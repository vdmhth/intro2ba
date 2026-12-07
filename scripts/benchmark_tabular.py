"""Compare tabular classifiers on the chronological PaySim validation period."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.fraud.features.transactions import (
    CATEGORICAL_FEATURES,
    CONTEXT_FEATURES,
    FEATURE_SETS,
    build_features,
)


ALERT_BUDGETS = (500, 1000, 2000)
MODELS = ("lightgbm", "catboost", "xgboost", "tabm", "tabicl")
TREE_GRID = {
    "catboost": (
        {"iterations": 450, "depth": 6, "learning_rate": 0.045, "l2_leaf_reg": 8},
        {"iterations": 650, "depth": 8, "learning_rate": 0.035, "l2_leaf_reg": 12},
    ),
    "xgboost": (
        {"n_estimators": 450, "max_depth": 5, "learning_rate": 0.045, "min_child_weight": 4},
        {"n_estimators": 650, "max_depth": 7, "learning_rate": 0.035, "min_child_weight": 6},
    ),
}


def alert_metrics(labels, amounts, scores):
    """Use the highest recall under each alert cap, keeping tied scores together."""
    labels = np.asarray(labels, dtype=bool)
    amounts = np.asarray(amounts)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all() or len(scores) != len(labels):
        raise ValueError("Expected one finite score per validation row")
    frauds = int(labels.sum())
    fraud_amount = float(amounts[labels].sum())
    if not 0 < frauds < len(labels) or fraud_amount <= 0:
        raise ValueError("Expected both classes and a positive fraudulent amount")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    hits = np.cumsum(labels[order])
    hits_value = np.cumsum(labels[order] * amounts[order])
    endpoints = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
    by_budget = {}
    for budget in ALERT_BUDGETS:
        eligible = endpoints[endpoints < budget]
        if not eligible.size:
            by_budget[str(budget)] = None
            continue
        index = eligible[np.argmax(hits[eligible])]
        alerts = int(index) + 1
        caught = int(hits[index])
        missed_amount = max(0.0, fraud_amount - float(hits_value[index]))
        by_budget[str(budget)] = {
            "alerts": alerts,
            "frauds_detected": caught,
            "precision": caught / alerts,
            "recall": caught / frauds,
            "missed_fraud_amount": missed_amount,
            "missed_fraud_amount_fraction": missed_amount / fraud_amount,
            "threshold": float(ranked[index]),
        }
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "by_alert_budget": by_budget,
    }


def fit_tree(model_name, settings, x_train, y_train, x_val, threads):
    if model_name == "catboost":
        from src.fraud.models.catboost import fit_catboost

        start = perf_counter()
        estimator = fit_catboost(x_train, y_train, settings=settings, threads=threads)
        return time_predictions(
            lambda rows: estimator.predict_proba(rows)[:, 1], x_val, perf_counter() - start
        )

    from xgboost import XGBClassifier

    categorical = [name for name in x_train if name in CATEGORICAL_FEATURES]
    x_train, x_val = x_train.copy(), x_val.copy()
    for name in categorical:
        x_train[name] = x_train[name].astype("category")
        x_val[name] = pd.Categorical(x_val[name], categories=x_train[name].cat.categories)
    estimator = XGBClassifier(
        **settings,
        tree_method="hist",
        enable_categorical=True,
        max_delta_step=1.5,
        reg_lambda=8,
        n_jobs=threads,
        random_state=42,
    )
    start = perf_counter()
    estimator.fit(x_train, y_train)
    fit_seconds = perf_counter() - start
    return time_predictions(lambda rows: estimator.predict_proba(rows)[:, 1], x_val, fit_seconds)


def time_predictions(predict, validation, fit_seconds, latency_trials=12):
    started = perf_counter()
    scores = predict(validation)
    predict_seconds = perf_counter() - started
    latencies = []
    for index in range(min(latency_trials, len(validation))):
        row = validation.iloc[index:index + 1]
        started = perf_counter()
        predict(row)
        latencies.append((perf_counter() - started) * 1000)
    return scores, {
        "fit_seconds": fit_seconds,
        "validation_predict_seconds": predict_seconds,
        "single_row_median_ms": float(np.median(latencies)),
        "single_row_latency_trials": len(latencies),
    }


def torch_device(torch, device, threads):
    torch.set_num_threads(threads)
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def fit_tabm(args, x_train, y_train, x_val):
    import torch
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
    from tabm import TabM

    device = torch_device(torch, args.device, args.threads)
    torch.manual_seed(42)
    numeric = [name for name in x_train if name not in CATEGORICAL_FEATURES]
    categorical = [name for name in x_train if name in CATEGORICAL_FEATURES]
    prepare = ColumnTransformer([
        (
            "numeric",
            make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                QuantileTransformer(
                    n_quantiles=256, output_distribution="normal", subsample=100_000, random_state=42
                ),
            ),
            numeric,
        ),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)

    start = perf_counter()
    train = tensor(prepare.fit_transform(x_train))
    labels = tensor(y_train.to_numpy())
    settings = {
        "arch_type": "tabm-mini", "n_blocks": 2, "d_block": 128, "k": 8, "dropout": 0.1,
    }
    model = TabM.make(n_num_features=train.shape[1], d_out=1, **settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0003)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=tensor(np.array(16.0)))
    fit_seconds = perf_counter() - start

    def predict(rows):
        prepared = tensor(prepare.transform(rows))
        with torch.inference_mode():
            return np.concatenate([
                model(batch).squeeze(-1).sigmoid().mean(dim=1).cpu().numpy()
                for batch in prepared.split(8192)
            ])

    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        row_order = torch.randperm(len(train), device=device)
        for indices in row_order.split(8192):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train[indices]).squeeze(-1)
            target = labels[indices].unsqueeze(1).expand_as(logits)
            loss(logits, target).backward()
            optimizer.step()
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        fit_seconds += perf_counter() - started
        print(f"TabM epoch {epoch}/{args.epochs} on {device}", flush=True)
        if epoch in {max(1, args.epochs // 2), args.epochs}:
            model.eval()
            scores, timing = time_predictions(predict, x_val, fit_seconds)
            yield {**settings, "epoch": epoch, "positive_weight": 16, "device": device}, scores, timing


def fit_tabicl(args, x_train, y_train, x_val):
    import torch
    from tabicl import TabICLClassifier

    device = torch_device(torch, args.device, args.threads)
    negative = np.flatnonzero(y_train.to_numpy() == 0)
    positive = np.flatnonzero(y_train.to_numpy() == 1)
    for context_size in args.context_sizes:
        rng = np.random.default_rng(42)
        positives = max(1, min(len(positive), round(context_size * 0.20)))
        indices = np.concatenate([
            rng.choice(positive, positives, replace=False),
            rng.choice(negative, context_size - positives, replace=False),
        ])
        rng.shuffle(indices)
        settings = {
            "context_rows": context_size, "context_frauds": positives,
            "n_estimators": args.icl_estimators, "device": device,
            "checkpoint": args.checkpoint.name,
        }
        print(f"TabICLv2 context {context_size} on {device}", flush=True)
        estimator = TabICLClassifier(
            model_path=args.checkpoint,
            allow_auto_download=False,
            n_estimators=args.icl_estimators,
            batch_size=1,
            kv_cache=True,
            device=device,
            random_state=42,
            n_jobs=args.threads,
        )
        started = perf_counter()
        estimator.fit(x_train.iloc[indices], y_train.iloc[indices])
        fit_seconds = perf_counter() - started

        def predict(rows):
            result = []
            for start in range(0, len(rows), args.query_batch_size):
                batch = rows.iloc[start:start + args.query_batch_size]
                result.append(estimator.predict_proba(batch)[:, 1])
                if start and len(rows) > args.query_batch_size and len(result) % 16 == 0:
                    print(f"TabICLv2 scored {min(start + len(batch), len(rows)):,}/{len(rows):,}", flush=True)
            return np.concatenate(result)

        scores, timing = time_predictions(predict, x_val, fit_seconds, latency_trials=5)
        yield settings, scores, timing


def candidates(args, x_train, y_train, x_val, reference):
    if args.model == "lightgbm":
        from src.fraud.models.training import train_model

        settings = {**reference["model_params"], "n_jobs": args.threads}
        start = perf_counter()
        model = train_model(
            x_train, y_train, model="lightgbm", model_params=settings,
            imbalance=reference["imbalance"],
        )
        scores, timing = time_predictions(
            lambda rows: model.predict_proba(rows)[:, 1], x_val, perf_counter() - start
        )
        yield {**settings, "imbalance": reference["imbalance"]}, scores, timing
    elif args.model == "tabm":
        yield from fit_tabm(args, x_train, y_train, x_val)
    elif args.model == "tabicl":
        yield from fit_tabicl(args, x_train, y_train, x_val)
    else:
        for settings in TREE_GRID[args.model]:
            print(f"Running {args.model} {settings}", flush=True)
            scores, timing = fit_tree(args.model, settings, x_train, y_train, x_val, args.threads)
            yield settings, scores, timing


def run_benchmark(args):
    previous = json.loads(args.reference.read_text(encoding="utf-8"))
    champion = max(previous["results"], key=lambda entry: entry["average_precision"])
    train_end, val_end = previous["train_end"], previous["val_end"]
    columns = ["step", "nameDest", "type", "amount", "isFraud", *CONTEXT_FEATURES]
    transactions = pd.read_parquet(args.data, columns=columns, filters=[("step", "<=", val_end)])
    features = build_features(transactions, include_context=True)
    if previous["scope"] == "transfer_cash_out":
        eligible = transactions["type"].isin(("TRANSFER", "CASH_OUT"))
    elif previous["scope"] == "all":
        eligible = pd.Series(True, index=transactions.index)
    else:
        raise ValueError(f"Unsupported reference scope: {previous['scope']}")
    train = eligible & (transactions["step"] <= train_end)
    val = eligible & (transactions["step"] > train_end)
    y_train = transactions.loc[train, "isFraud"]
    y_val = transactions.loc[val, "isFraud"]
    amounts = transactions.loc[val, "amount"]
    results = []
    for feature_set in args.feature_sets:
        selected = [name for name in champion["config"]["features"] if name in FEATURE_SETS[feature_set]]
        x_train = features.loc[train, selected]
        x_val = features.loc[val, selected]
        print(f"Feature set {feature_set}", flush=True)
        for settings, scores, timing in candidates(args, x_train, y_train, x_val, champion["config"]):
            metrics = alert_metrics(y_val, amounts, scores)
            results.append({
                "feature_set": feature_set,
                "features": selected,
                "settings": settings,
                **metrics,
                **timing,
            })
            print(f"AP {metrics['average_precision']:.4f} | {metrics['by_alert_budget']['1000']}", flush=True)
    return {
        "model": args.model,
        "version": version(args.model),
        "reference": str(args.reference),
        "scope": previous["scope"],
        "train_end": train_end,
        "val_end": val_end,
        "train_rows": int(train.sum()),
        "validation_rows": int(val.sum()),
        "validation_frauds": int(y_val.sum()),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/interim/full_data.parquet.gzip"))
    parser.add_argument(
        "--reference", type=Path, default=Path("reports/model_validation_option_a_retune.json")
    )
    parser.add_argument("--feature-sets", nargs="+", choices=("base", "full"), default=("base", "full"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--context-sizes", nargs="+", type=int, default=(1024, 4096))
    parser.add_argument("--icl-estimators", type=int, default=1)
    parser.add_argument("--query-batch-size", type=int, default=2048)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(".venv/tabicl-classifier-v2-20260212.ckpt")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    if min(args.threads, args.epochs, args.icl_estimators, args.query_batch_size) < 1:
        parser.error("Threads, epochs, estimator count, and query batch size must be positive")
    if args.model == "tabicl" and (min(args.context_sizes) < 2 or not args.checkpoint.is_file()):
        parser.error("TabICL requires a local checkpoint and at least two context rows")
    report = run_benchmark(args)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
