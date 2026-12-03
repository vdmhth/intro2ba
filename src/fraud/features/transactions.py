"""Construct transaction features in chronological order."""

import numpy as np
import pandas as pd


HISTORY_FEATURES = (
    "dest_prior_count",
    "is_new_dest",
    "dest_steps_since_last",
    "dest_recv_24h",
)
BASE_FEATURES = ("amount_log", "type", "hour_sin", "hour_cos", *HISTORY_FEATURES)
CONTEXT_FEATURES = (
    "user_agent",
    "orig_account_age",
    "dest_account_age",
    "address_mismatch",
    "failed_attempts",
    "distance_to_billing",
)
AMOUNT_HISTORY_FEATURES = ("dest_amount_24h", "amount_log_vs_dest_prior_mean")
CASH_OUT_HISTORY_FEATURES = ("dest_cash_out_6h", "dest_steps_since_cash_out")
RECIPIENT_PROFILE_FEATURES = (
    "dest_recv_same_step",
    "dest_transfer_recv_24h",
    "amount_log_vs_dest_prior_max",
)
CATEGORICAL_FEATURES = frozenset(("type", "user_agent", "address_mismatch", "is_new_dest"))
FEATURE_SETS = {
    "base": BASE_FEATURES,
    "base_no_history": tuple(name for name in BASE_FEATURES if name not in HISTORY_FEATURES),
    "full": BASE_FEATURES + CONTEXT_FEATURES,
    "base_amount_history": BASE_FEATURES + AMOUNT_HISTORY_FEATURES,
    "full_amount_history": BASE_FEATURES + CONTEXT_FEATURES + AMOUNT_HISTORY_FEATURES,
}


def build_features(
    transactions: pd.DataFrame,
    *,
    include_context: bool = False,
    include_amount_history: bool = False,
    include_cash_out_history: bool = False,
    include_recipient_profile: bool = False,
) -> pd.DataFrame:
    """Build features over the full timeline, before splitting or filtering rows.

    Steps must be nonnegative and ordered. Ties use the original file order.
    The output keeps the input index and excludes labels and account IDs.
    """
    required = {"step", "nameDest", "type", "amount"}
    if include_context:
        required.update(CONTEXT_FEATURES)
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing transaction columns: {', '.join(sorted(missing))}")

    steps = transactions["step"]
    if (
        not pd.api.types.is_integer_dtype(steps)
        or pd.api.types.is_bool_dtype(steps)
        or steps.isna().any()
        or not steps.is_monotonic_increasing
        or (steps < 0).any()
    ):
        raise ValueError("step must contain nonnegative integers in chronological order")

    recipients, accounts = pd.factorize(transactions["nameDest"], sort=False)
    if (recipients < 0).any():
        raise ValueError("nameDest must be present for every transaction")
    amount = transactions["amount"].to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(amount).any() or (amount < 0).any():
        raise ValueError("amount must be finite and nonnegative when present")

    # Pack (recipient, step) into ordered keys. The padding keeps the earliest
    # possible 24-hour window from crossing into the preceding recipient.
    lookback = 23
    last_step = int(steps.iloc[-1]) if len(steps) else 0
    stride = last_step + lookback + 1
    if stride * max(len(accounts), 1) - 1 > np.iinfo(np.int64).max:
        raise ValueError("step range is too large to encode recipient history")
    steps = steps.to_numpy(dtype=np.int64)
    account_start = recipients.astype(np.int64, copy=False) * stride
    keys = account_start + steps + lookback
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    rank = np.arange(len(steps))
    first = np.searchsorted(sorted_keys, account_start[order])
    window_start = np.searchsorted(sorted_keys, sorted_keys - lookback)

    history_count = np.empty(len(steps), dtype=np.int64)
    history_count[order] = rank - first
    recent_count = np.empty(len(steps), dtype=np.int64)
    recent_count[order] = rank - window_start
    steps_since_last = np.full(len(steps), np.nan)
    has_previous = rank > first
    rows = order[has_previous]
    steps_since_last[rows] = steps[rows] - steps[order[rank[has_previous] - 1]]

    hour_angle = steps % 24 * (2 * np.pi / 24)
    features = pd.DataFrame(
        {
            "amount_log": np.log1p(amount),
            "type": transactions["type"],
            "hour_sin": np.sin(hour_angle),
            "hour_cos": np.cos(hour_angle),
            "dest_prior_count": history_count,
            "is_new_dest": (history_count == 0).astype(np.int8),
            "dest_steps_since_last": steps_since_last,
            "dest_recv_24h": recent_count,
        },
        index=transactions.index,
    )
    if include_context:
        features[list(CONTEXT_FEATURES)] = transactions[list(CONTEXT_FEATURES)]
    if include_amount_history:
        sorted_amount = amount[order]
        # Prefix totals at rank exclude the row currently being scored.
        amount_prefix = np.zeros(len(steps) + 1)
        np.cumsum(np.nan_to_num(sorted_amount, nan=0.0), out=amount_prefix[1:])
        known_prefix = np.zeros(len(steps) + 1, dtype=np.int64)
        np.cumsum(~np.isnan(sorted_amount), out=known_prefix[1:])
        prior_known = known_prefix[rank] - known_prefix[first]
        prior_mean = np.full(len(steps), np.nan)
        np.divide(
            amount_prefix[rank] - amount_prefix[first],
            prior_known,
            out=prior_mean,
            where=prior_known > 0,
        )
        recent_amount = np.empty(len(steps))
        relative_amount = np.empty(len(steps))
        recent_amount[order] = amount_prefix[rank] - amount_prefix[window_start]
        relative_amount[order] = np.log1p(sorted_amount) - np.log1p(prior_mean)
        features["dest_amount_24h"] = recent_amount
        features["amount_log_vs_dest_prior_mean"] = relative_amount
    if include_cash_out_history:
        cash_out = transactions["type"].eq("CASH_OUT").to_numpy(dtype=bool, na_value=False)[order]
        cash_out_prefix = np.zeros(len(steps) + 1, dtype=np.int64)
        np.cumsum(cash_out, out=cash_out_prefix[1:])
        six_hour_start = np.searchsorted(sorted_keys, sorted_keys - 5)
        recent_cash_out = np.empty(len(steps), dtype=np.int64)
        recent_cash_out[order] = cash_out_prefix[rank] - cash_out_prefix[six_hour_start]

        # Shift the running last occurrence to exclude the current transaction.
        previous_cash_out = np.full(len(steps), -1, dtype=np.int64)
        previous_cash_out[1:] = np.maximum.accumulate(np.where(cash_out[:-1], rank[:-1], -1))
        has_cash_out = previous_cash_out >= first
        steps_since_cash_out = np.full(len(steps), np.nan)
        rows = order[has_cash_out]
        steps_since_cash_out[rows] = steps[rows] - steps[order[previous_cash_out[has_cash_out]]]
        features["dest_cash_out_6h"] = recent_cash_out
        features["dest_steps_since_cash_out"] = steps_since_cash_out
    if include_recipient_profile:
        same_step = np.empty(len(steps), dtype=np.int64)
        same_step[order] = rank - np.searchsorted(sorted_keys, sorted_keys)
        transfer = transactions["type"].eq("TRANSFER").to_numpy(dtype=bool, na_value=False)[order]
        transfer_prefix = np.zeros(len(steps) + 1, dtype=np.int64)
        np.cumsum(transfer, out=transfer_prefix[1:])
        recent_transfers = np.empty(len(steps), dtype=np.int64)
        recent_transfers[order] = transfer_prefix[rank] - transfer_prefix[window_start]

        # Carry the last known maximum through rows with missing amounts.
        amounts_by_recipient = pd.Series(np.nan_to_num(amount, nan=-1.0)).groupby(
            recipients, sort=False
        )
        running_max = amounts_by_recipient.cummax().to_numpy()
        prior_max = np.full(len(steps), np.nan)
        rows_with_history = order[has_previous]
        prior_max[rows_with_history] = running_max[order[rank[has_previous] - 1]]
        prior_max[prior_max < 0] = np.nan
        features["dest_recv_same_step"] = same_step
        features["dest_transfer_recv_24h"] = recent_transfers
        features["amount_log_vs_dest_prior_max"] = np.log1p(amount) - np.log1p(prior_max)
    return features
