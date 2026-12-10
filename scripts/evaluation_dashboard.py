
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "reports" / "evaluation"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = EVALUATION_DIR / "model_comparison.csv"
RULE_PATH = EVALUATION_DIR / "rule_baselines_validation.csv"

CHART_CONFIG = {"displaylogo": False, "responsive": True}

st.set_page_config(
    page_title="Fraud Detection Evaluation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. STYLING
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }
    [data-testid="stMetric"] {
        background: #F7F9FC;
        border: 1px solid #E5EAF1;
        padding: 15px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATA LOADING
# ============================================================

@st.cache_data
def load_data():
    models = pd.read_csv(MODEL_PATH)
    rules = pd.read_csv(RULE_PATH)

    models.columns = models.columns.str.strip()
    rules.columns = rules.columns.str.strip()

    return models, rules


@st.cache_data
def load_holdout_data():

    records = []

    model_name_map = {
        "catboost": "CatBoost",
        "tabicl": "TabICL",
        "lightgbm": "LightGBM",
        "xgboost": "XGBoost",
        "tabm": "TabM",
    }

    for file_path in sorted(
        REPORTS_DIR.glob("tabular_holdout_*.json")
    ):

        try:
            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            raw_model = str(
                data.get("model", file_path.stem)
            ).lower()

            model_name = model_name_map.get(
                raw_model,
                raw_model.title()
            )

            results = data.get("results", [])

            if not isinstance(results, list):
                continue

            for item in results:

                if not isinstance(item, dict):
                    continue

                feature_set = item.get(
                    "feature_set",
                    "unknown"
                )

                threshold = item.get("threshold")

                for period in [
                    "validation",
                    "test",
                    "stream"
                ]:

                    metrics = item.get(period)

                    if not isinstance(metrics, dict):
                        continue

                    records.append({
                        "model": model_name,
                        "feature_set": feature_set,
                        "period": period,
                        "rows": metrics.get("rows"),
                        "frauds": metrics.get("frauds"),
                        "average_precision": metrics.get(
                            "average_precision"
                        ),
                        "alerts": metrics.get("alerts"),
                        "alert_rate": metrics.get("alert_rate"),
                        "frauds_detected": metrics.get(
                            "frauds_detected"
                        ),
                        "false_alerts": metrics.get(
                            "false_alerts"
                        ),
                        "precision": metrics.get("precision"),
                        "recall": metrics.get("recall"),
                        "missed_fraud_amount": metrics.get(
                            "missed_fraud_amount"
                        ),
                        "missed_fraud_amount_share": metrics.get(
                            "missed_fraud_amount_fraction"
                        ),
                        "threshold": threshold,
                        "scope": data.get("scope"),
                    })

        except (OSError, json.JSONDecodeError) as error:

            st.warning(
                f"Could not read {file_path.name}: {error}"
            )

    columns = [
        "model",
        "feature_set",
        "period",
        "rows",
        "frauds",
        "average_precision",
        "alerts",
        "alert_rate",
        "frauds_detected",
        "false_alerts",
        "precision",
        "recall",
        "missed_fraud_amount",
        "missed_fraud_amount_share",
        "threshold",
        "scope",
    ]

    return pd.DataFrame(records, columns=columns)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def format_percent(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:.2%}"


def format_number(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"


def apply_layout(fig, height=450):

    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=55, r=35, t=65, b=75),
        font=dict(
            family="Arial, sans-serif",
            size=12,
            color="#243247"
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="#E9EEF5",
        zeroline=False,
        automargin=True
    )

    return fig


def show_table(data, formats=None):

    if formats:
        data = data.style.format(
            formats,
            na_rep="N/A"
        )

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 5. PAGE HEADER
# ============================================================

st.title("Fraud Detection Evaluation Dashboard")

st.markdown(
    """
    Evaluation of fraud detection models, feature engineering,
    holdout performance, operational trade-offs, and rule-based baselines.
    """
)

st.caption(
    "Project scope: TRANSFER and CASH_OUT transactions"
)


# ============================================================
# 6. LOAD DATA AND VALIDATE
# ============================================================

try:
    models, rules = load_data()
    holdouts = load_holdout_data()

except FileNotFoundError as error:

    st.error(
        f"Required file not found: {error.filename}"
    )
    st.stop()

except Exception as error:

    st.error(f"Unable to load evaluation data: {error}")
    st.stop()


MODEL_REQUIRED = [
    "model",
    "feature_set",
    "average_precision",
    "alerts_at_1000_budget",
    "precision_at_1000_budget",
    "recall_at_1000_budget",
    "missed_fraud_amount_share_at_1000_budget",
    "threshold_at_1000_budget",
]

RULE_REQUIRED = [
    "rule",
    "rows",
    "tp",
    "tn",
    "fp",
    "fn",
    "alerts",
    "precision",
    "recall",
    "f1",
    "missed_fraud_amount_fraction",
]

missing_model = [
    c for c in MODEL_REQUIRED
    if c not in models.columns
]

missing_rule = [
    c for c in RULE_REQUIRED
    if c not in rules.columns
]

if missing_model or missing_rule:

    st.error("Required columns are missing.")

    if missing_model:
        st.write("Model CSV missing:", missing_model)

    if missing_rule:
        st.write("Rule CSV missing:", missing_rule)

    st.stop()


numeric_model_columns = MODEL_REQUIRED[2:]

for column in numeric_model_columns:
    models[column] = pd.to_numeric(
        models[column],
        errors="coerce"
    )

for column in RULE_REQUIRED[1:]:
    rules[column] = pd.to_numeric(
        rules[column],
        errors="coerce"
    )

models["model"] = models["model"].astype(str).str.strip()
models["feature_set"] = (
    models["feature_set"].astype(str).str.strip().str.lower()
)

rules["rule"] = rules["rule"].astype(str).str.strip()

models = models.dropna(
    subset=["model", "feature_set", "average_precision"]
).copy()

if models.empty or rules.empty:
    st.error("Evaluation data is empty.")
    st.stop()


# ============================================================
# 7. SIDEBAR
# ============================================================

st.sidebar.title("Dashboard Controls")

feature_options = sorted(
    models["feature_set"].unique().tolist()
)

selected_features = st.sidebar.multiselect(
    "Feature Set",
    options=feature_options,
    default=feature_options
)

if not selected_features:
    st.warning("Select at least one feature set.")
    st.stop()

model_filtered = models[
    models["feature_set"].isin(selected_features)
].copy()

if model_filtered.empty:
    st.warning("No models match the selected filters.")
    st.stop()

st.sidebar.divider()

st.sidebar.caption(
    f"Model configurations: {len(models)}"
)

st.sidebar.caption(
    f"Rule baselines: {len(rules)}"
)

st.sidebar.caption(
    f"Holdout records: {len(holdouts)}"
)


# ============================================================
# 8. SELECTED CANDIDATE
# ============================================================

# Acceptance criteria
KPI_THRESHOLDS = {
    "average_precision": 0.50,
    "precision_at_1000_budget": 0.30,
    "recall_at_1000_budget": 0.58,
    "alerts_at_1000_budget": 1000,
    "missed_fraud_amount_share_at_1000_budget": 0.15,
}

# Select the best Full configuration for each model.
full_models = models[
    models["feature_set"] == "full"
].copy()

full_models = full_models.sort_values(
    "average_precision",
    ascending=False
).drop_duplicates(
    subset=["model"],
    keep="first"
)

# Select CatBoost Full as the candidate.
candidate_rows = full_models[
    full_models["model"].str.lower() == "catboost"
]

if not candidate_rows.empty:
    candidate = candidate_rows.iloc[0]
    candidate_name = "CatBoost Full"
else:
    candidate = full_models.iloc[0]
    candidate_name = (
        f"{candidate['model']} Full"
    )

# ============================================================
# 9. EXECUTIVE SUMMARY
# ============================================================

st.divider()
st.header("1. Executive Summary")

st.markdown(f"**Selected candidate: {candidate_name}**")

st.caption(
    "Validation results at the 1,000-alert budget."
)

kpis = st.columns(5)

kpi_data = [
    (
        "Average Precision",
        f"{candidate['average_precision']:.4f}"
    ),
    (
        "Precision",
        format_percent(candidate["precision_at_1000_budget"])
    ),
    (
        "Recall",
        format_percent(candidate["recall_at_1000_budget"])
    ),
    (
        "Alerts",
        format_number(candidate["alerts_at_1000_budget"])
    ),
    (
        "Missed Fraud Amount",
        format_percent(
            candidate[
                "missed_fraud_amount_share_at_1000_budget"
            ]
        )
    ),
]

for col, (label, value) in zip(kpis, kpi_data):
    col.metric(label, value)


st.info(
    "These are Validation results. They must not be confused "
    "with Test or Stream performance."
)

st.warning(
    "**Target leakage limitation:** CatBoost Full uses six generated "
    "contextual features that were conditionally generated using "
    "simulated fraud labels. This creates a target leakage or shortcut "
    "learning risk. Its performance should be treated as experimental, "
    "not as evidence of production readiness."
)

# ============================================================
# 9. KPI ACCEPTANCE EVALUATION
# ============================================================

st.subheader("KPI Acceptance Evaluation")

st.caption(
    "Each model is evaluated using its best Full feature-set "
    "configuration. PASS requires all five acceptance criteria."
)

evaluation_rows = []

for _, row in full_models.iterrows():

    ap = row["average_precision"]
    precision = row["precision_at_1000_budget"]
    recall = row["recall_at_1000_budget"]
    alerts = row["alerts_at_1000_budget"]
    missed = row["missed_fraud_amount_share_at_1000_budget"]

    checks = {
        "AP": pd.notna(ap) and ap >= 0.50,
        "Precision": (
            pd.notna(precision) and precision >= 0.30
        ),
        "Recall": (
            pd.notna(recall) and recall >= 0.58
        ),
        "Alerts": (
            pd.notna(alerts) and alerts <= 1000
        ),
        "Missed Amount": (
            pd.notna(missed) and missed <= 0.15
        ),
    }

    passed = sum(checks.values())

    evaluation_rows.append({
        "Model": row["model"],
        "Average Precision": ap,
        "AP": "PASS" if checks["AP"] else "FAIL",
        "Precision": precision,
        "Precision KPI": (
            "PASS" if checks["Precision"] else "FAIL"
        ),
        "Recall": recall,
        "Recall KPI": (
            "PASS" if checks["Recall"] else "FAIL"
        ),
        "Alerts": alerts,
        "Alerts KPI": (
            "PASS" if checks["Alerts"] else "FAIL"
        ),
        "Missed Amount Share": missed,
        "Missed Amount KPI": (
            "PASS" if checks["Missed Amount"] else "FAIL"
        ),
        "Score": f"{passed}/5",
        "Overall Status": (
            "PASS" if passed == 5 else "FAIL"
        ),
    })

kpi_results = pd.DataFrame(evaluation_rows)

# Show all five models in a consistent order.
model_order = [
    "CatBoost",
    "LightGBM",
    "XGBoost",
    "TabM",
    "TabICL",
]

kpi_results["_order"] = (
    kpi_results["Model"]
    .map({name: i for i, name in enumerate(model_order)})
    .fillna(999)
)

kpi_results = (
    kpi_results
    .sort_values("_order")
    .drop(columns="_order")
)

# Summary metrics
pass_count = (
    kpi_results["Overall Status"] == "PASS"
).sum()

col1, col2, col3 = st.columns(3)

col1.metric("Models Evaluated", len(kpi_results))
col2.metric("Models Passed", int(pass_count))
col3.metric("Models Failed", int(len(kpi_results) - pass_count))

# Detailed KPI table
show_table(
    kpi_results,
    {
        "Average Precision": "{:.4f}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "Alerts": "{:,.0f}",
        "Missed Amount Share": "{:.2%}",
    }
)

if pass_count > 0:
    passed_models = kpi_results.loc[
        kpi_results["Overall Status"] == "PASS",
        "Model"
    ].tolist()

    st.success(
        "Models meeting all five acceptance criteria: "
        + ", ".join(passed_models)
    )
else:
    st.error(
        "No model currently meets all five acceptance criteria."
    )

st.caption(
    "Criteria: AP >= 0.50 | Precision >= 30% | "
    "Recall >= 58% | Alerts <= 1,000 | "
    "Missed Fraud Amount Share <= 15%."
)


# ============================================================
# 10. MODEL PERFORMANCE
# ============================================================

st.divider()
st.header("2. Model Performance")


st.subheader("2.1 Average Precision")

ap_data = model_filtered.sort_values(
    "average_precision",
    ascending=False
)

fig = px.bar(
    ap_data,
    x="model",
    y="average_precision",
    color="feature_set",
    barmode="group",
    text_auto=".3f",
    color_discrete_map={
        "base": "#94A3B8",
        "full": "#2563EB"
    },
    labels={
        "model": "Model",
        "average_precision": "Average Precision",
        "feature_set": "Feature Set"
    }
)

fig.update_yaxes(
    title="Average Precision",
    range=[0, 0.65]
)

fig.update_xaxes(title="")

apply_layout(fig)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=CHART_CONFIG
)


st.subheader("2.2 Precision and Recall")

pr_data = model_filtered.melt(
    id_vars=["model", "feature_set"],
    value_vars=[
        "precision_at_1000_budget",
        "recall_at_1000_budget"
    ],
    var_name="metric",
    value_name="score"
)

pr_data["metric"] = pr_data["metric"].map({
    "precision_at_1000_budget": "Precision",
    "recall_at_1000_budget": "Recall"
})

fig = px.bar(
    pr_data,
    x="model",
    y="score",
    color="metric",
    facet_col="feature_set",
    barmode="group",
    text_auto=".1%",
    color_discrete_map={
        "Precision": "#0F766E",
        "Recall": "#2563EB"
    }
)

fig.update_yaxes(
    range=[0, 1],
    tickformat=".0%"
)

fig.update_xaxes(title="")

apply_layout(fig, 500)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=CHART_CONFIG
)


# ============================================================
# 11. FEATURE ENGINEERING IMPACT
# ============================================================

st.divider()
st.header("3. Feature Engineering Impact")

base = models[
    models["feature_set"] == "base"
]

full = models[
    models["feature_set"] == "full"
]

improvement = base.merge(
    full,
    on="model",
    suffixes=("_base", "_full")
)

if not improvement.empty:

    improvement["AP Improvement (pp)"] = (
        improvement["average_precision_full"]
        - improvement["average_precision_base"]
    ) * 100

    improvement["Precision Improvement (pp)"] = (
        improvement["precision_at_1000_budget_full"]
        - improvement["precision_at_1000_budget_base"]
    ) * 100

    improvement["Recall Improvement (pp)"] = (
        improvement["recall_at_1000_budget_full"]
        - improvement["recall_at_1000_budget_base"]
    ) * 100

    improvement["Missed Amount Reduction (pp)"] = (
        improvement[
            "missed_fraud_amount_share_at_1000_budget_base"
        ]
        - improvement[
            "missed_fraud_amount_share_at_1000_budget_full"
        ]
    ) * 100

    improvement_columns = [
        "AP Improvement (pp)",
        "Precision Improvement (pp)",
        "Recall Improvement (pp)",
        "Missed Amount Reduction (pp)"
    ]

    fig = go.Figure()

    for metric in improvement_columns:

        fig.add_trace(
            go.Bar(
                name=metric,
                x=improvement["model"],
                y=improvement[metric],
                text=[
                    f"{v:+.2f}"
                    for v in improvement[metric]
                ],
                textposition="outside"
            )
        )

    fig.update_layout(
        barmode="group",
        title="Base vs Full Feature Improvement",
        xaxis_title="Model",
        yaxis_title="Improvement (percentage points)"
    )

    apply_layout(fig, 500)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=CHART_CONFIG
    )

    st.caption(
        "Missed Amount Reduction is calculated as Base minus Full. "
        "Positive values indicate a reduction in missed fraud amount share."
    )

    show_table(
        improvement[
            ["model"] + improvement_columns
        ],
        {
            column: "{:+.2f} pp"
            for column in improvement_columns
        }
    )

else:

    st.warning(
        "No matching Base and Full feature-set pairs were found."
    )


# ============================================================
# 12. HOLDOUT PERFORMANCE
# ============================================================

st.divider()
st.header("4. Holdout Performance")

st.caption(
    "Results are loaded directly from existing tabular_holdout JSON files. "
    "Only available model and feature-set combinations are displayed."
)

if not holdouts.empty:

    holdout_models = sorted(
        holdouts["model"].dropna().unique().tolist()
    )

    selected_holdout_models = st.multiselect(
        "Select holdout models",
        options=holdout_models,
        default=holdout_models,
        key="holdout_models"
    )

    metric_labels = {
        "average_precision": "Average Precision",
        "precision": "Precision",
        "recall": "Recall",
        "alerts": "Alerts",
        "missed_fraud_amount_share": "Missed Fraud Amount Share"
    }

    selected_holdout_metric = st.selectbox(
        "Holdout metric",
        options=list(metric_labels.keys()),
        format_func=lambda x: metric_labels[x],
        key="holdout_metric"
    )

    holdout_filtered = holdouts[
        holdouts["model"].isin(selected_holdout_models)
    ].copy()

    if not holdout_filtered.empty:

        fig = px.bar(
            holdout_filtered,
            x="model",
            y=selected_holdout_metric,
            color="feature_set",
            facet_col="period",
            barmode="group",
            category_orders={
                "period": [
                    "validation",
                    "test",
                    "stream"
                ],
                "feature_set": [
                    "base",
                    "full"
                ]
            },
            text_auto=".3f",
            labels={
                "model": "Model",
                "feature_set": "Feature Set",
                selected_holdout_metric:
                    metric_labels[selected_holdout_metric]
            },
            title=metric_labels[selected_holdout_metric]
        )

        if selected_holdout_metric in [
            "average_precision",
            "precision",
            "recall",
            "missed_fraud_amount_share"
        ]:
            fig.update_yaxes(tickformat=".1%")

        apply_layout(fig, 480)

        st.plotly_chart(
            fig,
            use_container_width=True,
            config=CHART_CONFIG
        )

        st.subheader("Holdout Results Table")

        holdout_display = holdout_filtered.sort_values(
            ["period", "model", "feature_set"]
        )

        show_table(
            holdout_display,
            {
                "average_precision": "{:.4f}",
                "precision": "{:.2%}",
                "recall": "{:.2%}",
                "missed_fraud_amount_share": "{:.2%}",
                "alert_rate": "{:.3%}",
                "rows": "{:,.0f}",
                "frauds": "{:,.0f}",
                "alerts": "{:,.0f}",
                "frauds_detected": "{:,.0f}",
                "false_alerts": "{:,.0f}",
                "missed_fraud_amount": "{:,.2f}",
                "threshold": "{:.6f}"
            }
        )

        st.download_button(
            "Download Holdout Results CSV",
            data=holdout_filtered.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="holdout_performance.csv",
            mime="text/csv"
        )

    else:

        st.info("No records match the selected models.")

else:

    st.warning(
        "No holdout JSON files were found in the reports directory."
    )


# ============================================================
# 13. OPERATIONAL TRADE-OFF
# ============================================================

st.divider()
st.header("5. Operational Trade-off")

fig = px.scatter(
    model_filtered,
    x="alerts_at_1000_budget",
    y="missed_fraud_amount_share_at_1000_budget",
    color="model",
    symbol="feature_set",
    hover_data=[
        "average_precision",
        "precision_at_1000_budget",
        "recall_at_1000_budget",
        "threshold_at_1000_budget"
    ],
    labels={
        "alerts_at_1000_budget": "Number of Alerts",
        "missed_fraud_amount_share_at_1000_budget":
            "Missed Fraud Amount Share"
    }
)

fig.update_yaxes(tickformat=".1%")

fig.add_trace(
    go.Scatter(
        x=[candidate["alerts_at_1000_budget"]],
        y=[
            candidate[
                "missed_fraud_amount_share_at_1000_budget"
            ]
        ],
        mode="markers+text",
        name="Selected Candidate",
        text=[candidate_name],
        textposition="top center",
        marker={
            "symbol": "star",
            "size": 18,
            "color": "#DC2626"
        }
    )
)

apply_layout(fig, 500)

st.plotly_chart(
    fig,
    use_container_width=True,
    config=CHART_CONFIG
)

st.warning(
    "Missed Fraud Amount Share is not necessarily realized financial loss. "
    "A validated cost matrix is required for reliable cost comparisons."
)


# ============================================================
# 14. RULE-BASED BASELINE EVALUATION
# ============================================================

st.divider()
st.header("6. Rule-based Baseline Evaluation")

rule_label_map = {
    "isflaggedfraud": "Flagged Fraud",
    "amount_above_eda_cutoff": "Amount Above Cutoff",
    "isflaggedfraud_or_amount_above_cutoff":
        "Flag OR Amount Cutoff"
}

rules["rule_display"] = rules["rule"].apply(
    lambda value: rule_label_map.get(
        value.lower(),
        value.replace("_", " ").title()
    )
)

left, right = st.columns(2)

with left:

    fig = px.bar(
        rules.sort_values("recall"),
        x="recall",
        y="rule_display",
        orientation="h",
        text_auto=".1%",
        title="Recall by Rule"
    )

    fig.update_xaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    apply_layout(fig, 370)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=CHART_CONFIG
    )


with right:

    fig = px.bar(
        rules.sort_values("alerts"),
        x="alerts",
        y="rule_display",
        orientation="h",
        text_auto=",.0f",
        title="Alert Volume by Rule"
    )

    apply_layout(fig, 370)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=CHART_CONFIG
    )


st.subheader("Rule Baseline Metrics")

rule_columns = [
    "rule",
    "rows",
    "tp",
    "fp",
    "fn",
    "alerts",
    "precision",
    "recall",
    "f1",
    "specificity",
    "missed_fraud_amount_fraction",
    "total_cost"
]

rule_columns = [
    c for c in rule_columns
    if c in rules.columns
]

show_table(
    rules[rule_columns],
    {
        "precision": "{:.2%}",
        "recall": "{:.2%}",
        "f1": "{:.4f}",
        "specificity": "{:.2%}",
        "missed_fraud_amount_fraction": "{:.2%}",
        "total_cost": "{:,.2f}"
    }
)


# ============================================================
# 15. DETAILED RESULTS
# ============================================================

st.divider()
st.header("7. Detailed Results")

with st.expander("Model Comparison Table"):

    show_table(
        model_filtered.sort_values(
            "average_precision",
            ascending=False
        ),
        {
            "average_precision": "{:.4f}",
            "precision_at_1000_budget": "{:.2%}",
            "recall_at_1000_budget": "{:.2%}",
            "missed_fraud_amount_share_at_1000_budget": "{:.2%}",
            "threshold_at_1000_budget": "{:.6f}"
        }
    )


with st.expander("Threshold Details"):

    st.caption(
        "Thresholds are model-specific and should not be directly "
        "compared across different model architectures."
    )

    threshold_display = models[
        [
            "model",
            "feature_set",
            "threshold_at_1000_budget",
            "alerts_at_1000_budget"
        ]
    ].sort_values(
        ["model", "feature_set"]
    )

    show_table(
        threshold_display,
        {
            "threshold_at_1000_budget": "{:.6f}",
            "alerts_at_1000_budget": "{:,.0f}"
        }
    )


with st.expander("Raw Rule Baseline Results"):

    show_table(
        rules.drop(
            columns=["rule_display"]
        )
    )


# ============================================================
# 16. DOWNLOAD RESULTS
# ============================================================

st.divider()
st.header("8. Download Evaluation Results")

col1, col2, col3 = st.columns(3)

with col1:

    st.download_button(
        "Download Model Comparison CSV",
        data=models.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="model_comparison.csv",
        mime="text/csv",
        use_container_width=True
    )

with col2:

    st.download_button(
        "Download Rule Baselines CSV",
        data=rules.drop(
            columns=["rule_display"]
        ).to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="rule_baselines_validation.csv",
        mime="text/csv",
        use_container_width=True
    )

with col3:

    st.download_button(
        "Download Holdout CSV",
        data=holdouts.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="holdout_performance.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# 17. FOOTER
# ============================================================

st.divider()

st.caption(
    "Fraud Detection Evaluation Dashboard | "
    "Existing experiment artifacts only | "
    "No model retraining is performed."
)
