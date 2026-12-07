
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "reports" / "evaluation" / "model_comparison.csv"
RULE_PATH = ROOT / "reports" / "evaluation" / "rule_baselines_validation.csv"

st.set_page_config(
    page_title="Fraud Detection Evaluation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHART_TEMPLATE = "plotly_white"
CHART_CONFIG = {
    "displaylogo": False,
    "responsive": True,
}

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        h1 {
            font-weight: 750;
            letter-spacing: -0.5px;
        }

        h2 {
            padding-top: 0.5rem;
            font-weight: 700;
        }

        h3 {
            font-weight: 650;
        }

        [data-testid="stMetric"] {
            background-color: #F7F9FC;
            border: 1px solid #E5EAF1;
            padding: 16px 18px;
            border-radius: 10px;
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
        }

        [data-testid="stMetricValue"] {
            font-weight: 700;
        }

        .section-description {
            color: #64748B;
            font-size: 0.95rem;
        }

        @media print {
            [data-testid="stSidebar"] {
                display: none;
            }

            .block-container {
                max-width: 100%;
                padding: 0.5rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PAGE HEADER
# ============================================================

st.title("Fraud Detection Evaluation Dashboard")

st.markdown(
    """
    Comprehensive evaluation of fraud detection models, feature engineering
    strategies, operational performance, and rule-based baselines.
    """
)

st.caption(
    "Evaluation scope: Validation dataset | "
    "Model comparison: Base vs. Full feature sets"
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():
    models = pd.read_csv(MODEL_PATH)
    rules = pd.read_csv(RULE_PATH)

    models.columns = models.columns.str.strip()
    rules.columns = rules.columns.str.strip()

    return models, rules


try:
    models, rules = load_data()

except FileNotFoundError as error:
    st.error(
        f"Required evaluation file was not found: {error.filename}"
    )
    st.info(
        "Please verify that the evaluation CSV files are located "
        "in the reports/evaluation directory."
    )
    st.stop()

except Exception as error:
    st.error(f"Unable to load evaluation data: {error}")
    st.stop()


# ============================================================
# DATA VALIDATION
# ============================================================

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

missing_model = sorted(set(MODEL_REQUIRED) - set(models.columns))
missing_rule = sorted(set(RULE_REQUIRED) - set(rules.columns))

if missing_model or missing_rule:
    st.error("The evaluation CSV files are missing required columns.")

    if missing_model:
        st.write("Missing columns in model_comparison.csv:", missing_model)

    if missing_rule:
        st.write("Missing columns in rule_baselines_validation.csv:", missing_rule)

    st.stop()


# Convert numeric columns safely.
for column in MODEL_REQUIRED[2:]:
    models[column] = pd.to_numeric(
        models[column],
        errors="coerce",
    )

for column in RULE_REQUIRED[1:]:
    rules[column] = pd.to_numeric(
        rules[column],
        errors="coerce",
    )

models["model"] = models["model"].astype(str).str.strip()
models["feature_set"] = (
    models["feature_set"]
    .astype(str)
    .str.strip()
    .str.lower()
)

rules["rule"] = rules["rule"].astype(str).str.strip()

models = models.dropna(
    subset=["model", "feature_set", "average_precision"]
).copy()

if models.empty:
    st.error("No valid model evaluation records were found.")
    st.stop()

if rules.empty:
    st.error("No rule-based baseline records were found.")
    st.stop()


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def percentage_points(value):
    """Format a decimal difference as percentage points."""
    if pd.isna(value):
        return "N/A"

    return f"{value * 100:+.2f} pp"


def percentage(value, digits=2):
    """Format a numeric value as a percentage."""
    if pd.isna(value):
        return "N/A"

    return f"{value:.{digits}%}"


def build_chart_layout(fig, height=440):
    """Apply consistent styling to Plotly figures."""
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        autosize=True,
        margin=dict(l=55, r=35, t=65, b=75),
        font=dict(
            family="Arial, sans-serif",
            size=12,
            color="#243247",
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(
            bgcolor="rgba(255,255,255,0.8)",
            borderwidth=0,
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=12,
        ),
    )

    fig.update_xaxes(
        showgrid=False,
        automargin=True,
        zeroline=False,
    )

    fig.update_yaxes(
        gridcolor="#E9EEF5",
        zeroline=False,
        automargin=True,
    )

    return fig


def display_dataframe(data, formats=None):
    """Display a consistently formatted dataframe."""
    if formats:
        data = data.style.format(formats, na_rep="N/A")

    st.dataframe(
        data,
        width="stretch",
        hide_index=True,
    )


# ============================================================
# SIDEBAR CONTROLS
# ============================================================

st.sidebar.title("Dashboard Controls")
st.sidebar.caption("Customize the displayed evaluation results.")

feature_options = sorted(
    models["feature_set"].dropna().unique().tolist()
)

selected_features = st.sidebar.multiselect(
    "Feature Set",
    options=feature_options,
    default=feature_options,
)

if not selected_features:
    st.warning("Select at least one feature set to display the results.")
    st.stop()

filtered = models[
    models["feature_set"].isin(selected_features)
].copy()

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

st.sidebar.divider()

st.sidebar.markdown("**Evaluation Information**")
st.sidebar.caption(f"Model configurations: {len(models)}")
st.sidebar.caption(f"Rule-based baselines: {len(rules)}")
st.sidebar.caption("Dataset: Validation")
st.sidebar.caption("Alert budget: 1,000")


# ============================================================
# SELECTED MODEL
# ============================================================

# Candidate selection is based on the complete dataset,
# independently of the sidebar filter.

candidate_data = models[
    (models["model"].str.lower() == "catboost")
    & (models["feature_set"] == "full")
]

if not candidate_data.empty:
    candidate = candidate_data.sort_values(
        "average_precision",
        ascending=False,
    ).iloc[0]

    candidate_name = "CatBoost Full"
    candidate_is_catboost = True

else:
    candidate = models.sort_values(
        "average_precision",
        ascending=False,
    ).iloc[0]

    candidate_name = (
        f"{candidate['model']} "
        f"({candidate['feature_set'].title()})"
    )

    candidate_is_catboost = False


# Find CatBoost Base for comparison.
catboost_base = models[
    (models["model"].str.lower() == "catboost")
    & (models["feature_set"] == "base")
]

has_base_comparison = (
    candidate_is_catboost
    and not catboost_base.empty
)

if has_base_comparison:
    base_candidate = catboost_base.iloc[0]

    ap_delta = (
        candidate["average_precision"]
        - base_candidate["average_precision"]
    )

    precision_delta = (
        candidate["precision_at_1000_budget"]
        - base_candidate["precision_at_1000_budget"]
    )

    recall_delta = (
        candidate["recall_at_1000_budget"]
        - base_candidate["recall_at_1000_budget"]
    )

    missed_delta = (
        candidate["missed_fraud_amount_share_at_1000_budget"]
        - base_candidate["missed_fraud_amount_share_at_1000_budget"]
    )

else:
    ap_delta = None
    precision_delta = None
    recall_delta = None
    missed_delta = None


# ============================================================
# 1. EXECUTIVE SUMMARY
# ============================================================

st.divider()
st.header("1. Executive Summary")

st.markdown(
    f"**Selected candidate: {candidate_name}**"
)

st.caption(
    "The following metrics describe Validation performance "
    "at the 1,000-alert budget."
)

kpi_columns = st.columns(5)

with kpi_columns[0]:
    st.metric(
        "Average Precision",
        f"{candidate['average_precision']:.4f}",
        delta=(
            percentage_points(ap_delta)
            if has_base_comparison
            else None
        ),
        help="Area under the Precision-Recall curve.",
    )

with kpi_columns[1]:
    st.metric(
        "Precision",
        percentage(candidate["precision_at_1000_budget"]),
        delta=(
            percentage_points(precision_delta)
            if has_base_comparison
            else None
        ),
        help="Share of flagged transactions that are fraudulent.",
    )

with kpi_columns[2]:
    st.metric(
        "Recall",
        percentage(candidate["recall_at_1000_budget"]),
        delta=(
            percentage_points(recall_delta)
            if has_base_comparison
            else None
        ),
        help="Share of fraudulent transactions successfully detected.",
    )

with kpi_columns[3]:
    st.metric(
        "Alerts",
        f"{candidate['alerts_at_1000_budget']:,.0f}",
        help="Number of alerts generated at the selected threshold.",
    )

with kpi_columns[4]:
    st.metric(
        "Missed Fraud Amount Share",
        percentage(
            candidate["missed_fraud_amount_share_at_1000_budget"]
        ),
        delta=(
            percentage_points(missed_delta)
            if has_base_comparison
            else None
        ),
        delta_color="inverse",
        help=(
            "Share of total fraudulent transaction value "
            "associated with missed fraud cases."
        ),
    )

if has_base_comparison:
    st.caption(
        "Metric deltas are calculated against CatBoost Base. "
        "Positive percentage-point changes indicate higher metric values; "
        "a reduction in missed fraud amount share is preferable."
    )

st.info(
    "**Evaluation scope:** These results are from the Validation dataset. "
    "They must not be interpreted as Test-set results or as evidence "
    "of production readiness."
)

st.markdown("#### Key Findings")

if candidate_is_catboost:
    st.markdown(
        """
        - CatBoost Full achieves the highest Average Precision among
          the evaluated model configurations.
        - It also achieves the highest Precision and Recall at the
          1,000-alert budget in the current Validation results.
        - TabM Full has a slightly lower missed fraud amount share,
          so CatBoost Full should not be described as the best model
          across every individual metric.
        """
    )
else:
    st.markdown(
        f"""
        - {candidate_name} has the highest Average Precision
          among the available model configurations.
        - Review the operational metrics alongside Average Precision
          before selecting a final model.
        """
    )


# ============================================================
# 2. MODEL PERFORMANCE
# ============================================================

st.divider()
st.header("2. Model Performance")

st.markdown(
    """
    This section compares ranking performance and operational
    classification metrics across the available model configurations.
    """
)

# ------------------------------------------------------------
# 2.1 Average Precision
# ------------------------------------------------------------

st.subheader("2.1 Average Precision Comparison")

ap_data = filtered.sort_values(
    "average_precision",
    ascending=False,
).copy()

fig_ap = px.bar(
    ap_data,
    x="model",
    y="average_precision",
    color="feature_set",
    barmode="group",
    text_auto=".3f",
    category_orders={
        "feature_set": ["base", "full"],
    },
    color_discrete_map={
        "base": "#94A3B8",
        "full": "#2563EB",
    },
    labels={
        "model": "Model",
        "average_precision": "Average Precision",
        "feature_set": "Feature Set",
    },
)

fig_ap.update_layout(
    yaxis_title="Average Precision",
    xaxis_title="",
    yaxis=dict(
        range=[0, 0.65],
        tickformat=".2f",
    ),
    legend_title="Feature Set",
    bargap=0.25,
)

fig_ap.update_traces(
    textposition="outside",
    cliponaxis=False,
)

build_chart_layout(fig_ap, height=470)

st.plotly_chart(
    fig_ap,
    width="stretch",
    config=CHART_CONFIG,
)

st.caption(
    "The vertical axis is limited to 0.65 to improve visibility "
    "of differences between the evaluated configurations."
)


# ------------------------------------------------------------
# 2.2 Precision and Recall
# ------------------------------------------------------------

st.subheader("2.2 Precision and Recall at the 1,000-Alert Budget")

pr_data = filtered.melt(
    id_vars=["model", "feature_set"],
    value_vars=[
        "precision_at_1000_budget",
        "recall_at_1000_budget",
    ],
    var_name="metric",
    value_name="score",
)

pr_data["metric"] = pr_data["metric"].map({
    "precision_at_1000_budget": "Precision",
    "recall_at_1000_budget": "Recall",
})

fig_pr = px.bar(
    pr_data,
    x="model",
    y="score",
    color="metric",
    facet_col="feature_set",
    barmode="group",
    text_auto=".1%",
    category_orders={
        "feature_set": ["base", "full"],
        "metric": ["Precision", "Recall"],
    },
    color_discrete_map={
        "Precision": "#0F766E",
        "Recall": "#2563EB",
    },
    labels={
        "model": "Model",
        "score": "Score",
        "metric": "Metric",
        "feature_set": "Feature Set",
    },
)

fig_pr.update_yaxes(
    range=[0, 1],
    tickformat=".0%",
)

fig_pr.update_layout(
    height=500,
    xaxis_title="",
    yaxis_title="Score",
    legend_title="Metric",
    margin=dict(l=55, r=35, t=80, b=85),
)

fig_pr.update_traces(
    textposition="outside",
    cliponaxis=False,
)

build_chart_layout(fig_pr, height=500)

st.plotly_chart(
    fig_pr,
    width="stretch",
    config=CHART_CONFIG,
)


# ============================================================
# 3. FEATURE ENGINEERING IMPACT
# ============================================================

st.divider()
st.header("3. Feature Engineering Impact")

st.markdown(
    """
    This section measures the difference between the Base and Full
    feature sets for each model. Positive values indicate improvement
    for all four metrics shown below.
    """
)

base = models[
    models["feature_set"] == "base"
].copy()

full = models[
    models["feature_set"] == "full"
].copy()

improvement = base.merge(
    full,
    on="model",
    suffixes=("_base", "_full"),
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
        improvement["missed_fraud_amount_share_at_1000_budget_base"]
        - improvement["missed_fraud_amount_share_at_1000_budget_full"]
    ) * 100

    metrics_to_plot = [
        "AP Improvement (pp)",
        "Precision Improvement (pp)",
        "Recall Improvement (pp)",
        "Missed Amount Reduction (pp)",
    ]

    fig_improvement = go.Figure()

    metric_colors = [
        "#2563EB",
        "#0F766E",
        "#7C3AED",
        "#D97706",
    ]

    for metric, color in zip(metrics_to_plot, metric_colors):
        fig_improvement.add_trace(
            go.Bar(
                name=metric,
                x=improvement["model"],
                y=improvement[metric],
                marker_color=color,
                text=[
                    f"{value:+.1f}"
                    for value in improvement[metric]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + metric
                    + ": %{y:.2f} pp"
                    + "<extra></extra>"
                ),
            )
        )

    fig_improvement.update_layout(
        barmode="group",
        title="Performance Change from Base to Full Features",
        xaxis_title="Model",
        yaxis_title="Improvement (percentage points)",
        legend_title="Metric",
        margin=dict(l=60, r=35, t=75, b=75),
    )

    build_chart_layout(fig_improvement, height=500)

    st.plotly_chart(
        fig_improvement,
        width="stretch",
        config=CHART_CONFIG,
    )

    st.caption(
        "Missed Amount Reduction is calculated as Base minus Full. "
        "A positive value means the Full feature set reduces "
        "the missed fraud amount share."
    )

    st.subheader("Feature Engineering Improvement Summary")

    improvement_display = improvement[
        [
            "model",
            "AP Improvement (pp)",
            "Precision Improvement (pp)",
            "Recall Improvement (pp)",
            "Missed Amount Reduction (pp)",
        ]
    ].copy()

    display_dataframe(
        improvement_display,
        {
            "AP Improvement (pp)": "{:+.2f} pp",
            "Precision Improvement (pp)": "{:+.2f} pp",
            "Recall Improvement (pp)": "{:+.2f} pp",
            "Missed Amount Reduction (pp)": "{:+.2f} pp",
        },
    )

else:
    st.warning(
        "A complete Base and Full feature-set pair was not found "
        "for the feature engineering analysis."
    )


# ============================================================
# 4. OPERATIONAL TRADE-OFF
# ============================================================

st.divider()
st.header("4. Operational Trade-off")

st.markdown(
    """
    This section examines the relationship between alert volume
    and the share of fraudulent transaction value that remains undetected.
    """
)

fig_tradeoff = px.scatter(
    filtered,
    x="alerts_at_1000_budget",
    y="missed_fraud_amount_share_at_1000_budget",
    color="model",
    symbol="feature_set",
    hover_data={
        "average_precision": ":.4f",
        "precision_at_1000_budget": ":.2%",
        "recall_at_1000_budget": ":.2%",
        "threshold_at_1000_budget": ":.5f",
    },
    category_orders={
        "feature_set": ["base", "full"],
    },
    labels={
        "alerts_at_1000_budget": "Number of Alerts",
        "missed_fraud_amount_share_at_1000_budget":
            "Missed Fraud Amount Share",
        "feature_set": "Feature Set",
        "model": "Model",
    },
)

# Highlight the selected candidate.
fig_tradeoff.add_trace(
    go.Scatter(
        x=[candidate["alerts_at_1000_budget"]],
        y=[candidate["missed_fraud_amount_share_at_1000_budget"]],
        mode="markers+text",
        name="Selected Candidate",
        text=[candidate_name],
        textposition="top center",
        marker=dict(
            symbol="star",
            size=19,
            color="#DC2626",
            line=dict(
                color="white",
                width=1.5,
            ),
        ),
        hovertemplate=(
            "<b>Selected Candidate</b><br>"
            "Alerts: %{x:.0f}<br>"
            "Missed Amount Share: %{y:.2%}"
            "<extra></extra>"
        ),
    )
)

fig_tradeoff.update_yaxes(
    tickformat=".0%",
    title="Missed Fraud Amount Share",
)

fig_tradeoff.update_xaxes(
    title="Number of Alerts",
)

fig_tradeoff.update_layout(
    legend_title="Model / Feature Set",
    margin=dict(l=65, r=40, t=75, b=70),
)

build_chart_layout(fig_tradeoff, height=520)

st.plotly_chart(
    fig_tradeoff,
    width="stretch",
    config=CHART_CONFIG,
)

st.caption(
    "The chart focuses on the observed alert-volume range. "
    "The selected candidate is highlighted with a star."
)

st.warning(
    "**Metric interpretation:** Missed Fraud Amount Share represents "
    "the proportion of fraudulent transaction value associated with "
    "missed cases. It is not the same as realized financial loss. "
    "A validated cost matrix is required before making reliable "
    "total-cost comparisons."
)


# ============================================================
# 5. RULE-BASED BASELINE
# ============================================================

st.divider()
st.header("5. Rule-based Baseline Evaluation")

st.markdown(
    """
    Rule-based baselines provide reference points for evaluating
    the model-based fraud detection approaches on the Validation dataset.
    """
)

rule_left, rule_right = st.columns(2)

# Create shorter labels for chart readability.
rule_label_map = {
    "isflaggedfraud": "Flagged Fraud",
    "amount_above_eda_cutoff": "Amount Above Cutoff",
    "isflaggedfraud_or_amount_above_cutoff": "Flag OR Amount Cutoff",
}

rules["rule_display"] = rules["rule"].apply(
    lambda value: rule_label_map.get(
        value.lower(),
        value.replace("_", " ").title(),
    )
)

with rule_left:
    fig_rule_recall = px.bar(
        rules.sort_values("recall", ascending=True),
        x="recall",
        y="rule_display",
        orientation="h",
        text_auto=".1%",
        title="Recall by Rule",
        color="recall",
        color_continuous_scale="Blues",
        labels={
            "rule_display": "Rule",
            "recall": "Recall",
        },
    )

    fig_rule_recall.update_xaxes(
        range=[0, 1],
        tickformat=".0%",
        title="Recall",
    )

    fig_rule_recall.update_yaxes(
        title="",
    )

    fig_rule_recall.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=30, r=25, t=65, b=50),
    )

    build_chart_layout(fig_rule_recall, height=360)

    st.plotly_chart(
        fig_rule_recall,
        width="stretch",
        config=CHART_CONFIG,
    )

with rule_right:
    fig_rule_alerts = px.bar(
        rules.sort_values("alerts", ascending=True),
        x="alerts",
        y="rule_display",
        orientation="h",
        text_auto=",.0f",
        title="Alert Volume by Rule",
        color="alerts",
        color_continuous_scale="Teal",
        labels={
            "rule_display": "Rule",
            "alerts": "Number of Alerts",
        },
    )

    fig_rule_alerts.update_xaxes(
        title="Number of Alerts",
    )

    fig_rule_alerts.update_yaxes(
        title="",
    )

    fig_rule_alerts.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=30, r=25, t=65, b=50),
    )

    build_chart_layout(fig_rule_alerts, height=360)

    st.plotly_chart(
        fig_rule_alerts,
        width="stretch",
        config=CHART_CONFIG,
    )


st.subheader("Rule Baseline Performance Metrics")

rule_display_columns = [
    "rule",
    "tp",
    "fp",
    "fn",
    "alerts",
    "precision",
    "recall",
    "f1",
    "specificity",
    "missed_fraud_amount_fraction",
]

rule_display_columns = [
    column
    for column in rule_display_columns
    if column in rules.columns
]

display_dataframe(
    rules[rule_display_columns].copy(),
    {
        "precision": "{:.2%}",
        "recall": "{:.2%}",
        "f1": "{:.4f}",
        "specificity": "{:.2%}",
        "missed_fraud_amount_fraction": "{:.2%}",
    },
)


# Generate observations from the available rule results.
flag_rows = rules[
    rules["rule"].str.contains(
        "isFlaggedFraud",
        case=False,
        regex=False,
    )
]

amount_rows = rules[
    rules["rule"].str.contains(
        "amount_above",
        case=False,
        regex=False,
    )
]

combined_rows = rules[
    rules["rule"].str.contains(
        "_or_",
        case=False,
        regex=False,
    )
]

if not flag_rows.empty and flag_rows.iloc[0]["alerts"] == 0:
    st.info(
        "**Baseline observation:** The isFlaggedFraud rule generated "
        "no alerts on the Validation dataset and therefore did not "
        "detect any fraud cases in the current results."
    )

if not amount_rows.empty and not combined_rows.empty:
    amount_result = amount_rows.iloc[0]
    combined_result = combined_rows.iloc[0]

    same_alerts = (
        amount_result["alerts"] == combined_result["alerts"]
    )

    same_recall = (
        amount_result["recall"] == combined_result["recall"]
    )

    same_precision = (
        amount_result["precision"] == combined_result["precision"]
    )

    if same_alerts and same_recall and same_precision:
        st.info(
            "**Combined rule observation:** The combined rule produces "
            "the same alert count, Precision, and Recall as the amount "
            "cutoff rule in the current Validation results."
        )


# ============================================================
# 6. DETAILED RESULTS
# ============================================================

st.divider()
st.header("6. Detailed Results")

with st.expander("Model Comparison Table", expanded=False):
    model_display = filtered.sort_values(
        "average_precision",
        ascending=False,
    ).copy()

    display_dataframe(
        model_display,
        {
            "average_precision": "{:.4f}",
            "precision_at_1000_budget": "{:.2%}",
            "recall_at_1000_budget": "{:.2%}",
            "missed_fraud_amount_share_at_1000_budget": "{:.2%}",
            "threshold_at_1000_budget": "{:.6f}",
        },
    )

with st.expander("Threshold Details", expanded=False):
    st.caption(
        "Threshold values are model-specific. Their numerical scales "
        "should not be compared directly across different models."
    )

    threshold_display = filtered[
        [
            "model",
            "feature_set",
            "threshold_at_1000_budget",
            "alerts_at_1000_budget",
        ]
    ].sort_values(
        ["model", "feature_set"]
    ).copy()

    display_dataframe(
        threshold_display,
        {
            "threshold_at_1000_budget": "{:.6f}",
            "alerts_at_1000_budget": "{:,.0f}",
        },
    )

with st.expander("Raw Rule Baseline Results", expanded=False):
    display_dataframe(rules.drop(columns=["rule_display"]))


# ============================================================
# 7. DOWNLOAD RESULTS
# ============================================================

st.divider()
st.header("7. Download Evaluation Results")

st.markdown(
    "Download the source evaluation tables used by this dashboard."
)

download_left, download_right = st.columns(2)

with download_left:
    st.download_button(
        label="Download Model Comparison CSV",
        data=models.to_csv(index=False).encode("utf-8-sig"),
        file_name="model_comparison.csv",
        mime="text/csv",
        width="stretch",
    )

with download_right:
    st.download_button(
        label="Download Rule Baseline CSV",
        data=rules.drop(columns=["rule_display"]).to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="rule_baselines_validation.csv",
        mime="text/csv",
        width="stretch",
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Fraud Detection Evaluation Dashboard | "
    "Based on existing Validation evaluation results | "
    "No model training or threshold tuning is performed by this dashboard."
)
