"""CloudSpend: an interactive dashboard for simulated cloud billing analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detector import detect_anomalies
from src.cost_analyzer import (
    average_daily_cost,
    cost_trend,
    monthly_cost,
    service_cost,
    total_cost,
)
from src.data_processor import DEFAULT_DATA_PATH, load_billing_data
from src.forecasting import project_monthly_spend
from src.optimizer import generate_recommendations


st.set_page_config(
    page_title="CloudSpend | FinOps Analyzer",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: #f4f7fb; color: #172b4d; }
      [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1500px; padding: 1.5rem clamp(1rem, 3vw, 2.5rem) 2.5rem;
      }
      header[data-testid="stHeader"] {
        background: #101a2d !important; color: #f3f6fc !important;
      }
      header[data-testid="stHeader"] button,
      header[data-testid="stHeader"] button svg { color: #f3f6fc !important; fill: #f3f6fc !important; }
      [data-testid="stSidebar"] { background: #101a2d; }
      [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] label, [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #f3f6fc;
      }
      [data-testid="stSidebar"] [data-baseweb="select"] > div,
      [data-testid="stSidebar"] input {
        background-color: #fff; color: #172b4d;
      }
      [data-testid="stSidebar"] [data-baseweb="tag"] {
        color: #172b4d; background: #e8eff8;
      }
      [data-testid="stSidebar"] [data-baseweb="tag"] svg { fill: #172b4d; }
      .hero { padding: 1.4rem clamp(1.1rem, 3vw, 1.8rem); border-radius: 14px;
        color: #fff; background: linear-gradient(115deg,#172b4d,#176b87);
        margin-bottom: 1rem; box-shadow: 0 5px 18px #172b4d18; }
      .hero h1 { margin: 0; color: #fff; font-size: 2rem; letter-spacing: -.02em; }
      .hero p { margin: .4rem 0 0; color: #f0f7fc; font-size: 1rem; line-height: 1.5; }
      .stApp [data-testid="stCaptionContainer"] {
        color: #46566b !important; font-size: .9rem; line-height: 1.55;
      }
      .stApp [data-testid="stCaptionContainer"] *,
      .stApp [data-testid="stCaptionContainer"] p {
        color: #405168 !important; opacity: 1 !important;
      }
      .stApp [data-testid="stMetric"] {
        min-height: 112px; background: #fff; border: 1px solid #e1e8f0;
        padding: 1rem 1.1rem; border-radius: 12px; box-shadow: 0 2px 8px #172b4d0a;
      }
      .stApp [data-testid="stMetricLabel"] p {
        color: #45566d !important; font-size: .9rem; font-weight: 600;
      }
      .stApp [data-testid="stMetricValue"] { color: #172b4d; }
      .stApp [data-testid="stExpander"] {
        background: #fff; border: 1px solid #e1e8f0; border-radius: 10px;
      }
      .stApp [data-testid="stExpander"] summary,
      .stApp [data-testid="stExpander"] summary p {
        color: #243a56 !important; font-weight: 600;
      }
      .section-title { color:#172b4d; font-weight:700; font-size:1.18rem; margin:.9rem 0 .45rem; }
      [data-testid="stPlotlyChart"] { margin-bottom: .35rem; }
      @media (max-width: 700px) {
        .hero h1 { font-size: 1.55rem; }
        [data-testid="stAppViewContainer"] .main .block-container { padding-top: 1rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading simulated billing records...")
def get_billing_data(data_path: str) -> pd.DataFrame:
    return load_billing_data(data_path)


def format_usd(value: float) -> str:
    return f"${value:,.2f}"


st.markdown(
    """
    <div class="hero">
      <h1>☁️ CloudSpend</h1>
      <p>Understand cloud spend, spot unusual charges, and prioritize review opportunities.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "DEMO DATA — This dashboard uses simulated AWS-style billing records only. "
    "It does not connect to or monitor actual AWS resources."
)

try:
    billing = get_billing_data(str(DEFAULT_DATA_PATH))
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f"Could not load the billing dataset: {exc}")
    st.stop()

with st.sidebar:
    st.header("Filters")
    min_date = billing["Date"].min().date()
    max_date = billing["Date"].max().date()
    selected_dates = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    selected_regions = st.multiselect(
        "Region",
        options=sorted(billing["Region"].unique()),
        default=sorted(billing["Region"].unique()),
    )
    selected_services = st.multiselect(
        "Service",
        options=sorted(billing["Service"].unique()),
        default=sorted(billing["Service"].unique()),
    )
    monthly_budget = st.number_input(
        "Monthly budget (USD)",
        min_value=1.0,
        value=10_000.0,
        step=250.0,
        help="Used for a run-rate comparison against the latest visible calendar month.",
    )

if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
else:
    start_date = end_date = selected_dates

filtered = billing[
    billing["Date"].dt.date.between(start_date, end_date)
    & billing["Region"].isin(selected_regions)
    & billing["Service"].isin(selected_services)
].copy()

if filtered.empty:
    st.warning("No billing records match these filters. Adjust the sidebar selections.")
    st.stop()

analyzed = detect_anomalies(filtered)
anomaly_count = int(analyzed["Is_Anomaly"].sum())
recommendations = generate_recommendations(analyzed)
estimated_savings = float(recommendations["Estimated_Monthly_Savings_USD"].sum())
budget = project_monthly_spend(filtered, float(monthly_budget))
service_summary = service_cost(filtered)

kpis = st.columns(4)
kpis[0].metric("Filtered spend", format_usd(total_cost(filtered)))
kpis[1].metric("Potential monthly savings*", format_usd(estimated_savings))
kpis[2].metric("Unusual records", f"{anomaly_count:,}")
kpis[3].metric("Services in view", f"{filtered['Service'].nunique()}")
st.caption(
    "*Potential savings are assumption-based estimates, not verified or realized savings. "
    f"Average daily spend in this filter: {format_usd(average_daily_cost(filtered))}."
)

left, right = st.columns([1.65, 1])
with left:
    st.markdown('<div class="section-title">Spend trend</div>', unsafe_allow_html=True)
    trend = cost_trend(filtered)
    trend_chart = go.Figure()
    trend_chart.add_trace(
        go.Scatter(
            x=trend["Date"],
            y=trend["Cost_USD"],
            mode="lines",
            name="Daily spend",
            line={"color": "#1769aa", "width": 1.8},
        )
    )
    trend_chart.add_trace(
        go.Scatter(
            x=trend["Date"],
            y=trend["Rolling_7_Day_USD"],
            mode="lines",
            name="7-day average",
            line={"color": "#087f6b", "width": 3},
        )
    )
    trend_chart.update_layout(
        height=330,
        margin={"l": 8, "r": 8, "t": 15, "b": 8},
        yaxis_title="Cost (USD)",
        xaxis_title=None,
        legend={"orientation": "h", "y": 1.12},
        template="plotly_white",
        font={"color": "#24364b"},
        yaxis={"gridcolor": "#e6ecf2", "tickprefix": "$", "tickformat": ",.0f"},
        xaxis={"gridcolor": "#f0f3f7"},
    )
    st.plotly_chart(trend_chart, width="stretch")
with right:
    st.markdown('<div class="section-title">Spend by service</div>', unsafe_allow_html=True)
    service_chart = px.pie(
        service_summary,
        names="Service",
        values="Cost_USD",
        hole=0.58,
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    service_chart.update_layout(
        height=330,
        margin={"l": 0, "r": 0, "t": 15, "b": 8},
        legend={"orientation": "h", "y": -0.08},
        template="plotly_white",
        font={"color": "#24364b"},
    )
    service_chart.update_traces(
        textposition="inside", texttemplate="%{percent}", hovertemplate="%{label}<br>$%{value:,.2f}<extra></extra>"
    )
    st.plotly_chart(service_chart, width="stretch")

monthly = monthly_cost(filtered)
if not monthly.empty:
    monthly_chart = px.bar(
        monthly,
        x="Month",
        y="Cost_USD",
        title="Monthly expenditure · selected filters",
        color_discrete_sequence=["#2d7ff9"],
        labels={"Cost_USD": "Cost (USD)", "Month": "Month"},
    )
    monthly_chart.update_layout(
        height=300,
        template="plotly_white",
        margin={"t": 55, "b": 10},
        font={"color": "#24364b"},
        yaxis={"gridcolor": "#e6ecf2", "tickprefix": "$", "tickformat": ",.0f"},
    )
    st.plotly_chart(monthly_chart, width="stretch")

st.markdown('<div class="section-title">Anomaly detection</div>', unsafe_allow_html=True)
chart_data = analyzed.copy()
chart_data["Anomaly_Status"] = chart_data["Is_Anomaly"].map(
    {True: "Unusual", False: "Typical"}
)
anomaly_chart = px.scatter(
    chart_data,
    x="Date",
    y="Cost_USD",
    color="Anomaly_Status",
    hover_data=["Service", "Resource_ID", "Region", "Usage_Hours"],
    color_discrete_map={"Typical": "#95a5b5", "Unusual": "#e85656"},
    labels={"Cost_USD": "Cost (USD)", "Date": "Date"},
)
anomaly_chart.update_layout(
    height=340,
    template="plotly_white",
    legend_title=None,
    font={"color": "#24364b"},
    yaxis={"gridcolor": "#e6ecf2", "tickprefix": "$", "tickformat": ",.0f"},
)
st.plotly_chart(anomaly_chart, width="stretch")

anomalies = analyzed[analyzed["Is_Anomaly"]].sort_values("Anomaly_Score", ascending=False)
with st.expander(f"View unusual billing records ({len(anomalies)})", expanded=False):
    st.dataframe(
        anomalies[
            [
                "Date",
                "Service",
                "Resource_ID",
                "Region",
                "Cost_USD",
                "Usage_Hours",
                "Anomaly_Score",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

st.markdown('<div class="section-title">Optimization review queue</div>', unsafe_allow_html=True)
st.caption(
    "Review prompts, not verified savings. Monthly estimates use illustrative rates against a "
    "30-day run-rate; confirm workload, attachment, and activity before acting. Storage size alone "
    "does not establish that a resource is unused."
)
st.dataframe(
    recommendations,
    width="stretch",
    hide_index=True,
    column_config={
        "Observed_Cost_USD": st.column_config.NumberColumn(format="$%.2f"),
        "Estimated_Monthly_Savings_USD": st.column_config.NumberColumn(format="$%.2f"),
    },
)

st.markdown('<div class="section-title">Monthly budget monitor</div>', unsafe_allow_html=True)
budget_cols = st.columns(4)
budget_cols[0].metric(f"Observed filtered spend · {budget['month']}", format_usd(budget["actual_spend"]))
budget_cols[1].metric("Remaining budget", format_usd(budget["remaining_budget"]))
budget_cols[2].metric("Budget utilized", f"{budget['budget_utilization_pct']:.1f}%")
budget_cols[3].metric("Projected month-end", format_usd(budget["projected_spend"]))
st.progress(min(max(budget["budget_utilization_pct"] / 100, 0.0), 1.0))
if budget["budget_exceeded"]:
    st.error("The observed spend for the latest visible month has exceeded the entered budget.")
elif budget["projected_spend"] > monthly_budget:
    st.warning("At the observed daily run-rate, projected month-end spend is above budget.")
else:
    st.success("Observed spend is currently within the entered monthly budget.")
st.caption(
    f"Budget comparison uses only {budget['month']} records that match the selected date, "
    f"region, and service filters—not the cumulative total across months. The projection uses "
    f"a {budget['observed_days']}-day observed calendar span and scales its average across "
    f"{budget['days_in_month']} calendar days."
)

st.markdown('<div class="section-title">Data exports</div>', unsafe_allow_html=True)
export_left, export_right = st.columns(2)
export_left.download_button(
    "Download filtered billing CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="cloudspend_filtered_billing.csv",
    mime="text/csv",
    width="stretch",
)
export_right.download_button(
    "Download anomaly records CSV",
    data=anomalies.to_csv(index=False).encode("utf-8"),
    file_name="cloudspend_anomalies.csv",
    mime="text/csv",
    width="stretch",
)

with st.expander("Service cost summary"):
    st.dataframe(service_summary, width="stretch", hide_index=True)
