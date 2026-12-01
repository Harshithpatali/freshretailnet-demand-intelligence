"""Executive decision brief for the FreshRetailNet-LT external evaluation."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Executive decision brief | FreshRetailNet", page_icon="📊", layout="wide")
st.title("Executive decision brief")
st.caption("External temporal validation · FreshRetailNet-LT v1.0 · Forecast quality and current model decision")

st.info(
    "**Decision: retain the current baseline; do not promote the calibrated challenger.** "
    "The challenger has slightly higher MAE and WAPE at all three horizons. Its small RMSE gains "
    "at 7 and 14 days do not outweigh the lack of consistent improvement."
)

st.subheader("Evaluation at a glance")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Training observations", "7.87M")
k2.metric("Official evaluation rows", "70,000")
k3.metric("Series in rolling sample", "3,000 / 10,000")
k4.metric("Rolling test dates", "70", help="Five chronological 14-day test folds")
st.caption(
    "External source: FreshRetailNet-LT v1.0. Training: 2023-06-05 to 2025-07-13. "
    "Official labeled evaluation: 2025-07-14 to 2025-07-20. This is not the original FreshRetailNet-50K cohort."
)

st.subheader("Forecast comparison by horizon")
comparison = pd.DataFrame([
    {"Horizon": "1 day", "Model": "Seasonal-naive baseline", "MAE": 0.512200, "RMSE": 0.810287, "WAPE (%)": 31.43755},
    {"Horizon": "1 day", "Model": "Calibrated challenger", "MAE": 0.513225, "RMSE": 0.810798, "WAPE (%)": 31.50044},
    {"Horizon": "7 days", "Model": "Seasonal-naive baseline", "MAE": 0.561840, "RMSE": 0.872176, "WAPE (%)": 34.27958},
    {"Horizon": "7 days", "Model": "Calibrated challenger", "MAE": 0.562563, "RMSE": 0.870563, "WAPE (%)": 34.32372},
    {"Horizon": "14 days", "Model": "Seasonal-naive baseline", "MAE": 0.602842, "RMSE": 0.922348, "WAPE (%)": 36.58082},
    {"Horizon": "14 days", "Model": "Calibrated challenger", "MAE": 0.603351, "RMSE": 0.920163, "WAPE (%)": 36.61166},
])
chart = px.bar(comparison, x="Horizon", y="WAPE (%)", color="Model", barmode="group", text_auto=".2f",
               title="Weighted absolute percentage error (lower is better)")
chart.update_layout(height=390, margin={"l": 10, "r": 10, "t": 55, "b": 10},
                    legend={"orientation": "h", "y": 1.12}, yaxis_title="WAPE (%)")
st.plotly_chart(chart, use_container_width=True)
st.dataframe(comparison.pivot(index="Horizon", columns="Model", values=["MAE", "RMSE", "WAPE (%)"]).round(5),
             use_container_width=True)

with st.expander("What does the statistical comparison say?"):
    st.markdown(
        "- **1-day:** MAE, RMSE and WAPE all move slightly against the challenger; reported 95% intervals exclude zero in the unfavourable direction.\n"
        "- **7-day:** MAE and WAPE move against the challenger; RMSE improves by 0.185%.\n"
        "- **14-day:** MAE and WAPE intervals cross zero; RMSE improves by 0.237%.\n\n"
        "The paired 500-replicate store-product cluster bootstrap quantifies cross-sectional uncertainty "
        "conditional on the selected temporal windows. It does not quantify uncertainty across future time windows."
    )

st.subheader("Inventory scenario snapshot")
inventory = pd.DataFrame([
    {"Scenario": "7-day lead · daily review · unconstrained", "Baseline fill rate (%)": 84.4751, "Challenger fill rate (%)": 84.1110},
    {"Scenario": "7-day lead · 7-day review · constrained", "Baseline fill rate (%)": 66.8009, "Challenger fill rate (%)": 66.6255},
])
st.dataframe(inventory.round(3), hide_index=True, use_container_width=True)
st.caption(
    "Illustrative simulation on normalized observed-sales proxies: initial stock 0, holding cost 0.05/unit-day, "
    "shortage penalty 2.0/unit and ordering cost 5.0/order. These are not measured retailer fill rates, "
    "savings or executable replenishment recommendations."
)

st.subheader("Business interpretation")
left, right = st.columns(2)
with left:
    st.markdown(
        "**What the evidence supports**\n\n"
        "- External ingestion and schema audits completed across 7.94 million rows.\n"
        "- Rolling comparison is reproducible across five chronological folds.\n"
        "- Forecast errors increase with the prediction horizon.\n"
        "- The calibrated challenger has not demonstrated consistent gains."
    )
with right:
    st.markdown(
        "**What the evidence does not support**\n\n"
        "- A claim that the challenger improves forecast accuracy overall.\n"
        "- Measured sales recovery, reduced waste or retailer savings.\n"
        "- A claim that normalized observed sales equal unconstrained demand.\n"
        "- A same-population later-period test of the original FreshRetailNet-50K model."
    )

st.warning(
    "**Stockout caveat:** observed sales can be censored when products are unavailable. "
    "The model forecasts observed sales, not identified latent customer demand. Read the stockout-censoring "
    "note before interpreting replenishment scenarios."
)
st.markdown("### Source reports")
st.markdown(
    "- [External temporal validation and detailed metrics](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/blob/main/docs/FRESHRETAILNET_LT_VALIDATION.md)\n"
    "- [Model promotion decision](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/blob/main/docs/EXECUTIVE_DECISION_REPORT.md)\n"
    "- [Stockout-censored demand explainer](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/blob/main/docs/STOCKOUT_CENSORED_DEMAND.md)\n"
    "- [Reproducible external evaluation guide](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/blob/main/docs/ONE_COMMAND_EVALUATION.md)"
)
