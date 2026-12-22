from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.layout import end, start
from components.theme import GOLD, INK, SHORT, chart, kpi, style, table
from model import MODELS, annualised_vol_pct

ROOT = Path(__file__).resolve().parents[1]
ctx = start("dashboard")
prices, pred, metrics, res = ctx.prices, ctx.pred, ctx.metrics, ctx.res
lo, hi = prices.session_date.min().date(), prices.session_date.max().date()
rng = st.slider("Date range", min_value=lo, max_value=hi, value=(pd.Timestamp("2022-01-01").date(), hi), key="dash_range")
p = prices[(prices.session_date.dt.date >= rng[0]) & (prices.session_date.dt.date <= rng[1])]
q = pred[(pred.target_date.dt.date >= rng[0]) & (pred.target_date.dt.date <= rng[1]) & pred.observed.notna()]
k = st.columns(4)
kpi(k[0], "Last close", f"{prices.close.iloc[-1]:,.0f}", "vendor unit, unverified")
kpi(k[1], "Last data date", f"{prices.session_date.iloc[-1]:%d %b %Y}", "historical snapshot")
kpi(k[2], "Next-session forecast", f"{annualised_vol_pct(res.next_session['har_ols']):.2f} %", "HAR, annualised", "gold")
kpi(k[3], "Average volatility in range", f"{p.historical_vol_ann_pct.mean():.1f} %", f"{len(p):,} sessions selected")
a, b = st.columns(2)
fig = go.Figure(go.Scatter(x=p.session_date, y=p.historical_vol_ann_pct, line=dict(color=GOLD, width=2), name="volatility"))
with a:
    chart(style(fig, 330, "How has risk evolved? 22-session volatility", "annualised %", legend=False))
mth = q.set_index("target_date")[["har_ols", "observed"]].resample("MS").mean()
fig = go.Figure()
fig.add_trace(go.Scatter(x=mth.index, y=mth.observed, name="observed squared return", line=dict(color=INK, width=2.4)))
fig.add_trace(go.Scatter(x=mth.index, y=mth.har_ols, name="predicted variance (HAR)", line=dict(color=GOLD, width=2.4)))
with b:
    chart(style(fig, 330, "Can we trust the model? Monthly variance", "daily variance"))
st.markdown("### Model evaluation (gold_model_evaluation)")
Q = metrics.set_index(["model", "partition"])
table(["Model", "Validation MSE ×10⁻⁷", "Validation QLIKE", "Test MSE ×10⁻⁷", "Test QLIKE"],
      [(f"<b>{SHORT[m]}</b>", f"{Q.loc[(m, 'validation'), 'MSE'] * 1e7:.3f}", f"{Q.loc[(m, 'validation'), 'QLIKE']:.4f}",
        f"{Q.loc[(m, 'test'), 'MSE'] * 1e7:.3f}", f"{Q.loc[(m, 'test'), 'QLIKE']:.4f}") for m in MODELS],
      right=(1, 2, 3, 4), sel=MODELS.index(res.selected))
st.markdown("### The production report in Microsoft Fabric")
a, b = st.columns([3, 2], gap="large")
a.image(str(ROOT / "assets" / "evidence" / "66_report_reading_view.jpg"), caption="rpt_afrisk_school, Power BI, Direct Lake")
with b:
    b.image(str(ROOT / "assets" / "evidence" / "58_semantic_model_relationships.jpg"), caption="Star schema: dim_date and dim_instrument → gold facts")
    st.caption("Direct Lake reads the Delta tables directly: one copy of the data, no refresh to schedule. Variance, not volatility, is "
               "averaged in the model chart; evaluation metrics are never joined to daily rows.")
end("dashboard")
