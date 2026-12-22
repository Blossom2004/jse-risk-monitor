from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from components.layout import end, start
from components.theme import BAD, BLUE, GOLD, GOOD, MUTED, chart, chip, light, note, style, table
from model import FEATURES, Z, qlike_losses

ROOT = Path(__file__).resolve().parents[1]
ctx = start("monitoring")
prices, pred, q, f = ctx.prices, ctx.pred, ctx.quality, ctx.facts


def psi(e, a, bins=10):
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    pe = np.clip(np.histogram(np.clip(e, edges[0], edges[-1]), edges)[0] / len(e), 1e-6, None)
    pa = np.clip(np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0] / len(a), 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


ev = pred[pred.partition.isin(["validation", "test"])].copy()
gap = (qlike_losses(ev.har_ols, ev.observed) - qlike_losses(ev.baseline_q_monthly, ev.observed))
roll = pd.Series(gap, index=ev.index).rolling(63).mean()
ret = dict(zip(prices.session_date, prices.log_return))
ev["breach"] = ev.target_date.map(ret) < -Z[0.99] * np.sqrt(ev.har_ols)
rate = ev.breach.rolling(250).mean() * 100
train, test = pred[pred.partition == "train"], pred[pred.partition == "test"]
drift = pd.DataFrame([{"feature": c, "ks": stats.ks_2samp(train[c], test[c]).statistic, "psi": psi(train[c].to_numpy(), test[c].to_numpy())} for c in FEATURES])
fails = int((q.status == "fail").sum())
last_gap, last_rate = roll.dropna().iloc[-1], rate.dropna().iloc[-1]

health = [
    ("Data", "good" if fails == 0 else "bad", f"{len(q)} quality rules, {fails} failing", f"snapshot ends {prices.session_date.iloc[-1]:%d %b %Y}"),
    ("Model", "warn" if last_gap > 0 else "good", f"QLIKE gap to baseline {last_gap:+.3f}", f"VaR 99 % breach rate {last_rate:.1f} % (target 1 %)"),
    ("Pipelines", "good", "every run succeeded after the rebuild", "Fabric Monitor hub · gold_run_status"),
    ("Stream", "bad", f"interrupted since {f['stream_last_event_utc'][11:16]} UTC", f"producer stopped; alarm after {f['stream_health_threshold_s']} s"),
    ("Platform", "good", f"{f['policies_compliant']}/{f['policies_total']} policies compliant", f"project cost {f['project_cost_usd']:.2f} USD"),
]
word = {"good": "healthy", "warn": "watch", "bad": "alarm"}
cols = st.columns(5)
for col, (name, s, l1, l2) in zip(cols, health):
    col.markdown(f'<div class="kpi"><div class="l">{name}</div><div class="v" style="font-size:28px">{light(s)}{word[s]}</div>'
                 f'<div class="s">{l1}<br>{l2}</div></div>', unsafe_allow_html=True)
st.caption("Stream ‘alarm’ is the expected state after the demo: the producer is stopped, and the rule detected it. "
           "Model ‘watch’ means the last quarter favours the simpler baseline: the re-training rule applies.")

a, b = st.columns(2)
fig = go.Figure(go.Scatter(x=ev.target_date, y=roll, line=dict(color=GOLD, width=2.2), fill="tozeroy", fillcolor="rgba(138,97,16,0.10)", name="gap"))
fig.add_hline(y=0, line_dash="dot", line_color=MUTED, annotation_text="above 0 for a quarter → re-train")
with a:
    chart(style(fig, 320, "Model: HAR minus baseline, 63-session QLIKE", legend=False))
fig = go.Figure(go.Scatter(x=ev.target_date, y=rate, line=dict(color=BLUE, width=2.2), name="breach rate"))
fig.add_hline(y=1, line_dash="dot", line_color=GOOD, annotation_text="expected 1 %")
fig.add_hline(y=2.5, line_dash="dot", line_color=BAD, annotation_text="alarm 2.5 %")
with b:
    chart(style(fig, 320, "Risk: 99 % VaR breach rate, 250 sessions (%)", legend=False))

a, b = st.columns(2, gap="large")
with a:
    st.markdown("### Input drift, training years against the test year")
    table(["Feature", "Kolmogorov–Smirnov", "PSI", "Status"],
          [(r.feature, f"{r.ks:.3f}", f"{r.psi:.2f}", chip("major shift", "bad") if r.psi > 0.25 else chip("moderate", "warn") if r.psi > 0.1 else chip("stable", "good"))
           for r in drift.itertuples()], right=(1, 2))
    st.caption("The training years include the 2020 crash, so the test year is calmer: an expected shift, and the reason for walk-forward re-fitting.")
with b:
    st.markdown("### Alarm rules")
    table(["Alarm", "Rule", "Action"], [
        ("Model beaten", "QLIKE gap > 0 for 63 sessions", "Re-train (walk-forward)"),
        ("Risk under-estimated", "VaR 99 % breaches > 2.5 % over 250 sessions", "Student-t VaR"),
        ("Input drift", "PSI > 0.25 on a feature", "Refit on an expanding window"),
        ("Stream down", f"no event for {f['stream_health_threshold_s']} s", "Restart the producer"),
        ("Cloud change", "any administrative operation", "E-mail alert to the team"),
        ("Cost", "50 / 80 / 100 % of the budget", "E-mail alert to the team")])
st.markdown("### Platform evidence")
a, b, c = st.columns(3)
a.image(str(ROOT / "assets" / "evidence" / "76_rt_market_monitoring_stream_interrupted.jpg"), caption="Real-Time dashboard: stream interrupted")
b.image(str(ROOT / "assets" / "evidence" / "39_log_analytics_keyvault_audit.jpg"), caption="Key Vault audit in Log Analytics (KQL)")
c.image(str(ROOT / "assets" / "evidence" / "52_policy_compliance_assignments.jpg"), caption="Project policies 100 % compliant")
end("monitoring")
