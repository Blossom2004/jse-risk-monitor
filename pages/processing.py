import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.layout import end, start
from components.theme import BLUE, GOLD, INK, chart, chip, flow, kpi, light, note, style, table
from model import annualised_vol_pct

ctx = start("processing")
q, pred = ctx.quality, ctx.pred
n_issues = len(ctx.anomalies) + int((q.check.str.endswith("UNVERIFIED") & (q.rows_affected > 0)).sum())
n_eval = len(ctx.metrics[ctx.metrics.partition.isin(["validation", "test"])]) * 2
n_days = (ctx.prices.session_date.max() - ctx.prices.session_date.min()).days + 1
T = st.tabs(["Batch · Spark medallion", "Real time · live replay console"])

with T[0]:
    flow([("Bronze", "3 CSV files + manifest, never modified", ""),
          ("Silver", f"silver_prices {len(ctx.raw):,} · quality issues {n_issues} · features {len(ctx.feat):,}", "fab"),
          ("Gold", f"daily metrics {len(ctx.prices):,} · predictions {len(pred):,} · evaluation {n_eval}", "fab"),
          ("Power BI", f"dim_date {n_days:,} · dim_instrument {len(ctx.instrument)}", "out")])
    st.markdown("")
    table(["Layer", "Table", "What the Spark step does", "Rows"], [
        ("Bronze", "Files/bronze", "Copied by the pipeline, kept exactly as delivered", "3 files"),
        ("Silver", "silver_prices", "Types the columns, applies the nine quality rules, joins the session calendar", f"{len(ctx.raw):,}"),
        ("Silver", "silver_quality_issues", "One row per finding, with severity and disposition", f"{n_issues}"),
        ("Silver", "silver_features", "Log returns and the 1-, 5- and 22-session squared-return averages; label = next r²", f"{len(ctx.feat):,}"),
        ("Gold", "gold_daily_metrics", "Close, volume, log return, 22-session annualised volatility", f"{len(ctx.prices):,}"),
        ("Gold", "gold_predictions", "Four model forecasts for every session and the next one", f"{len(pred):,}"),
        ("Gold", "gold_model_evaluation", "MSE and QLIKE per model on validation and test", f"{n_eval}"),
    ], right=(3,))
    st.markdown("**Features** — known at today’s close, so nothing looks ahead; windows must be complete and are never imputed.")
    st.latex(r"r_t=\ln\frac{P_t}{P_{t-1}}\qquad q^{d}_t=r_t^2\qquad q^{w}_t=\tfrac15\textstyle\sum_{i=0}^{4} r_{t-i}^2\qquad "
             r"q^{m}_t=\tfrac1{22}\textstyle\sum_{i=0}^{21} r_{t-i}^2\qquad y_t=r_{t+1}^2")
    note("Every write overwrites its table, so a re-run never duplicates rows. The whole chain was re-run from code after the original "
         "workspace was lost, which proves the batch path is reproducible.")

with T[1]:
    ss = st.session_state
    ss.setdefault("rt_events", [])
    ss.setdefault("rt_running", False)
    ss.setdefault("rt_pos", 0)
    ss.setdefault("rt_session", str(uuid.uuid4())[:8])
    st.markdown("The producer re-emits each historical bar as a JSON event. In Fabric it goes to **Eventstream**, then the "
                "**Eventhouse** table MarketEvents, queried in KQL by the real-time dashboard. This console runs the same logic here.")
    c = st.columns([1.1, 1.1, 1.1, 1.5, 1.5])
    if c[0].button("▶ Start producer", type="primary", width="stretch", disabled=ss.rt_running):
        ss.rt_running = True
        st.rerun()
    if c[1].button("■ Stop (outage)", width="stretch", disabled=not ss.rt_running):
        ss.rt_running = False
        st.rerun()
    if c[2].button("↺ Reset", width="stretch"):
        ss.rt_events, ss.rt_pos, ss.rt_running, ss.rt_session = [], 0, False, str(uuid.uuid4())[:8]
        st.rerun()
    c[3].select_slider("Events per second", [1, 2, 5, 10], 2, key="rt_rate")
    c[4].select_slider("Alarm after (seconds)", [5, 10, 30, 60], 10, key="rt_threshold")
    rows = ctx.replay

    @st.fragment(run_every=1.0 if (ss.rt_running or ss.rt_events) else None)
    def console():
        now = datetime.now(timezone.utc)
        if ss.rt_running:
            for _ in range(ss.rt_rate):
                row = rows[ss.rt_pos % len(rows)]
                ss.rt_events.append({"event_id": f"{ss.rt_session}:{ss.rt_pos}", "historical_session_date": row["session_date"],
                                     "arrival_at": datetime.now(timezone.utc), "close": float(row["close"]),
                                     "volume": float(row["volume"]), "market_data_type": "simulated"})
                ss.rt_pos += 1
            ss.rt_events = ss.rt_events[-3000:]
        ev = pd.DataFrame(ss.rt_events)
        k = st.columns(4)
        if ev.empty:
            k[0].markdown(f'<div class="kpi"><div class="l">Stream health</div><div class="v" style="font-size:30px">{light("bad")}no events</div>'
                          f'<div class="s">press Start</div></div>', unsafe_allow_html=True)
            for col, lbl in zip(k[1:], ["Events received", "Events in last 10 s", "Last replayed session"]):
                col.markdown(f'<div class="kpi"><div class="l">{lbl}</div><div class="v">—</div></div>', unsafe_allow_html=True)
            return
        age = max((now - ev.arrival_at.iloc[-1]).total_seconds(), 0.0)
        ok = age <= ss.rt_threshold
        k[0].markdown(f'<div class="kpi"><div class="l">Stream health</div><div class="v {"good" if ok else "bad"}" style="font-size:30px">'
                      f'{light("good" if ok else "bad")}{"active" if ok else "interrupted"}</div>'
                      f'<div class="s">last event {age:.0f} s ago · alarm after {ss.rt_threshold} s</div></div>', unsafe_allow_html=True)
        recent = int((ev.arrival_at >= now - pd.Timedelta(seconds=10)).sum())
        k[1].markdown(f'<div class="kpi"><div class="l">Events received</div><div class="v">{len(ev):,}</div><div class="s">session {ss.rt_session}</div></div>', unsafe_allow_html=True)
        k[2].markdown(f'<div class="kpi"><div class="l">Events in last 10 s</div><div class="v">{recent}</div><div class="s">≈ {recent / 10:.1f} per second</div></div>', unsafe_allow_html=True)
        k[3].markdown(f'<div class="kpi"><div class="l">Last replayed session</div><div class="v" style="font-size:30px">{ev.historical_session_date.iloc[-1]}</div>'
                      f'<div class="s">close {ev.close.iloc[-1]:,.0f} · simulated</div></div>', unsafe_allow_html=True)
        a, b = st.columns([3, 2])
        tail = ev.tail(400)
        fig = go.Figure(go.Scatter(x=tail.arrival_at, y=tail.close, line=dict(color=INK, width=2), name="replayed close"))
        with a:
            chart(style(fig, 280, "Replayed close, by arrival time", legend=False))
        per = ev.set_index("arrival_at").resample("5s").size()
        fig = go.Figure(go.Bar(x=per.index, y=per.values, marker_color=GOLD, name="events"))
        with b:
            chart(style(fig, 280, "Events per 5 seconds", legend=False))
        closes = ev.drop_duplicates("historical_session_date").close.to_numpy()
        if len(closes) >= 23:
            qd = np.diff(np.log(closes)) ** 2
            co = ctx.res.har_coefficients
            h = co["intercept"] + co["q_daily"] * qd[-1] + co["q_weekly"] * qd[-5:].mean() + co["q_monthly"] * qd[-22:].mean()
            note(f"<b>Streaming inference.</b> From the last 22 replayed bars, the registered HAR model forecasts "
                 f"<b>{annualised_vol_pct(max(h, ctx.res.floor)):.1f} %</b> annualised for the next session. "
                 f"The stream feeds inference only, never training.")
        st.markdown("**Latest events**")
        st.dataframe(ev.tail(6).iloc[::-1].drop(columns=["arrival_at"]), hide_index=True, width="stretch")

    console()
    st.markdown("### The same rules in Fabric (KQL)")
    a, b = st.columns(2, gap="large")
    a.markdown("**Activity per minute**, duplicates removed")
    a.code("""MarketEvents
| extend arrival_at = ingestion_time()
| where arrival_at >= ago(1h)
| where market_data_type == "simulated"
| summarize arg_max(arrival_at, *) by event_id
| summarize events = count(), avg_close = avg(close)
    by instrument_id, minute = bin(arrival_at, 1m)""", language="kusto")
    b.markdown(f"**Stream health**, alarm after {ctx.facts['stream_health_threshold_s']} s")
    b.code(f"""MarketEvents
| extend arrival_at = ingestion_time()
| summarize arg_max(arrival_at, *) by instrument_id
| extend age_seconds = datetime_diff('second', now(), arrival_at)
| extend stream_status = iff(age_seconds > {ctx.facts['stream_health_threshold_s']},
         "interrupted or delayed", "active (simulated)")""", language="kusto")
    f = ctx.facts
    st.markdown(f"**Observed in Fabric on {f['stream_date']}** — {sum(m['events'] for m in f['stream_minutes'])} events in "
                f"{len(f['stream_minutes'])} one-minute windows; after the producer stopped, the dashboard reported the stream interrupted "
                f"(last event {f['stream_last_event_utc']} UTC).")
    table(["Minute (UTC)", "Events", "Average replayed close"],
          [(m["minute_utc"], f"{m['events']}", f"{m['avg_close']:,.1f}") for m in f["stream_minutes"]], right=(1, 2))
end("processing")
