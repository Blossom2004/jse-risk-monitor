import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.layout import end, start
from components.theme import BAD, GOLD, GOOD, GREY, INK, LINE, MODEL_COLORS, SHORT, chart, chip, kpi, note, style, table
from model import FEATURES, MODELS, Z, annualised_vol_pct, build_features, ewma_forecast

ctx = start("inference")
res, pred, prices = ctx.res, ctx.pred, ctx.prices
nxt, co = res.next_session, res.har_coefficients


def tex(x):
    m_, e_ = f"{x:.2e}".split("e")
    return rf"{m_}\times 10^{{{int(e_)}}}"


def score(x):
    out = {"baseline_q_monthly": x.q_monthly.to_numpy(float),
           "har_ols": co["intercept"] + sum(co[f] * x[f].to_numpy(float) for f in FEATURES),
           "ewma_rm": x.ewma_rm.to_numpy(float), "gbr": res.gbr_model.predict(x[FEATURES])}
    return {k: np.maximum(v, res.floor) for k, v in out.items()}


T = st.tabs(["Next session", "Check a past date", "What if…", "Batch scoring"])
with T[0]:
    v = annualised_vol_pct(nxt["har_ols"])
    realised = prices.historical_vol_ann_pct.iloc[-1]
    a, b = st.columns([1, 1], gap="large")
    fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=v, number=dict(suffix=" %", valueformat=".2f", font=dict(family="EB Garamond", size=64, color=INK)),
                                 delta=dict(reference=realised, suffix=" pts vs last 22 sessions", font=dict(size=16)),
                                 gauge=dict(axis=dict(range=[0, 120], ticksuffix=" %"), bar=dict(color=GOLD, thickness=0.28),
                                            steps=[dict(range=[0, 30], color="#E9EFE7"), dict(range=[30, 60], color="#F3EAD7"),
                                                   dict(range=[60, 120], color="#F1DEDA")],
                                            threshold=dict(line=dict(color=INK, width=3), value=realised))))
    with a:
        chart(style(fig, 330, f"Session after {nxt['feature_date']:%d %b %Y}: annualised volatility", legend=False))
        st.caption("Black tick: realised volatility of the last 22 sessions. Bands: calm below 30 %, stressed above 60 %.")
    with b:
        st.markdown("**How the registered model computes it**")
        last = pred.iloc[-1]
        st.latex(rf"\hat h = {tex(co['intercept'])} {co['q_daily']:+.3f}\,q^d {co['q_weekly']:+.3f}\,q^w {co['q_monthly']:+.3f}\,q^m")
        st.latex(rf"\hat h = {tex(nxt['har_ols'])}\ \Rightarrow\ \sigma = 100\sqrt{{252\,\hat h}} = {v:.2f}\,\%")
        table(["Input", "Value"], [("q daily (today’s r²)", f"{last.q_daily:.2e}"), ("q weekly (5-session mean)", f"{last.q_weekly:.2e}"),
                                  ("q monthly (22-session mean)", f"{last.q_monthly:.2e}")], right=(1,))
        kk = st.columns(2)
        kpi(kk[0], "1-day VaR 99 %", f"−{Z[0.99] * np.sqrt(nxt['har_ols']) * 100:.2f} %", "a loss larger than this: about 1 day in 100")
        kpi(kk[1], "1-day VaR 95 %", f"−{Z[0.95] * np.sqrt(nxt['har_ols']) * 100:.2f} %", "about 1 day in 20")
    table(["Model", "Next-session volatility", "1-day VaR 99 %"],
          [(f"<b>{SHORT[m]}</b>", f"{annualised_vol_pct(nxt[m]):.1f} %", f"−{Z[0.99] * np.sqrt(nxt[m]) * 100:.2f} %") for m in MODELS],
          right=(1, 2), sel=MODELS.index("har_ols"))
with T[1]:
    p = pred[pred.partition != "next_session"]
    dates = p.feature_date.dt.date.tolist()
    d = st.select_slider("Forecast made at the close of", options=dates, value=dates[-60], key="inf_date")
    row = p[p.feature_date.dt.date == d].iloc[0]
    actual = prices.set_index("session_date").log_return.get(row.target_date)
    var99 = -Z[0.99] * np.sqrt(row.har_ols)
    held = actual >= var99
    st.markdown(f'<div class="inshort" style="border-left-color:{GOOD if held else BAD}"><b>Verdict</b>'
                f'HAR forecast {annualised_vol_pct(row.har_ols):.1f} % with a 99 % VaR of {var99:.2%}. On {row.target_date:%d %b %Y} the stock moved '
                f'{actual:+.2%}: the limit <span style="color:{GOOD if held else BAD};font-weight:700">{"held" if held else "was breached"}</span>.</div>',
                unsafe_allow_html=True)
    rows = []
    for m in MODELS:
        lim = -Z[0.99] * np.sqrt(row[m])
        rows.append((f"<b>{SHORT[m]}</b>", f"{annualised_vol_pct(row[m]):.1f} %", f"{lim:.2%}", chip("held", "good") if actual >= lim else chip("breached", "bad")))
    table(["Model", "Forecast volatility", "99 % VaR", "Outcome"], rows, right=(1, 2), sel=MODELS.index("har_ols"))
    st.caption(f"Partition: {row.partition}. The models never saw this outcome when it lies in validation or test.")
with T[2]:
    st.markdown("Describe the market at today’s close; the app builds the three HAR inputs and asks all four trained models.")
    w = st.columns(3)
    today = w[0].slider("Today’s move (± %)", 0.0, 10.0, 2.0, 0.1)
    week = w[1].slider("Typical daily move, last week (%)", 0.0, 8.0, 1.5, 0.1)
    month = w[2].slider("Typical daily move, last month (%)", 0.0, 8.0, 1.5, 0.1)
    x = pd.DataFrame({"q_daily": [(today / 100) ** 2], "q_weekly": [(week / 100) ** 2], "q_monthly": [(month / 100) ** 2]})
    x["ewma_rm"] = res.settings.ewma_lambda * x.q_weekly + (1 - res.settings.ewma_lambda) * x.q_daily
    h = score(x)
    k = st.columns(4)
    for col, m in zip(k, MODELS):
        kpi(col, SHORT[m], f"{annualised_vol_pct(h[m][0]):.1f} %", f"99 % VaR −{Z[0.99] * np.sqrt(h[m][0]) * 100:.2f} %", "gold" if m == "har_ols" else "")
    note("Try a big move today in a calm month: HAR reacts mostly through its weekly term, the baseline does not move, the trees jump in steps.")
with T[3]:
    st.markdown("Upload a CSV with `session_date` and `close` (24 rows or more). Features are rebuilt with the batch rules and every row is scored.")
    template = prices[["session_date", "close"]].tail(60).assign(session_date=lambda d_: d_.session_date.dt.date)
    st.download_button("Download a template (last 60 sessions)", template.to_csv(index=False), "afrisk_template.csv", "text/csv",
                       icon=":material/download:")
    up = st.file_uploader("CSV file", type="csv", key="inf_upload")
    src = None
    if up is not None:
        try:
            src = pd.read_csv(up, parse_dates=["session_date"])[["session_date", "close"]]
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
    elif st.toggle("Use the template data", key="inf_tpl"):
        src = template.assign(session_date=pd.to_datetime(template.session_date))
    if src is not None:
        src = src.dropna().sort_values("session_date").drop_duplicates("session_date")
        src = src[src.close > 0]
        if len(src) < 24:
            st.error("At least 24 valid rows are needed.")
        else:
            src["log_return"] = np.log(src.close / src.close.shift(1))
            f = build_features(src.reset_index(drop=True))
            f["ewma_rm"] = ewma_forecast(f.q_daily.to_numpy(float), float(f.q_monthly.iloc[0]), res.settings.ewma_lambda)
            h = score(f)
            out = f[["feature_date"]].copy()
            for m in MODELS:
                out[f"{SHORT[m]} σ %"] = annualised_vol_pct(h[m]).round(2)
            out["HAR VaR 99 % (%)"] = (-Z[0.99] * np.sqrt(h["har_ols"]) * 100).round(2)
            st.success(f"{len(out)} rows scored. Next-session HAR forecast: {out.iloc[-1]['HAR σ %']:.2f} %.")
            st.dataframe(out.tail(12), hide_index=True, width="stretch")
            st.download_button("Download predictions", out.to_csv(index=False), "afrisk_predictions.csv", "text/csv", icon=":material/download:")
end("inference")
