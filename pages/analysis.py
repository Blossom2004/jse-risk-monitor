import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from components.layout import end, start
from components.theme import BAD, BLUE, GOLD, GOOD, GREY, INK, MUTED, chart, kpi, note, style, table
from model import acf

ctx = start("analysis")
p, raw = ctx.prices, ctx.raw
r = p.log_return.dropna()
worst, best = p.loc[p.log_return.idxmin()], p.loc[p.log_return.idxmax()]
a1, a2 = acf(p.log_return, 30), acf(p.log_return ** 2, 30)
k = st.columns(5)
kpi(k[0], "Rows × columns", f"{raw.shape[0]:,} × {raw.shape[1]}", "one instrument, daily bars")
kpi(k[1], "Close range", f"{p.close.min():,.0f}–{p.close.max():,.0f}", "vendor units")
kpi(k[2], "Worst day", f"{worst.log_return:+.1%}", f"{worst.session_date:%d %b %Y}", "bad")
kpi(k[3], "Excess kurtosis", f"{stats.kurtosis(r):.1f}", "fat tails: extreme days are frequent", "gold")
kpi(k[4], "Autocorrelation of r²", f"{a2[1]:.2f}", f"vs {a1[1]:+.2f} for returns: size clusters", "gold")

st.markdown("### Price and volume")
st.caption("The close fell to its low in the March 2020 crash, then roughly tripled by 2026.")
fig = go.Figure(go.Scatter(x=p.session_date, y=p.close, name="Close", line=dict(color=INK, width=1.6), fill="tozeroy",
                           fillcolor="rgba(20,33,61,0.05)"))
for row, txt, col in [(p.loc[p.close.idxmin()], "low", BAD), (p.loc[p.close.idxmax()], "high", GOOD)]:
    fig.add_annotation(x=row.session_date, y=row.close, text=f"{txt} {row.close:,.0f}", showarrow=True, arrowcolor=col, font=dict(color=col, size=14))
chart(style(fig, 320, None, "close (vendor units)", legend=False))
fig = go.Figure(go.Bar(x=p.session_date, y=p.volume / 1e6, marker_color="#C9C2B2", name="volume"))
fig.add_trace(go.Scatter(x=p.session_date, y=(p.volume / 1e6).rolling(22).mean(), line=dict(color=GOLD, width=2), name="22-session mean"))
chart(style(fig, 220, None, "millions of shares"))

a, b = st.columns(2, gap="large")
with a:
    st.markdown("### Returns are not normal")
    st.caption(f"Daily returns average {r.mean():.3%} with σ {r.std():.2%}; the tails are much heavier than a bell curve.")
    xs = np.linspace(r.min(), r.max(), 300)
    fig = go.Figure(go.Histogram(x=r * 100, nbinsx=90, histnorm="probability density", marker_color=BLUE, opacity=0.75, name="daily log returns"))
    fig.add_trace(go.Scatter(x=xs * 100, y=stats.norm.pdf(xs, r.mean(), r.std()) / 100, line=dict(color=GOLD, width=2.5), name="normal, same σ"))
    fig.update_layout(hovermode="closest")
    chart(style(fig, 340, None, "density", "daily log return (%)"))
with b:
    st.markdown("### Volatility by year")
    y = ctx.yearly
    st.caption(f"{int(y.loc[y['volatility % (ann.)'].idxmax(), 'year'])} stands out at {y['volatility % (ann.)'].max():.1f} %; "
               f"later years stay between {y['volatility % (ann.)'][1:].min():.0f} and {y['volatility % (ann.)'][1:].max():.0f} %.")
    top = y["volatility % (ann.)"].idxmax()
    fig = go.Figure(go.Bar(x=y.year.astype(str), y=y["volatility % (ann.)"], marker_color=[GOLD if i == top else GREY for i in y.index],
                           text=[f"{v:.1f} %" for v in y["volatility % (ann.)"]], textposition="outside", textfont=dict(size=14, color=INK)))
    fig.update_yaxes(range=[0, y["volatility % (ann.)"].max() * 1.2])
    chart(style(fig, 340, None, "annualised volatility (%)", legend=False))

st.markdown("### Why variance can be forecast")
st.caption("Bars above the grey band are real memory. Returns have none; squared returns keep it for weeks: volatility clustering.")
band = 1.96 / np.sqrt(r.size)
fig = go.Figure()
fig.add_trace(go.Bar(x=np.arange(1, 31), y=a1[1:], name="returns r", marker_color=GREY))
fig.add_trace(go.Bar(x=np.arange(1, 31), y=a2[1:], name="squared returns r²", marker_color=GOLD))
fig.add_hrect(y0=-band, y1=band, fillcolor="rgba(95,107,124,0.12)", line_width=0)
fig.update_layout(barmode="group", hovermode="closest")
chart(style(fig, 300, None, "autocorrelation", "lag (sessions)"))

st.markdown("### Summary statistics")
d = raw[["open", "high", "low", "close", "volume"]].describe().T
table(["Variable", "Missing", "Mean", "Std. dev.", "Min", "Median", "Max"],
      [(n, f"{raw[n].isna().sum()}", f"{s['mean']:,.1f}", f"{s['std']:,.1f}", f"{s['min']:,.0f}", f"{s['50%']:,.0f}", f"{s['max']:,.0f}")
       for n, s in d.iterrows()], right=(1, 2, 3, 4, 5, 6))
note(f"This is a regression task, so there are no classes: the label is the next session’s squared log return. "
     f"{ctx.feat.target.notna().sum():,} rows have a label and one row is the live forecast.")
end("analysis")
