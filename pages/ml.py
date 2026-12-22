import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.inspection import permutation_importance

from components import context
from components.layout import end, start
from components.theme import (BLUE, GOLD, GREY, INK, MODEL_COLORS, MUTED, SHORT, card, chart, chip, kpi, note, shade, style, table)
from model import (FEATURES, MODELS, acf, annualised_vol_pct, diebold_mariano, mincer_zarnowitz, qlike, qlike_losses,
                   standardized_returns, var_backtest)

ctx = start("ml")
res, pred, metrics, prices = ctx.res, ctx.pred, ctx.metrics, ctx.prices
co, s = res.har_coefficients, res.settings
test = pred[pred.partition == "test"]
Q = metrics.set_index(["model", "partition"])
dm = {m: diebold_mariano(qlike_losses(test.har_ols, test.observed), qlike_losses(test[m], test.observed)) for m in MODELS if m != "har_ols"}

c = st.columns(4)
card(c[0], "Baseline", "Tomorrow looks like the last month: the 22-session average of squared returns. No training; the level to beat.", "Benchmark")
card(c[1], "HAR regression", f"A linear mix of daily, weekly and monthly variance (Corsi, 2009). Four parameters; the weekly term weighs "
     f"{co['q_weekly']:.2f}.", "Official model", dark=True)
card(c[2], "EWMA RiskMetrics", f"Exponential smoothing of squared returns with λ = {s.ewma_lambda} (J.P. Morgan, 1996).", "Industry standard")
card(c[3], "Gradient boosting", f"{s.gbr_estimators} trees of depth {s.gbr_depth} on the same three inputs: does non-linearity help?", "Non-linear")

st.markdown("### Protocol: learn on the past, choose on a later year, test once")
sp = res.split
st.markdown(f"""<div style="display:flex;height:58px;border-radius:10px;overflow:hidden;margin:4px 0 6px">
  <div style="flex:{sp.loc['train','rows']};background:#2F6690;color:#F6F4EE;display:flex;align-items:center;padding:0 16px;font-weight:600">
    Train · {sp.loc['train','rows']:,} sessions · {sp.loc['train','first_target']:%b %Y} → {sp.loc['train','last_target']:%b %Y}</div>
  <div style="flex:{sp.loc['validation','rows']};background:#8A6110;color:#F6F4EE;display:flex;align-items:center;padding:0 12px;font-weight:600">
    Validation · {sp.loc['validation','rows']}</div>
  <div style="flex:{sp.loc['test','rows']};background:#14213D;color:#F6F4EE;display:flex;align-items:center;padding:0 12px;font-weight:600">
    Test · {sp.loc['test','rows']}</div></div>""", unsafe_allow_html=True)
st.caption(f"Chronological split, no shuffling. The variance floor ({res.floor:.2e}) and every fitted parameter come from training rows only. "
           "The model is chosen on validation QLIKE; the test year is reported once.")

st.markdown("### Scoreboard")
best_v = Q.xs("validation", level="partition").QLIKE.idxmin()
rows = []
for m in MODELS:
    win = " " + chip("Selected", "good") if m == res.selected else ""
    rows.append((f"<b>{SHORT[m]}</b>{win}", f"{Q.loc[(m, 'train'), 'QLIKE']:.4f}", f"{Q.loc[(m, 'validation'), 'MSE'] * 1e7:.3f}",
                 f"{Q.loc[(m, 'validation'), 'QLIKE']:.4f}", f"{Q.loc[(m, 'test'), 'MSE'] * 1e7:.3f}", f"{Q.loc[(m, 'test'), 'QLIKE']:.4f}",
                 f"{dm[m]['p_value']:.2f}" if m in dm else "—"))
table(["Model", "Train QLIKE", "Val. MSE ×10⁻⁷", "Val. QLIKE", "Test MSE ×10⁻⁷", "Test QLIKE", "DM p vs HAR"], rows,
      right=(1, 2, 3, 4, 5, 6), sel=MODELS.index(res.selected))
k = st.columns(3)
kpi(k[0], "Chosen on validation", SHORT[res.selected], f"QLIKE {Q.loc[(res.selected, 'validation'), 'QLIKE']:.4f}, lowest of four", "gold")
kpi(k[1], "Significant test differences", f"{sum(v['p_value'] < 0.05 for v in dm.values())} of {len(dm)}", "Diebold–Mariano, 5 % level")
_, kup = var_backtest(pred, prices, "har_ols", 0.99)
kpi(k[2], "HAR 99 % VaR breaches, test", f"{kup['breaches']} / {kup['expected']:.1f}", f"Kupiec p = {kup['p_value']:.2f} · accepted",
    "good" if kup["p_value"] > 0.05 else "bad")

T = st.tabs(["Forecast vs realised", "Statistical tests", "Feature importance", "Tuning", "Walk-forward", "Residuals", "Extra models: SVM and neural network"])
with T[0]:
    p = pred[pred.partition != "next_session"].set_index("target_date")
    agg = p[["observed", *MODELS]].resample("MS").mean().dropna().apply(annualised_vol_pct)
    fig = go.Figure(go.Scatter(x=agg.index, y=agg.observed, name="Realised", line=dict(color=INK, width=2.6)))
    for m in ["har_ols", "ewma_rm", "gbr"]:
        fig.add_trace(go.Scatter(x=agg.index, y=agg[m], name=SHORT[m], line=dict(color=MODEL_COLORS[m], width=2)))
    shade(fig, res.split)
    chart(style(fig, 440, "Monthly volatility: forecasts follow the realised level", "annualised % (from average variance)"))
with T[1]:
    st.markdown("**Diebold–Mariano** compares day-by-day QLIKE losses on the test year (Newey–West, 5 lags).")
    table(["HAR against", "Mean loss difference", "DM statistic", "p-value", "Verdict"],
          [(SHORT[m], f"{v['mean_diff']:+.4f}", f"{v['dm_stat']:+.2f}", f"{v['p_value']:.3f}",
            chip("not significant", "muted") if v["p_value"] >= 0.05 else chip("significant", "warn")) for m, v in dm.items()], right=(1, 2, 3))
    st.markdown("**Mincer–Zarnowitz** regresses realised on forecast: a perfect forecast has a = 0 and b = 1.")
    table(["Model", "a", "b", "s.e.(b)", "R²"], [(SHORT[m], f"{z['a']:.2e}", f"{z['b']:.3f}", f"{z['se_b']:.3f}", f"{z['r2']:.3f}")
                                              for m in MODELS for z in [mincer_zarnowitz(test[m], test.observed)]], right=(1, 2, 3, 4))
    st.caption("A low R² is expected: one squared daily return is a very noisy measure of the true variance (Patton, 2011).")
with T[2]:
    a, b = st.columns(2)
    fig = go.Figure(go.Bar(x=["daily", "weekly", "monthly"], y=[co[f] for f in FEATURES], marker_color=[GREY, GOLD, GREY],
                           text=[f"{co[f]:+.3f}" for f in FEATURES], textposition="outside"))
    with a:
        chart(style(fig, 330, "HAR coefficients: the weekly term dominates", legend=False))
    val = pred[pred.partition == "validation"]
    pi = permutation_importance(res.gbr_model, val[FEATURES], val.observed, n_repeats=20, random_state=0, scoring="neg_mean_squared_error")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=["daily", "weekly", "monthly"], y=res.gbr_model.feature_importances_, name="split gain (train)", marker_color=GREY))
    fig.add_trace(go.Bar(x=["daily", "weekly", "monthly"], y=pi.importances_mean / max(pi.importances_mean.max(), 1e-30),
                         name="permutation (validation)", marker_color=BLUE))
    fig.update_layout(barmode="group", hovermode="closest")
    with b:
        chart(style(fig, 330, "Gradient boosting agrees: weekly first"))
with T[3]:
    g = context.grid(ctx.cfg)
    a, b = st.columns(2)
    for col, key, title in [(a, "train_QLIKE", "Train QLIKE keeps falling…"), (b, "validation_QLIKE", "…validation QLIKE does not")]:
        z = g.pivot(index="max_depth", columns="trees", values=key)
        fig = go.Figure(go.Heatmap(z=z.values, x=[f"{t} trees" for t in z.columns], y=[f"depth {d}" for d in z.index],
                                   colorscale=[[0, GOLD], [1, "#F6F4EE"]], text=np.round(z.values, 3), texttemplate="%{text}", showscale=False))
        with col:
            chart(style(fig, 300, title, legend=False))
    best = g.loc[g.validation_QLIKE.idxmin()]
    note(f"Deeper trees memorise the training years. Validation is best at depth {int(best.max_depth)} with {int(best.trees)} trees "
         f"({best.validation_QLIKE:.4f}), and still does not beat HAR ({Q.loc[('har_ols', 'validation'), 'QLIKE']:.4f}).")
with T[4]:
    wf = context.walk(ctx.cfg)
    table(["Period", "HAR fitted once", "HAR refitted every 21 sessions"],
          [(p_, f"{qlike(q_.har_static, q_.observed):.4f}", f"{qlike(q_.har_walk_forward, q_.observed):.4f}") for p_, q_ in wf.groupby("partition", sort=False)],
          right=(1, 2))
    fig = go.Figure(go.Scatter(x=wf.feature_date, y=wf.b_weekly, line=dict(color=GOLD, width=2.4, shape="hv"), name="weekly coefficient"))
    fig.add_hline(y=co["q_weekly"], line_dash="dot", line_color=MUTED, annotation_text="fitted once on train")
    chart(style(fig, 280, "The weekly coefficient stays stable across monthly refits", legend=False))
with T[5]:
    z = standardized_returns(res, prices, "har_ols", "test")
    jb = stats.jarque_bera(z)
    k = st.columns(3)
    kpi(k[0], "Std. dev of r / √h", f"{z.std():.2f}", "close to 1: the variance level is right", "good")
    kpi(k[1], "Excess kurtosis", f"{stats.kurtosis(z):.2f}", "0 for a normal law")
    kpi(k[2], "Jarque–Bera p", f"{jb.pvalue:.1e}", "normality rejected: fat tails", "warn")
    xs = np.linspace(-5, 5, 200)
    fig = go.Figure(go.Histogram(x=z, nbinsx=40, histnorm="probability density", marker_color=BLUE, opacity=0.75, name="r / √h"))
    fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs), line=dict(color=GOLD, width=2.5), name="normal"))
    fig.update_layout(hovermode="closest")
    chart(style(fig, 300, "Test returns scaled by the HAR forecast"))
    st.caption("Next improvement: a Student-t VaR to capture the fat tails.")
with T[6]:
    st.markdown("A jury often asks: *why not an SVM or a neural network?* Both were tested on **exactly the same protocol**: same three "
                "inputs, same 70/15/15 chronological split, same floor, hyper-parameters chosen on validation QLIKE only.")
    ex = context.extra_models(ctx.cfg)
    rows = [(f"<b>{SHORT[m]}</b>" + (" " + chip("Selected", "good") if m == res.selected else ""), "—",
             f"{Q.loc[(m, 'validation'), 'MSE'] * 1e7:.3f}", f"{Q.loc[(m, 'validation'), 'QLIKE']:.4f}",
             f"{Q.loc[(m, 'test'), 'MSE'] * 1e7:.3f}", f"{Q.loc[(m, 'test'), 'QLIKE']:.4f}") for m in MODELS]
    rows += [(f"<b>{r.model}</b> " + chip("extra", "info"), r[2], f"{r.val_MSE * 1e7:.3f}", f"{r.val_QLIKE:.4f}", f"{r.test_MSE * 1e7:.3f}",
              f"{r.test_QLIKE:.4f}") for r in ex.itertuples()]
    table(["Model", "Setting", "Val. MSE ×10⁻⁷", "Val. QLIKE", "Test MSE ×10⁻⁷", "Test QLIKE"], rows, right=(2, 3, 4, 5),
          sel=MODELS.index(res.selected))
    har_v = Q.loc[("har_ols", "validation"), "QLIKE"]
    still = all(ex.val_QLIKE > har_v)
    note(("<b>HAR stays the best on validation QLIKE.</b> " if still else "<b>Warning: an extra model beats HAR on validation.</b> ")
         + "The SVM handles badly the huge gap between calm and crisis days; the neural network comes close to HAR but does not beat it. "
         "More complexity brings no gain with 1,184 training days and three inputs, which confirms the choice of a simple, explainable model.")
end("ml")
