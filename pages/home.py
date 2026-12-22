import numpy as np
import streamlit as st

from components import context
from components.layout import end
from components.theme import GOLD_LIGHT, kpi, note
from model import annualised_vol_pct
from services import SERVICES

ctx = context.get()
p = ctx.prices
v = p.historical_vol_ann_pct.dropna().to_numpy()
idx = np.linspace(0, len(v) - 1, 220).astype(int)
v = v[idx]
W, H = 1360, 150
xs = np.linspace(0, W, len(v))
ys = H - (v - v.min()) / (v.max() - v.min()) * (H - 16) - 8
pts = " ".join(f"{x:.0f},{y:.0f}" for x, y in zip(xs, ys))
streamed = sum(m["events"] for m in ctx.facts["stream_minutes"])

st.markdown(f"""<div class="hero">
  <div class="eyebrow">Design of Cloud Data-Driven Applications · UIR 2026/2027</div>
  <h1>JSE Risk Monitor</h1>
  <p>Can a cloud platform turn a raw market-data export into a traceable, secured and monitored forecast of tomorrow’s risk for
  FirstRand, delivered both in batch and as a continuous stream?</p>
  <svg viewBox="0 0 {W} {H}" width="100%" height="{H}" preserveAspectRatio="none" aria-label="FirstRand 22-session volatility, 2020 to 2026">
    <polyline class="vline" points="{pts}" fill="none" stroke="{GOLD_LIGHT}" stroke-width="2.5" stroke-opacity="0.85"/></svg>
</div>""", unsafe_allow_html=True)
st.caption(f"The gold line is FirstRand’s real 22-session volatility, {p.session_date.min():%b %Y} to {p.session_date.max():%b %Y}.")

k = st.columns(4)
kpi(k[0], "Trading sessions", f"{len(p):,}", f"{p.session_date.min():%d %b %Y} → {p.session_date.max():%d %b %Y}")
kpi(k[1], "Next-session volatility", f"{annualised_vol_pct(ctx.res.next_session['har_ols']):.2f} %", "registered HAR model, annualised", "gold")
kpi(k[2], "Events streamed", f"{streamed}", f"Eventstream → Eventhouse, {ctx.facts['stream_date']}")
kpi(k[3], "Cloud services", f"{len(SERVICES)}", f"{sum(s[0] == 'Azure' for s in SERVICES)} Azure · {sum(s[0] == 'Fabric' for s in SERVICES)} Microsoft Fabric")

st.markdown("")
a, b = st.columns([1, 3], vertical_alignment="center")
if a.button("Start the tour  →", type="primary", width="stretch", on_click=lambda: st.session_state.update(pres_toggle=True, pres_mode=True)):
    st.switch_page("pages/subject.py")
b.markdown("Starts presentation mode: larger text, no sidebar, and Next / Previous buttons on every page.")

st.markdown("## How it fits together")
st.caption("Each box opens its page.")
with st.container(key="arch"):
    st.markdown('<div class="eyebrow" style="color:#2F6690">Batch path · daily history 2020–2026</div>', unsafe_allow_html=True)
    c = st.columns(6)
    c[0].page_link("pages/data_ingestion.py", label="Vendor export · JSE.xlsx", icon=":material/description:")
    c[1].page_link("pages/data_ingestion.py", label="Blob Storage · snapshot", icon=":material/cloud_upload:")
    c[2].page_link("pages/processing.py", label="Pipeline · bronze", icon=":material/account_tree:")
    c[3].page_link("pages/processing.py", label="Lakehouse · silver, gold", icon=":material/layers:")
    c[4].page_link("pages/ml.py", label="Spark + MLflow · 4 models", icon=":material/model_training:")
    with c[5].container(key="archout"):
        st.page_link("pages/dashboard.py", label="Power BI report", icon=":material/dashboard:")
    st.markdown('<div class="eyebrow" style="color:#2F6690;margin-top:10px">Streaming path · simulated real time</div>', unsafe_allow_html=True)
    c = st.columns(6)
    c[0].page_link("pages/processing.py", label="Replay producer", icon=":material/play_circle:")
    c[1].page_link("pages/processing.py", label="Eventstream", icon=":material/stream:")
    c[2].page_link("pages/processing.py", label="Eventhouse · KQL", icon=":material/storage:")
    c[3].page_link("pages/monitoring.py", label="Real-time health", icon=":material/monitor_heart:")
    c[4].page_link("pages/inference.py", label="Inference app", icon=":material/online_prediction:")
    with c[5].container(key="archout2"):
        st.page_link("pages/deployment.py", label="Deployment", icon=":material/rocket_launch:")
    st.markdown('<div class="eyebrow" style="color:#2F6690;margin-top:10px">Across both paths</div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].page_link("pages/services.py", label="Identity, RBAC, Key Vault, Policy", icon=":material/shield_lock:")
    c[1].page_link("pages/monitoring.py", label="Audit logs, alerts, budget", icon=":material/notifications_active:")
    c[2].page_link("pages/mlops.py", label="MLOps and CI/CD", icon=":material/autorenew:")
    c[3].page_link("pages/evidence.py", label="Evidence gallery", icon=":material/photo_library:")
note("Replayed events feed monitoring and inference only: they are never added to the training data.")
end("home")
