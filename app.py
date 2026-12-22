"""AFRISK · JSE Risk Monitor — presentation-grade application.  Run: python -m streamlit run app.py"""
import streamlit as st

from components.context import OFFICIAL
from components.registry import PAGES
from components.theme import inject_css

st.set_page_config(page_title="AFRISK · JSE Risk Monitor", page_icon=":material/monitoring:", layout="wide",
                   initial_sidebar_state="collapsed")
st.session_state.setdefault("cfg", OFFICIAL)

pages = [st.Page(f, title=t, icon=i, default=(k == "home")) for k, f, t, i, *_ in PAGES]
nav = st.navigation(pages, position="top")

# brand bar + presentation toggle
a, b = st.columns([4, 1], vertical_alignment="center")
a.markdown('<div class="brand"><div class="mark"></div><div><div class="name">JSE Risk Monitor</div>'
           '<div class="sub">FirstRand (FSR.XJSE) · next-session risk on Microsoft Azure and Fabric</div></div></div>',
           unsafe_allow_html=True)
st.session_state.setdefault("pres_mode", False)
if "pres_toggle" not in st.session_state:  # widget state is dropped on page switches; restore it from the durable key
    st.session_state.pres_toggle = st.session_state.pres_mode
b.toggle("Presentation mode", key="pres_toggle", on_change=lambda: st.session_state.update(pres_mode=st.session_state.pres_toggle),
         help="Larger text, no sidebar, Next/Previous buttons and a page counter.")
inject_css(st.session_state.pres_mode)

with st.sidebar:
    st.markdown("### ML experiment settings")
    st.caption("Defaults are the registered run. Change them to re-train the four models live.")
    tf = st.slider("Train share", 0.50, 0.80, OFFICIAL[0], 0.05)
    vf = st.slider("Validation share", 0.10, 0.25, OFFICIAL[1], 0.05)
    lam = st.slider("EWMA λ (RiskMetrics 0.94)", 0.80, 0.99, OFFICIAL[2], 0.01)
    fq = st.select_slider("Variance floor quantile", [0.0, 0.005, 0.01, 0.02, 0.05], OFFICIAL[3])
    ne = st.slider("Gradient boosting trees", 50, 500, OFFICIAL[4], 50)
    dp = st.slider("Gradient boosting depth", 1, 5, OFFICIAL[5])
    lr = st.select_slider("Gradient boosting learning rate", [0.01, 0.03, 0.05, 0.1, 0.2], OFFICIAL[6])
    if tf + vf >= 0.95:
        st.error("Train + validation must leave at least 5 % for the test.")
    else:
        st.session_state.cfg = (tf, vf, lam, fq, ne, dp, lr)
    st.success("Registered model fsr_har_variance v1" if st.session_state.cfg == OFFICIAL else "Custom experiment",
               icon=":material/verified:" if st.session_state.cfg == OFFICIAL else ":material/science:")

nav.run()
