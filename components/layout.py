"""Page frame: header with 'In short', honesty labels, and presentation-mode step navigation."""
import streamlit as st

from components import context
from components.registry import BY_KEY, KEYS, PAGES
from components.theme import honesty


def start(key):
    _, _, _, _, eyebrow, title, short = BY_KEY[key]
    i = KEYS.index(key)
    a, b = st.columns([5, 1])
    a.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="pagetitle">{title}</div>', unsafe_allow_html=True)
    if st.session_state.get("pres_mode"):
        b.markdown(f'<div class="stepcount" style="margin-top:14px">Page {i} / {len(PAGES) - 1}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="inshort"><b>In short</b>{short}</div>', unsafe_allow_html=True)
    ctx = context.get()
    if not ctx.official:
        st.warning("Custom ML experiment from the sidebar: these figures are not the registered model’s.", icon=":material/science:")
    return ctx


def end(key):
    i = KEYS.index(key)
    st.divider()
    if st.session_state.get("pres_mode"):
        a, m, b = st.columns([1, 3, 1])
        if i > 0 and a.button("← Previous", width="stretch", key=f"prev_{key}"):
            st.switch_page(PAGES[i - 1][1])
        m.markdown(f'<div class="stepcount" style="text-align:center;margin-top:8px">Page {i} / {len(PAGES) - 1} · {PAGES[i][2]}</div>',
                   unsafe_allow_html=True)
        if i < len(PAGES) - 1 and b.button("Next →", width="stretch", type="primary", key=f"next_{key}"):
            st.switch_page(PAGES[i + 1][1])
    honesty()
    st.caption("AFRISK · JSE Risk Monitor · Design of Cloud Data-Driven Applications, Pr. Ibrahim Rahhal · UIR 2026/2027 · "
               "Microsoft Azure and Microsoft Fabric · snapshot jse_63a8ed985a5a978a")
