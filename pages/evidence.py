from pathlib import Path

import streamlit as st

from components.layout import end, start

ROOT = Path(__file__).resolve().parents[1]
ctx = start("evidence")
items = ctx.evidence
cats = list(dict.fromkeys(e["category"] for e in items))
pick = st.pills("Category", cats, selection_mode="multi", default=cats, key="ev_cats")
shown = [e for e in items if e["category"] in (pick or [])]
st.caption(f"{len(shown)} of {len(items)} screenshots. Click Enlarge to open one full size.")


@st.dialog("Evidence", width="large")
def big(e):
    st.image(str(ROOT / "assets" / "evidence" / e["file"]))
    st.markdown(f"**{e['category']}** · {e['caption']}")


cols = st.columns(4)
for i, e in enumerate(shown):
    with cols[i % 4]:
        with st.container(border=True):
            st.image(str(ROOT / "assets" / "evidence" / e["file"]))
            st.markdown(f'<div class="tag">{e["category"]}</div><div style="font-size:14px;color:#3E4A5C;min-height:44px">{e["caption"]}</div>',
                        unsafe_allow_html=True)
            if st.button("Enlarge", key=f"ev_{e['file']}", icon=":material/zoom_in:", width="stretch"):
                big(e)
end("evidence")
