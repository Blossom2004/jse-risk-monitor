"""Look and feel: paper theme matching the defence deck, one Plotly template, small HTML building blocks."""
import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------- palette (same as the slide deck)
PAPER, PAPER2, CARD = "#F6F4EE", "#ECE8DD", "#FBFAF6"
INK, BODY, MUTED, LINE = "#14213D", "#3E4A5C", "#5F6B7C", "#D9D2C2"
GOLD, GOLD_LIGHT, BLUE = "#8A6110", "#E0B54A", "#2F6690"
GOOD, WARN, BAD = "#3F7D4E", "#B7791F", "#A63D32"
GREY = "#9AA3AE"
MODEL_COLORS = {"observed": INK, "baseline_q_monthly": GREY, "har_ols": GOLD, "ewma_rm": BLUE, "gbr": "#7A6BA8"}
SHORT = {"baseline_q_monthly": "Baseline", "har_ols": "HAR", "ewma_rm": "EWMA", "gbr": "Gradient boosting"}
PART_FILL = {"train": "rgba(47,102,144,0.07)", "validation": "rgba(138,97,16,0.09)", "test": "rgba(20,33,61,0.07)"}

SERIF = "'EB Garamond', Georgia, serif"
SANS = "'Public Sans', Arial, sans-serif"

pio.templates["afrisk"] = go.layout.Template(layout=dict(
    font=dict(family=SANS, color=BODY, size=15),
    title=dict(font=dict(family=SERIF, size=22, color=INK), x=0, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[GOLD, BLUE, INK, GREY, "#7A6BA8", GOOD],
    xaxis=dict(gridcolor="#E4DED0", linecolor=LINE, zeroline=False, tickfont=dict(size=14), title=dict(font=dict(size=15))),
    yaxis=dict(gridcolor="#E4DED0", linecolor=LINE, zeroline=False, tickfont=dict(size=14), title=dict(font=dict(size=15))),
    legend=dict(orientation="h", y=-0.16, bgcolor="rgba(0,0,0,0)", font=dict(size=14)),
    hoverlabel=dict(bgcolor=CARD, bordercolor=LINE, font=dict(family=SANS, color=INK, size=14)),
    hovermode="x unified", margin=dict(l=8, r=8, t=56, b=8),
))
pio.templates.default = "afrisk"


def style(fig, height=380, title=None, ytitle=None, xtitle=None, legend=True):
    fig.update_layout(height=height, title=title, showlegend=legend, margin=dict(l=8, r=8, t=56 if title else 16, b=8))
    if ytitle:
        fig.update_yaxes(title=ytitle)
    if xtitle:
        fig.update_xaxes(title=xtitle)
    return fig


def chart(fig, **kw):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}, **kw)


# ---------------------------------------------------------------- CSS
def inject_css(presentation: bool):
    scale = 1.18 if presentation else 1.0
    st.html(f"""<style>
  @font-face {{ font-family:'Public Sans'; src:url('/app/static/fonts/public-sans-latin-400-normal.woff2') format('woff2'); font-weight:400; }}
  @font-face {{ font-family:'Public Sans'; src:url('/app/static/fonts/public-sans-latin-600-normal.woff2') format('woff2'); font-weight:600; }}
  @font-face {{ font-family:'Public Sans'; src:url('/app/static/fonts/public-sans-latin-700-normal.woff2') format('woff2'); font-weight:700; }}
  @font-face {{ font-family:'EB Garamond'; src:url('/app/static/fonts/eb-garamond-latin-600-normal.woff2') format('woff2'); font-weight:600; }}
  @font-face {{ font-family:'EB Garamond'; src:url('/app/static/fonts/eb-garamond-latin-400-italic.woff2') format('woff2'); font-style:italic; }}
  #MainMenu, footer, .stDeployButton, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stStatusWidget"] {{ display:none !important; }}
  .block-container, [data-testid="stMainBlockContainer"] {{ max-width:1440px; padding-top:4.6rem; padding-bottom:4rem; }}
  [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ font-size:{16 * scale:.0f}px; line-height:1.55; color:{BODY}; }}
  h1, h2, h3 {{ font-family:{SERIF} !important; color:{INK} !important; letter-spacing:-0.005em; }}
  h1 {{ font-size:{40 * scale:.0f}px !important; font-weight:600 !important; }}
  h2 {{ font-size:{28 * scale:.0f}px !important; font-weight:600 !important; }}
  h3 {{ font-size:{20 * scale:.0f}px !important; font-weight:600 !important; }}
  [data-testid="stHeader"] {{ background:{PAPER}; border-bottom:1px solid {LINE}; }}
  {"section[data-testid='stSidebar'], [data-testid='stSidebarCollapsedControl'], [data-testid='stExpandSidebarButton'] {display:none !important;}" if presentation else ""}
  .brand {{ display:flex; align-items:center; gap:14px; }}
  .brand .mark {{ width:14px; height:14px; background:{GOLD}; transform:rotate(45deg); }}
  .brand .name {{ font-family:{SERIF}; font-size:{26 * scale:.0f}px; font-weight:600; color:{INK}; }}
  .brand .sub {{ font-size:14px; color:{MUTED}; letter-spacing:.04em; }}
  .eyebrow {{ color:{GOLD}; font-size:14px; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin:6px 0 2px; }}
  .pagetitle {{ font-family:{SERIF}; font-size:{40 * scale:.0f}px; font-weight:600; color:{INK}; line-height:1.15; margin:0 0 10px; }}
  .inshort {{ background:{CARD}; border:1px solid {LINE}; border-left:5px solid {GOLD}; border-radius:12px; padding:14px 20px; margin:6px 0 22px;
             font-size:{20 * scale:.0f}px; line-height:1.45; color:{INK}; }}
  .inshort b {{ color:{GOLD}; font-weight:700; letter-spacing:.04em; font-size:{14 * scale:.0f}px; text-transform:uppercase; margin-right:10px; }}
  .kpi {{ background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:16px 18px; height:100%; }}
  .kpi .l {{ color:{MUTED}; font-size:{14 * scale:.0f}px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; }}
  .kpi .v {{ font-family:{SERIF}; font-size:{40 * scale:.0f}px; font-weight:600; color:{INK}; line-height:1.1; margin-top:4px; }}
  .kpi .v.gold {{ color:{GOLD}; }} .kpi .v.good {{ color:{GOOD}; }} .kpi .v.bad {{ color:{BAD}; }} .kpi .v.warn {{ color:{WARN}; }}
  .kpi .s {{ color:{MUTED}; font-size:{14 * scale:.0f}px; margin-top:4px; line-height:1.35; }}
  .card {{ background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:18px 20px; height:100%; }}
  .card.dark {{ background:{INK}; border-color:{INK}; }}
  .card.dark h4, .card.dark p {{ color:#F6F4EE; }} .card.dark .tag {{ color:{GOLD_LIGHT}; }}
  .card h4 {{ font-family:{SANS}; font-size:{18 * scale:.0f}px; font-weight:700; color:{INK}; margin:0 0 6px; }}
  .card p {{ font-size:{16 * scale:.0f}px; line-height:1.5; color:{BODY}; margin:0; }}
  .tag {{ color:{GOLD}; font-size:13px; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin-bottom:6px; }}
  .chip {{ display:inline-block; padding:3px 12px; border-radius:999px; font-size:13px; font-weight:700; letter-spacing:.03em; border:1px solid; }}
  .chip.good {{ color:{GOOD}; border-color:{GOOD}; background:rgba(63,125,78,.08); }}
  .chip.warn {{ color:{WARN}; border-color:{WARN}; background:rgba(183,121,31,.08); }}
  .chip.bad {{ color:{BAD}; border-color:{BAD}; background:rgba(166,61,50,.08); }}
  .chip.info {{ color:{BLUE}; border-color:{BLUE}; background:rgba(47,102,144,.08); }}
  .chip.muted {{ color:{MUTED}; border-color:{LINE}; background:{PAPER2}; }}
  .light {{ display:inline-block; width:14px; height:14px; border-radius:50%; margin-right:8px; vertical-align:-1px; }}
  .light.good {{ background:{GOOD}; box-shadow:0 0 0 4px rgba(63,125,78,.18); }}
  .light.warn {{ background:{WARN}; box-shadow:0 0 0 4px rgba(183,121,31,.18); }}
  .light.bad {{ background:{BAD}; box-shadow:0 0 0 4px rgba(166,61,50,.18); }}
  .honesty {{ display:flex; flex-wrap:wrap; gap:8px; margin:0 0 6px; }}
  .note {{ background:rgba(138,97,16,.07); border-left:4px solid {GOLD}; border-radius:8px; padding:12px 16px; margin:8px 0 14px; color:{INK}; font-size:{16 * scale:.0f}px; line-height:1.5; }}
  .step {{ display:flex; gap:14px; align-items:flex-start; margin-bottom:14px; }}
  .step .n {{ flex:none; width:34px; height:34px; border-radius:50%; background:{INK}; color:#F6F4EE; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:15px; }}
  .step .t {{ font-size:{16 * scale:.0f}px; line-height:1.5; color:{BODY}; }} .step .t b {{ color:{INK}; }}
  .flow {{ display:flex; align-items:stretch; gap:0; margin:6px 0 4px; }}
  .flow .bx {{ flex:1; background:{CARD}; border:1.5px solid #9FB3C8; border-radius:12px; padding:12px 14px; }}
  .flow .bx.fab {{ border-color:{BLUE}; }} .flow .bx.out {{ background:{INK}; border-color:{INK}; }}
  .flow .bx h5 {{ margin:0 0 2px; font-size:{16 * scale:.0f}px; color:{INK}; font-family:{SANS}; font-weight:700; }}
  .flow .bx.out h5 {{ color:#F6F4EE; }} .flow .bx p {{ margin:0; font-size:14px; color:{MUTED}; line-height:1.35; }} .flow .bx.out p {{ color:#C8D2E2; }}
  .flow .ar {{ flex:none; width:34px; align-self:center; text-align:center; color:{GOLD}; font-weight:700; font-size:22px; }}
  .stepcount {{ text-align:right; color:{MUTED}; font-size:14px; font-weight:600; letter-spacing:.08em; text-transform:uppercase; }}
  div[data-testid="stTabs"] button p {{ font-size:{16 * scale:.0f}px; font-weight:600; }}
  [data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:10px; }}
  .st-key-arch [data-testid="stPageLink"] a {{ background:{CARD}; border:1.5px solid #9FB3C8; border-radius:12px; padding:12px 14px; min-height:64px; }}
  .st-key-arch [data-testid="stPageLink"] a:hover {{ border-color:{GOLD}; background:#FFFDF6; }}
  .st-key-arch [data-testid="stPageLink"] p {{ font-weight:700; color:{INK}; font-size:15px; }}
  .st-key-archout [data-testid="stPageLink"] a, .st-key-archout2 [data-testid="stPageLink"] a {{ background:{INK}; border-color:{INK}; }}
  .st-key-archout [data-testid="stPageLink"] p, .st-key-archout2 [data-testid="stPageLink"] p {{ color:#F6F4EE; }}
  .tbl {{ width:100%; border-collapse:collapse; margin:4px 0 8px; }}
  .tbl th {{ text-align:left; font-size:{14 * scale:.0f}px; color:{INK}; font-weight:700; padding:10px 10px; border-bottom:2px solid {INK}; letter-spacing:.02em; }}
  .tbl td {{ font-size:{15 * scale:.0f}px; color:{BODY}; padding:10px 10px; border-bottom:1px solid {LINE}; vertical-align:top; }}
  .tbl td.r, .tbl th.r {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .tbl tr.sel td {{ background:rgba(138,97,16,.09); }}
  .tbl td b {{ color:{INK}; }}
  button[kind="primary"] p, button[kind="primary"] span {{ color:#FBFAF6 !important; font-weight:700; }}
  button[kind="primary"] {{ background:{INK} !important; border-color:{INK} !important; }}
  .st-key-arch [data-testid="stPageLink"] a {{ width:100%; }}
  .st-key-arch [data-testid="stPageLink"] p {{ white-space:normal !important; line-height:1.3; }}
  .hero {{ background:{INK}; border-radius:16px; padding:34px 38px 0; overflow:hidden; position:relative; }}
  .hero .eyebrow {{ color:{GOLD_LIGHT}; }}
  .hero h1 {{ color:#F6F4EE !important; margin:4px 0 10px; font-size:{56 * scale:.0f}px !important; }}
  .hero p {{ color:#C8D2E2; font-size:{20 * scale:.0f}px; line-height:1.5; max-width:980px; margin:0; }}
  .hero svg {{ display:block; margin-top:10px; }}
  .hero .vline {{ stroke-dasharray:4200; stroke-dashoffset:4200; animation:draw 3.2s ease-out forwards; }}
  @keyframes draw {{ to {{ stroke-dashoffset:0; }} }}
</style>""")


# ---------------------------------------------------------------- building blocks
def esc(x):
    return html.escape(str(x))


def kpi(col, label, value, sub="", cls=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v {cls}">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def card(col, title, body, tag=None, dark=False):
    t = f'<div class="tag">{tag}</div>' if tag else ""
    col.markdown(f'<div class="card{" dark" if dark else ""}">{t}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def chip(text, kind="muted"):
    return f'<span class="chip {kind}">{text}</span>'


def light(kind):
    return f'<span class="light {kind}"></span>'


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def steps(items):
    st.markdown("".join(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div></div>' for i, t in enumerate(items, 1)),
                unsafe_allow_html=True)


def flow(boxes):
    """boxes = [(title, sub, kind)], kind in '', 'fab', 'out'."""
    parts = []
    for i, (t, s, k) in enumerate(boxes):
        if i:
            parts.append('<div class="ar">→</div>')
        parts.append(f'<div class="bx {k}"><h5>{t}</h5><p>{s}</p></div>')
    st.markdown(f'<div class="flow">{"".join(parts)}</div>', unsafe_allow_html=True)


def honesty():
    st.markdown('<div class="honesty">' + chip("Historical snapshot to 10 Nov 2026", "muted") + chip("Prices unverified by the vendor", "warn")
                + chip("Stream is a simulated replay", "info") + chip("Not investment advice", "muted") + "</div>", unsafe_allow_html=True)


def shade(fig, split):
    for part, row in split.iterrows():
        fig.add_vrect(x0=row.first_target, x1=row.last_target, fillcolor=PART_FILL[part], line_width=0,
                      annotation_text=part.upper(), annotation_position="top left", annotation_font=dict(size=12, color=MUTED))


def graph(dot_body: str):
    st.graphviz_chart(f"""digraph {{ rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
      node [shape=box style="rounded,filled" fillcolor="{CARD}" color="#9FB3C8" fontcolor="{INK}" fontname="Helvetica" fontsize=12];
      edge [color="{GOLD}" fontcolor="{MUTED}" fontname="Helvetica" fontsize=10];
      {dot_body} }}""", width="stretch")


def table(headers, rows, right=(), sel=None):
    """Static HTML table in the deck style. right = indexes of numeric columns; sel = index of a highlighted row."""
    th = "".join(f'<th class="{"r" if i in right else ""}">{h}</th>' for i, h in enumerate(headers))
    body = "".join(f'<tr class="{"sel" if j == sel else ""}">' + "".join(f'<td class="{"r" if i in right else ""}">{c}</td>'
                   for i, c in enumerate(r)) + "</tr>" for j, r in enumerate(rows))
    st.markdown(f'<table class="tbl"><tr>{th}</tr>{body}</table>', unsafe_allow_html=True)
