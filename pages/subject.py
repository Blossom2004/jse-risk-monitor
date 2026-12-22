import streamlit as st

from components.layout import end, start
from components.theme import card, chip, kpi, note
from model import annualised_vol_pct

ctx = start("subject")
a, b = st.columns([3, 2], gap="large")
with a:
    st.markdown("### Context")
    st.markdown("FirstRand Limited is one of South Africa’s largest banking groups and a member of the Johannesburg Stock Exchange "
                "Top 40 index. A risk analyst who follows it needs two figures every evening: how risky the stock has been, and how "
                "risky the next session is likely to be. The only material we had was a vendor spreadsheet export: no lineage, no "
                "access control, no validation.")
    st.markdown("### Problem statement")
    st.markdown('<div class="note" style="font-family:\'EB Garamond\',Georgia,serif;font-size:24px;font-style:italic;line-height:1.35">'
                "Can a cloud platform turn a raw market-data export into a traceable, secured and monitored forecast of tomorrow’s "
                "risk, delivered both in batch and as a continuous stream?</div>", unsafe_allow_html=True)
    st.markdown("### Scope")
    st.markdown("One instrument (FSR.XJSE), one frozen snapshot ending on 10 November 2026. Currency, unit and adjustments were not "
                "confirmed by the vendor and stay labelled as unverified. The stream replays history; it is not a live feed.")
with b:
    st.markdown("### Objectives")
    done = [
        ("Land the export in Azure as a versioned, auditable snapshot", "Data"),
        ("Validate the data and build volatility features in Spark", "Analysis · Processing"),
        ("Compare four variance models and register the best one", "Machine learning"),
        ("Replay the history as a monitored real-time stream", "Processing · Monitoring"),
        ("Deliver results in Power BI and an inference application", "Dashboard · Inference"),
        ("Secure, govern and cost-control the whole chain", "Services · Monitoring"),
    ]
    for t, where in done:
        st.markdown(f'<div class="card" style="margin-bottom:10px;padding:12px 16px">{chip("Done", "good")} '
                    f'<span style="font-weight:600;color:#14213D;margin-left:8px">{t}</span>'
                    f'<div style="color:#5F6B7C;font-size:14px;margin-top:4px">see {where}</div></div>', unsafe_allow_html=True)
k = st.columns(3)
kpi(k[0], "Instrument", "FSR.XJSE", "FirstRand Ltd · JSE Top 40")
kpi(k[1], "Realised volatility, last 22 sessions", f"{ctx.prices.historical_vol_ann_pct.iloc[-1]:.1f} %", "annualised, to 10 Nov 2026")
kpi(k[2], "Next-session forecast", f"{annualised_vol_pct(ctx.res.next_session['har_ols']):.2f} %", "registered HAR model", "gold")
end("subject")
