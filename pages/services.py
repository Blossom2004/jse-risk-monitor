from pathlib import Path

import streamlit as st

from components.layout import end, start
from components.theme import chip, kpi, table
from services import SERVICES

ROOT = Path(__file__).resolve().parents[1]
ctx = start("services")
f = ctx.facts
k = st.columns(4)
kpi(k[0], "Cloud services", f"{len(SERVICES)}", f"{sum(s[0] == 'Azure' for s in SERVICES)} Azure · {sum(s[0] == 'Fabric' for s in SERVICES)} Fabric")
kpi(k[1], "Policies compliant", f"{f['policies_compliant']} / {f['policies_total']}", "G1–G5 on the project resources", "good")
kpi(k[2], "Secrets in code", "0", "Key Vault only; gitleaks on every commit", "good")
kpi(k[3], "Project cost", f"{f['project_cost_usd']:.2f} USD", f"budget {f['budget_usd_month']} USD a month with alerts", "good")

a, b = st.columns([1, 2])
plat = a.pills("Platform", ["Azure", "Fabric"], selection_mode="multi", default=["Azure", "Fabric"], key="svc_plat")
layers = sorted({s[3] for s in SERVICES})
lay = b.pills("Layer", layers, selection_mode="multi", key="svc_layer")
shown = [s for s in SERVICES if s[0] in (plat or []) and (not lay or s[3] in lay)]
cols = st.columns(4)
for i, (p_, name, res_, layer, role) in enumerate(shown):
    cols[i % 4].markdown(f'<div class="card" style="margin-bottom:14px"><div class="tag">{p_} · {layer}</div><h4>{name}</h4>'
                         f'<p style="font-size:14px;color:#5F6B7C;margin-bottom:6px">{res_}</p><p>{role}</p></div>', unsafe_allow_html=True)
if not shown:
    st.info("No service matches these filters.")

st.markdown("### Security controls, tested in practice")
ev = [("E1", "Signed-in, authorised access", "Upload with an Entra account succeeds", "10_E1_authorized_upload_entra.jpg"),
      ("E2", "Control plane separate from data plane", "An Owner without a data role cannot list the container", None),
      ("E3", "Anonymous access refused", "HTTP 409 PublicAccessNotPermitted", "11_E3_anonymous_access_409_PublicAccessNotPermitted.jpg"),
      ("E4", "Policy prevents drift", "Public storage account refused: RequestDisallowedByPolicy", "16_E4_policy_deny_public_storage.jpg"),
      ("E5", "Least privilege in the portal", "A data role alone does not open the storage account", "12_E5_least_privilege_portal_no_access.jpg"),
      ("E6", "Untagged resource denied", "A resource without the project tag is refused", "23_E6_policy_deny_untagged_alert_rule.jpg")]
table(["Evidence", "Control", "Result"], [(chip(e, "good"), f"<b>{c}</b>", r) for e, c, r, _ in ev])
sel = st.segmented_control("Show the screenshot", [e for e, *_ in ev], default="E3", key="sec_shot")
if sel:
    e = next(x for x in ev if x[0] == sel)
    if e[3]:
        st.image(str(ROOT / "assets" / "evidence" / e[3]), caption=f"{e[0]} · {e[1]}: {e[2]}", width=900)
    else:
        st.info(f"{e[0]} was recorded as a portal message during the test; no screenshot is kept for it.")
st.caption("Identity: one personal Entra ID account per member, MFA, no shared accounts. Data roles sit at the narrowest scope "
           "(container, vault). Network isolation was left out on purpose: private endpoints would add cost beyond a school project.")
end("services")
