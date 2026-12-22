import streamlit as st

from components.layout import end, start
from components.theme import chip, flow, note, table

ctx = start("deployment")
f = ctx.facts
flow([("Git repository", "Bicep · notebooks · app · tests", ""), ("Azure", "resource group, storage, vault, logs, policy, budget", ""),
      ("Fabric pipeline", "copy + Spark notebooks", "fab"), ("Model registry", f"{f['registered_model']} v{f['registered_version']}", "fab"),
      ("Gold tables", "batch scoring, idempotent", "fab"), ("Report + app", "what the analyst uses", "out")])
st.markdown("")
table(["Component", "How it is deployed", "Where it runs", "Status"], [
    ("<b>Infrastructure</b>", "Bicep templates (main, core, governance, fabric-capacity, budget) deployed by numbered scripts 00–07; "
     "99_cleanup removes everything", "Azure, North Europe", chip("Deployed", "good")),
    ("<b>Data and processing</b>", "Pipeline pl_afrisk_batch copies the snapshot and runs the Spark notebooks, which overwrite silver and gold",
     "Fabric workspace, Lakehouse", chip("Deployed", "good")),
    ("<b>Model</b>", f"The selected MLflow run is registered as {f['registered_model']} v{f['registered_version']} and scored in batch into "
     "gold_predictions", "Fabric ML model registry", chip("Registered", "good")),
    ("<b>Report</b>", "Direct Lake semantic model on the gold tables; report shared read-only, without re-share or build rights",
     "Power BI in Fabric", chip("Shared", "good")),
    ("<b>Application</b>", "This Streamlit app, packaged with a Dockerfile and checked by CI; runs from the same snapshot and model code",
     "Laptop · container host", chip("Ready", "info")),
    ("<b>Scheduled re-training</b>", "Walk-forward refit evaluated; promotion v1 → v2 through the CI gate", "Fabric pipeline",
     chip("Designed", "warn")),
])
note("The model is deployed for <b>batch inference</b>: forecasts for every session, and the next one, are computed per run and stored in "
     "a gold table. A daily risk figure needs no permanently running endpoint, so nothing costs money between runs.")
st.markdown(f"**Proof of reproducibility.** Access to the original workspace was lost on {f['workspace_lost']}; on {f['workspace_rebuilt']} the "
            f"whole chain was redeployed from code in a new workspace in one run ({f['rebuild_tables']} tables).")
end("deployment")
