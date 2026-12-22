from pathlib import Path

import streamlit as st

from components.layout import end, start
from components.theme import card, chip, flow, table

ROOT = Path(__file__).resolve().parents[1]
ctx = start("mlops")
f = ctx.facts
flow([("Commit", "pre-commit: gitleaks, private keys", ""), ("CI", "lint · secret scan · tests · app starts", ""),
      ("Train + track", f"MLflow: 1 parent, {f['mlflow_child_runs']} child runs", "fab"), ("Select", "validation QLIKE", "fab"),
      ("Register", f"{f['registered_model']} v{f['registered_version']}", "fab"), ("Score", "gold tables", "fab"),
      ("Monitor", "drift · breaches → re-train", "out")])
st.markdown("")
a, b = st.columns([3, 2], gap="large")
with a:
    S = {"Implemented": "good", "Proven": "good", "In repository": "info", "Designed": "warn"}
    table(["Practice", "How", "Status"], [
        ("Experiment tracking", f"MLflow exp_fsr_variance: {f['mlflow_metrics']} metrics, {f['mlflow_params']} parameters", chip("Implemented", "good")),
        ("Model registry", f"{f['registered_model']} v{f['registered_version']}; reload reproduces predictions to 1e-12", chip("Implemented", "good")),
        ("Data versioning", "snapshot id from the file’s SHA-256", chip("Implemented", "good")),
        ("Reproducible pipeline", "one notebook rebuilds every table", chip("Proven", "good")),
        ("Idempotent publishing", "overwrite per model version", chip("Implemented", "good")),
        ("Secret hygiene", "Key Vault; gitleaks in pre-commit and CI", chip("Implemented", "good")),
        ("Infrastructure as code", "Bicep templates and scripts", chip("Implemented", "good")),
        ("Continuous integration", "GitHub Actions workflow and unit tests", chip("In repository", "info")),
        ("Continuous training", "walk-forward refit every 21 sessions", chip("Designed", "warn")),
        ("Model promotion", "v1 → v2 behind the CI and validation gate", chip("Designed", "warn"))])
with b:
    card(st, f"The workspace was lost on {f['workspace_lost']}",
         f"Access to the original Fabric workspace failed with HTTP 401. On {f['workspace_rebuilt']} the whole chain, from bronze files to the "
         f"registered model and the report, was rebuilt from code in a new workspace in a single run ({f['rebuild_tables']} tables). "
         "That incident is the strongest proof that the project is reproducible.", "Proof of reproducibility", dark=True)
    st.markdown("")
    st.image(str(ROOT / "assets" / "evidence" / "64_mlflow_run_tree.jpg"), caption="MLflow: one parent run, one child run per model")
T = st.tabs(["CI workflow", "Unit tests"])
with T[0]:
    st.code((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"), language="yaml")
with T[1]:
    src = (ROOT / "tests" / "test_model.py").read_text(encoding="utf-8")
    names = [l.split("def ")[1].split("(")[0] for l in src.splitlines() if l.startswith("def test_")]
    table(["Test", "What it guarantees"], [(f"<code>{n}</code>", n.replace("test_", "").replace("_", " ")) for n in names])
end("mlops")
