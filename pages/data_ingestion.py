import json

import pandas as pd
import streamlit as st

from components.layout import end, start
from components.theme import chip, flow, kpi, steps, table

ctx = start("data")
m = ctx.manifest
k = st.columns(4)
kpi(k[0], "Source file", "JSE.xlsx", f"sheet {m['sheet']} · {m['ticker']}")
kpi(k[1], "Full extract", f"{m['complete_rows']:,}", f"sessions, {m['complete_start']} → {m['complete_end']}")
kpi(k[2], "Project window", f"{m['project_rows']:,}", f"sessions, {m['project_start']} → {m['project_end']}", "gold")
kpi(k[3], "Snapshot id", m["source_snapshot_id"][4:], "first 16 hex digits of the file’s SHA-256")
st.markdown("### Ingestion in four steps")
flow([("1 · Collect", "values read without running Bloomberg formulas", ""), ("2 · Version", "SHA-256 → snapshot id and folder", ""),
      ("3 · Land", "private Blob container, Entra ID upload, logged", ""), ("4 · Ingest", "pipeline pl_afrisk_batch → Lakehouse bronze", "fab"),
      ("Ready", "silver and gold Delta tables", "out")])
a, b = st.columns(2, gap="large")
with a:
    steps(["<b>Collect.</b> A script reads the saved numeric values of the TOP 40 sheet (close, open, high, low, volume), sorts by date "
           "and writes a CSV plus a JSON manifest recording the hash, the cell mapping and each transformation.",
           "<b>Version.</b> The workbook’s SHA-256 gives the snapshot id. Every row carries it, and it names the folder in Blob Storage, "
           "so a result can always be traced back to the exact file."])
with b:
    steps(["<b>Land.</b> Files are uploaded with a personal Entra ID account into the private container market-history. Storage keys "
           "are disabled and every read or write is logged.",
           "<b>Ingest.</b> The Fabric pipeline copies the snapshot to the Lakehouse bronze area through an organisational-account "
           "connection, then runs the preparation notebook."])

T = st.tabs(["Quality rules", "Data contract", "Raw sample", "Manifest"])
with T[0]:
    q = ctx.quality
    badge = {"pass": chip("Pass", "good"), "flag": chip("Flag", "warn"), "fail": chip("Fail", "bad"), "label": chip("Label", "info")}
    table(["Status", "Check", "Rule", "Rows", "Disposition"],
          [(badge[r.status], f"<b>{r.check}</b>", r.rule, f"{r.rows_affected:,}", r.disposition) for r in q.itertuples()], right=(3,))
    st.caption(f"{int((q.status == 'pass').sum())} rules pass with zero rows affected; the unverified currency, unit and adjustment "
               "are carried as labels, never guessed. Both vendor anomalies of the full extract fall before 2020.")
with T[1]:
    st.dataframe(pd.DataFrame([
        ("instrument_id", "string", "FSR.XJSE", "Exchange-qualified identifier"),
        ("session_date", "date", "2020-01-02", "Observed JSE session"),
        ("close · open · high · low", "double", "6325.0", "Vendor quotation unit, unverified"),
        ("volume", "double", "3508816", "Shares traded"),
        ("currency · price_unit · adjustment_status", "string", "UNVERIFIED", "Kept visible until confirmed"),
        ("validation_status", "string", "valid / excluded", "Result of the quality rules"),
        ("source_snapshot_id · source_sheet · source_row", "string · int", "jse_63a8… · TOP 40 · 5003", "Lineage to the Excel cell"),
    ], columns=["Column", "Type", "Example", "Meaning"]), hide_index=True, width="stretch")
with T[2]:
    st.dataframe(ctx.raw.head(15), hide_index=True, width="stretch")
with T[3]:
    st.code(json.dumps(m, indent=2), language="json")
end("data")
