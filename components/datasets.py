"""Data loading, P1 quality checks and descriptive statistics (same rules as the Fabric notebooks)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data"
PRICES_FILE = ROOT / "firstrand_daily_projet.csv"
INSTRUMENT_ID = "FSR.XJSE"
SNAPSHOT_ID = "jse_63a8ed985a5a978a"


def load_raw() -> pd.DataFrame:
    return pd.read_csv(PRICES_FILE, encoding="utf-8-sig", parse_dates=["session_date"])


def load_anomalies() -> pd.DataFrame:
    return pd.read_csv(ROOT / "anomalies_source.csv", encoding="utf-8-sig", parse_dates=["session_date"],
                       dtype={"original_value": str}, keep_default_na=False)


def load_sessions() -> pd.DataFrame:
    return pd.read_csv(ROOT / "seances_observees.csv", encoding="utf-8-sig", parse_dates=["session_date"])


def load_manifest() -> dict:
    return json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))


def load_instrument() -> pd.DataFrame:
    return pd.read_csv(ROOT / "instrument_master.csv", encoding="utf-8-sig")


def quality_checks(raw: pd.DataFrame, anomalies: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """The P1 checks of 01_prepare_data: issues are recorded, never silently corrected."""
    lo, hi = raw.session_date.min(), raw.session_date.max()
    ohlc_bad = ((raw.high < raw[["open", "close", "low"]].max(axis=1)) |
                (raw.low > raw[["open", "close", "high"]].min(axis=1)))
    in_scope = anomalies[(anomalies.session_date >= lo) & (anomalies.session_date <= hi)]
    observed = set(sessions.session_date)
    rows = [
        ("DUPLICATE_SESSION", "Two rows for the same session date", int(raw.session_date.duplicated(keep=False).sum()),
         "error", "Excluded: contradictory duplicates are not resolved arbitrarily"),
        ("INVALID_CLOSE", "Close missing, zero or negative", int((raw.close.isna() | (raw.close <= 0)).sum()),
         "error", "Excluded from returns"),
        ("INVALID_VOLUME", "Volume missing or negative", int((raw.volume.isna() | (raw.volume < 0)).sum()),
         "warning", "Kept, volume shown as missing"),
        ("OHLC_BOUNDS", "High/low do not bound open/close", int(ohlc_bad.sum()), "warning", "Kept unchanged, flagged"),
        ("CALENDAR", "Date absent from the observed JSE session calendar", int((~raw.session_date.isin(observed)).sum()),
         "warning", "Kept, labelled not_in_observed_calendar"),
        ("SOURCE_ANOMALY", f"Vendor anomalies in the full 2000–2026 extract ({len(anomalies)} found)", len(in_scope),
         "info", "Both fall before 2020: outside the project window"),
        ("CURRENCY_UNVERIFIED", "Currency not confirmed by the data vendor", int((raw.currency == "UNVERIFIED").sum()),
         "info", "Kept; shown as a warning label in every report"),
        ("PRICE_UNIT_UNVERIFIED", "Quotation unit not confirmed (cents vs rand)", int((raw.price_unit == "UNVERIFIED_VENDOR_UNIT").sum()),
         "info", "Returns are scale-free, so the model is unaffected"),
        ("ADJUSTMENT_UNVERIFIED", "Dividend/split adjustment not confirmed", int((raw.adjustment_status == "UNVERIFIED").sum()),
         "info", "Kept; documented as a limit"),
    ]
    out = pd.DataFrame(rows, columns=["check", "rule", "rows_affected", "severity", "disposition"])
    out["status"] = np.where(out.rows_affected == 0, "pass",
                             np.where(out.severity == "info", "label", np.where(out.severity == "error", "fail", "flag")))
    return out


def yearly_summary(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices.copy()
    p["year"] = p.session_date.dt.year
    rows = []
    for y, g in p.groupby("year"):
        r = g.log_return.dropna()
        peak = g.close.cummax()
        rows.append({"year": y, "sessions": len(g), "first close": g.close.iloc[0], "last close": g.close.iloc[-1],
                     "min close": g.close.min(), "max close": g.close.max(),
                     "return %": 100 * (g.close.iloc[-1] / g.close.iloc[0] - 1),
                     "volatility % (ann.)": 100 * r.std() * np.sqrt(252),
                     "max drawdown %": 100 * (g.close / peak - 1).min(),
                     "avg volume (M)": g.volume.mean() / 1e6})
    return pd.DataFrame(rows)


def replay_events(raw: pd.DataFrame) -> list:
    """The rows the P3 producer re-emits (firstrand_replay.csv = close + volume of every session)."""
    cols = ["instrument_id", "session_date", "close", "volume", "currency", "price_unit", "source_snapshot_id"]
    return raw[cols].assign(session_date=raw.session_date.dt.strftime("%Y-%m-%d")).to_dict("records")
