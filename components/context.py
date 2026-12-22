"""Cached data and model results shared by every page (same code and numbers as the Fabric notebooks)."""
import json
from pathlib import Path
from types import SimpleNamespace

import streamlit as st

from components import datasets as D
from model import Settings, build_features, gbr_grid, load_prices, run, walk_forward_har

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = (0.70, 0.15, 0.94, 0.01, 200, 2, 0.03)


@st.cache_data(show_spinner=False)
def _data():
    raw = D.load_raw()
    prices = load_prices(str(D.PRICES_FILE))
    anomalies, sessions = D.load_anomalies(), D.load_sessions()
    return dict(raw=raw, prices=prices, feat=build_features(prices), anomalies=anomalies, sessions=sessions,
                manifest=D.load_manifest(), instrument=D.load_instrument(),
                quality=D.quality_checks(raw, anomalies, sessions), yearly=D.yearly_summary(prices), replay=D.replay_events(raw),
                facts=json.loads((ROOT / "data" / "observed_facts.json").read_text(encoding="utf-8")),
                evidence=json.loads((ROOT / "data" / "evidence.json").read_text(encoding="utf-8")))


@st.cache_resource(show_spinner=False)
def _result(cfg):
    return run(_data()["feat"], Settings(*cfg))


@st.cache_data(show_spinner=False)
def grid(cfg):
    return gbr_grid(_data()["feat"], Settings(*cfg))


@st.cache_data(show_spinner=False)
def walk(cfg):
    return walk_forward_har(_result(cfg), 21)


def get():
    cfg = st.session_state.get("cfg", OFFICIAL)
    d = _data()
    res = _result(cfg)
    return SimpleNamespace(**d, res=res, pred=res.predictions, metrics=res.metrics, cfg=cfg, official=cfg == OFFICIAL)


@st.cache_data(show_spinner="Training the extra models…")
def extra_models(cfg):
    """SVM and small neural network on the exact same protocol (inputs, split, floor). Hyper-parameters chosen on validation QLIKE."""
    import numpy as np
    import pandas as pd
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR

    from model import FEATURES, mse, qlike
    res = _result(cfg)
    pr = res.predictions
    tr, va, te = (pr[pr.partition == k] for k in ("train", "validation", "test"))
    scale = 1e4  # variances are ~1e-4: rescale for numerical stability, then scale back
    cands = {"SVM (SVR, RBF kernel)": [(f"C = {c}", make_pipeline(StandardScaler(), SVR(C=c, epsilon=0.01))) for c in (0.1, 1, 10)],
             "Neural network (MLP 16-8)": [(f"alpha = {a}", make_pipeline(StandardScaler(), MLPRegressor(
                 hidden_layer_sizes=(16, 8), alpha=a, max_iter=2000, early_stopping=True, random_state=0))) for a in (1e-3, 1e-1)]}
    rows = []
    for name, grid in cands.items():
        best = None
        for setting, m in grid:
            m.fit(tr[FEATURES] * scale, tr.observed * scale)
            hv = np.maximum(m.predict(va[FEATURES] * scale) / scale, res.floor)
            if best is None or qlike(hv, va.observed) < best[0]:
                ht = np.maximum(m.predict(te[FEATURES] * scale) / scale, res.floor)
                best = (qlike(hv, va.observed), setting, mse(hv, va.observed), qlike(ht, te.observed), mse(ht, te.observed))
        rows.append({"model": name, "setting (chosen on validation)": best[1], "val_MSE": best[2], "val_QLIKE": best[0],
                     "test_MSE": best[4], "test_QLIKE": best[3]})
    return pd.DataFrame(rows)
