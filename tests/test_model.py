"""Unit tests run by CI: leakage rules, metrics and the official model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import (FEATURES, Settings, annualised_vol_pct, build_features, kupiec_pof, load_prices, mse,  # noqa: E402
                   qlike, run)

DATA = ROOT / "data" / "firstrand_daily_projet.csv"


@pytest.fixture(scope="module")
def prices():
    return load_prices(str(DATA))


@pytest.fixture(scope="module")
def official(prices):
    return run(build_features(prices), Settings())


def test_features_use_only_the_past(prices):
    feat = build_features(prices)
    q = prices.log_return ** 2
    i = 100
    row = feat[feat.feature_date == prices.session_date.iloc[i]].iloc[0]
    assert row.q_daily == pytest.approx(q.iloc[i])
    assert row.q_weekly == pytest.approx(q.iloc[i - 4:i + 1].mean())
    assert row.q_monthly == pytest.approx(q.iloc[i - 21:i + 1].mean())
    assert row.target == pytest.approx(q.iloc[i + 1])


def test_windows_are_complete(prices):
    feat = build_features(prices)
    assert feat[FEATURES].notna().all().all()
    assert len(feat) == len(prices) - 22


def test_split_is_chronological(official):
    s = official.split
    assert s.loc["train", "last_target"] < s.loc["validation", "first_target"]
    assert s.loc["validation", "last_target"] < s.loc["test", "first_target"]
    assert list(s["rows"]) == [1184, 254, 254]


def test_floor_comes_from_training_targets(official):
    p = official.predictions
    train = p[p.partition == "train"].observed
    assert official.floor == pytest.approx(train[train > 0].quantile(0.01))
    assert (p[["baseline_q_monthly", "har_ols", "ewma_rm", "gbr"]] >= official.floor).all().all()


def test_metrics_formulas():
    h, y = np.array([1.0, 2.0]), np.array([1.0, 4.0])
    assert mse(h, y) == pytest.approx(2.0)
    assert qlike(h, y) == pytest.approx(np.mean(np.log(h) + y / h))


def test_official_model(official):
    assert official.selected == "har_ols"
    assert annualised_vol_pct(official.next_session["har_ols"]) == pytest.approx(40.85, abs=0.05)
    val = official.metrics.set_index(["model", "partition"]).loc[("har_ols", "validation")]
    assert val.QLIKE == pytest.approx(-7.3224, abs=1e-3)


def test_kupiec_known_case():
    out = kupiec_pof(4, 254, 0.01)
    assert out["breaches"] == 4 and out["expected"] == pytest.approx(2.54)
    assert 0.3 < out["p_value"] < 0.5
