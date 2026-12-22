"""AFRISK P2 - FirstRand next-session variance: data prep + the 4 models.

Same rules as the Fabric notebooks (01_prepare_data_fabric, 02_train_model, 03_score_publish):
- squared daily log returns, HAR features over complete windows only (never imputed);
- chronological train / validation / test split, no shuffling;
- positive variance floor from TRAINING targets only, applied to every model;
- MSE and QLIKE, model selected on validation QLIKE, test reported only.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

FEATURES = ["q_daily", "q_weekly", "q_monthly"]
MODELS = ["baseline_q_monthly", "har_ols", "ewma_rm", "gbr"]
MODEL_LABELS = {
    "baseline_q_monthly": "Baseline (22-day average)",
    "har_ols": "HAR (linear regression)",
    "ewma_rm": "EWMA RiskMetrics",
    "gbr": "Gradient boosting",
}
TRADING_DAYS = 252
VOL_WINDOW = 22


def annualised_vol_pct(variance):
    """Daily variance -> annualised volatility in %: 100 * sqrt(252 * h)."""
    return 100 * np.sqrt(TRADING_DAYS * np.asarray(variance, dtype=float))


def load_prices(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["session_date"])
    df = df[df.close.notna() & (df.close > 0)].drop_duplicates("session_date", keep=False)
    df = df.sort_values("session_date").reset_index(drop=True)
    df["log_return"] = np.log(df.close / df.close.shift(1))
    df["historical_vol_ann_pct"] = 100 * df.log_return.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std() * np.sqrt(TRADING_DAYS)
    return df


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    q = prices.log_return ** 2
    feat = pd.DataFrame({
        "feature_date": prices.session_date,
        "target_date": prices.session_date.shift(-1),
        "q_daily": q,
        "q_weekly": q.rolling(5, min_periods=5).mean(),
        "q_monthly": q.rolling(22, min_periods=22).mean(),
        "target": q.shift(-1),
    })
    return feat.dropna(subset=["q_monthly"]).reset_index(drop=True)


def ewma_forecast(q_daily: np.ndarray, first_value: float, lam: float) -> np.ndarray:
    h = np.empty(len(q_daily))
    h[0] = first_value
    for t in range(1, len(q_daily)):
        h[t] = lam * h[t - 1] + (1 - lam) * q_daily[t]
    return h


def mse(h, y):
    return float(np.mean((np.asarray(y) - np.asarray(h)) ** 2))


def qlike(h, y):
    h = np.asarray(h, dtype=float)
    return float(np.mean(np.log(h) + np.asarray(y) / h))


@dataclass
class Settings:
    train_frac: float = 0.70
    val_frac: float = 0.15
    ewma_lambda: float = 0.94
    floor_quantile: float = 0.01
    gbr_estimators: int = 200
    gbr_depth: int = 2
    gbr_learning_rate: float = 0.03
    seed: int = 0


@dataclass
class Result:
    settings: Settings
    predictions: pd.DataFrame          # one row per feature_date, all 4 forecasts (floored)
    metrics: pd.DataFrame              # model x partition x metric
    split: pd.DataFrame                # partition counts and dates
    floor: float
    har_coefficients: dict
    selected: str
    next_session: dict = field(default_factory=dict)
    gbr_model: object = None


def run(feat: pd.DataFrame, s: Settings) -> Result:
    feat = feat.copy()
    feat["ewma_rm"] = ewma_forecast(feat.q_daily.to_numpy(float), float(feat.q_monthly.iloc[0]), s.ewma_lambda)

    eligible = feat[feat.target.notna()].reset_index(drop=True)
    n = len(eligible)
    i_train, i_val = int(n * s.train_frac), int(n * (s.train_frac + s.val_frac))
    eligible["partition"] = "test"
    eligible.loc[: i_train - 1, "partition"] = "train"
    eligible.loc[i_train: i_val - 1, "partition"] = "validation"
    train = eligible[eligible.partition == "train"]

    floor = float(train.loc[train.target > 0, "target"].quantile(s.floor_quantile))
    har = LinearRegression().fit(train[FEATURES], train.target)
    gbr = GradientBoostingRegressor(n_estimators=s.gbr_estimators, max_depth=s.gbr_depth,
                                    learning_rate=s.gbr_learning_rate, subsample=0.8,
                                    random_state=s.seed).fit(train[FEATURES], train.target)

    def forecasts(part):
        raw = {
            "baseline_q_monthly": part.q_monthly.to_numpy(float),
            "har_ols": har.predict(part[FEATURES]),
            "ewma_rm": part.ewma_rm.to_numpy(float),
            "gbr": gbr.predict(part[FEATURES]),
        }
        return {k: np.maximum(v, floor) for k, v in raw.items()}

    pred = feat[["feature_date", "target_date", "target", *FEATURES]].rename(columns={"target": "observed"}).copy()
    for k, v in forecasts(feat).items():
        pred[k] = v
    part_map = dict(zip(eligible.feature_date, eligible.partition))
    pred["partition"] = pred.feature_date.map(part_map).fillna("next_session")

    rows = []
    for part_name in ["train", "validation", "test"]:
        part = pred[pred.partition == part_name]
        for k in MODELS:
            rows.append({"model": k, "partition": part_name, "MSE": mse(part[k], part.observed),
                         "QLIKE": qlike(part[k], part.observed), "n": len(part)})
    metrics = pd.DataFrame(rows)
    val = metrics[metrics.partition == "validation"]
    selected = val.loc[val.QLIKE.idxmin(), "model"]

    split = (pred[pred.partition != "next_session"].groupby("partition")
             .agg(rows=("feature_date", "size"), first_target=("target_date", "min"), last_target=("target_date", "max"))
             .reindex(["train", "validation", "test"]))

    last = pred.iloc[-1]
    next_session = {"feature_date": last.feature_date, **{k: float(last[k]) for k in MODELS}}
    coefs = {"intercept": float(har.intercept_), **{f: float(c) for f, c in zip(FEATURES, har.coef_)}}
    return Result(s, pred, metrics, split, floor, coefs, selected, next_session, gbr)


# ---------------------------------------------------------------- evaluation extras
from math import erf, sqrt, log


def _norm_sf(z: float) -> float:
    return 0.5 * (1 - erf(z / sqrt(2)))


def qlike_losses(h, y):
    h = np.asarray(h, dtype=float)
    return np.log(h) + np.asarray(y, dtype=float) / h


def diebold_mariano(loss_a, loss_b, lag: int = 5) -> dict:
    """DM test of equal predictive accuracy. d = loss_a - loss_b; negative mean => A better.
    Newey-West variance with `lag` lags; two-sided normal p-value."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(var / n)
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat), "p_value": float(2 * _norm_sf(abs(stat)))}


def mincer_zarnowitz(h, y) -> dict:
    """Regress realised y on forecast h: y = a + b*h. A well-calibrated forecast has a = 0, b = 1."""
    h = np.asarray(h, dtype=float); y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(h), h])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    cov = xtx_inv @ (X.T * resid ** 2) @ X @ xtx_inv          # White (HC0) robust covariance
    se = np.sqrt(np.diag(cov))
    r2 = 1 - resid.var() / y.var()
    return {"a": float(beta[0]), "b": float(beta[1]), "se_b": float(se[1]),
            "t_b_eq_1": float((beta[1] - 1) / se[1]), "r2": float(r2)}


def kupiec_pof(breaches: int, n: int, p: float) -> dict:
    """Kupiec proportion-of-failures test for a VaR at coverage p."""
    x = breaches
    phat = x / n
    ll0 = (n - x) * log(1 - p) + (x * log(p) if x else 0.0)
    ll1 = ((n - x) * log(1 - phat) if x < n else 0.0) + (x * log(phat) if x else 0.0)
    lr = -2 * (ll0 - ll1)
    p_value = 2 * _norm_sf(sqrt(max(lr, 0.0)))               # chi2(1) tail via normal
    return {"breaches": x, "expected": n * p, "lr": float(lr), "p_value": float(p_value)}


Z = {0.95: 1.6448536269514722, 0.99: 2.3263478740408408}


def var_backtest(pred: pd.DataFrame, prices: pd.DataFrame, model: str, level: float, partition: str = "test"):
    """1-day parametric VaR (normal, zero mean) from a variance forecast, checked against the next return."""
    ret = dict(zip(prices.session_date, prices.log_return))
    part = pred[pred.partition == partition].copy()
    part["next_return"] = part.target_date.map(ret)
    part["var"] = -Z[level] * np.sqrt(part[model])
    part["breach"] = part.next_return < part["var"]
    return part, kupiec_pof(int(part.breach.sum()), len(part), 1 - level)


# ---------------------------------------------------------------- deep-dive analyses
def acf(x, nlags: int = 30) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)] - np.nanmean(x)
    denom = x @ x
    return np.array([1.0] + [(x[k:] @ x[:-k]) / denom for k in range(1, nlags + 1)])


def walk_forward_har(res: "Result", refit_every: int = 21) -> pd.DataFrame:
    """Re-estimate HAR on an expanding window during validation+test, refitting every `refit_every` sessions.
    At each refit only rows whose target is already known (target_date <= feature_date) are used: no look-ahead."""
    pred = res.predictions
    eligible = pred[pred.partition.isin(["train", "validation", "test"])].reset_index(drop=True)
    feats = build_features_from_pred(pred)
    out = []
    start = int((eligible.partition == "train").sum())
    for i0 in range(start, len(eligible), refit_every):
        block = eligible.iloc[i0:i0 + refit_every]
        cutoff = block.feature_date.iloc[0]
        hist = feats[(feats.target_date <= cutoff) & feats.target.notna()]
        model = LinearRegression().fit(hist[FEATURES], hist.target)
        x = feats.set_index("feature_date").loc[block.feature_date, FEATURES]
        h = np.maximum(model.predict(x), res.floor)
        out.append(pd.DataFrame({"feature_date": block.feature_date.values, "target_date": block.target_date.values,
                                 "partition": block.partition.values, "observed": block.observed.values,
                                 "har_static": block.har_ols.values, "har_walk_forward": h,
                                 "b_weekly": model.coef_[1]}))
    return pd.concat(out, ignore_index=True)


def build_features_from_pred(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.rename(columns={"observed": "target"})[["feature_date", "target_date", "target", *FEATURES]] \
        if set(FEATURES) <= set(pred.columns) else None


def gbr_grid(feat: pd.DataFrame, s: "Settings", depths=(1, 2, 3, 4), trees=(100, 200, 400)) -> pd.DataFrame:
    """Hyper-parameter sensitivity of gradient boosting, scored on VALIDATION QLIKE (never on test)."""
    rows = []
    for d in depths:
        for t in trees:
            r = run(feat, Settings(s.train_frac, s.val_frac, s.ewma_lambda, s.floor_quantile, t, d, s.gbr_learning_rate))
            m = r.metrics.set_index(["model", "partition"])
            rows.append({"max_depth": d, "trees": t,
                         "train_QLIKE": m.loc[("gbr", "train"), "QLIKE"],
                         "validation_QLIKE": m.loc[("gbr", "validation"), "QLIKE"]})
    return pd.DataFrame(rows)


def standardized_returns(res: "Result", prices: pd.DataFrame, model: str = "har_ols", partition: str = "test"):
    ret = dict(zip(prices.session_date, prices.log_return))
    part = res.predictions[res.predictions.partition == partition]
    z = part.target_date.map(ret).to_numpy(float) / np.sqrt(part[model].to_numpy(float))
    return z[~np.isnan(z)]
