"""Statistical model of the monthly gas share of (gas + hard-coal) generation vs. the modelled SRMC gap.

Two questions, kept separate:

1. **Explanation** (full sample, in-sample): how many percentage points of gas share does a cheaper-gas month buy,
   once seasonality and slow structural change are controlled for? OLS with Newey-West (HAC) standard errors,
   because monthly residuals are autocorrelated.
2. **Forecast / nowcast** (out-of-sample): given this month's fuel and carbon prices (hence the SRMC gap, which is
   known once the month's prices are), does the gap improve on naive forecasts of the gas share? Expanding window,
   refitted every month on past data only; the tanh scale is re-selected inside every training window.

The SRMC gap enters as ``tanh(gap / s)``: switching saturates (in 2022 the gap reached -324 EUR/MWh, but the gas share
cannot fall below what must-run CHP and system needs keep online), so a linear term would be dominated by the crisis months.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

S_GRID = (10.0, 20.0, 30.0, 50.0, 100.0)   # EUR/MWh_e, candidate tanh scales


def hac_ols(X: np.ndarray, y: np.ndarray, lags: int = 3) -> dict:
    """OLS with Newey-West (Bartlett kernel) covariance. ``lags=0`` gives White (HC0) standard errors."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    xtx_inv = np.linalg.pinv(X.T @ X)
    xe = X * e[:, None]
    s = xe.T @ xe
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = xe[lag:].T @ xe[:-lag]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    return {"beta": beta, "se": np.sqrt(np.diag(cov)), "resid": e, "r2": 1.0 - e.var() / y.var(), "n": len(y)}


def _frame(gm: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({"share": 100.0 * gm["gas_share_gas_coal"].to_numpy(),
                      "gap": gm["srmc_gap_coal_minus_gas"].to_numpy(),
                      "month": np.asarray(gm.index.month), "year": np.asarray(gm.index.year)}, index=gm.index)
    if "fleet_switched_share" in gm:
        d["fleet"] = gm["fleet_switched_share"].to_numpy()
    for c in FUND_COLS:
        if c in gm:
            d[c] = gm[c].to_numpy()
    d["t"] = np.arange(len(d)) / 12.0
    d["share_lag"] = d["share"].shift(1)
    return d


FUND_COLS = ("heat_k", "vres_share_pct", "net_import_share_pct")


def design(d: pd.DataFrame, spec: str, s: float, driver: str = "tanh") -> tuple[np.ndarray, list[str]]:
    """Regressor matrix; ``<spec>_fund`` adds the fundamental controls in FUND_COLS
    (heat-demand proxy, wind+solar share of load, net-import share of load) to ``<spec>``."""
    if spec.endswith("_fund"):
        X, names = _design(d, spec[: -len("_fund")], s, driver)
        return np.column_stack([X] + [d[c].to_numpy() for c in FUND_COLS]), names + list(FUND_COLS)
    return _design(d, spec, s, driver)


def _design(d: pd.DataFrame, spec: str, s: float, driver: str = "tanh") -> tuple[np.ndarray, list[str]]:
    """Regressor matrix for a named specification (``spec`` in SPECS).

    ``driver="tanh"``: tanh(gap / s) of the base-plant SRMC gap. ``driver="fleet"``: the fleet switched share
    F in [0, 1] from :mod:`spreads.fleet_switch` (no scale; ``s`` is ignored). The coefficient keeps the name
    ``tanh_gap`` so downstream tables are unchanged; for the fleet driver it is pp of gas share per unit of F.
    """
    cols, names = [np.ones(len(d))], ["const"]
    if spec != "ar1":
        x = d["fleet"].to_numpy() if driver == "fleet" else np.tanh(d["gap"].to_numpy() / s)
        cols.append(x); names.append("tanh_gap")
    if spec in ("arx", "ar1"):
        cols.append(d["share_lag"].to_numpy()); names.append("share_lag")
    if spec in ("static_seasonal", "within_year"):
        for k in range(2, 13):
            cols.append((d["month"].to_numpy() == k).astype(float)); names.append(f"m{k}")
    if spec in ("static", "static_seasonal", "arx"):
        cols.append(d["t"].to_numpy()); names.append("trend")
    if spec == "within_year":
        for yv in sorted(d["year"].unique())[1:]:
            cols.append((d["year"].to_numpy() == yv).astype(float)); names.append(f"y{yv}")
    return np.column_stack(cols), names


SPECS = {
    "static": "gap + linear trend",
    "static_seasonal": "gap + month-of-year + trend",
    "within_year": "gap + month-of-year + year fixed effects (explanatory only)",
    "arx": "last month's share + gap + trend",
    "ar1": "last month's share only (no gap)",
    "static_fund": "gap + trend + heat, wind/solar and import controls",
    "static_seasonal_fund": "gap + month-of-year + trend + fundamentals",
    "within_year_fund": "gap + month-of-year + year FE + fundamentals (explanatory only)",
    "arx_fund": "last month's share + gap + trend + fundamentals",
    "ar1_fund": "last month's share + fundamentals (no gap)",
}


def best_scale(d: pd.DataFrame, spec: str, grid=S_GRID, driver: str = "tanh") -> float:
    """tanh scale with the highest in-sample R^2 on ``d`` (rows with NaNs dropped). 1.0 for the fleet driver."""
    if driver == "fleet":
        return 1.0
    best, best_r2 = grid[0], -np.inf
    for s in grid:
        X, _ = design(d, spec, s)
        ok = ~np.isnan(X).any(axis=1)
        r2 = hac_ols(X[ok], d["share"].to_numpy()[ok], 0)["r2"]
        if r2 > best_r2:
            best, best_r2 = s, r2
    return best


def explanatory_table(gm: pd.DataFrame, lags: int = 3, driver: str = "tanh") -> pd.DataFrame:
    """Full-sample fits. ``pp_per_eur_at_0`` = marginal effect d(share)/d(gap) at gap = 0 [pp per EUR/MWh];
    ``swing_pp_-20_+20`` = modelled share change when the gap moves from -20 to +20 EUR/MWh."""
    d = _frame(gm)
    rows = []
    for spec in ("static", "static_seasonal", "within_year", "arx"):
        s = best_scale(d, spec, driver=driver)
        X, names = design(d, spec, s, driver)
        ok = ~np.isnan(X).any(axis=1)
        f = hac_ols(X[ok], d["share"].to_numpy()[ok], lags)
        b, se = f["beta"][names.index("tanh_gap")], f["se"][names.index("tanh_gap")]
        rows.append({"spec": spec, "driver": driver, "description": SPECS[spec],
                     "tanh_scale_eur_mwh": s if driver == "tanh" else np.nan, "n": f["n"],
                     "coef_tanh_gap_pp": b, "hac_se": se, "t_stat": b / se, "r2": f["r2"],
                     "pp_per_eur_at_0": b / s if driver == "tanh" else np.nan,
                     "swing_pp_-20_+20": b * (np.tanh(20 / s) - np.tanh(-20 / s)) if driver == "tanh" else np.nan,
                     "coef_share_lag": f["beta"][names.index("share_lag")] if "share_lag" in names else np.nan})
    return pd.DataFrame(rows)


def explanatory_table_fund(gm: pd.DataFrame, lags: int = 3, driver: str = "fleet") -> pd.DataFrame:
    """Does the price driver survive heat / renewables / import controls? Full-sample HAC fits with and without them."""
    d = _frame(gm)
    rows = []
    for spec in ("static", "static_fund", "within_year", "within_year_fund", "arx", "arx_fund", "ar1_fund"):
        s = best_scale(d, spec, driver=driver)
        X, names = design(d, spec, s, driver)
        ok = ~np.isnan(X).any(axis=1)
        f = hac_ols(X[ok], d["share"].to_numpy()[ok], lags)
        row = {"spec": spec, "driver": driver, "description": SPECS[spec], "n": f["n"], "r2": f["r2"]}
        for c in ("tanh_gap",) + FUND_COLS + ("share_lag",):
            if c in names:
                k = names.index(c)
                row[f"coef_{c}"] = f["beta"][k]
                row[f"t_{c}"] = f["beta"][k] / f["se"][k]
        rows.append(row)
    return pd.DataFrame(rows)


def expanding_forecast_fund_exante(gm: pd.DataFrame, start: int = 24, spec: str = "arx_fund",
                                   driver: str = "fleet") -> pd.DataFrame:
    """Like :func:`expanding_forecast` for a ``_fund`` spec, but the target month's fundamentals are replaced by
    their same-calendar-month mean over the training window (i.e. *without* knowing this month's weather,
    renewables or imports). The price driver is still this month's, as in all other nowcasts."""
    d = _frame(gm)
    y = d["share"].to_numpy()
    pred = []
    for k in range(start, len(d)):
        tr = d.iloc[:k]
        s = best_scale(tr, spec, driver=driver)
        X, _ = design(tr, spec, s, driver)
        ok = ~np.isnan(X).any(axis=1)
        beta = hac_ols(X[ok], tr["share"].to_numpy()[ok], 0)["beta"]
        dk = d.iloc[: k + 1].copy()
        same = tr["month"] == d["month"].iloc[k]
        for c in FUND_COLS:
            dk.iloc[-1, dk.columns.get_loc(c)] = tr.loc[same, c].mean()
        xk, _ = design(dk, spec, s, driver)
        pred.append(float(xk[-1] @ beta))
    return pd.DataFrame({"month": d.index[start:].astype(str), "actual": y[start:], f"{spec}_exante": pred})


def expanding_forecast(gm: pd.DataFrame, start: int = 24, specs=("static", "static_seasonal", "arx", "ar1"),
                       driver: str = "tanh") -> pd.DataFrame:
    """One-step-ahead predictions for months ``start``..end, each from a model fitted on earlier months only
    (tanh scale re-selected on the training window). Also the persistence (last month) and same-calendar-month
    mean baselines. Returns one row per predicted month."""
    d = _frame(gm)
    y = d["share"].to_numpy()
    out = {"month": d.index[start:].astype(str), "actual": y[start:],
           "persistence": y[start - 1:-1],
           "calendar_mean": [y[:k][d["month"].to_numpy()[:k] == d["month"].iloc[k]].mean() for k in range(start, len(d))]}
    for spec in specs:
        pred = []
        for k in range(start, len(d)):
            tr = d.iloc[:k]
            s = best_scale(tr, spec, driver=driver) if spec != "ar1" else 1.0
            X, _ = design(tr, spec, s, driver)
            ok = ~np.isnan(X).any(axis=1)
            beta = hac_ols(X[ok], tr["share"].to_numpy()[ok], 0)["beta"]
            xk, _ = design(d.iloc[: k + 1], spec, s, driver)
            pred.append(float(xk[-1] @ beta))
        out[spec] = pred
    return pd.DataFrame(out)


def forecast_scores(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in fc.columns.drop(["month", "actual"]):
        e = fc[c].to_numpy() - fc["actual"].to_numpy()
        rows.append({"model": c, "rmse_pp": float(np.sqrt(np.mean(e ** 2))), "mae_pp": float(np.mean(np.abs(e))),
                     "bias_pp": float(e.mean())})
    s = pd.DataFrame(rows).sort_values("rmse_pp").reset_index(drop=True)
    s["rmse_vs_persistence"] = s["rmse_pp"] / float(s.loc[s.model == "persistence", "rmse_pp"].iloc[0]) - 1.0
    return s


def leave_one_year_out(gm: pd.DataFrame, spec: str = "static") -> pd.DataFrame:
    """Predict every month of year Y from a model fitted on all other years (no lagged terms allowed)."""
    if spec in ("arx", "ar1", "within_year"):
        raise ValueError("leave-one-year-out needs a spec without lags or year effects")
    d = _frame(gm)
    rows = []
    for yv in sorted(d["year"].unique()):
        tr, te = d[d["year"] != yv], d[d["year"] == yv]
        s = best_scale(tr, spec)
        beta = hac_ols(design(tr, spec, s)[0], tr["share"].to_numpy(), 0)["beta"]
        # the trend regressor must use the global time index, so build the test design on the full frame
        X_all, _ = design(d, spec, s)
        p = X_all[(d["year"] == yv).to_numpy()] @ beta
        e = p - te["share"].to_numpy()
        rows.append({"year": int(yv), "n": len(te), "rmse_pp": float(np.sqrt(np.mean(e ** 2))), "bias_pp": float(e.mean()),
                     "tanh_scale": s})
    return pd.DataFrame(rows)


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, lags: int = 3) -> dict:
    """DM test on squared-error loss d = e1^2 - e2^2 (negative mean = model 1 better).

    Newey-West long-run variance with ``lags`` Bartlett lags; two-sided p-value from the normal distribution.
    """
    from math import erf, sqrt

    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / n
    for lag in range(1, lags + 1):
        lrv += 2 * (1 - lag / (lags + 1)) * (dc[lag:] @ dc[:-lag]) / n
    stat = d.mean() / np.sqrt(lrv / n)
    p = 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))
    return {"mean_loss_diff": float(d.mean()), "dm_stat": float(stat), "p_value": float(p), "n": n}
