"""Fleet-level coal-to-gas switching curve.

The single-plant switching price (base efficiencies) and its two-corner band treat the fleet as one CCGT and one
coal unit. Here each fleet is split into ``n`` equal-capacity efficiency bands spread uniformly between the
ILLUSTRATIVE low/high efficiencies in ``config/assumptions.yaml``. For every (gas band i, coal band j) pair the
pair switching price is

    EUA*_ij = (F_gas,i - F_coal,j) / (c_coal,j - c_gas,i)          (gas band i cheaper than coal band j iff EUA > EUA*_ij)

and the **switched share** at carbon price E is the capacity-weighted share of pairs in which gas is cheaper:

    F(E) = sum_ij w_i w_j 1[S_gas,i(E) < S_coal,j(E)]  =  empirical CDF of EUA*_ij evaluated at E.

F(E) is the probability that a random MW of gas capacity is cheaper than a random MW of hard-coal capacity. It is
0 when no gas band beats any coal band, 1 when every gas band beats every coal band, and it is a parameter-free,
saturating transform of fuel and carbon prices (no fitted tanh scale). Its quantiles give the EUA needed to switch
10 / 50 / 90 % of the gas-coal pairs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import carbon_intensity, fuel_cost


def bands(low: float, high: float, n: int) -> np.ndarray:
    """Midpoints of ``n`` equal-capacity bands spread uniformly over [low, high]."""
    if n < 1 or high < low:
        raise ValueError("need n >= 1 and high >= low")
    edges = np.linspace(low, high, n + 1)
    return 0.5 * (edges[:-1] + edges[1:])


def pair_switch_prices(p_gas: float, p_coal: float, eta_g: np.ndarray, eta_c: np.ndarray,
                       ef_g: float, ef_c: float, vom_g: float, vom_c: float) -> np.ndarray:
    """Matrix [i, j] of EUA* for gas band i vs coal band j (EUR/t)."""
    fg = fuel_cost(p_gas, eta_g, vom_g)[:, None]
    fc = fuel_cost(p_coal, eta_c, vom_c)[None, :]
    den = carbon_intensity(ef_c, eta_c)[None, :] - carbon_intensity(ef_g, eta_g)[:, None]
    if (den <= 0).any():
        raise ValueError("gas band not less carbon-intensive than a coal band: switching price undefined")
    return (fg - fc) / den


def switched_share(sw: np.ndarray, eua: float | np.ndarray) -> np.ndarray:
    """F(E): share of equal-weight pairs with EUA*_ij < E."""
    s = np.sort(sw.ravel())
    return np.searchsorted(s, np.atleast_1d(eua), side="left") / s.size


def monthly_fleet_switch(monthly: pd.DataFrame, cfg: dict, n: int = 10) -> pd.DataFrame:
    g, c = cfg["gas_plant"], cfg["coal_plant"]
    eg = bands(g["efficiency_low"], g["efficiency_high"], n)
    ec = bands(c["efficiency_low"], c["efficiency_high"], n)
    rows = []
    for per, r in monthly.iterrows():
        sw = pair_switch_prices(r["gas_eur_mwh_th"], r["coal_eur_mwh_th"], eg, ec,
                                g["emission_factor_t_per_mwh_th"], c["emission_factor_t_per_mwh_th"],
                                g["vom_eur_per_mwh_e"], c["vom_eur_per_mwh_e"])
        rows.append({"month": per, "eua": r["eua"],
                     "fleet_switched_share": float(switched_share(sw, r["eua"])[0]),
                     "eua_for_10pct": float(np.quantile(sw, 0.10)),
                     "eua_for_50pct": float(np.quantile(sw, 0.50)),
                     "eua_for_90pct": float(np.quantile(sw, 0.90)),
                     "pair_min": float(sw.min()), "pair_max": float(sw.max())})
    return pd.DataFrame(rows).set_index("month")


def curve(monthly: pd.DataFrame, cfg: dict, months: list[str], eua_grid: np.ndarray, n: int = 10) -> pd.DataFrame:
    """F(E) on ``eua_grid`` for selected months (columns)."""
    g, c = cfg["gas_plant"], cfg["coal_plant"]
    eg = bands(g["efficiency_low"], g["efficiency_high"], n)
    ec = bands(c["efficiency_low"], c["efficiency_high"], n)
    out = {}
    for mth in months:
        per = pd.Period(mth, freq="M")
        if per not in monthly.index:
            continue
        r = monthly.loc[per]
        sw = pair_switch_prices(r["gas_eur_mwh_th"], r["coal_eur_mwh_th"], eg, ec,
                                g["emission_factor_t_per_mwh_th"], c["emission_factor_t_per_mwh_th"],
                                g["vom_eur_per_mwh_e"], c["vom_eur_per_mwh_e"])
        out[mth] = switched_share(sw, eua_grid)
    return pd.DataFrame(out, index=pd.Index(eua_grid, name="eua"))
