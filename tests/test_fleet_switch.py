import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spreads import fleet_switch, model, regression  # noqa: E402

G = {"efficiency": 0.5, "efficiency_low": 0.45, "efficiency_high": 0.58, "emission_factor_t_per_mwh_th": 0.20196,
     "vom_eur_per_mwh_e": 2.5, "hub_to_plant_eur_per_mwh_th": 0.0}
C = {"efficiency": 0.38, "efficiency_low": 0.35, "efficiency_high": 0.45, "emission_factor_t_per_mwh_th": 0.34056,
     "calorific_kcal_per_kg": 6000, "freight_usd_per_t": 12.0, "vom_eur_per_mwh_e": 4.0}
CFG = {"gas_plant": G, "coal_plant": C, "eua_eur_per_t": {2026: 76.02},
       "eua_eur_per_t_quarterly": {"2026Q1": 75.95, "2026Q2": 76.12, "2026Q3": 82.52},
       "eua_carry_forward_last_quarter": True}


def test_bands_midpoints():
    b = fleet_switch.bands(0.4, 0.5, 4)
    assert b == pytest.approx([0.4125, 0.4375, 0.4625, 0.4875])
    with pytest.raises(ValueError):
        fleet_switch.bands(0.5, 0.4, 3)


def test_single_band_equals_plant_switch_price():
    sw = fleet_switch.pair_switch_prices(40.0, 14.0, np.array([0.5]), np.array([0.38]), 0.20196, 0.34056, 2.5, 4.0)
    ref = model.switching_price(40.0, 14.0, 0.5, 0.38, 0.20196, 0.34056, 2.5, 4.0)
    assert sw[0, 0] == pytest.approx(float(ref))


def test_switched_share_is_cdf_and_srmc_consistent():
    eg, ec = fleet_switch.bands(0.45, 0.58, 10), fleet_switch.bands(0.35, 0.45, 10)
    sw = fleet_switch.pair_switch_prices(45.0, 13.0, eg, ec, 0.20196, 0.34056, 2.5, 4.0)
    grid = np.linspace(-100, 400, 201)
    f = fleet_switch.switched_share(sw, grid)
    assert np.all(np.diff(f) >= 0) and f[0] == 0.0 and f[-1] == 1.0
    # brute force: count pairs with gas SRMC < coal SRMC at E = 120
    e = 120.0
    sg = 45.0 / eg + 2.5 + e * 0.20196 / eg
    sc = 13.0 / ec + 4.0 + e * 0.34056 / ec
    brute = (sg[:, None] < sc[None, :]).mean()
    assert fleet_switch.switched_share(sw, e)[0] == pytest.approx(brute)
    # efficient CCGT vs old coal switches first
    assert sw[-1, 0] == sw.min() and sw[0, -1] == sw.max()


def test_quarterly_eua_with_carry_forward():
    idx = pd.period_range("2025-12", "2026-11", freq="M")
    eua, src = model.eua_with_source(idx, {2025: 73.86, 2026: 76.02}, CFG["eua_eur_per_t_quarterly"], True)
    assert eua[pd.Period("2025-12", "M")] == 73.86 and src[pd.Period("2025-12", "M")] == "annual"
    assert eua[pd.Period("2026-02", "M")] == 75.95
    assert eua[pd.Period("2026-05", "M")] == 76.12
    assert eua[pd.Period("2026-09", "M")] == 82.52 and src[pd.Period("2026-09", "M")] == "quarterly"
    assert eua[pd.Period("2026-10", "M")] == 82.52 and src[pd.Period("2026-10", "M")] == "carried"
    eua2, _ = model.eua_with_source(idx, {2025: 73.86, 2026: 76.02}, CFG["eua_eur_per_t_quarterly"], False)
    assert eua2[pd.Period("2026-10", "M")] == 76.02


def test_monthly_fleet_switch_monotone_in_eua():
    idx = pd.period_range("2026-01", "2026-03", freq="M")
    fe = pd.DataFrame({"gas_eur_mwh_th": [30.0, 30.0, 30.0], "coal_eur_mwh_th": 12.0, "usd_per_eur": 1.1}, index=idx)
    m = model.monthly_table(fe, CFG)
    m["eua"] = [20.0, 80.0, 200.0]
    f = fleet_switch.monthly_fleet_switch(m, CFG, n=10)
    assert f["fleet_switched_share"].is_monotonic_increasing
    assert (f["eua_for_10pct"] <= f["eua_for_50pct"]).all() and (f["eua_for_50pct"] <= f["eua_for_90pct"]).all()


def test_fleet_driver_regression_recovers_coefficient():
    rng = np.random.default_rng(0)
    idx = pd.period_range("2019-01", periods=80, freq="M")
    fsh = rng.uniform(0, 1, 80)
    share = 0.45 + 0.15 * fsh + rng.normal(0, 0.005, 80)
    gm = pd.DataFrame({"gas_share_gas_coal": share, "srmc_gap_coal_minus_gas": rng.normal(0, 20, 80),
                       "fleet_switched_share": fsh}, index=idx)
    t = regression.explanatory_table(gm, driver="fleet").set_index("spec")
    assert t.loc["static", "coef_tanh_gap_pp"] == pytest.approx(15.0, abs=0.5)
    assert np.isnan(t.loc["static", "tanh_scale_eur_mwh"])


def test_diebold_mariano_sign():
    rng = np.random.default_rng(1)
    e2 = rng.normal(0, 2, 200)
    e1 = 0.5 * e2
    r = regression.diebold_mariano(e1, e2)
    assert r["mean_loss_diff"] < 0 and r["dm_stat"] < 0 and r["p_value"] < 0.01
