import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spreads import lignite, model  # noqa: E402


@pytest.fixture
def cfg():
    return yaml.safe_load((ROOT / "config" / "assumptions.yaml").read_text())


@pytest.fixture
def monthly(cfg):
    idx = pd.period_range("2024-01", periods=3, freq="M")
    f = pd.DataFrame({"gas_eur_mwh_th": [10.0, 35.0, 130.0], "coal_eur_mwh_th": [10.0, 16.0, 34.0]}, index=idx)
    return model.monthly_table(f, cfg)


def test_lignite_cost_matches_hand_calculation(monthly, cfg):
    t = lignite.three_fuel_monthly(monthly, cfg)
    assert t["ci_lignite"].iloc[0] == pytest.approx(101e3 * 3.6 / 1e6 / 0.36)
    assert t["fuel_lignite"].iloc[0] == pytest.approx(4 / 0.36 + 4)
    assert t["srmc_lignite"].iloc[0] == pytest.approx(4 / 0.36 + 4 + 65.01 * 1.01)
    np.testing.assert_allclose(t["switch_gas_hard_coal"], monthly["switch_price"])


@pytest.mark.parametrize("competitor,col", [
    ("hard_coal", "switch_gas_hard_coal"), ("lignite", "switch_gas_lignite")])
def test_pairwise_costs_equal_at_switching_price(monthly, cfg, competitor, col):
    t = lignite.three_fuel_monthly(monthly, cfg)
    e = t[col]
    np.testing.assert_allclose(t["fuel_gas"] + e * t["ci_gas"], t[f"fuel_{competitor}"] + e * t[f"ci_{competitor}"], atol=1e-9)


def test_gas_is_cheapest_of_three_above_combined_threshold(monthly, cfg):
    t = lignite.three_fuel_monthly(monthly, cfg)
    for _, r in t.iterrows():
        for delta, expected in ((-0.01, False), (0.01, True)):
            e = r["switch_gas_both"] + delta
            costs = {k: r[f"fuel_{k}"] + e * r[f"ci_{k}"] for k in lignite.ORDER}
            assert (costs["gas"] < min(costs["hard_coal"], costs["lignite"])) == expected


def test_hard_coal_lignite_threshold_with_reversed_intensity(monthly, cfg):
    for eta in (0.36, 0.43):  # 43 % lignite is less carbon-intensive than 38 % hard coal
        t = lignite.three_fuel_monthly(monthly, cfg, efficiency=eta)
        e = t["switch_hard_coal_lignite"]
        np.testing.assert_allclose(t["fuel_hard_coal"] + e * t["ci_hard_coal"],
                                   t["fuel_lignite"] + e * t["ci_lignite"], atol=1e-9)


def test_inverse_breakeven_does_not_depend_on_assumed_lignite_fuel(monthly, cfg):
    a = lignite.three_fuel_monthly(monthly, cfg, fuel_price=0)
    b = lignite.three_fuel_monthly(monthly, cfg, fuel_price=12)
    for k in ("gas", "hard_coal"):
        col = f"lignite_breakeven_noncarbon_vs_{k}"
        np.testing.assert_allclose(a[col], b[col])
        np.testing.assert_allclose(a[col] + a["eua"] * a["ci_lignite"], a[f"srmc_{k}"])


@pytest.mark.parametrize("kwargs", [{"efficiency": 0}, {"efficiency": 1.2}, {"fuel_price": -1}])
def test_invalid_lignite_parameters(monthly, cfg, kwargs):
    with pytest.raises(ValueError):
        lignite.three_fuel_monthly(monthly, cfg, **kwargs)


def test_hourly_aggregation_dst_and_missing(monthly, cfg):
    t = lignite.three_fuel_monthly(monthly, cfg)
    idx = pd.date_range("2024-03-31 01:00", periods=4, freq="h", tz="UTC").tz_convert("Europe/Berlin")
    s = float(t.loc["2024-03", "srmc_lignite"])
    price = pd.Series([s + 10, s, s - 20, 50.0], index=idx)
    gen = pd.DataFrame({"gas": [1.0, 2, 3, 4], "hard_coal": [1.0, 1, 1, 1],
                        "lignite": [10.0, 20, 30, np.nan]}, index=idx)
    h = lignite.hourly_three_fuel(price, gen, t)
    assert len(h) == 3
    a = lignite.annual_three_fuel(h, t.loc["2024-03":"2024-03"])
    assert a.loc[2024, "flex_gm_lignite"] == pytest.approx(10)
    assert a.loc[2024, "share_hours_positive_lignite"] == pytest.approx(1 / 3)
    assert a.loc[2024, "gen_share_below_srmc_lignite"] == pytest.approx(50 / 60)
    assert a.loc[2024, "co2_mt_lignite"] == pytest.approx(60 * 1.01 / 1e6)
    assert a.loc[2024, "negative_price_hours"] == 0


def test_sensitivity_grid_is_monotone(monthly, cfg):
    c = copy.deepcopy(cfg)
    idx = pd.date_range("2024-01-15", "2024-03-15", freq="D", tz="Europe/Berlin")
    price = pd.Series(np.linspace(-20, 200, len(idx)), index=idx)
    s = lignite.sensitivity(monthly, price, c)
    lc = c["lignite_plant"]
    assert len(s) == len(lc["sensitivity_fuel_eur_per_mwh_th"]) * len(lc["sensitivity_efficiency"])
    assert (s[["months_lignite_cheapest", "months_hard_coal_cheapest", "months_gas_cheapest"]].sum(axis=1) == 3).all()
    for _, g in s.groupby("lignite_efficiency"):
        assert (np.diff(g.sort_values("lignite_fuel_eur_mwh_th")["flex_gm_total_eur_per_mw"]) <= 1e-8).all()
        assert (np.diff(g.sort_values("lignite_fuel_eur_mwh_th")["months_lignite_cheapest"]) <= 0).all()
