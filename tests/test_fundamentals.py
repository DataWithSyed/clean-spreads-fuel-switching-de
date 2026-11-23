import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spreads import fundamentals, regression  # noqa: E402

DWD_SAMPLE = """Lufttemperatur Monatsmittel  Januar
Jahr;Monat;Brandenburg/Berlin;Deutschland;
2024;01;     1.00;     2.50;
2025;01;    -0.50;     0.40;
"""


def test_parse_dwd_monthly():
    s = fundamentals.parse_dwd_monthly(DWD_SAMPLE)
    assert list(s.index.astype(str)) == ["2024-01", "2025-01"]
    assert s.iloc[0] == pytest.approx(2.5) and s.iloc[1] == pytest.approx(0.4)


def test_heat_proxy_threshold():
    t = pd.Series([20.0, 15.0, 10.0, -2.0])
    assert fundamentals.heat_proxy(t).tolist() == [0.0, 0.0, 5.0, 17.0]


def test_validate_heat_proxy_perfect_linear():
    idx = pd.period_range("2020-01", periods=24, freq="M")
    heat = pd.Series(np.linspace(0, 15, 24), index=idx)
    hdd = heat * idx.days_in_month * 1.1
    v = fundamentals.validate_heat_proxy(heat, hdd)
    assert v["pearson_r"] == pytest.approx(1.0) and v["slope_hdd_per_proxy_degday"] == pytest.approx(1.1)


def _gm(n=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2019-01", periods=n, freq="M")
    fleet = rng.uniform(0, 1, n)
    heat = np.clip(15 - (10 + 8 * np.sin(np.arange(n) / 12 * 2 * np.pi)), 0, None)
    vres = rng.normal(40, 8, n)
    imp = rng.normal(0, 6, n)
    share = 40 + 15 * fleet + 0.5 * heat + 0.2 * vres + 0.5 * imp + rng.normal(0, 1, n)
    return pd.DataFrame({"gas_share_gas_coal": share / 100, "srmc_gap_coal_minus_gas": rng.normal(0, 20, n),
                         "fleet_switched_share": fleet, "heat_k": heat, "vres_share_pct": vres,
                         "net_import_share_pct": imp}, index=idx)


def test_fund_design_adds_columns():
    d = regression._frame(_gm())
    X, names = regression.design(d, "arx_fund", 1.0, "fleet")
    Xb, nb = regression.design(d, "arx", 1.0, "fleet")
    assert names == nb + list(regression.FUND_COLS)
    assert X.shape[1] == Xb.shape[1] + 3


def test_explanatory_fund_recovers_coefficients():
    t = regression.explanatory_table_fund(_gm(n=120), driver="fleet").set_index("spec")
    r = t.loc["static_fund"]
    assert r["coef_tanh_gap"] == pytest.approx(15, abs=1.5)
    assert r["coef_net_import_share_pct"] == pytest.approx(0.5, abs=0.1)
    assert r["coef_vres_share_pct"] == pytest.approx(0.2, abs=0.08)


def test_exante_does_not_use_target_month_fundamentals():
    gm = _gm()
    a = regression.expanding_forecast_fund_exante(gm, start=30)
    gm2 = gm.copy()
    k = 40
    for c in regression.FUND_COLS:
        gm2.iloc[k, gm2.columns.get_loc(c)] += 1000.0
    b = regression.expanding_forecast_fund_exante(gm2, start=30)
    # prediction for month k must be unchanged (its own fundamentals are replaced by training means)
    assert a["arx_fund_exante"].iloc[k - 30] == pytest.approx(b["arx_fund_exante"].iloc[k - 30])
    # the conditional nowcast does use them
    c1 = regression.expanding_forecast(gm, start=30, specs=("arx_fund",), driver="fleet")
    c2 = regression.expanding_forecast(gm2, start=30, specs=("arx_fund",), driver="fleet")
    assert c1["arx_fund"].iloc[k - 30] != pytest.approx(c2["arx_fund"].iloc[k - 30])
