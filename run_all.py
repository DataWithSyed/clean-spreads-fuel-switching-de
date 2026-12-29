"""End-to-end pipeline: download/cache data -> spreads & switching price -> results/ + figures/.

Usage:  python run_all.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from spreads import data, dispatch, lignite, fleet_switch, fundamentals, model, plots, regression  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"


def main(refresh: bool = False) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "assumptions.yaml").read_text())
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    log = []

    def say(msg):
        print(msg); log.append(msg)

    # --- data
    fuels = data.load_fuels(refresh)
    fx = data.load_fx(refresh)
    fuels_eur = model.fuel_prices_eur(fuels, fx, cfg).loc[start[:7]:end[:7]]
    price = data.load_day_ahead(start, end, cfg["market"]["bidding_zone"], refresh)
    gen = data.load_generation(start, end, cfg["market"]["country"], refresh)
    say(f"Fuel months: {fuels_eur.index[0]} .. {fuels_eur.index[-1]} ({len(fuels_eur)})")
    say(f"Hourly prices: {len(price)} h, missing {int(price.isna().sum())}; generation: {len(gen)} h")

    # --- model
    m = model.monthly_table(fuels_eur, cfg)
    h = model.hourly_spreads(price, m)
    ann = model.annual_summary(h, m)
    css_prof = model.hour_of_day_profile(h, "css")
    cds_prof = model.hour_of_day_profile(h, "cds")
    grid = np.arange(0, cfg["analysis"]["eua_sweep_max"] + 1e-9, cfg["analysis"]["eua_sweep_step"])
    sweep = model.eua_sweep(m, grid)
    gm = model.generation_monthly(gen, m)
    rho = model.spearman(gm["gas_share_gas_coal"], gm["srmc_gap_coal_minus_gas"])
    rho_switch = model.spearman(gm["gas_share_gas_coal"], gm["eua_minus_switch"])
    # within-year: remove each year's mean (controls for slow structural change, e.g. coal-plant closures)
    yr = gm.index.year
    rho_within = model.spearman(gm["gas_share_gas_coal"] - gm.groupby(yr)["gas_share_gas_coal"].transform("mean"),
                                gm["srmc_gap_coal_minus_gas"] - gm.groupby(yr)["srmc_gap_coal_minus_gas"].transform("mean"))

    # gas share when gas is cheaper vs. when coal is cheaper
    share_gas_cheaper = float(gm.loc[gm["srmc_gap_coal_minus_gas"] > 0, "gas_share_gas_coal"].mean())
    share_coal_cheaper = float(gm.loc[gm["srmc_gap_coal_minus_gas"] <= 0, "gas_share_gas_coal"].mean())

    # EUA needed for gas to be cheaper in >= 50 % of months, per year
    eua_needed_50 = {int(y): (float(sweep.index[np.argmax(sweep[y].values >= 0.5)]) if (sweep[y] >= 0.5).any() else None)
                     for y in sweep.columns}

    # --- fleet-level switching curve (efficiency bands) and its reality check
    fcfg = cfg["fleet_switch"]
    fleet = fleet_switch.monthly_fleet_switch(m, cfg, n=fcfg["n_bands"])
    curves = fleet_switch.curve(m, cfg, fcfg["curve_months"], np.arange(0.0, 501.0, 1.0), n=fcfg["n_bands"])
    gm = gm.join(fleet[["fleet_switched_share"]], how="left")
    rho_fleet = model.spearman(gm["gas_share_gas_coal"], gm["fleet_switched_share"])
    rho_fleet_within = model.spearman(
        gm["gas_share_gas_coal"] - gm.groupby(yr)["gas_share_gas_coal"].transform("mean"),
        gm["fleet_switched_share"] - gm.groupby(yr)["fleet_switched_share"].transform("mean"))
    reg_fleet = regression.explanatory_table(gm, driver="fleet")
    fc_fleet = regression.expanding_forecast(gm, start=24, specs=("static", "static_seasonal", "arx"), driver="fleet")
    fleet_year = fleet.groupby(fleet.index.year).agg(
        mean_switched_share=("fleet_switched_share", "mean"), mean_eua=("eua", "mean"),
        mean_eua_for_50pct=("eua_for_50pct", "mean"), months=("eua", "size"))
    fleet_out = fleet.copy(); fleet_out.index = fleet_out.index.astype(str)
    fleet_out.join(m_src := m[["eua_source"]].set_axis(m.index.astype(str))).round(3).to_csv(
        RES / "fleet_switching_monthly.csv", index_label="month")
    curves.round(4).to_csv(RES / "fleet_switching_curves.csv")
    fleet_year.round(3).to_csv(RES / "fleet_switching_annual.csv", index_label="year")
    reg_fleet.round(4).to_csv(RES / "gas_share_regression_fleet_driver.csv", index=False)

    # --- statistical model of gas share vs SRMC gap (explanatory fit + out-of-sample forecast check)
    reg = regression.explanatory_table(gm)
    fc = regression.expanding_forecast(gm, start=24)
    scores = regression.forecast_scores(fc)
    fc_cmp = fc.merge(fc_fleet[["month", "static", "static_seasonal", "arx"]].rename(
        columns={"static": "static_fleet", "static_seasonal": "static_seasonal_fleet", "arx": "arx_fleet"}), on="month")
    scores_cmp = regression.forecast_scores(fc_cmp)
    scores_cmp.round(4).to_csv(RES / "gas_share_forecast_scores_fleet_vs_tanh.csv", index=False)
    err = {c: fc_cmp[c].to_numpy() - fc_cmp["actual"].to_numpy() for c in ("arx_fleet", "ar1", "arx", "static_fleet", "static")}
    dm = {f"{a}_vs_{b}": regression.diebold_mariano(err[a], err[b])
          for a, b in (("arx_fleet", "ar1"), ("arx_fleet", "arx"), ("static_fleet", "static"))}
    yrs = pd.PeriodIndex(fc_cmp["month"], freq="M").year
    by_year = pd.DataFrame({c: pd.Series(err[c] ** 2).groupby(yrs).mean() ** 0.5 for c in err})
    by_year.index.name = "year"
    by_year.round(3).to_csv(RES / "gas_share_forecast_rmse_by_year_fleet_vs_tanh.csv")
    loyo = regression.leave_one_year_out(gm, "static")

    # --- fundamentals: heat demand (DWD temperature), wind+solar and net imports (Energy-Charts)
    fund = fundamentals.monthly_fundamentals(start, end, refresh)
    heat_check = fundamentals.validate_heat_proxy(fund["heat_k"], fundamentals.load_eurostat_hdd(refresh))
    gmf = gm.join(fund, how="left")
    assert not gmf[list(regression.FUND_COLS)].isna().any().any(), "missing fundamentals"
    reg_fund = pd.concat([regression.explanatory_table_fund(gmf, driver=dv) for dv in ("fleet", "tanh")],
                         ignore_index=True)
    fc_fund = regression.expanding_forecast(gmf, start=24, specs=("arx", "arx_fund", "ar1_fund", "static_seasonal_fund"),
                                            driver="fleet")
    fc_fund = fc_fund.rename(columns={"arx": "arx_fleet", "arx_fund": "arx_fleet_fund",
                                      "static_seasonal_fund": "static_seasonal_fleet_fund"})
    ex = regression.expanding_forecast_fund_exante(gmf, start=24, spec="arx_fund", driver="fleet")
    fc_fund["arx_fleet_fund_exante"] = ex["arx_fund_exante"].to_numpy()
    fc_fund = fc_fund.merge(fc[["month", "ar1"]], on="month")
    scores_fund = regression.forecast_scores(fc_fund)
    errf = {c: fc_fund[c].to_numpy() - fc_fund["actual"].to_numpy()
            for c in ("arx_fleet_fund", "arx_fleet_fund_exante", "arx_fleet", "ar1", "ar1_fund", "persistence")}
    dm_fund = {f"{a}_vs_{b}": regression.diebold_mariano(errf[a], errf[b])
               for a, b in (("arx_fleet_fund", "arx_fleet"), ("arx_fleet_fund", "ar1"), ("ar1_fund", "ar1"),
                            ("arx_fleet_fund", "ar1_fund"), ("arx_fleet_fund_exante", "arx_fleet"))}
    yrs_f = pd.PeriodIndex(fc_fund["month"], freq="M").year
    by_year_fund = pd.DataFrame({c: pd.Series(errf[c] ** 2).groupby(yrs_f).mean() ** 0.5 for c in errf})
    by_year_fund.index.name = "year"
    fund_out = fund.copy(); fund_out.index = fund_out.index.astype(str)
    fund_out.round(3).to_csv(RES / "monthly_fundamentals.csv", index_label="month")
    reg_fund.round(4).to_csv(RES / "gas_share_regression_fundamentals.csv", index=False)
    fc_fund.round(3).to_csv(RES / "gas_share_forecast_oos_fundamentals.csv", index=False)
    scores_fund.round(4).to_csv(RES / "gas_share_forecast_scores_fundamentals.csv", index=False)
    by_year_fund.round(3).to_csv(RES / "gas_share_forecast_rmse_by_year_fundamentals.csv")

    # --- dispatch-constrained value (min stable generation, part load, min up/down, start costs)
    dcfg = cfg["dispatch"]
    ug = dispatch.unit_from_cfg(cfg["gas_plant"], dcfg["gas"], "CCGT")
    uc = dispatch.unit_from_cfg(cfg["coal_plant"], dcfg["coal"], "Hard coal")
    dtab = dispatch.annual_dispatch_table(h, m, {"CCGT": (ug, "gas_eur_mwh_th"), "Hard coal": (uc, "coal_eur_mwh_th")})
    dsens = pd.concat([dispatch.start_cost_sensitivity(h, m, ug, "gas_eur_mwh_th", dcfg["start_cost_sensitivity"]),
                       dispatch.start_cost_sensitivity(h, m, uc, "coal_eur_mwh_th", dcfg["start_cost_sensitivity"])])
    dtab.round(4).to_csv(RES / "dispatch_constrained_value.csv", index=False)
    dsens.round(2).to_csv(RES / "dispatch_start_cost_sensitivity.csv", index=False)

    # --- outputs
    reg.round(4).to_csv(RES / "gas_share_regression.csv", index=False)
    fc.round(3).to_csv(RES / "gas_share_forecast_oos.csv", index=False)
    scores.round(4).to_csv(RES / "gas_share_forecast_scores.csv", index=False)
    loyo.round(3).to_csv(RES / "gas_share_leave_one_year_out.csv", index=False)
    m_out = m.copy(); m_out.index = m_out.index.astype(str)
    m_out.round(4).to_csv(RES / "monthly_srmc_switching.csv", index_label="month")
    ann.round(3).to_csv(RES / "annual_summary.csv")
    gm_out = gm.copy(); gm_out.index = gm_out.index.astype(str)
    gm_out.round(4).to_csv(RES / "monthly_generation_vs_spread.csv", index_label="month")
    css_prof.round(3).to_csv(RES / "css_hour_of_day.csv", index_label="hour")
    cds_prof.round(3).to_csv(RES / "cds_hour_of_day.csv", index_label="hour")

    price_m = h["price"].copy(); price_m.index = price_m.index.tz_localize(None)
    price_m = price_m.resample("MS").mean(); price_m.index = price_m.index.to_period("M")
    price_m = price_m.reindex(m.index)

    plots.switching_price(m, FIG / "fuel_switching_price.png", cfg)
    plots.srmc_stack(m, price_m, FIG / "srmc_gas_vs_coal.png")
    plots.clean_spreads_monthly(h, FIG / "clean_spreads_monthly.png")
    plots.hour_profile(css_prof, cds_prof, FIG / "spreads_hour_of_day.png")
    plots.gas_share_scatter(gm, rho, FIG / "gas_share_vs_srmc_gap.png")
    plots.eua_sweep(sweep, m.groupby(m.index.year)["eua"].mean().to_dict(), FIG / "eua_sweep_gas_vs_coal.png")
    plots.gross_margin(ann, FIG / "spread_option_gross_margin.png")
    plots.gas_share_model(gm, reg.set_index("spec").loc["static"], fc, scores, FIG / "gas_share_model.png")
    plots.dispatch_value(dtab, dsens, FIG / "dispatch_constrained_value.png")
    plots.fleet_switch(curves, fleet, m, FIG / "fleet_switching_curve.png")
    plots.fundamentals_model(gmf, reg_fund, scores_fund, FIG / "gas_share_fundamentals.png")

    peak = m["switch_price"].idxmax()
    summary = {
        "period": f"{start} .. {end}",
        "assumptions": {"eta_gas": cfg["gas_plant"]["efficiency"], "eta_coal": cfg["coal_plant"]["efficiency"]},
        "carbon_intensity_t_per_mwh_e": {"gas": round(float(m["ci_gas"].iloc[0]), 4), "coal": round(float(m["ci_coal"].iloc[0]), 4)},
        "switch_price_peak": {"month": str(peak), "eur_per_t": round(float(m.loc[peak, "switch_price"]), 1)},
        "switch_price_min": {"month": str(m["switch_price"].idxmin()), "eur_per_t": round(float(m["switch_price"].min()), 1)},
        "months_gas_cheaper": {"n": int(m["gas_cheaper"].sum()), "of": int(len(m))},
        "spearman_gas_share_vs_srmc_gap": round(rho, 3),
        "spearman_gas_share_vs_eua_minus_switch": round(rho_switch, 3),
        "spearman_within_year_demeaned": round(rho_within, 3),
        "gas_share_when_gas_cheaper": round(share_gas_cheaper, 3),
        "gas_share_when_coal_cheaper": round(share_coal_cheaper, 3),
        "eua_needed_for_gas_cheaper_in_50pct_of_months": eua_needed_50,
        "gas_share_model": {
            "explanatory": json.loads(reg.drop(columns="description").round(4).to_json(orient="records")),
            "forecast_oos_months": f"{fc['month'].iloc[0]} .. {fc['month'].iloc[-1]} ({len(fc)})",
            "forecast_scores": json.loads(scores.round(4).to_json(orient="records")),
            "leave_one_year_out_static_rmse_pp": json.loads(loyo.set_index("year")["rmse_pp"].round(3).to_json()),
        },
        "dispatch_constrained": json.loads(dtab.round(4).to_json(orient="records")),
        "fleet_switching": {
            "n_bands": fcfg["n_bands"],
            "spearman_gas_share_vs_fleet_share": round(rho_fleet, 3),
            "spearman_within_year_fleet": round(rho_fleet_within, 3),
            "annual": json.loads(fleet_year.round(3).to_json(orient="index")),
            "last_month": {"month": str(fleet.index[-1]),
                           **{k: round(float(v), 2) for k, v in fleet.iloc[-1].items()}},
            "explanatory_fleet_driver": json.loads(reg_fleet.drop(columns="description").round(4).to_json(orient="records")),
            "forecast_scores_fleet_vs_tanh": json.loads(scores_cmp.round(4).to_json(orient="records")),
            "diebold_mariano_squared_error": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in dm.items()},
            "forecast_rmse_by_year": json.loads(by_year.round(3).to_json(orient="index")),
        },
        "fundamentals": {
            "heat_proxy_vs_eurostat_hdd": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in heat_check.items()},
            "explanatory": json.loads(reg_fund.drop(columns="description").round(4).to_json(orient="records")),
            "forecast_scores": json.loads(scores_fund.round(4).to_json(orient="records")),
            "diebold_mariano_squared_error": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in dm_fund.items()},
            "forecast_rmse_by_year": json.loads(by_year_fund.round(3).to_json(orient="index")),
        },
        "annual": json.loads(ann.round(3).to_json(orient="index")),
        "notes": ["2026 covers Jan-Oct; 2026 EUA uses DEHSt quarterly VWAPs Q1 75.95 / Q2 76.12 / Q3 82.52 EUR/t; "
                  "October 2026 carries Q3 (no DEHSt figure found).",
                  "Spreads use monthly fuel prices and an annual-average EUA: intra-month fuel/carbon moves are ignored."],
    }
    # --- lignite: three-fuel merit order
    lig = lignite.run(m, price, gen, cfg, RES, FIG)
    say("Lignite three-fuel analysis: " + json.dumps({k: v for k, v in lig.items() if k != "annual"}))
    say(pd.read_csv(RES / "lignite_annual.csv")[["year", "srmc_gas", "srmc_hard_coal", "srmc_lignite",
        "months_cheapest_gas", "months_cheapest_hard_coal", "months_cheapest_lignite",
        "switch_gas_lignite", "gen_share_below_srmc_lignite"]].to_string(index=False))

    summary["lignite"] = lig
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    say(ann.round(2).to_string())
    say(f"Spearman(gas share, coal-gas SRMC gap) = {rho:.3f}; vs (EUA - switch price) = {rho_switch:.3f}; within-year = {rho_within:.3f}")
    say(f"Gas share of gas+hard coal: {share_gas_cheaper:.1%} when gas cheaper vs {share_coal_cheaper:.1%} when coal cheaper")
    say(f"EUA needed for gas cheaper in >=50% of months: {eua_needed_50}")
    for _, r in reg.iterrows():
        say(f"Gas share model [{r['spec']}]: tanh scale {r['tanh_scale_eur_mwh']:.0f}, coef {r['coef_tanh_gap_pp']:.2f} pp "
            f"(HAC se {r['hac_se']:.2f}, t {r['t_stat']:.1f}), R2 {r['r2']:.3f}, {r['pp_per_eur_at_0']:.3f} pp per EUR/MWh at gap 0, "
            f"swing -20..+20 EUR/MWh {r['swing_pp_-20_+20']:.1f} pp")
    say(f"Out-of-sample one-step forecasts {fc['month'].iloc[0]}..{fc['month'].iloc[-1]} (n={len(fc)}):")
    say(scores.round(3).to_string(index=False))
    say("Leave-one-year-out RMSE (static spec), pp: " + ", ".join(f"{int(r.year)}: {r.rmse_pp:.2f}" for r in loyo.itertuples()))
    say("Dispatch-constrained 1 MW unit (EUR/MW; bound = free switching, pf = perfect-foresight DP, day = day-by-day):")
    say(dtab[["unit", "year", "free_switching_bound", "pf_gross_margin", "day_gross_margin", "pf_starts", "day_starts",
              "pf_run_hours", "pf_capture", "day_capture"]].round(3).to_string(index=False))
    say(f"Fleet switching: Spearman(gas share, F) = {rho_fleet:.3f}; within-year = {rho_fleet_within:.3f}")
    say(fleet_year.round(3).to_string())
    say(reg_fleet[["spec", "coef_tanh_gap_pp", "hac_se", "t_stat", "r2"]].round(3).to_string(index=False))
    say(scores_cmp.round(3).to_string(index=False))
    say("DM tests: " + json.dumps(dm))
    say(by_year.round(2).to_string())
    say("Heat proxy vs Eurostat HDD: " + json.dumps(heat_check))
    say(reg_fund.drop(columns="description").round(3).to_string(index=False))
    say(scores_fund.round(3).to_string(index=False))
    say("DM tests (fundamentals): " + json.dumps(dm_fund))
    say(by_year_fund.round(2).to_string())
    say("Fleet switching last 4 months:\n" + fleet.tail(4).round(2).to_string())
    (RES / "run_log.txt").write_text("\n".join(log) + "\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download all cached raw data")
    main(ap.parse_args().refresh)
