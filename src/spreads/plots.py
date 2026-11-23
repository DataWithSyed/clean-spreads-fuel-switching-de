"""Figures (matplotlib, PNG, 150 dpi)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GAS, COAL, CO2, PWR = "#1f77b4", "#4d4d4d", "#2ca02c", "#d62728"
SRC = "Data: Energy-Charts.info (Fraunhofer ISE; SMARD/BNetzA), World Bank Pink Sheet, ECB, DEHSt/EEX. CC BY 4.0 where stated."

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})


def _ts(idx: pd.PeriodIndex):
    return idx.to_timestamp(how="start")


def _footer(fig, extra=""):
    fig.text(0.01, 0.005, SRC + (" " + extra if extra else ""), fontsize=6.5, color="grey", ha="left", va="bottom")


def switching_price(m: pd.DataFrame, out: Path, cfg: dict):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    t = _ts(m.index)
    cap = 400
    ax.fill_between(t, m["switch_low"].clip(upper=cap), m["switch_high"].clip(upper=cap), color=GAS, alpha=0.15,
                    step="mid", label="Switching band (CCGT 58%/coal 35% .. CCGT 45%/coal 45%)")
    ax.step(t, m["switch_price"].clip(upper=cap), where="mid", color=GAS, lw=1.8,
            label=f"Switching CO2 price, base (CCGT {cfg['gas_plant']['efficiency']:.0%} vs coal {cfg['coal_plant']['efficiency']:.0%})")
    ax.step(t, m["eua"], where="mid", color=CO2, lw=2.2, label="EUA, German avg. auction price (DEHSt; annual, 2026 quarterly)")
    ax.fill_between(t, -60, cap, where=m["gas_cheaper"].values, color=CO2, alpha=0.07, step="mid",
                    label="Months where gas SRMC < coal SRMC (base case)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-60, cap)
    ax.set_ylabel("EUR / tCO2")
    ax.set_title("Coal-to-gas fuel-switching carbon price vs. EUA, Germany 2019 - Oct 2026 (monthly)")
    peak = m["switch_price"].idxmax()
    ax.annotate(f"peak {m['switch_price'].max():.0f} EUR/t ({peak})", xy=(_ts(pd.PeriodIndex([peak]))[0], cap),
                xytext=(10, -18), textcoords="offset points", fontsize=8)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    _footer(fig, "Values above 400 EUR/t clipped.")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def srmc_stack(m: pd.DataFrame, price_monthly: pd.Series, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    t = _ts(m.index)
    for ax, fuel, col, lab in [(axes[0], "gas", GAS, "CCGT"), (axes[1], "coal", COAL, "Hard coal")]:
        fuel_part = m[f"fuel_{fuel}"]
        ax.stackplot(t, fuel_part, m[f"carbon_{fuel}"], colors=[col, CO2], alpha=0.75,
                     labels=["Fuel + VOM", "Carbon (EUA x intensity)"], step="mid")
        ax.step(t, price_monthly.values, where="mid", color=PWR, lw=1.4, label="DE-LU day-ahead, monthly baseload avg.")
        ax.set_title(f"{lab} short-run marginal cost vs. power price")
        ax.set_ylabel("EUR / MWh_e")
        ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def clean_spreads_monthly(h: pd.DataFrame, out: Path):
    hm = h[["css", "cds"]].copy()
    hm.index = hm.index.tz_localize(None)
    mm = hm.resample("MS").mean()
    pk = h[(h.index.dayofweek < 5) & (h.index.hour >= 8) & (h.index.hour < 20)][["css", "cds"]].copy()
    pk.index = pk.index.tz_localize(None)
    pm = pk.resample("MS").mean()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(mm.index, mm["css"], color=GAS, lw=1.8, label="Clean spark spread, baseload")
    ax.plot(mm.index, mm["cds"], color=COAL, lw=1.8, label="Clean dark spread, baseload")
    ax.plot(pm.index, pm["css"], color=GAS, lw=1, ls="--", label="Clean spark spread, peak (Mon-Fri 08-20)")
    ax.plot(pm.index, pm["cds"], color=COAL, lw=1, ls="--", label="Clean dark spread, peak (Mon-Fri 08-20)")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("EUR / MWh_e")
    ax.set_title("Monthly clean spark and clean dark spreads, Germany (DE-LU day-ahead)")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def hour_profile(prof_css: pd.DataFrame, prof_cds: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cmap = plt.get_cmap("viridis")
    prof_css = prof_css.drop(columns=[2022], errors="ignore")
    prof_cds = prof_cds.drop(columns=[2022], errors="ignore")
    years = list(prof_css.columns)
    for ax, prof, title in [(axes[0], prof_css, "Clean spark spread (CCGT)"), (axes[1], prof_cds, "Clean dark spread (hard coal)")]:
        for i, y in enumerate(years):
            ax.plot(prof.index, prof[y], color=cmap(i / max(len(years) - 1, 1)), lw=1.6 if y >= 2023 else 1,
                    label=str(y) + (" (Jan-Oct)" if y == years[-1] else ""))
        ax.axhline(0, color="k", lw=0.7)
        ax.set_xlabel("Hour of day (Europe/Berlin, hour starting)")
        ax.set_title(title + " by hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("Mean spread, EUR / MWh_e")
    axes[1].legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    _footer(fig, "2022 (energy crisis, spreads off-scale) omitted; see results/*_hour_of_day.csv.")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def gas_share_scatter(gm: pd.DataFrame, rho: float, out: Path):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    yrs = gm.index.year
    sc = ax.scatter(gm["srmc_gap_coal_minus_gas"], 100 * gm["gas_share_gas_coal"], c=yrs, cmap="viridis", s=28,
                    edgecolor="k", lw=0.3)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("Year")
    ax.axvline(0, color="k", lw=0.7)
    ax.set_xlabel("Coal SRMC - gas SRMC (EUR/MWh_e)   ->  gas cheaper to the right")
    ax.set_ylabel("Gas share of gas + hard-coal generation (%)")
    ax.set_title(f"Does the merit order follow the spread? Germany, monthly\nSpearman rho = {rho:.2f} (n = {len(gm)} months)")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out); plt.close(fig)


def eua_sweep(sweep: pd.DataFrame, eua_actual: dict, out: Path):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    cmap = plt.get_cmap("viridis")
    years = list(sweep.columns)
    for i, y in enumerate(years):
        c = cmap(i / max(len(years) - 1, 1))
        ax.plot(sweep.index, 100 * sweep[y], color=c, lw=1.6, label=str(y) + (" (Jan-Oct)" if y == years[-1] else ""))
        ea = float(eua_actual[y])
        ax.plot([ea], [100 * np.interp(ea, sweep.index, sweep[y])], "o", color=c, mec="k", ms=5)
    ax.set_xlabel("Flat EUA price assumed for the whole year (EUR/tCO2)")
    ax.set_ylabel("Months with gas SRMC < coal SRMC (%)")
    ax.set_title("How high must the carbon price be for gas to beat coal? (base efficiencies)\n"
                 "dots = actual German average auction price that year")
    ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _footer(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def gross_margin(ann: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(ann))
    ax.bar(x - 0.2, ann["gm_gas_eur_per_mw"] / 1000, 0.4, color=GAS, label="CCGT (hours with CSS > 0)")
    ax.bar(x + 0.2, ann["gm_coal_eur_per_mw"] / 1000, 0.4, color=COAL, label="Hard coal (hours with CDS > 0)")
    ax.set_xticks(x, [f"{y}" + ("\n(Jan-Oct)" if y == ann.index[-1] else "") for y in ann.index])
    ax.set_ylabel("k EUR / MW / year")
    ax.set_title("Hourly spread-option gross margin of a perfectly flexible 1 MW unit (no start costs, no constraints)")
    for i, (g, c) in enumerate(zip(ann["gm_gas_eur_per_mw"], ann["gm_coal_eur_per_mw"])):
        ax.text(i - 0.2, g / 1000, f"{g/1000:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + 0.2, c / 1000, f"{c/1000:.0f}", ha="center", va="bottom", fontsize=7)
    ax.legend(frameon=False, fontsize=8)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def gas_share_model(gm: pd.DataFrame, fit_row: pd.Series, fc: pd.DataFrame, scores: pd.DataFrame, out: Path,
                    xlim=(-80, 40)):
    """Left: monthly gas share vs SRMC gap with the fitted saturating curve (static spec, trend at sample mean).
    Right: out-of-sample one-step predictions vs actual."""
    from .regression import _frame, design, hac_ols
    d = _frame(gm)
    s = float(fit_row["tanh_scale_eur_mwh"])
    X, names = design(d, "static", s)
    beta = hac_ols(X, d["share"].to_numpy(), 3)["beta"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    inside = d["gap"].between(*xlim)
    sc = ax[0].scatter(d.loc[inside, "gap"], d.loc[inside, "share"], c=d.loc[inside, "year"], cmap="viridis", s=26,
                       edgecolor="k", lw=0.3)
    fig.colorbar(sc, ax=ax[0]).set_label("Year")
    g = np.linspace(*xlim, 300)
    yhat = beta[0] + beta[names.index("tanh_gap")] * np.tanh(g / s) + beta[names.index("trend")] * d["t"].mean()
    ax[0].plot(g, yhat, color=PWR, lw=2, label=f"fit: share = a + b·tanh(gap/{s:.0f}) + trend (R² {fit_row['r2']:.2f})")
    ax[0].axvline(0, color="k", lw=0.7)
    n_out = int((~inside).sum())
    ax[0].set_xlabel("Coal SRMC - gas SRMC (EUR/MWh_e)  ->  gas cheaper to the right")
    ax[0].set_ylabel("Gas share of gas + hard coal (%)")
    ax[0].set_title(f"Saturating fit (all 93 months; {n_out} months with gap < {xlim[0]} not shown)", fontsize=9)
    ax[0].legend(fontsize=7.5, loc="lower right")
    t = pd.PeriodIndex(fc["month"], freq="M").to_timestamp()
    ax[1].plot(t, fc["actual"], color="k", lw=1.8, label="actual")
    sc_ = scores.set_index("model")["rmse_pp"]
    for col, c, ls in (("persistence", "grey", "--"), ("arx", PWR, "-"), ("static", GAS, ":")):
        ax[1].plot(t, fc[col], color=c, ls=ls, lw=1.3, label=f"{col} (RMSE {sc_[col]:.1f} pp)")
    ax[1].set_ylabel("Gas share of gas + hard coal (%)")
    ax[1].set_title("Out-of-sample, one month ahead (expanding window, refitted monthly)", fontsize=9)
    ax[1].legend(fontsize=7.5, ncol=2)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out); plt.close(fig)


def dispatch_value(tab: pd.DataFrame, sens: pd.DataFrame, out: Path):
    """Top: free-switching bound vs constrained perfect-foresight vs day-by-day commitment, per unit and year.
    Bottom-left: share of the bound captured. Bottom-right: start-cost sensitivity of starts per year (CCGT)."""
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    units = list(dict.fromkeys(tab["unit"]))
    for j, u in enumerate(units):
        ax = fig.add_subplot(gs[0, j])
        d = tab[tab["unit"] == u].set_index("year")
        x = np.arange(len(d))
        col = GAS if j == 0 else COAL
        ax.bar(x - 0.27, d["free_switching_bound"] / 1e3, 0.27, color=col, alpha=0.3, label="free-switching bound")
        ax.bar(x, d["pf_gross_margin"] / 1e3, 0.27, color=col, alpha=0.75, label="constrained, perfect foresight (year)")
        ax.bar(x + 0.27, d["day_gross_margin"] / 1e3, 0.27, color=col, hatch="//", edgecolor="white", alpha=0.95,
               label="constrained, day-by-day commitment")
        ax.set_xticks(x, [f"{y}" + ("*" if y == d.index[-1] else "") for y in d.index])
        ax.set_ylabel("k EUR / MW")
        ax.set_title(f"{u}: gross margin after start costs")
        if d["free_switching_bound"].max() > 4 * d["free_switching_bound"].median():
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax = fig.add_subplot(gs[1, 0])
    for j, u in enumerate(units):
        d = tab[tab["unit"] == u]
        col = GAS if j == 0 else COAL
        ax.plot(d["year"], 100 * d["pf_capture"], "o-", color=col, label=f"{u}, perfect foresight")
        ax.plot(d["year"], 100 * d["day_capture"], "s--", color=col, alpha=0.7, label=f"{u}, day-by-day")
    ax.set_ylabel("% of free-switching bound captured"); ax.set_ylim(0, 100)
    ax.set_title("How much of the hourly spread option a real unit can capture")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
    ax = fig.add_subplot(gs[1, 1])
    s = sens[sens["unit"] == units[0]]
    for fct, g in s.groupby("start_cost_factor"):
        ax.plot(g["year"], g["starts"], "o-", label=f"start C&M x{fct:g}")
    ax.set_ylabel("starts per year (perfect foresight)")
    ax.set_title(f"{units[0]}: starts vs. start wear-and-tear cost")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    _footer(fig, "*2026 = Jan-Oct. Plant parameters illustrative; start C&M from Kumar et al. (2012), NREL.")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out); plt.close(fig)


def fleet_switch(curves: pd.DataFrame, fleet: pd.DataFrame, monthly: pd.DataFrame, out: Path):
    """Left: fleet switched share F(EUA) for selected months. Right: EUA needed for 10/50/90 % vs actual EUA."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    cmap = plt.get_cmap("viridis")
    for k, col in enumerate(curves.columns):
        c = cmap(k / max(1, len(curves.columns) - 1))
        ax[0].plot(curves.index, 100 * curves[col], color=c, lw=1.8, label=col)
        e = float(monthly.loc[pd.Period(col, freq="M"), "eua"])
        f = float(fleet.loc[pd.Period(col, freq="M"), "fleet_switched_share"])
        ax[0].plot([e], [100 * f], "o", color=c, ms=6)
    ax[0].set_xlabel("EUA (EUR/t)")
    ax[0].set_ylabel("Gas-coal capacity pairs where gas is cheaper (%)")
    ax[0].set_title("Fleet switching curve (dots: actual EUA that month)")
    ax[0].set_xlim(0, 500)
    ax[0].set_ylim(-2, 102)
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    t = fleet.index.to_timestamp()
    ax[1].fill_between(t, fleet["eua_for_10pct"].clip(-50, 400), fleet["eua_for_90pct"].clip(-50, 400),
                       color="#9ecae1", alpha=0.6, label="EUA for 10-90 % of pairs")
    ax[1].plot(t, fleet["eua_for_50pct"].clip(-50, 400), color="#08519c", lw=1.6, label="EUA for 50 % of pairs")
    ax[1].step(t, monthly.loc[fleet.index, "eua"], where="mid", color=CO2, lw=2.0, label="actual EUA (DEHSt)")
    ax[1].set_ylim(-50, 400)
    ax[1].set_ylabel("EUR/t (clipped at 400)")
    ax[1].set_title("EUA needed to switch the fleet, monthly")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="upper left")
    _footer(fig, "Efficiency bands ILLUSTRATIVE (CCGT 45-58 %, coal 35-45 %, 10 bands). Oct 2026 EUA = Q3 carried.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fundamentals_model(gmf: pd.DataFrame, reg_fund: pd.DataFrame, scores_fund: pd.DataFrame, out: Path):
    """Left: effect of a 1-SD move in each driver on the gas share (pp, +/- 2 HAC s.e.), fleet driver, with and
    without year effects. Right: out-of-sample RMSE of the nowcasts with and without fundamentals."""
    from .regression import _frame
    d = _frame(gmf)
    sd = {"tanh_gap": d["fleet"].std(), "heat_k": d["heat_k"].std(), "vres_share_pct": d["vres_share_pct"].std(),
          "net_import_share_pct": d["net_import_share_pct"].std()}
    labels = {"tanh_gap": "fleet switched share F", "heat_k": "heat proxy (15 °C − T)",
              "vres_share_pct": "wind+solar % of load", "net_import_share_pct": "net imports % of load"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    r = reg_fund[reg_fund["driver"] == "fleet"].set_index("spec")
    y = np.arange(len(sd))
    for off, spec, c in ((-0.15, "static_fund", GAS), (0.15, "within_year_fund", PWR)):
        b = np.array([r.loc[spec, f"coef_{k}"] * sd[k] for k in sd])
        se = np.array([abs(r.loc[spec, f"coef_{k}"] / r.loc[spec, f"t_{k}"]) * sd[k] for k in sd])
        ax[0].errorbar(b, y + off, xerr=2 * se, fmt="o", color=c, capsize=3,
                       label={"static_fund": "trend only", "within_year_fund": "month + year fixed effects"}[spec])
    ax[0].axvline(0, color="k", lw=0.7)
    ax[0].set_yticks(y, [labels[k] for k in sd])
    ax[0].set_xlabel("pp of gas share per 1 SD of the driver (± 2 HAC s.e.)")
    ax[0].set_title("Full-sample fits, all drivers together", fontsize=9)
    ax[0].legend(fontsize=7.5)
    s = scores_fund.sort_values("rmse_pp")
    ax[1].barh(s["model"], s["rmse_pp"], color=[PWR if "fund" in m else "grey" for m in s["model"]])
    for i, v in enumerate(s["rmse_pp"]):
        ax[1].text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=7.5)
    ax[1].set_xlabel("RMSE, pp of gas share (one month ahead, expanding window)")
    ax[1].set_title("Out-of-sample nowcasts; red = with fundamentals", fontsize=9)
    ax[1].tick_params(axis="y", labelsize=7.5)
    _footer(fig, "Temperature: Deutscher Wetterdienst (DWD CDC).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out); plt.close(fig)
