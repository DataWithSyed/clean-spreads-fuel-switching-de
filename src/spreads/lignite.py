"""Three-fuel merit order: lignite, hard coal and CCGT gas.

Lignite has no liquid traded fuel price. Its fuel price and VOM are therefore ILLUSTRATIVE constants, and
every main result is accompanied by a sensitivity over lignite fuel cost and efficiency.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .model import spearman

ORDER = ("gas", "hard_coal", "lignite")
NAMES = {"gas": "gas", "hard_coal": "hard coal", "lignite": "lignite"}


def pairwise_switch(f_clean, c_clean, f_dirty, c_dirty):
    """EUA at which the lower-carbon plant equals the higher-carbon plant.

    The lower-carbon plant is strictly cheaper above this value.
    """
    den = np.asarray(c_dirty, dtype=float) - np.asarray(c_clean, dtype=float)
    if np.any(den <= 0):
        raise ValueError("the first plant must have the lower carbon intensity")
    return (f_clean - f_dirty) / (c_dirty - c_clean)


def three_fuel_monthly(m: pd.DataFrame, cfg: dict, fuel_price: float | None = None,
                       efficiency: float | None = None) -> pd.DataFrame:
    lc = cfg["lignite_plant"]
    p = float(lc["fuel_eur_per_mwh_th"] if fuel_price is None else fuel_price)
    eta = float(lc["efficiency"] if efficiency is None else efficiency)
    if not 0 < eta <= 1:
        raise ValueError("lignite efficiency must be in (0, 1]")
    if p < 0:
        raise ValueError("lignite fuel price must be non-negative")
    f = {
        "gas": m["fuel_gas"],
        "hard_coal": m["fuel_coal"],
        "lignite": pd.Series(p / eta + float(lc["vom_eur_per_mwh_e"]), index=m.index),
    }
    c = {
        "gas": m["ci_gas"],
        "hard_coal": m["ci_coal"],
        "lignite": pd.Series(float(lc["emission_factor_t_per_mwh_th"]) / eta, index=m.index),
    }
    out = pd.DataFrame(index=m.index)
    out["eua"] = m["eua"]
    out["eua_source"] = m["eua_source"]
    for k in ORDER:
        out[f"fuel_{k}"] = f[k]
        out[f"ci_{k}"] = c[k]
        out[f"srmc_{k}"] = f[k] + out["eua"] * c[k]
    out["switch_gas_hard_coal"] = pairwise_switch(f["gas"], c["gas"], f["hard_coal"], c["hard_coal"])
    # Hard coal vs lignite depends on efficiencies; handle either carbon ordering.
    gc = c["lignite"] - c["hard_coal"]
    if (gc > 0).all():
        out["switch_hard_coal_lignite"] = pairwise_switch(f["hard_coal"], c["hard_coal"], f["lignite"], c["lignite"])
    elif (gc < 0).all():
        out["switch_hard_coal_lignite"] = pairwise_switch(f["lignite"], c["lignite"], f["hard_coal"], c["hard_coal"])
    else:
        out["switch_hard_coal_lignite"] = np.nan
    out["switch_gas_lignite"] = pairwise_switch(f["gas"], c["gas"], f["lignite"], c["lignite"])
    # Gas is cheapest of all three above the larger of its two pairwise switching prices.
    out["switch_gas_both"] = out[["switch_gas_hard_coal", "switch_gas_lignite"]].max(axis=1)
    s = out[[f"srmc_{k}" for k in ORDER]].copy()
    s.columns = list(ORDER)
    out["cheapest"] = s.idxmin(axis=1)
    out["cheapest_srmc"] = s.min(axis=1)
    # Inverse question, independent of the assumed lignite fuel price:
    # lignite non-carbon cost (fuel/eta + VOM) at which lignite matches each competitor at the actual EUA.
    for k in ("gas", "hard_coal"):
        out[f"lignite_breakeven_noncarbon_vs_{k}"] = out[f"srmc_{k}"] - out["eua"] * c["lignite"]
    return out


def hourly_three_fuel(price: pd.Series, gen: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    h = price.rename("price").to_frame()
    for k in ORDER:
        h[f"gen_{k}"] = gen[k].reindex(h.index)
    per = h.index.tz_localize(None).to_period("M")
    for k in ORDER:
        for col in ("srmc", "ci", "fuel"):
            h[f"{col}_{k}"] = t[f"{col}_{k}"].reindex(per).to_numpy()
        h[f"spread_{k}"] = h["price"] - h[f"srmc_{k}"]
    return h.dropna()


def _mean(x: pd.Series) -> float:
    return float(x.mean()) if len(x) else float("nan")


def annual_three_fuel(h: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y in sorted(set(t.index.year)):
        hy = h[h.index.year == y]
        ty = t[t.index.year == y]
        r = {"year": int(y), "hours": len(hy), "months": len(ty), "eua": float(ty["eua"].mean())}
        for k in ORDER:
            r[f"srmc_{k}"] = float(ty[f"srmc_{k}"].mean())
            r[f"months_cheapest_{k}"] = int((ty["cheapest"] == k).sum())
        for col in ("switch_gas_hard_coal", "switch_gas_lignite", "switch_gas_both"):
            r[col] = float(ty[col].mean())
        r["months_gas_cheaper_than_lignite"] = int((ty["srmc_gas"] < ty["srmc_lignite"]).sum())
        r["months_hard_coal_cheaper_than_lignite"] = int((ty["srmc_hard_coal"] < ty["srmc_lignite"]).sum())
        total = sum(float(hy[f"gen_{k}"].sum()) for k in ORDER)
        emissions = 0.0
        for k in ORDER:
            sp = hy[f"spread_{k}"]
            g = hy[f"gen_{k}"]
            pos = sp > 0
            r[f"share_hours_positive_{k}"] = float(pos.mean())
            r[f"flex_gm_{k}"] = float(sp.clip(lower=0).sum())
            r[f"gen_twh_{k}"] = float(g.sum() / 1e6)
            r[f"gen_share_below_srmc_{k}"] = float(g[~pos].sum() / g.sum()) if g.sum() else float("nan")
            r[f"mean_mw_positive_{k}"] = _mean(g[pos])
            r[f"mean_mw_nonpositive_{k}"] = _mean(g[~pos])
            e = float((g * hy[f"ci_{k}"]).sum())
            emissions += e
            r[f"co2_mt_{k}"] = e / 1e6
        r["lignite_share_of_three"] = float(hy["gen_lignite"].sum() / total) if total else float("nan")
        r["lignite_share_of_co2"] = r["co2_mt_lignite"] * 1e6 / emissions if emissions else float("nan")
        r["co2_intensity_three"] = emissions / total if total else float("nan")
        neg = hy["price"] < 0
        r["negative_price_hours"] = int(neg.sum())
        r["lignite_mean_mw_negative_price"] = _mean(hy.loc[neg, "gen_lignite"])
        r["lignite_gen_twh_negative_price"] = float(hy.loc[neg, "gen_lignite"].sum() / 1e6)
        r["carbon_share_of_lignite_srmc"] = float((ty["eua"] * ty["ci_lignite"]).sum() / ty["srmc_lignite"].sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index("year")


def sensitivity(m: pd.DataFrame, h_price: pd.Series, cfg: dict) -> pd.DataFrame:
    """Grid over lignite fuel price and efficiency, whole period."""
    lc = cfg["lignite_plant"]
    rows = []
    for p, eta in product(lc["sensitivity_fuel_eur_per_mwh_th"], lc["sensitivity_efficiency"]):
        t = three_fuel_monthly(m, cfg, fuel_price=float(p), efficiency=float(eta))
        per = h_price.dropna().index.tz_localize(None).to_period("M")
        pr = h_price.dropna()
        s = t["srmc_lignite"].reindex(per).to_numpy()
        ok = ~np.isnan(s)
        sp = pr.to_numpy()[ok] - s[ok]
        rows.append({
            "lignite_fuel_eur_mwh_th": float(p),
            "lignite_efficiency": float(eta),
            "carbon_intensity": float(t["ci_lignite"].iloc[0]),
            "months": len(t),
            "months_lignite_cheapest": int((t["cheapest"] == "lignite").sum()),
            "months_hard_coal_cheapest": int((t["cheapest"] == "hard_coal").sum()),
            "months_gas_cheapest": int((t["cheapest"] == "gas").sum()),
            "months_gas_cheaper_than_lignite": int((t["srmc_gas"] < t["srmc_lignite"]).sum()),
            "mean_switch_gas_lignite": float(t["switch_gas_lignite"].mean()),
            "share_hours_positive": float((sp > 0).mean()),
            "flex_gm_total_eur_per_mw": float(np.clip(sp, 0, None).sum()),
        })
    return pd.DataFrame(rows)


def monthly_generation_check(h: pd.DataFrame, t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    per = h.index.tz_localize(None).to_period("M")
    g = h[[f"gen_{k}" for k in ORDER]].groupby(per).mean()
    out = pd.DataFrame(index=g.index)
    out["lignite_mean_mw"] = g["gen_lignite"]
    out["lignite_share_of_three"] = g["gen_lignite"] / g.sum(axis=1)
    out["gas_share_of_gas_lignite"] = g["gen_gas"] / (g["gen_gas"] + g["gen_lignite"])
    out["lignite_advantage_vs_gas"] = (t["srmc_gas"] - t["srmc_lignite"]).reindex(g.index)
    out["lignite_advantage_vs_hard_coal"] = (t["srmc_hard_coal"] - t["srmc_lignite"]).reindex(g.index)
    yr = out.index.year

    def within(a: pd.Series, b: pd.Series) -> float:
        return spearman(a - a.groupby(yr).transform("mean"), b - b.groupby(yr).transform("mean"))

    stats = {
        "months": len(out),
        "spearman_lignite_share_vs_advantage_gas": spearman(out["lignite_share_of_three"], out["lignite_advantage_vs_gas"]),
        "spearman_within_year_lignite_share_vs_advantage_gas": within(out["lignite_share_of_three"], out["lignite_advantage_vs_gas"]),
        "spearman_lignite_mw_vs_advantage_hard_coal": spearman(out["lignite_mean_mw"], out["lignite_advantage_vs_hard_coal"]),
        "spearman_within_year_lignite_mw_vs_advantage_hard_coal": within(out["lignite_mean_mw"], out["lignite_advantage_vs_hard_coal"]),
    }
    return out, stats


def plot(t: pd.DataFrame, h: pd.DataFrame, ann: pd.DataFrame, sens: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plots import CO2, _footer

    colors = {"gas": "#1f77b4", "hard_coal": "#4d4d4d", "lignite": "#a0692a"}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    x = t.index.to_timestamp()
    ax = axs[0, 0]
    for k in ORDER:
        ax.step(x, t[f"srmc_{k}"], where="mid", color=colors[k], label=NAMES[k].capitalize(), lw=1.6)
    ax.set_title("Short-run marginal cost")
    ax.set_ylabel("EUR / MWh_e")
    ax.legend(frameon=False)

    ax = axs[0, 1]
    cap = 400
    ax.step(x, t["switch_gas_hard_coal"].clip(upper=cap), where="mid", color=colors["hard_coal"],
            label="Gas vs hard coal")
    ax.step(x, t["switch_gas_lignite"].clip(upper=cap), where="mid", color=colors["lignite"],
            label="Gas vs lignite")
    ax.step(x, t["eua"], where="mid", color=CO2, lw=2, label="EUA")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(min(-40, float(t[["switch_gas_hard_coal", "switch_gas_lignite"]].min().min()) - 5), cap)
    ax.set_title(f"Switching carbon price (axis capped at {cap})")
    ax.set_ylabel("EUR / tCO2")
    ax.legend(frameon=False)

    ax = axs[1, 0]
    xs = np.arange(len(ann))
    w = 0.26
    for i, k in enumerate(ORDER):
        ax.bar(xs + (i - 1) * w, ann[f"gen_share_below_srmc_{k}"] * 100, w, color=colors[k],
               label=NAMES[k].capitalize())
    ax.set_xticks(xs, [str(y) if y != ann.index[-1] else f"{int(y)}*" for y in ann.index])
    ax.set_ylabel("% of annual generation")
    ax.set_title("Actual generation in hours at or below modelled SRMC")
    ax.legend(frameon=False, fontsize=8)

    ax = axs[1, 1]
    pv = sens.pivot(index="lignite_fuel_eur_mwh_th", columns="lignite_efficiency", values="months_lignite_cheapest")
    im = ax.imshow(pv.to_numpy(), cmap="YlOrBr", aspect="auto", origin="lower",
                   vmin=0, vmax=len(t))
    ax.set_xticks(range(len(pv.columns)), [f"{c:.0%}" for c in pv.columns])
    ax.set_yticks(range(len(pv.index)), [f"{v:g}" for v in pv.index])
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = int(pv.iloc[i, j])
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > 0.6 * len(t) else "black")
    ax.grid(False)
    ax.set_xlabel("Lignite efficiency")
    ax.set_ylabel("Lignite fuel price, EUR / MWh_th")
    ax.set_title(f"Months lignite is cheapest of three (of {len(t)})")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(f"Lignite in the German fossil merit order, {t.index[0]} to {t.index[-1]}")
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    _footer(fig, "Lignite fuel and VOM: illustrative.")
    fig.savefig(path)
    plt.close(fig)


def run(m: pd.DataFrame, price: pd.Series, gen: pd.DataFrame, cfg: dict, res: Path, fig: Path) -> dict:
    import json
    t = three_fuel_monthly(m, cfg)
    h = hourly_three_fuel(price, gen, t)
    ann = annual_three_fuel(h, t)
    sens = sensitivity(m, price, cfg)
    check, stats = monthly_generation_check(h, t)
    out = t.join(check)
    out.index = out.index.astype(str)
    out.round(4).to_csv(res / "lignite_monthly.csv", index_label="month")
    ann.round(4).to_csv(res / "lignite_annual.csv")
    sens.round(4).to_csv(res / "lignite_sensitivity.csv", index=False)
    plot(t, h, ann, sens, fig / "lignite_three_fuel.png")
    return {
        "hours_used": len(h),
        "cheapest_months": {k: int((t["cheapest"] == k).sum()) for k in ORDER},
        "months_gas_cheaper_than_lignite": int((t["srmc_gas"] < t["srmc_lignite"]).sum()),
        "months_hard_coal_cheaper_than_lignite": int((t["srmc_hard_coal"] < t["srmc_lignite"]).sum()),
        "mean_switch_gas_hard_coal": round(float(t["switch_gas_hard_coal"].mean()), 2),
        "mean_switch_gas_lignite": round(float(t["switch_gas_lignite"].mean()), 2),
        "mean_switch_gas_both": round(float(t["switch_gas_both"].mean()), 2),
        "generation_check": {k: round(float(v), 4) for k, v in stats.items()},
        "annual": json.loads(ann.round(4).to_json(orient="index")),
    }
