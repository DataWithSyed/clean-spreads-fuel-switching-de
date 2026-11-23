"""Monthly fundamental drivers of the German gas share that the price-only models leave out.

* **Heat demand proxy** from the Deutscher Wetterdienst (DWD) Climate Data Center monthly area-mean air temperature
  for Germany (``regional_averages_tm_MM.txt``, column ``Deutschland``; open data, "Quelle: Deutscher Wetterdienst").
  ``heat_k = max(15 - T_month, 0)`` in kelvin, the heating threshold used in the Eurostat degree-day definition.
  It is a monthly-mean proxy (no daily data), so it is checked against Eurostat monthly HDD (``nrg_chdd_m``, DE)
  where both exist.
* **Wind + solar share of load** and **net imports share of load** from the same Energy-Charts ``public_power``
  files the generation check already uses (``Wind onshore`` + ``Wind offshore`` + ``Solar``, ``Load``,
  ``Cross border electricity trading``).

All three are *realised* values for the month, so models that use them are conditional nowcasts ("given this month's
weather and renewables"), exactly like the existing models are conditional on this month's fuel and carbon prices.
"""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd

from . import data

DWD_URL = ("https://opendata.dwd.de/climate_environment/CDC/regional_averages_DE/monthly/air_temperature_mean/"
           "regional_averages_tm_{mm:02d}.txt")
EUROSTAT_HDD = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_chdd_m?geo=DE&indic_nrg=HDD"
                "&format=JSON&lang=EN&sinceTimePeriod=2019-01")
HEAT_BASE_C = 15.0

SYSTEM_COLS = {"Wind onshore": "wind_on", "Wind offshore": "wind_off", "Solar": "solar", "Load": "load",
               "Cross border electricity trading": "net_import"}


def parse_dwd_monthly(text: str) -> pd.Series:
    """Parse one DWD regional-average monthly file into a Series of Germany-mean temperature (degC) by month."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    hdr = next(i for i, ln in enumerate(lines) if ln.startswith("Jahr"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df[pd.to_numeric(df["Jahr"], errors="coerce").notna()]
    idx = pd.PeriodIndex([f"{int(y)}-{int(m):02d}" for y, m in zip(df["Jahr"], df["Monat"])], freq="M")
    return pd.Series(pd.to_numeric(df["Deutschland"], errors="coerce").to_numpy(), index=idx, name="temp_c")


def load_temperature(refresh: bool = False) -> pd.Series:
    parts = []
    for mm in range(1, 13):
        f = data._get(DWD_URL.format(mm=mm), data.RAW / f"dwd_tm_{mm:02d}.txt", refresh)
        parts.append(parse_dwd_monthly(f.read_text(encoding="latin-1")))
    return pd.concat(parts).sort_index()


def heat_proxy(temp_c: pd.Series, base: float = HEAT_BASE_C) -> pd.Series:
    return (base - temp_c).clip(lower=0.0).rename("heat_k")


def load_eurostat_hdd(refresh: bool = False) -> pd.Series:
    f = data._get(EUROSTAT_HDD, data.RAW / "eurostat_nrg_chdd_m_DE.json", refresh)
    d = json.loads(f.read_text())
    tidx = d["dimension"]["time"]["category"]["index"]
    inv = {v: k for k, v in tidx.items()}
    vals = {inv[int(k)]: v for k, v in d["value"].items()}
    s = pd.Series(vals)
    s.index = pd.PeriodIndex(s.index, freq="M")
    return s.sort_index().rename("hdd_eurostat")


def load_system(start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Monthly mean MW of wind, solar, load and net cross-border trading from the cached Energy-Charts files."""
    parts = []
    for y in data._years(start, end):
        s, e = max(pd.Timestamp(start), pd.Timestamp(f"{y}-01-01")), min(pd.Timestamp(end), pd.Timestamp(f"{y}-12-31"))
        f = data._get(f"{data.EC_BASE}/public_power?country=de&start={s:%Y-%m-%d}&end={e:%Y-%m-%d}",
                      data.RAW / f"public_power_de_{y}.json", refresh)
        d = json.loads(f.read_text())
        idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True).tz_convert(data.TZ)
        cols = {SYSTEM_COLS[p["name"]]: p["data"] for p in d["production_types"] if p["name"] in SYSTEM_COLS}
        parts.append(pd.DataFrame(cols, index=idx, dtype="float64"))
    g = pd.concat(parts).sort_index()
    g = g[~g.index.duplicated()].loc[start:end]
    m = g.groupby(g.index.tz_localize(None).to_period("M")).mean()
    return m


def monthly_fundamentals(start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    temp = load_temperature(refresh)
    sysm = load_system(start, end, refresh)
    out = pd.DataFrame(index=sysm.index)
    out["temp_c"] = temp.reindex(out.index)
    out["heat_k"] = heat_proxy(out["temp_c"])
    out["vres_share_pct"] = 100 * (sysm["wind_on"] + sysm["wind_off"] + sysm["solar"]) / sysm["load"]
    out["net_import_share_pct"] = 100 * sysm["net_import"] / sysm["load"]
    return out


def validate_heat_proxy(heat: pd.Series, hdd: pd.Series) -> dict:
    j = pd.concat([heat, hdd], axis=1, join="inner").dropna()
    days = j.index.days_in_month.to_numpy()
    x = j.iloc[:, 0].to_numpy() * days          # proxy degree-days in the month
    y = j.iloc[:, 1].to_numpy()
    r = float(np.corrcoef(x, y)[0, 1])
    b = float(np.polyfit(x, y, 1)[0])
    return {"n_months": int(len(j)), "first": str(j.index[0]), "last": str(j.index[-1]), "pearson_r": r,
            "slope_hdd_per_proxy_degday": b}
