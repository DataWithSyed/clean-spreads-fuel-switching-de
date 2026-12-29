# Clean Spark & Clean Dark Spreads and the Coal-to-Gas Fuel-Switching Carbon Price (Germany, 2019 – Oct 2026)

When is a gas plant cheaper to run than a coal plant, and how high does the EU carbon price have to be to make it so?
This repo answers that for **Germany (DE-LU bidding zone)** with **real public data**. It covers 68,664 hourly day-ahead
prices, monthly TTF gas and thermal-coal prices, ECB exchange rates, official German EUA auction averages (annual, and DEHSt quarterly for 2026) and actual
gas / hard-coal generation. From these it computes:

* monthly **short-run marginal costs (SRMC)** for a CCGT and a hard-coal unit (fuel + VOM + carbon),
* hourly **clean spark spreads (CSS)** and **clean dark spreads (CDS)**,
* the monthly **fuel-switching CO2 price**, the EUA level at which gas and coal SRMC are equal, together with an efficiency band,
* a **fleet-level switching curve**. Both fleets are split into efficiency bands, which gives the share of gas–coal capacity
  pairs in which gas is cheaper at a given EUA, and the EUA needed to switch 10 / 50 / 90 % of the fleet. This parameter-free
  driver is also tested against the gas share in and out of sample,
* an **EUA sweep** that shows how high a carbon price would have been needed each year for gas to beat coal,
* a **reality check** that tests whether the actual German merit order (gas share of gas + hard-coal output) follows the modelled SRMC gap,
* a **statistical model of the gas share vs. the spread** (saturating regression with HAC errors) and an honest
  **out-of-sample forecast test** against naive baselines,
* the **hour-of-day shape** of spreads (solar cannibalisation) and a simple hourly **spread-option gross margin**,
* a test of whether the spread effect **survives heat-demand, wind/solar and import controls** (DWD temperature, Energy-Charts),
  in sample and out of sample,
* a **dispatch-constrained valuation** of a 1 MW CCGT and hard-coal unit (minimum stable generation, part-load
  efficiency, minimum up/down times, start costs) by exact dynamic programming, under perfect foresight and under
  day-by-day commitment, to show how much of that free-switching margin a real unit can actually capture,
* a **three-fuel comparison with lignite** (assumed mine-mouth costs, sensitivity grid and actual hourly generation).

> Plant parameters (efficiencies, VOM, coal freight) are **illustrative fleet assumptions**, not data for a specific unit.
> Everything else comes from the cited public sources. This is an analysis/teaching project. It is not a trading signal
> and it makes no claim about real-world trading performance.

---

## Key results (from `python run_all.py`)

Base case: CCGT 50 % efficiency (0.404 tCO2/MWh_e), hard coal 38 % (0.896 tCO2/MWh_e).

| Year | DE-LU baseload €/MWh | TTF gas €/MWh_th | Coal €/MWh_th (delivered) | EUA €/t (DE auction avg.) | Mean switching price €/t | Months gas < coal | Mean CSS €/MWh | Mean CDS €/MWh | Hours CSS > 0 | Hours CDS > 0 | Flex GM gas k€/MW | Flex GM coal k€/MW |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2019 | 37.7 | 14.6 | 10.7 | 24.66 | -1.0 | 12/12 | -4.0 | -16.7 | 39 % | 8 % | 29 | 5 |
| 2020 | 30.5 | 9.6 | 9.8 | 24.59 | -16.2 | 12/12 | -1.2 | -21.2 | 48 % | 8 % | 44 | 7 |
| 2021 | 96.8 | 47.1 | 16.0 | 52.47 | 102.7 | 6/12 | -21.6 | 3.5 | 26 % | 33 % | 65 | 212 |
| 2022 | 235.4 | 132.1 | 34.4 | 80.40 | 349.6 | 0/12 | -64.5 | 68.7 | 26 % | 66 % | 165 | 786 |
| 2023 | 95.2 | 41.4 | 17.4 | 83.68 | 72.3 | 8/12 | -23.9 | -29.5 | 28 % | 22 % | 60 | 48 |
| 2024 | 78.5 | 34.6 | 15.6 | 65.01 | 54.1 | 8/12 | -19.5 | -24.8 | 26 % | 23 % | 71 | 69 |
| 2025 | 89.3 | 36.4 | 13.6 | 73.86 | 72.1 | 8/12 | -15.7 | -16.7 | 36 % | 33 % | 89 | 90 |
| 2026 (Jan–Oct) | 114.0 | 53.5 | 13.3 | 78.63* | 143.2 | 2/10 | -27.6 | 4.5 | 35 % | 57 % | 78 | 197 |

\*Mean of the monthly EUA built from the DEHSt quarterly 2026 VWAPs (Q1 75.95, Q2 76.12, Q3 82.52 €/t). No Q4 figure was found, so October carries Q3 and is flagged `carried` in `results/fleet_switching_monthly.csv`. "Flex GM" is the sum of positive hourly clean spreads for a perfectly
flexible 1 MW unit (no start costs, ramping or outages), so it is an upper bound and not a plant P&L.

**What the data says**

* **Gas beat coal in 56 of 94 months.** At base efficiencies the switching price ranged from **−31.7 €/t (May 2020)**,
  when gas was cheaper than coal even before carbon, to **738.8 €/t (Aug 2022)** at the height of the gas crisis, when no
  plausible EUA could restore gas ahead of coal (0/12 months in 2022).
* **2023–2025 sat right at the switching point.** The average switching price (54–72 €/t) was close to the EUA (65–84 €/t),
  so the gas/coal ranking flipped month to month, and gas was cheaper in 8 of 12 months each year.
  In 2024 an EUA of only **47 €/t** would have been enough for gas to win half the months. In 2023 and 2025 it would have taken ~66–67 €/t.
* **2026 has swung back to coal.** World Bank TTF prices jumped from about 32–34 €/MWh_th (Jan–Feb) to 45–54 €/MWh_th (Mar–Jul), 62 in Aug, 75 in Sep and **87 €/MWh_th in Oct**. That pushed the switching price
  to 229.7 €/t in Sep and **273.1 €/t in Oct 2026**, 3.3× the Q3 EUA of 82.52 €/t. Gas was cheaper only in Jan–Feb. Getting gas ahead of coal in half of the 2026 months would
  have needed an EUA of about **119 €/t**. The higher Q3 EUA (82.52 vs the 76.02 H1 proxy used before) flips no month.
* **The real merit order follows the spread.** Across 94 months, the gas share of gas + hard-coal generation
  (Energy-Charts actual output) has a Spearman ρ of **0.49** with the modelled coal-minus-gas SRMC gap. After removing each year's mean,
  which controls for slow structural change such as coal-plant closures, ρ rises to **0.59**. The gas share averaged **61.1 %** in months where gas was cheaper
  and **52.6 %** where coal was cheaper.
* **The spread explains the gas share, but does not help forecast it beyond last month's value.** A saturating fit
  `share = a + b·tanh(gap / 30 €/MWh) + controls` gives b = **10.8 pp** (Newey-West s.e. 1.8, t = 6.1) even with
  month-of-year and year fixed effects (R² 0.72), i.e. about **0.36 pp of gas share per €/MWh** near the switching point
  and **≈13 pp** between a month where coal is 20 €/MWh cheaper and one where gas is 20 €/MWh cheaper. Out of sample
  (one month ahead, Jan 2021 – Oct 2026, refitted each month on past data only), adding the tanh gap to last month's share
  does not beat an AR(1) on the share alone (RMSE **6.39 vs 6.32 pp**). AR(1) is only **2.4 %** better than plain
  persistence (6.47 pp), and gap-only models are worse (7.61 pp). The fleet switching curve does better (next bullet). So the spread is a real driver, but month to month
  the share is mostly persistent and the rest is driven by things this data does not contain (CHP heat demand,
  outages, wind/solar, imports, closures). A later extension adds heat, wind/solar and imports: they are significant in sample but do not improve the out-of-sample nowcast (see below).
* **A real CCGT captures only 53–77 % of the free-switching margin, and less since 2023.** With minimum stable
  generation (CCGT 45 %, coal 40 %), part-load efficiency loss, minimum up/down times (4 h / 8 h) and start costs
  (NREL warm-start wear-and-tear + start fuel and its CO2), the perfect-foresight CCGT gross margin is **127.7 k€/MW**
  in 2022 (77 % of the 165.4 k€/MW bound) but only **31.8–53.9 k€/MW in 2023–2025 (53–61 %)**. Committing one
  day at a time without looking past midnight loses another 1–8 pp (2.6–3.9 pp in 2023–2026; 2025: **50.4 k€/MW**, 57 %). The optimal
  CCGT schedule went from **39–47 starts a year in 2019–2022 to 95–102 in 2024–2025**, with the average run falling
  from 38–94 h to 22–30 h per start, and start costs now take **20–25 %** of its energy margin (9–17 % before 2023).
  Coal kept 94–96 % of its bound in 2021–2022, when spreads were wide and it ran long blocks (150–160 h per start), but 44–61 % in 2023–2025. Doubling or halving the
  start cost changes the 2025 CCGT margin by −7.5 % / +5.9 % but the number of starts by −47 % / +36 % (54 / 139 vs 102),
  so the start-cost assumption mainly moves *how* the unit runs, less *what it earns*.
* **The fleet switching curve: 0 % of the gas–coal fleet switched in Jul–Oct 2026, and it is a better forecast driver.**
  Both fleets are split into 10 ILLUSTRATIVE efficiency bands (CCGT 45–58 %, coal 35–45 %). The capacity-weighted share of gas–coal
  pairs in which gas is cheaper, at the actual EUA, averaged **61 / 60 / 50 %** in 2023 / 2024 / 2025 but only **14 %** in 2026, and
  **0 %** from Jul to Oct 2026. Even the most efficient CCGT against the oldest coal unit needed 89–180 €/t, and switching half
  the pairs needed **285.8 €/t in Oct 2026** (10–90 %: 217–386 €/t), against 62 €/t in Oct 2025. As a regressor, this share
  (no fitted scale) explains about as much in sample as the tuned tanh gap (within-year R² 0.71 vs 0.72; 13.6 pp per unit share,
  HAC s.e. 2.5). Out of sample it is the **best forecaster tested**: last month's share + fleet share + trend reaches RMSE
  **5.69 pp**, against 6.32 for AR(1) (−9.9 %) and 6.47 for persistence (−12.0 %). It is better in 5 of 6 years (2021 slightly worse),
  and the gap-only static model improves from 7.61 to 6.50 pp. The gain is **not statistically significant** on 70 months
  (Diebold–Mariano on squared errors: p = 0.10 vs AR(1), 0.18 vs the tanh ARX, 0.11 static vs static), so treat it as a
  promising, not a proven, improvement.
* **The price signal survives weather, renewables and imports, but those controls do not improve the forecast (negative result).**
  To test the omitted drivers named in earlier limitations, three monthly fundamentals were added: a heat-demand proxy
  max(15 °C − T, 0) from the DWD Germany area-mean temperature (it tracks Eurostat monthly heating degree days with
  r = **0.993** over the 84 months 2019–2025 where both exist), the wind + solar share of load (25.7–59.0 %), and the net-import
  share of load (−16.0 to +16.1 %, both Energy-Charts). In sample, the fleet switched share stays strongly significant:
  **11.7 pp per unit share (t 5.0)** with month and year fixed effects, down from 13.6 pp (t 5.4) without the controls,
  and 14.1 pp (t 6.1) vs 17.9 pp with only a trend. Net imports are the strongest new driver (+0.63 pp of gas share per pp
  of load, t 3.1 with fixed effects, ≈ +4.3 pp per SD); more wind and solar goes with a higher gas share of gas + coal
  (+0.16 pp per pp, t 1.4 with fixed effects, t 2.3 with trend only). The heat proxy is not significant once month
  effects absorb seasonality (t 0.8). R² rises only from 0.71 to 0.74. **Out of sample the controls hurt**: the
  conditional nowcast with the same month's realised fundamentals has RMSE **6.17 pp vs 5.69** for the fleet ARX without them
  (DM p = 0.12), and with calendar-month averages in place of the unknown month's fundamentals it falls to **7.84 pp**
  (bias −4.5 pp, DM p < 0.001). The averages are stale because the wind/solar share rose and Germany moved from net exporter
  to net importer and back. Adding the fundamentals to AR(1) changes nothing (6.35 vs 6.32, p = 0.92). With 3 extra
  parameters and 24–93 training months the gain in fit does not carry over, so the **fleet ARX stays the recommended
  nowcast**.
* **Solar is reshaping the spreads.** In 2026 (Jan–Oct) the average midday (13:00) clean spark spread is about **−98 €/MWh**, while the evening
  peak (20:00) is about **+34 €/MWh**. Thermal value now sits in the evening ramp, which is also where BESS competes.

### Lignite: three-fuel merit order

With illustrative lignite assumptions (36 % efficiency, 4 €/MWh_th fuel, 4 €/MWh_e VOM), **lignite is the cheapest of lignite,
hard coal and gas in 73 of 94 months**; gas is cheapest in 21. Gas needs on average **131.0 €/t** to beat lignite,
versus 96.1 €/t to beat hard coal. Across 24 sensitivity cases, lignite is cheapest in 16–91 months.
Lignite generated 36.3 % of its output in hours at or below its modelled SRMC, and its monthly share is almost uncorrelated
with its cost advantage over gas (ρ = 0.10). Full method, annual table and limitations: [docs/LIGNITE.md](docs/LIGNITE.md).

### Figures

**Fuel-switching CO2 price vs. EUA**. Green shading marks months where gas SRMC < coal SRMC:
![Fuel-switching carbon price](figures/fuel_switching_price.png)

**SRMC build-up (fuel + VOM, carbon) vs. monthly baseload power price**
![SRMC gas vs coal](figures/srmc_gas_vs_coal.png)

**Monthly clean spark & clean dark spreads (baseload and peak)**
![Clean spreads](figures/clean_spreads_monthly.png)

**EUA needed for gas to beat coal, by year** (dots mark the actual German auction average)
![EUA sweep](figures/eua_sweep_gas_vs_coal.png)

**Reality check: actual gas share vs. modelled SRMC gap**
![Gas share vs SRMC gap](figures/gas_share_vs_srmc_gap.png)

**Statistical model of the gas share and out-of-sample forecast check**
![Gas share model](figures/gas_share_model.png)

**Dispatch-constrained value vs. the free-switching bound** (top), share captured and CCGT starts vs. start cost (bottom)
![Dispatch-constrained value](figures/dispatch_constrained_value.png)

**Fleet switching curve** (share of gas–coal capacity pairs where gas is cheaper vs EUA; EUA needed to switch 10–90 % of pairs)
![Fleet switching curve](figures/fleet_switching_curve.png)

**Gas share with fundamental controls** (heat proxy, wind + solar, net imports): effect sizes and out-of-sample RMSE.

![Gas share fundamentals](figures/gas_share_fundamentals.png)

**Spreads by hour of day** (solar cannibalisation of midday hours)
![Hour of day](figures/spreads_hour_of_day.png)

**Upper-bound hourly spread-option gross margin**
![Gross margin](figures/spread_option_gross_margin.png)

**Lignite in the three-fuel merit order**
![Lignite three-fuel analysis](figures/lignite_three_fuel.png)

---

## Method

Per MWh of electricity (MWh_e), for technology *x* ∈ {gas, coal}, with fuel price *p* (€/MWh_th), net efficiency η,
fuel emission factor EF (tCO2/MWh_th) and variable O&M:

```
fuel cost          F_x  = p_x / η_x + VOM_x                       [€/MWh_e]
carbon intensity   c_x  = EF_x / η_x                              [tCO2/MWh_e]
SRMC               S_x  = F_x + EUA · c_x
clean spark spread CSS  = P_DA − S_gas          clean dark spread  CDS = P_DA − S_coal
switching price    EUA* = (F_gas − F_coal) / (c_coal − c_gas)      gas is cheaper ⇔ EUA > EUA*
```

* **Fuel conversion.** TTF $/MMBtu × 3.412142 MMBtu/MWh ÷ (USD per EUR). Coal: (FOB Richards Bay $/t + 12 $/t freight to ARA/plant)
  ÷ (USD per EUR) ÷ 6.978 MWh_th/t (6,000 kcal/kg NAR).
* **Timing.** Hourly DE-LU day-ahead prices (15-min products from Oct 2025 are averaged to hours, Europe/Berlin time) are
  combined with that month's fuel prices and that year's EUA average. For 2026 the EUA is quarterly (DEHSt Q1–Q3), and October carries Q3.
* **Switching band.** The easiest switch is an efficient CCGT (58 %) vs. an old coal unit (35 %). The hardest is an old CCGT (45 %) vs. an efficient coal unit (45 %).
* **EUA sweep.** For each year, the share of months with S_gas < S_coal is computed for a flat EUA from 0 to 150 €/t.
* **Reality check.** Monthly mean gas and hard-coal net generation (Energy-Charts public net generation) is used to form the gas share of gas + hard coal,
  which is then rank-correlated with S_coal − S_gas. This two-fuel check excludes lignite because it has no traded fuel price; the separate
  [lignite analysis](docs/LIGNITE.md) uses assumed mine-mouth costs.
* **Gas-share model** (`src/spreads/regression.py`). Gas share (pp) is regressed on `tanh(gap / s)`, where gap = coal SRMC − gas SRMC,
  because switching saturates (the 2022 gap reached −324 €/MWh). Four specifications: + linear trend; + month-of-year + trend;
  + month-of-year + year fixed effects (explanatory only); + last month's share + trend (ARX). Standard errors are
  Newey-West (3 lags). The scale s is picked from {10, 20, 30, 50, 100} €/MWh by in-sample fit (30 in the full sample).
  **Forecast test:** expanding window starting Jan 2021 (24 training months), refitted every month on past data only, with s
  re-selected inside each training window; the gap of the predicted month is treated as known (a nowcast given that month's
  fuel and carbon prices). Baselines: persistence (last month), AR(1), same-calendar-month mean. A leave-one-year-out
  check of the trend model is also written (`results/gas_share_leave_one_year_out.csv`; RMSE 4.4–11.3 pp by year, worst 2020).

* **Fleet switching curve** (`src/spreads/fleet_switch.py`). Gas and coal fleets are each split into 10 equal-capacity
  efficiency bands spread uniformly over the switching-band range. Each pair (i, j) has its own switching price
  EUA*_ij = (F_gas,i − F_coal,j) / (c_coal,j − c_gas,i), and the switched share F(E) is the empirical CDF of EUA*_ij at E.
  This equals the probability that a random MW of gas is cheaper than a random MW of hard coal. Its 10 / 50 / 90 % quantiles give
  the EUA needed to switch that share of pairs. In the gas-share regression and forecast test, F replaces tanh(gap / s). It
  needs no scale, so nothing is tuned inside the training windows. A Diebold–Mariano test (Newey-West, 3 lags) compares squared errors.
* **Fundamental controls** (`src/spreads/fundamentals.py`). Heat proxy = max(15 °C − T_month, 0), from the DWD monthly
  area-mean temperature for Germany (15 °C is the heating threshold in the Eurostat degree-day definition; a monthly mean is
  used because the period needs no daily data, and it is validated against Eurostat `nrg_chdd_m` HDD for Germany, which
  ends in Dec 2025). Wind (onshore + offshore) + solar and net cross-border trading (positive = import) are monthly mean MW from
  the Energy-Charts `public_power` files, divided by mean load. `<spec>_fund` adds the three to a spec. Full-sample fits use
  Newey-West s.e. (3 lags). The out-of-sample test uses the same expanding window as above, in two versions: *conditional*
  (this month's realised fundamentals, like the prices) and *ex ante* (each fundamental replaced by its same-calendar-month
  mean in the training window).
* **Dispatch-constrained value** (`src/spreads/dispatch.py`). Per MW of capacity, the unit is either off or on
  between minimum stable generation P_min and full load. Heat input is linear in output: at P_min the efficiency is
  η_full − Δη, and the incremental heat rate above P_min is set so that full load has η_full. When on, output is
  P_min, or full load if the price exceeds the incremental cost (fuel + CO2 + VOM); this is optimal for a
  linear cost curve. A start costs wear-and-tear C&M (€/MW) plus start fuel (MWh_th/MW) priced at fuel + CO2.
  The commitment state (on for k hours / off for k hours, up to the minimum up/down time) is solved exactly by
  backward dynamic programming over each calendar year (**perfect foresight**). In the **day-by-day** case each
  Europe/Berlin delivery day (23/25 h on DST days) is optimised using only that day's prices, with the state and
  counters carried over midnight and no value placed on later days. The free-switching bound is the existing
  "flex GM": full-load clean spread summed over positive hours. Tests check the DP against brute-force enumeration.

## Assumptions

| Parameter | Value | Source |
|---|---|---|
| CCGT efficiency (base / band) | 50 % / 45–58 % | ILLUSTRATIVE fleet values |
| Hard-coal efficiency (base / band) | 38 % / 35–45 % | ILLUSTRATIVE fleet values |
| Gas emission factor | 56.1 kgCO2/GJ = 0.20196 tCO2/MWh_th | IPCC 2006 Guidelines, Vol. 2, Table 2.2 |
| Coal emission factor | 94.6 kgCO2/GJ = 0.34056 tCO2/MWh_th (other bituminous coal) | IPCC 2006 Guidelines, Vol. 2, Table 2.2 |
| Coal calorific value | 6,000 kcal/kg NAR | World Bank Pink Sheet series definition |
| Coal freight + handling to plant | 12 $/t | ILLUSTRATIVE |
| Lignite efficiency / fuel / VOM | 36 % / 4 €/MWh_th / 4 €/MWh_e; sensitivity over 32–43 % and 0–12 €/MWh_th | ILLUSTRATIVE |
| Lignite emission factor | 101 kgCO2/GJ = 0.3636 tCO2/MWh_th | IPCC 2006 Guidelines, Vol. 2, Table 2.2 |
| VOM gas / coal | 2.5 / 4.0 €/MWh_e | ILLUSTRATIVE |
| Gas hub-to-plant cost | 0 €/MWh_th (TTF = delivered) | ILLUSTRATIVE |
| EUA | annual German average auction price (table above); 2026 quarterly VWAP Q1 75.95 / Q2 76.12 / Q3 82.52 €/t, Oct 2026 = Q3 carried | DEHSt / EEX; DEHSt quarterly reports 2026 |
| Fleet efficiency distribution (switching curve) | 10 equal-capacity bands, uniform over CCGT 45–58 % and coal 35–45 % | ILLUSTRATIVE (not a unit list) |
| Min stable generation CCGT / coal | 45 % / 40 % of capacity | ILLUSTRATIVE |
| Part-load efficiency drop at P_min CCGT / coal | 6 pp (50 → 44 %) / 4 pp (38 → 34 %) | ILLUSTRATIVE |
| Min up / min down time CCGT / coal | 4 h / 4 h, 8 h / 8 h | ILLUSTRATIVE |
| Start wear-and-tear cost CCGT / coal | 55 / 65 € per MW per start | Kumar et al. (2012), *Power Plant Cycling Costs*, NREL/SR-5500-55433, Table 1-1: median lower-bound warm-start C&M cost, gas CC and large sub-critical coal (2011 $/MW, used as €/MW without adjustment; sensitivity ×0–4) |
| Start fuel CCGT / coal | 1.5 / 4.0 MWh_th per MW per start | ILLUSTRATIVE |

All values are in [`config/assumptions.yaml`](config/assumptions.yaml). Edit it and re-run to test your own fleet.

---

## Data sources & licences

| Data | Source | Licence / terms |
|---|---|---|
| DE-LU hourly/15-min day-ahead price | [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE), `/price?bzn=DE-LU`; original data Bundesnetzagentur / SMARD.de | **CC BY 4.0** (as stated in the API response) |
| Germany public net generation by fuel (gas, hard coal, lignite) | [Energy-Charts API](https://api.energy-charts.info/), `/public_power?country=de` | **CC BY 4.0** (Energy-Charts API data licence: "Unless stated otherwise … CC BY 4.0", attribution Energy-Charts.info) |
| Monthly Natural gas, Europe (TTF) and Coal, South African (FOB Richards Bay, 6,000 kcal/kg NAR), USD | World Bank, [Commodity Price Data (The Pink Sheet)](https://www.worldbank.org/en/research/commodity-markets), monthly historical file, updated 3 Nov 2026 (data through Oct 2026) | World Bank [Terms of Use for Datasets](https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets) (attribution). The World Bank notes that some South African coal months in 2022–2024 are estimates. |
| Monthly USD per EUR reference rate | [ECB Data Portal](https://data.ecb.europa.eu/), series `EXR.M.USD.EUR.SP00.A` | ECB statistics reuse policy (free reuse with source acknowledged) |
| Annual average EUA auction price, Germany, 2019–2025 | DEHSt (German Emissions Trading Authority at UBA), ["Versteigerungsergebnisse seit 2012"](https://www.dehst.de/DE/Themen/EU-ETS-1/EU-ETS-1-Informationen/Versteigerung/versteigerung_node.html), source EEX/DEHSt | Individual figures cited as reference values |
| 2026 quarterly EUA VWAP (Q1 75.95, Q2 76.12, Q3 82.52 €/t) | DEHSt, *German Auctioning of Emission Allowances*, quarterly reports Q1, Q2 and Q3 2026 | Individual figures cited as reference values |
| Germany monthly area-mean air temperature, 1881–Oct 2026 | Deutscher Wetterdienst, [Climate Data Center, regional averages](https://opendata.dwd.de/climate_environment/CDC/regional_averages_DE/monthly/air_temperature_mean/) (`regional_averages_tm_MM.txt`, column *Deutschland*) | DWD open data, source to be credited ("Quelle: Deutscher Wetterdienst") |
| Germany monthly heating degree days (validation only, 2019–2025) | Eurostat `nrg_chdd_m` | Eurostat reuse policy (free reuse with acknowledgement) |
| Germany wind, solar, load, cross-border trading | [Energy-Charts API](https://api.energy-charts.info/), `/public_power?country=de` (same files as above) | **CC BY 4.0** |
| CO2 emission factors | IPCC (2006), *2006 IPCC Guidelines for National Greenhouse Gas Inventories*, Vol. 2, Ch. 2, Table 2.2 | Cited values |

**No raw data is redistributed.** `run_all.py` downloads the source files into `data/raw/`, which is git-ignored.
`results/` contains only derived, aggregated outputs. Figures and derived tables carry the attribution above.

---

## How to run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py              # first run downloads ~45 MB into data/raw/ (cached), then ~5 s
python run_all.py --refresh    # force re-download
pytest -q                      # 44 unit tests
```

Outputs: `results/summary.json` (headline numbers), `results/annual_summary.csv`, `results/monthly_srmc_switching.csv`,
`results/monthly_generation_vs_spread.csv`, `results/css_hour_of_day.csv`, `results/cds_hour_of_day.csv`,
`results/gas_share_regression.csv`, `results/gas_share_forecast_oos.csv`, `results/gas_share_forecast_scores.csv`,
`results/gas_share_leave_one_year_out.csv`, `results/dispatch_constrained_value.csv`,
`results/dispatch_start_cost_sensitivity.csv`, `results/fleet_switching_monthly.csv`, `results/fleet_switching_annual.csv`,
`results/fleet_switching_curves.csv`, `results/gas_share_regression_fleet_driver.csv`,
`results/gas_share_forecast_scores_fleet_vs_tanh.csv`, `results/gas_share_forecast_rmse_by_year_fleet_vs_tanh.csv`,
`results/monthly_fundamentals.csv`, `results/gas_share_regression_fundamentals.csv`,
`results/gas_share_forecast_oos_fundamentals.csv`, `results/gas_share_forecast_scores_fundamentals.csv`,
`results/gas_share_forecast_rmse_by_year_fundamentals.csv`, `results/lignite_monthly.csv`, `results/lignite_annual.csv`, `results/lignite_sensitivity.csv`, `results/run_log.txt`, and the twelve figures in `figures/`.

## Repository layout

```
config/assumptions.yaml   # plant parameters, emission factors, EUA reference prices (all tagged by source)
src/spreads/
  data.py                 # download + cache: Energy-Charts, World Bank Pink Sheet, ECB FX
  model.py                # SRMC, clean spreads, switching price, EUA sweep, generation check
  regression.py           # gas share vs SRMC gap: HAC regression, expanding-window forecast test
  dispatch.py             # unit commitment DP: min stable gen, part load, min up/down, start costs
  fleet_switch.py         # efficiency-band fleet switching curve (pair switching prices, switched share)
  fundamentals.py         # DWD heat proxy, wind/solar and net-import shares, Eurostat HDD check
  lignite.py              # three-fuel merit order with lignite, sensitivity and actual generation
  plots.py                # figures
run_all.py                # end-to-end pipeline
tests/test_model.py       # unit tests (unit conversions, SRMC equality at EUA*, band ordering, sweep, regression)
tests/test_dispatch.py    # DP vs brute force, bound ordering, part-load curve, DST day blocks
tests/test_fleet_switch.py  # bands, pair prices vs plant formula, CDF vs brute force, quarterly EUA, DM test
tests/test_fundamentals.py  # DWD parser, heat proxy, coefficient recovery, ex-ante nowcast ignores target-month data
tests/test_lignite.py     # three-fuel switching thresholds, inverse costs, hourly aggregation, sensitivity
```

## Limitations

* **Monthly fuel prices and annual (2026: quarterly) EUA averages** stand in for the daily forward/spot prices that plants actually hedge against.
  Intra-month moves, hedging and contract structures are ignored, and October 2026 carries the Q3-2026 EUA.
  A monthly EUA series would be better, but no free, openly licensed one was found when checked (Oct 2026): Ember's
  carbon-price charts use Montel data that is not downloadable, ICAP's downloadable weekly series is ICE data under
  ICAP's terms of use, and EEX end-of-day files are a paid product. DEHSt's quarterly auction reports are now used for 2026.
* **The gas-share model is a correlational time-series fit on 93 monthly points.** The tanh scale was chosen by fit, the
  crisis year 2022 has high leverage, and even with the heat, wind/solar and import controls the model leaves out outages, closures and CHP heat contracts, so the
  coefficients describe association, not a causal switching elasticity.
* **Generic plants.** Real fleets have a distribution of efficiencies, part-load penalties, start-up costs, minimum stable
  generation, must-run CHP heat obligations, gas transport/storage costs and coal logistics. The switching band shows only part of this spread.
* **South African FOB coal + fixed freight** is a proxy for the API2 (CIF ARA) price that German plants reference. Freight
  actually varies over time.
* **Gross margin.** The "flex GM" is an upper bound (free switching, perfect foresight). The dispatch-constrained
  values are more realistic but still use day-ahead prices only, full availability (no outages or maintenance), one
  start type (no hot/warm/cold distinction), no ramp limits, no CHP heat obligation, and monthly fuel / annual EUA
  prices. They ignore intraday, balancing and capacity revenues, and the plant parameters are illustrative.
* **The generation check is correlational.** Gas share is also driven by CHP heat demand, outages, coal phase-out
  (reserve and closures), grid constraints and imports. The within-year ρ partly controls for structural trends but is not causal.
* **The fleet switching curve uses an assumed uniform efficiency spread**, not the real German unit list. It ignores CHP heat
  obligations, fuel contracts and plant-specific logistics, and it weights all gas–coal pairs equally.
* Lignite is analysed separately with **assumed constant fuel and operating costs**; see [docs/LIGNITE.md](docs/LIGNITE.md) for sensitivity and limitations. It remains outside the gas-share regressions and fleet switching curve.
* Educational/portfolio model. It is not validated against any specific asset and is not investment or trading advice.

## License

Code: MIT © 2026 Syed Muhammad Taha Nasir. See [LICENSE](LICENSE). Third-party data stays under the terms listed above.
