# Lignite in the three-fuel merit order

Lignite produced **660.8 TWh** of German public net generation from January 2019 to October 2026,
more than gas (384.2 TWh) or hard coal (294.8 TWh). This analysis adds
lignite to the coal-versus-gas comparison. The existing two-fuel calculations and regressions are unchanged.

## Method

* Lignite: **36 %** net efficiency, fuel **4 €/MWh_th**, VOM **4 €/MWh_e**. These three are **illustrative assumptions**, because lignite has no traded market price.
  Non-carbon cost = 4 / 0.36 + 4 = **15.1 €/MWh_e**.
* IPCC 2006 default emission factor for lignite: 101 kgCO2/GJ = 0.3636 tCO2/MWh_th, giving **1.010 tCO2/MWh_e**
  (hard coal 0.896, CCGT 0.404 at base efficiencies).
* Gas and hard coal use the same monthly inputs as the rest of the project (see [README](../README.md#method)).
* For each pair, the switching carbon price is (F_lower-carbon − F_higher-carbon) / (c_higher-carbon − c_lower-carbon).
  Gas is the cheapest of all three above the **maximum** of its two pairwise switching prices, because gas has the lowest carbon intensity.
* The monthly file also reports the lignite non-carbon cost at which lignite would equal gas or hard coal at the recorded EUA.
  This inverse value does not depend on the assumed lignite fuel price.
* Actual hourly Energy-Charts generation is compared with the day-ahead price. CO2 is estimated as generation × full-load carbon intensity for the three fuels only.

## Results

| Year | Gas SRMC €/MWh | Hard coal SRMC €/MWh | Lignite SRMC €/MWh | Months lignite cheapest | EUA for gas vs hard coal €/t | EUA for gas vs lignite €/t | Hours lignite spread > 0 | Lignite flex GM k€/MW | Lignite generation at or below SRMC |
|---|---|---|---|---|---|---|---|---|---|
| 2019 | 41.7 | 54.4 | 40.0 | 7/12 | -1.0 | 27.4 | 43% | 36.0 | 49.3% |
| 2020 | 31.6 | 51.7 | 39.9 | 3/12 | -16.2 | 10.9 | 26% | 23.1 | 64.1% |
| 2021 | 118.0 | 93.2 | 68.1 | 8/12 | 102.7 | 134.7 | 57% | 336.9 | 37.1% |
| 2022 | 299.2 | 166.6 | 96.3 | 12/12 | 349.6 | 415.1 | 85% | 1272.6 | 9.2% |
| 2023 | 119.2 | 124.8 | 99.6 | 11/12 | 72.3 | 115.9 | 48% | 129.9 | 38.3% |
| 2024 | 98.0 | 103.3 | 80.8 | 11/12 | 54.1 | 93.4 | 48% | 138.4 | 39.7% |
| 2025 | 105.2 | 106.0 | 89.7 | 11/12 | 72.1 | 99.3 | 54% | 154.6 | 32.4% |
| 2026 (Jan–Oct) | 141.2 | 109.5 | 94.5 | 10/10 | 143.2 | 155.7 | 69% | 266.6 | 18.8% |

* **Lignite is the cheapest of the three in 73 of 94 months.** Gas is cheapest in the other 21 (14 of them in 2019–2020);
  hard coal is never the cheapest of the three in the base case. Gas was cheaper than hard coal in 56 months, so the two-fuel
  comparison overstates how often gas was the cheapest fossil option.
* Averaged over all months, the switching price is **131.0 €/t for gas vs lignite** and **96.1 €/t for gas vs hard coal**.
  To make gas cheaper than both, the average threshold is 131.2 €/t. In October 2026 the bottleneck was hard coal:
  gas vs lignite needed 265.7 €/t, gas vs hard coal 273.1 €/t.
* Carbon accounts for **84.0 %** of lignite SRMC in January–October 2026, compared with 62.2% in 2019.
* Over all 68,664 hours, **36.3 %** of lignite generation occurred when the day-ahead price was at or below modelled lignite SRMC,
  versus 54.3 % for gas and 54.6 % for hard coal. Lignite still generated **8.85 TWh** during 2,525 negative-price hours (1.3 % of lignite generation).
  In 2026, lignite averaged 2,741 MW during 474 negative-price hours.
* Estimated CO2 from lignite is 667.4 Mt, **61.4%** of the estimated total for the three fuels,
  while lignite supplied 49.3% of their electricity.
* **Weak monthly relationship:** lignite's share of the three fuels has almost no rank correlation with its cost advantage over gas
  (Spearman ρ = 0.10; within-year −0.01). Monthly lignite output and its cost advantage over hard coal are more related
  (ρ = 0.32; within-year 0.36). These are correlations only.

## Sensitivity

A 24-case grid varies lignite fuel cost (0–12 €/MWh_th) and efficiency (32–43 %), keeping VOM at 4 €/MWh_e.
The number of months in which lignite is cheapest ranges from **16 to 91** out of 94. At the base efficiency, raising the fuel cost
from 0 to 12 €/MWh_th reduces it from 90 to 26. Hard coal becomes the cheapest option in some months only when lignite fuel costs
at least 6 €/MWh_th within this grid. The lignite ranking is therefore sensitive to an assumption that cannot be observed directly.

![Lignite three-fuel analysis](../figures/lignite_three_fuel.png)

The asterisk in the lower-left panel marks the partial year 2026 (January–October).

## Limitations

* Lignite parameters are constant over time; actual fuel, transport and operating costs differ by mine and plant.
* Generation during hours below SRMC does not by itself mean plants lost money: the generic plant costs differ from individual plants,
  monthly fuel and averaged EUA prices ignore contracts and daily moves, and plants have minimum loads, start-up costs, heat obligations,
  reserve contracts and other revenues. The hourly comparison treats each hour separately.
* The high share of hard-coal generation below modelled SRMC in 2019–2020 (84.0 % and 81.7 %) shows that the generic cost model is a poor
  description of when the actual hard-coal fleet ran in those years.
* Flexible gross margin sums positive hourly spreads for a perfectly flexible 1 MW unit and is an upper bound.
* Estimated CO2 uses full-load efficiencies and public net generation; it excludes allocated heat and other fuels.

## Reproduce

`python run_all.py` writes `results/lignite_monthly.csv`, `results/lignite_annual.csv`, `results/lignite_sensitivity.csv`
and `figures/lignite_three_fuel.png`. Code: `src/spreads/lignite.py`; tests: `tests/test_lignite.py`.
