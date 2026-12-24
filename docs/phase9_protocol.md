# Phase 9 protocol

Written on December 24, 2026, before any 2022–2024 field imagery was downloaded. Only scene counts had been seen. Nothing here may change after results are known. Later departures are listed at the end.

**Seasons.** 2022, 2023 and 2024, each with its own USDA boundary release and crop map. Fields must be at least 90% corn in that year. Every 2025 setting stays fixed, including the haze limit, the NDVI gap of −0.10 and the robust Z limit of −2.

**Status.** 2022–2024 were never used to choose a setting, so they test the thresholds independently. They come before 2025, so this is a test on other seasons and not a forecast of future performance. 2025 was used in Phases 6–8, so any result on 2025 is exploratory.

## 1. Does the alert rule hold up in other seasons?

Rerun the block benchmark separately in each season, with the same events and folds procedure as v2. The rule is **confirmed** only if all of these hold in all three seasons:

- It flags no more than 8% of eligible field periods.
- It newly catches at least 40% of injected declines.
- At equal workload (5% of field periods), the rule beats Isolation Forest on newly caught declines, with a 95% block interval above zero.

Results for −0.15 and for robust Z alone are reported for comparison and decide nothing.

## 2. Does Isolation Forest improve with more seasons?

Train on earlier seasons only. Test on 2024 (trained on 2022–2023) and 2025 (trained on 2022–2024). Compare with the rule on the same events, with the workload of each method set to 5%. Adopt the forest only if it beats the rule in both years with intervals above zero.

## 3. Can history reveal area-wide declines?

For each ten-day period, compare the median of all corn fields with the same period in earlier seasons. Mark a period as an **area-wide shortfall** when it is at least 0.10 below the median of the earlier seasons and below every one of them. At least two earlier seasons are needed. With at most three, this is descriptive.

## 4. Is a forecast useful?

Predict a field's next ten-day median NDVI with XGBoost, using only values available when the current period ends. Tune on 2024 after training on 2022–2023. Then refit on 2022–2024 and test once on 2025.

Baselines on identical samples: the last valid NDVI, the earlier seasons' median for that period, and the last valid NDVI plus the usual change between the two periods. The forecast **adds value** only if its mean absolute error is below every baseline, with 95% block intervals of the difference below zero, over the whole season and over June–August.

Forecast shortfalls are then compared with the rule as an alert signal on the 2025 injected declines at 5% workload. This comparison is exploratory.

## Matching fields between years

A field is matched to a 2025 field when each is the other's best overlap and their intersection covers at least 80% of their union. Other pairs count as unmatched. Crops rotate, so matching is used for reporting only. Baselines pool all corn fields of a year.

## Departures

1. **2024 crop map** (December 24, 2026, before any 2024 field values were computed). USDA's service returned a faulty 2024 map containing only codes 1 and 254, and other official sources could not be reached. For 2024, a field counts as corn when USDA's boundary release codes it as corn for 2024 and its pixels were at least 90% corn or at least 90% soybeans in both the 2023 and 2025 maps. The same substitute picked truly 90% corn fields 88%, 97% and 97% of the time in 2022, 2023 and 2025.
