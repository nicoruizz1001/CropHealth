# Case study: one flagged field and its neighbor

Field 4 had the largest persistent alert of 2025. Field 54, 20 m away, was measured in all nine alert periods and never flagged. The pair was picked by a fixed rule: the largest persistent deficit, then the nearest field with a complete, alert-free season.

![NDVI and imagery for fields 4 and 54](../results/v2/case_study.png)

| | Field 4 | Field 54 |
| --- | --- | --- |
| Area | 62.1 ha | 33.5 ha |
| Corn pixels in 2025 | 98% | 93% |
| Crop in 2024 | Soybeans | Corn |
| Alert periods | June 10 – July 9 (three) | None |
| Largest gap to peers | −0.48 | −0.02 |

## What the data shows

| Period | Peers | Field 4 | Gap | Field 54 | Gap | Usable images (4 / 54) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| May 31 – Jun 9 | 0.40 | 0.21 | −0.19 | 0.45 | +0.06 | 3 / 3 |
| Jun 10 – 19 | 0.83 | 0.35 | **−0.48** | 0.86 | +0.03 | 1 / 1 |
| Jun 20 – 29 | 0.88 | 0.50 | **−0.39** | 0.89 | +0.01 | 2 / 2 |
| Jun 30 – Jul 9 | 0.91 | 0.77 | **−0.14** | 0.92 | +0.01 | 2 / 2 |
| Jul 10 – 19 | 0.91 | 0.89 | −0.02 | 0.92 | +0.01 | 1 / 1 |

- On June 19 field 4 still looks mostly like bare soil, while field 54 is fully green.
- Field 4 then greens up steadily. It matches its peers by mid-July and stays level with them through mid-August.
- In September field 4 stays green longer than its peers.

## How much to trust it

- **The June alerts are strong.** The gap is large, three clear images agree, and the photos show it.
- **The July period is weak.** It uses two images, and the July 4 image has cloud and shadow over part of the field. Its haze score of 0.0244 passed just under the 0.025 limit. Without that image the gap would be −0.065 and there would be no alert for this period.

## Likely explanation

A late start followed by full recovery and a later finish fits late planting or replanting better than lasting stress. That is an interpretation: planting dates and field visits would be needed to confirm it. The useful result is narrower. The method picked out a field that was clearly behind, and left its neighbor alone.
