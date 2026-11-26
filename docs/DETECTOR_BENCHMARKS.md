# Detector benchmarks (Detector Arena)

## Protocol

* Streams of 3,000 points from N(0, 1); drift starts at index 1,500.
  * `sudden_0.5sd`: mean shifts by 0.5 σ at once;
  * `gradual_0.5sd`: each point is drawn from the shifted distribution with probability
    ramping 0 → 1 over 600 points;
  * `sudden_0.25sd`: a subtle 0.25 σ shift;
  * `no_drift`: no change (measures false alarms only).
* Window detectors compare the first 200 points with each later non-overlapping window
  of 200; streaming detectors consume points one by one after the same 200-point warm-up.
* A detection within 1,000 points after the drift start is a true detection; earlier
  detections, or any detection on `no_drift`, are false alarms (counted per stream).
* Score thresholds were **calibrated** on 10 tuning seeds (1001-1010) to a 5 %
  false-alarm rate *per window*; evaluation used disjoint seeds 1-10.

Reproduce: `python scripts/run_benchmarks.py`.

## Results (10 evaluation seeds per scenario)

| Scenario | Detector | Detection rate | Stream false-alarm rate | Mean delay (points) |
|---|---|---|---|---|
| sudden 0.5σ | KS | 100 % | 30 % | 179 |
| sudden 0.5σ | PSI | 100 % | 60 % | 159 |
| sudden 0.5σ | Wasserstein | 100 % | 20 % | 139 |
| sudden 0.5σ | Jensen-Shannon | 100 % | 50 % | 219 |
| sudden 0.5σ | Hellinger | 100 % | 50 % | 219 |
| sudden 0.5σ | ADWIN | 100 % | 0 % | 86 |
| sudden 0.5σ | Page-Hinkley | 100 % | 30 % | 57 |
| gradual 0.5σ | KS | 100 % | 30 % | 459 |
| gradual 0.5σ | Wasserstein | 100 % | 20 % | 419 |
| gradual 0.5σ | ADWIN | 100 % | 0 % | 464 |
| gradual 0.5σ | Page-Hinkley | 100 % | 30 % | 207 |
| gradual 0.5σ | Jensen-Shannon / Hellinger | 90 % | 50 % | 677 / 655 |
| sudden 0.25σ | KS | 90 % | 30 % | 388 |
| sudden 0.25σ | Wasserstein | 100 % | 20 % | 319 |
| sudden 0.25σ | ADWIN | 100 % | 0 % | 294 |
| sudden 0.25σ | Page-Hinkley | 100 % | 30 % | 100 |
| sudden 0.25σ | Jensen-Shannon | 60 % | 50 % | 432 |
| sudden 0.25σ | Hellinger | 50 % | 50 % | 339 |
| no drift | KS / PSI / Wasserstein | — | 40 % / 60 % / 20 % | — |
| no drift | JS / Hellinger | — | 60 % / 60 % | — |
| no drift | ADWIN / Page-Hinkley | — | 0 % / 70 % | — |

Measured on a 2-vCPU Linux container, Python 3.13. Runtime per stream ranged from about
4 ms (ADWIN, Page-Hinkley) to about 50 ms (KS); see the script output for exact values.

## What these numbers do and do not show

* **Per-window calibration does not control stream-level false alarms.** Each no-drift
  stream contains 14 evaluation windows; a 5 % per-window rate compounds to a much higher
  chance of at least one alarm per stream. This is visible for every window detector and
  is the most important practical finding here: production use needs a stream-level
  alarm budget (e.g. Bonferroni across windows, or requiring consecutive alarms).
* **Page-Hinkley with default parameters (λ = 50) alarms on 70 % of no-drift streams**
  of 3,000 points, because a zero-drift random walk of that length routinely exceeds 50.
  Its low delay comes at that cost; λ should scale with stream length.
* **ADWIN** had no false alarms and detected every shift in these settings, at moderate delay.
* Histogram-based distances (Jensen-Shannon, Hellinger) lost power on the subtle 0.25 σ
  shift with 200-point windows.
* These results apply to univariate Gaussian mean shifts only. They say nothing about
  variance shifts, heavy tails, categorical data, multivariate structure or concept
  drift. **No detector is declared universally best.**
