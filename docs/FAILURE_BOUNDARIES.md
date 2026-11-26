# Failure boundaries

Given a robustness curve - the mean metric at each tested severity - and a requirement
(e.g. F1 ≥ 0.80), DriftLens reports where the requirement stops holding.

## Algorithm (`ml_engine/stress_testing/failure_boundary.py`)

1. Sort measured points by severity; record unmeasured severities separately.
2. Mark each point pass/fail (≥ threshold for higher-is-better metrics, ≤ for error metrics).
3. Every adjacent pair whose status differs is a **crossing**, labelled `fails` or
   `recovers`, with a linearly interpolated severity for orientation only.
4. Status:
   * `fails_at_baseline` - the requirement is violated even at the lowest severity;
   * `no_failure_observed` - every tested point passes;
   * `boundary_found` - the first `fails` crossing gives the interval
     `[last passing, first failing]` severity.
5. `non_monotonic` is set when the metric improves as severity increases anywhere;
   `multiple_crossings` when the curve crosses more than once.
6. With repeated trials, a **conservative interval** is computed from the pessimistic
   95 % CI bound of each point.

## Worked example (from the specification, verified in the unit tests)

| Severity | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| F1 | 0.96 | 0.95 | 0.92 | 0.87 | 0.79 | 0.68 |

With a requirement of 0.80 the boundary interval is **[0.3, 0.4]**; linear interpolation
places the crossing near 0.39.

## Interpretation rules

* Boundaries are **observed on the tested grid, dataset and scenario only**. They are not
  guarantees about other data, other perturbations or untested severities. Every result
  carries this caveat.
* Degradation is not assumed to be monotonic; all crossings are reported.
* Missing points are never filled in; a boundary interval can therefore span a gap.
