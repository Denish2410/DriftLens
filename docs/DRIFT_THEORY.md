# Drift theory

A deployed model learned a mapping from inputs `x` to targets `y` under a joint
distribution `P_ref(x, y) = P_ref(x) · P_ref(y | x)`. Drift is any change in that joint
distribution after deployment.

| Kind | What changes | Detectable without labels? | DriftLens tooling |
|---|---|---|---|
| Covariate (data) drift | `P(x)` | Yes | Univariate and multivariate detectors in the drift explorer |
| Prior (label) shift | `P(y)` | Only via predictions or labels | Class prevalence perturbation, prediction drift |
| Concept drift | `P(y \| x)` | No - requires labels | DDM on error streams, performance monitoring, concept-drift streams |
| Prediction drift | distribution of model outputs | Yes | Prediction drift monitor |

Key consequences, enforced in the code:

1. **Input drift is not performance degradation.** A feature can drift without harming
   the model (if the model ignores it, or the shift stays in a well-learned region).
   DriftLens reports drift and measured performance separately, and the recommendation
   engine recommends retraining only when *measured* performance degraded **and**
   important features drifted.
2. **Prediction drift alone never triggers retraining.** Output changes can reflect a
   legitimate population change the model handles correctly.
3. **Changing inputs is not concept drift.** The simulation lab calls input
   perturbations covariate shift. Genuine concept drift is generated only by the
   concept-drift streams, where the labelling function itself changes
   (`ml_engine/simulation/concept.py`).
4. **Significance is not importance.** With 100,000 rows a KS test flags tiny, harmless
   shifts. Every detector reports an effect size (KS D, Cramér's V, PSI, normalised
   Wasserstein, ...) next to any p-value.

## Temporal patterns

```mermaid
flowchart LR
  S[Sudden: step change at t0] --- G[Gradual: old and new concepts interleave, new becomes more frequent]
  G --- I[Incremental: the distribution moves continuously]
  I --- R[Recurring: drift switches on and off periodically]
```

All four are produced by `ml_engine/simulation/patterns.py` as per-row severity schedules
that also record the ground-truth drift location used to score detectors.

## Multiple testing

Testing 50 features at α = 0.05 yields about 2.5 false alarms when nothing changed.
DriftLens corrects p-values per detector across features with Benjamini-Hochberg (false
discovery rate, default) or Bonferroni (family-wise error rate), and re-makes each
decision on the adjusted p-value. A feature is flagged when a configurable vote of its
detectors (any / majority / all) agrees.

## Window size trade-offs

Window-based detectors trade sensitivity against false alarms: small windows react fast
but are noisy; large windows are stable but slow. Per-window thresholds compound over a
long stream - the Detector Arena measured stream-level false-alarm rates of 20-60 % for
window detectors calibrated to 5 % *per window* (see
[DETECTOR_BENCHMARKS.md](DETECTOR_BENCHMARKS.md)).
