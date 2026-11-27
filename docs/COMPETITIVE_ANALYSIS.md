# Competitive analysis

DriftLens builds on ideas that mature tools already implement. This comparison is based
on the public documentation of those projects as generally known; features change, so
check each project's current docs before relying on a specific claim.

| Capability | Evidently AI | NannyML | Alibi Detect | DriftLens (this repo) |
|---|---|---|---|---|
| Univariate drift tests and distances | Yes, many | Yes | Yes | Yes (5 numerical, 4 categorical) |
| Multivariate drift | Partial | Yes (PCA reconstruction, domain classifier) | Yes (MMD, LSDD, classifier, learned kernels) | Yes (PCA reconstruction, MMD, classifier two-sample) |
| Online / streaming detectors | Limited | No | Yes (online MMD/LSDD, CVM) | ADWIN, Page-Hinkley, DDM |
| Performance estimation without labels | No | Yes (CBPE, DLE) - a key strength | No | Accuracy only, confidence-based, for calibrated binary classifiers |
| Reports and dashboards | Yes, mature | Yes | Library only | Web app + JSON/CSV/HTML reports |
| Controlled stress testing with severity sweeps | Not a focus | Not a focus | Not a focus | Yes, with label-validity handling |
| Failure-boundary intervals and vulnerability heatmaps | No | No | No | Yes (proposed differentiator) |
| Detector benchmarking on known drift locations | No | No | No | Yes (Detector Arena) |
| Incident lifecycle and recommendations | Monitoring/alerts in hosted offering | Alerts | No | Yes, rule-based |
| Deep learning / text / image drift | Yes (text) | Limited | Yes (strong) | No |

An unrelated research framework already uses the name **DriftLens**: Greco, Vacchetti,
Apiletti and Cerquitelli, "Unsupervised Concept Drift Detection from Deep Learning
Representations in Real-time" (arXiv:2406.17813; IEEE TKDE, 2025). It detects drift in
deep-learning embeddings of unstructured data (text, images, audio) without labels. This
repository is a separate project focused on tabular models, stress testing and
operations; it does not claim to be the first drift detection platform, and its name is
configurable.

## Verified vs proposed differentiators

**Verified in this repository** (implemented and covered by tests): stress testing with
label-validity policies and oracle relabelling; empirical failure-boundary intervals with
crossings and CI-based conservative bounds; vulnerability maps that never estimate
missing cells; a detector benchmarking lab with disjoint tuning and evaluation seeds;
evidence-based recommendations that refuse to recommend retraining on prediction drift alone.

**Not verified**: that these workflows produce better operational outcomes than
existing tools. That would require user studies or real production case studies, which
have not been done.
