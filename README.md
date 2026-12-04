
<div align="left">

# 🔍 DriftLens

### Detect Drift. Discover Weaknesses. Prevent Model Failures.

**An open-source AI/ML reliability, observability, and model stress-testing workbench.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)

[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Redis](https://img.shields.io/badge/Redis-DC382D?style=for-the-badge&logo=redis&logoColor=white)](https://redis.io/)
[![Scikit Learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[![Tests](https://img.shields.io/badge/Reported_Tests-283_Passed-success?style=flat-square)](#-testing--quality)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/Denish2410/DriftLens?style=flat-square)](https://github.com/Denish2410/DriftLens/stargazers)
[![GitHub Last Commit](https://img.shields.io/github/last-commit/Denish2410/DriftLens?style=flat-square)](https://github.com/Denish2410/DriftLens/commits)

[Overview](#-overview) •
[Features](#-core-capabilities) •
[Architecture](#-system-architecture) •
[Quick Start](#-quick-start) •
[Benchmarks](#-performance-benchmarks) •
[Documentation](#-documentation) •
[Future Roadmap](#-future-vision--ai-failure-intelligence)

---

**Don't just monitor your models. Understand when, where, and why they fail.**

</div>

## 🚧 Development & Validation Status

DriftLens is under active development. The existing capabilities below describe the current implementation as documented by the project. A comprehensive end-to-end validation of the entire application is still pending.

| Status | Meaning |
|:---|:---|
| Documented implementation | Functionality described in the current project; not necessarily independently verified end to end |
| Reported test result | A previously reported automated test result; not a guarantee of complete application correctness |
| Validation pending | Requires comprehensive functional, statistical, integration or operational testing |
| Planned | Proposed future functionality; not currently claimed as implemented |

The reported test counts and benchmarks are historical project results, not a fresh verification or production-readiness certification. Future capabilities are explicitly separated from the existing feature inventory.

---

## 📖 Overview

Machine learning models are trained on historical data.

But the real world changes.

Customer behavior evolves, fraud patterns shift, data pipelines break, and production models gradually lose reliability — often without obvious warning.

**DriftLens** is an open-source AI/ML reliability workbench designed to investigate these problems through statistical drift detection, controlled experiments, model stress testing, explainability, and evidence-based recommendations.

It brings model monitoring, experimentation, and failure analysis into a unified environment.

### What makes DriftLens different?

- Detect distribution shifts using statistically grounded methods.
- Investigate model degradation with measured performance metrics.
- Simulate realistic drift and changing data conditions.
- Stress-test models before failures occur in production.
- Discover failure boundaries and vulnerable feature combinations.
- Compare drift detectors through reproducible experiments.
- Generate actionable recommendations backed by computed evidence.

> **Scientific integrity is a core design principle.**
>
> Every reported metric comes from an executed computation.
> Estimated metrics are explicitly identified.
> Missing labels, undefined metrics, and unmeasured experiments are never presented as measured results.

---

## ⚡ Project at a Glance

<div align="center">

| **283** | **10** | **4** | **12** |
|:---:|:---:|:---:|:---:|
| Reported Passing Tests | Perturbation Methods | Drift Schedules | Capability Areas |

</div>

---

## 🎯 The Problem

Traditional model evaluation answers:

> How well does my model perform on the test dataset?

DriftLens helps answer:

> How reliable is my model when the real world stops behaving like its training data?

```mermaid
flowchart LR
    A[Historical Training Data] --> B[Trained ML Model]
    B --> C[Production Deployment]
    C --> D[Changing Real World]
    D --> E[Data and Concept Drift]
    E --> F[Model Degradation]
    F --> G[Unreliable Predictions]

    E --> H[DriftLens]
    H --> I[Detect]
    H --> J[Investigate]
    H --> K[Stress Test]
    H --> L[Recommend]

    style G fill:#991b1b,color:#fff
    style H fill:#2563eb,color:#fff
    style L fill:#047857,color:#fff
```

---

## 🚀 Core Capabilities

| Module | Purpose |
|:---|:---|
| 📊 **Drift Explorer** | Detect statistical distribution changes |
| 📈 **Performance Monitoring** | Track model performance and degradation |
| 🎯 **Label-Free Estimation** | Estimate binary classification accuracy without immediate labels |
| 🛡️ **Data Quality** | Identify data pipeline and quality issues |
| 🧪 **Simulation Lab** | Generate controlled drift scenarios |
| 🔥 **Stress Testing** | Evaluate model robustness under perturbations |
| 🗺️ **Failure Boundaries** | Identify conditions under which models fail |
| 🧠 **Explainability** | Investigate feature-level model behavior |
| ⚔️ **Detector Arena** | Benchmark competing drift detection algorithms |
| 🔮 **Forecasting** | Forecast monitored metrics with empirical intervals |
| 🚨 **Incident Management** | Track incidents and evidence-based recommendations |
| 🔌 **SDK & Reporting** | Integrate monitoring and export findings |

---

## 🔬 Under the Hood

<details open>
<summary><b>📊 01 — Statistical Drift Detection</b></summary>

### Numerical Drift

- Kolmogorov–Smirnov (KS) test
- Population Stability Index (PSI)
- Wasserstein distance
- Jensen–Shannon divergence
- Hellinger distance

### Categorical Drift

- Chi-square test with Cochran's rule
- Jensen–Shannon divergence
- Total variation distance
- Unseen category detection

### Multivariate Drift

- PCA reconstruction error
- Maximum Mean Discrepancy (MMD) permutation test
- Classifier two-sample test

### Streaming Drift

- ADWIN
- Page-Hinkley
- Drift Detection Method (DDM)

### Statistical Reliability

- Benjamini–Hochberg correction
- Bonferroni correction
- Separate reporting of effect sizes and p-values

📚 [Drift Theory](docs/DRIFT_THEORY.md) ·
[Statistical Methods](docs/STATISTICAL_METHODS.md)

</details>

<details>
<summary><b>📈 02 — Model Performance Monitoring</b></summary>

### Classification Metrics

| Metric | Metric |
|:---|:---|
| Accuracy | Precision |
| Recall | F1 Score |
| ROC-AUC | PR-AUC |
| Log Loss | Brier Score |
| Calibration Error | Confusion Matrix |

### Regression Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score
- Mean Absolute Percentage Error (MAPE), when defined

Supports:

- Windowed performance analysis
- Subgroup comparisons
- Reference dataset comparisons
- Delayed ground-truth labels

</details>

<details>
<summary><b>🎯 03 — Label-Free Performance Estimation</b></summary>

Estimate binary classification accuracy when ground-truth labels are not immediately available.

- Probability calibration on held-out reference data
- Platt scaling
- Isotonic calibration
- Separate sampling intervals and calibration allowances
- Distribution shift warnings
- Explicit `ESTIMATED` and unavailable states
- Validation against measured accuracy on demo datasets

Estimates are never presented as measured ground-truth performance.

📚 [Methodology & Validation Results](docs/PERFORMANCE_ESTIMATION.md)

</details>

<details>
<summary><b>🛡️ 04 — Data Quality Intelligence</b></summary>

Detect problems before they silently degrade model performance.

| Quality Check | Description |
|:---|:---|
| Schema Validation | Infer and compare dataset schemas |
| Missing Values | Identify incomplete observations |
| Infinite Values | Detect invalid numerical values |
| Range Validation | Identify out-of-range observations |
| Outlier Detection | Discover unusual data points |
| Category Validation | Detect previously unseen categories |
| Constant Features | Identify non-varying features |
| Duplicate Detection | Discover repeated observations |
| Data Freshness | Evaluate dataset freshness |

Issues are categorized into pipeline failures and degradation signals.

</details>

<details>
<summary><b>🧪 05 — Drift Simulation Lab</b></summary>

Generate reproducible experiments using 10 label-aware perturbation methods.

### Supported Drift Schedules

| Schedule | Behavior |
|:---|:---|
| Sudden | Abrupt distribution change |
| Gradual | Progressive transition between distributions |
| Incremental | Continuous evolution of data |
| Recurring | Previously observed patterns return |

### Genuine Concept-Drift Streams

- SEA concepts
- Rotating hyperplane
- Fraud tactic switching

Controlled experiments support investigation of model behavior under changing conditions.

📚 [Experiment Methodology](docs/EXPERIMENT_METHODOLOGY.md)

</details>

<details>
<summary><b>🔥 06 — Model Stress Testing</b></summary>

Evaluate model robustness under increasingly challenging data conditions.

```mermaid
flowchart LR
    A[Reference Dataset] --> B[Perturbation Engine]
    B --> C[Severity Sweep]
    C --> D[Repeated Trials]
    D --> E[Real Model Inference]
    E --> F[Performance Metrics]
    F --> G[Robustness Analysis]
```

- Configurable severity sweeps
- Repeated experimental trials
- Real model inference
- Confidence intervals per measured cell
- Oracle relabelling when perturbations invalidate labels

📚 [Stress Testing](docs/STRESS_TESTING.md)

</details>

<details>
<summary><b>🗺️ 07 — Failure Boundaries & Vulnerability Maps</b></summary>

Discover the conditions under which model performance crosses a defined failure threshold.

- Failure boundary intervals
- Multiple threshold crossings
- Non-monotonic behavior detection
- Conservative confidence interval bounds
- Measured vulnerability heatmaps
- Per-cell experimental trial drill-down

Unmeasured cells are never represented as experimental results.

📚 [Failure Boundaries](docs/FAILURE_BOUNDARIES.md)

</details>

<details>
<summary><b>🧠 08 — Model Explainability</b></summary>

Investigate which features contribute to model behavior and how those contributions change.

- Permutation feature importance
- SHAP-based explanations
- Attribution grouping back to original features
- SHAP additivity verification
- Attribution shift detection
- Evidence-backed investigation priorities

📚 [Explainability](docs/EXPLAINABILITY.md)

</details>

<details>
<summary><b>⚔️ 09 — Detector Arena</b></summary>

Compare drift detection algorithms on streams with known drift events.

| Evaluation Metric | Purpose |
|:---|:---|
| Detection Rate | Measure successful drift detection |
| False Alarm Rate | Measure incorrect drift alerts |
| Detection Delay | Measure responsiveness |
| Runtime | Compare computational cost |
| Memory Usage | Compare resource requirements |

Tuning and evaluation use disjoint random seeds.

📚 [Detector Benchmarks](docs/DETECTOR_BENCHMARKS.md)

</details>

<details>
<summary><b>🔮 10 — Metric Forecasting</b></summary>

Supported forecasting methods:

- Naive forecasting
- Moving average
- Exponential smoothing
- Damped Holt forecasting

Evaluation includes rolling-origin backtesting and empirical prediction intervals.

Forecasts are distinguished from observed measurements.

</details>

<details>
<summary><b>🚨 11 — Incident Management & Recommendations</b></summary>

Convert monitoring signals into structured investigation workflows.

- Incident deduplication
- Incident lifecycle management
- Alert cooldowns
- Audit trails
- Deterministic recommendation rules
- Evidence-backed investigation guidance

</details>

<details>
<summary><b>🔌 12 — SDK & Reporting</b></summary>

Integrate DriftLens into existing machine learning workflows.

- Python SDK
- API-key authenticated ingestion
- Fail-safe ingestion behavior
- JSON report exports
- Formula-safe CSV exports
- Printable HTML reports

📚 [API Reference](docs/API_REFERENCE.md)

</details>

---

## 🔄 End-to-End Workflow

```mermaid
flowchart TD
    A[Reference Dataset] --> C[DriftLens Engine]
    B[Current Dataset] --> C

    C --> D[Data Quality Analysis]
    C --> E[Statistical Drift Detection]
    C --> F[Performance Monitoring]

    D --> G[Evidence Collection]
    E --> G
    F --> G

    G --> H[Simulation Lab]
    G --> I[Model Explainability]

    H --> J[Stress Testing]
    J --> K[Failure Boundaries]
    K --> L[Vulnerability Maps]

    I --> M[Investigation Findings]
    L --> M

    M --> N[Recommendations]
    M --> O[Incident Management]
    M --> P[Exportable Reports]

    style C fill:#2563eb,color:#fff
    style G fill:#7c3aed,color:#fff
    style M fill:#0f766e,color:#fff
```

---

## 🏗️ System Architecture

DriftLens follows a **modular monolith architecture**, separating the machine learning engine from application services, persistence, background processing, and presentation.

```mermaid
flowchart TB

    subgraph Clients
        UI[React + TypeScript]
        SDK[Python SDK]
    end

    subgraph Application
        API[FastAPI REST API]
        SVC[Application Services]
        Q[Thread Pool / RQ Queue]
        W[Background Worker]
    end

    subgraph ML_Engine
        DR[Drift Detection]
        PM[Performance]
        DQ[Data Quality]
        SL[Simulation]
        ST[Stress Testing]
        EX[Explainability]
        DA[Detector Arena]
        FC[Forecasting]
    end

    subgraph Infrastructure
        DB[(PostgreSQL)]
        FS[(File Storage)]
        RD[(Redis)]
        MLF[MLflow - Optional]
    end

    UI -->|REST /api/v1| API
    SDK -->|X-API-Key| API

    API --> SVC
    SVC --> DB
    SVC --> Q
    Q --> W
    Q -. RQ backend .-> RD

    SVC --> DR
    SVC --> PM
    SVC --> DQ

    W --> DR
    W --> PM
    W --> DQ
    W --> SL
    W --> ST
    W --> EX
    W --> DA
    W --> FC

    W --> DB
    W --> FS
    W -.-> MLF

    style API fill:#009688,color:#fff
    style DB fill:#336791,color:#fff
    style W fill:#7c3aed,color:#fff
```

### Architectural Principles

| Layer | Responsibility |
|:---|:---|
| `ml_engine/` | Pure Python statistical and ML computations |
| `backend/` | REST API, application services and persistence |
| `frontend/` | Interactive React application |
| `sdk/` | Python integration and ingestion |
| Background Workers | Asynchronous experiment execution |
| PostgreSQL | Persistent application data |
| File Storage | Datasets and generated artifacts |

The ML engine has no web framework or database dependencies.

📚 [Architecture](docs/ARCHITECTURE.md) ·
[ER Diagram](docs/ER_DIAGRAM.md)

---

## 🛠️ Technology Stack

| Layer | Technologies |
|:---|:---|
| **Machine Learning** | Python, Scikit-learn, SHAP |
| **Statistical Analysis** | Statistical tests, distance metrics, permutation testing |
| **Backend** | FastAPI, REST API |
| **Frontend** | React, TypeScript, Vite |
| **Database** | PostgreSQL |
| **Background Processing** | Thread Pool, RQ, Redis |
| **Experiment Tracking** | MLflow (optional) |
| **Infrastructure** | Docker, Docker Compose |
| **Database Migrations** | Alembic |
| **Testing** | Pytest, Vitest, Playwright |
| **Code Quality** | Ruff, ESLint, TypeScript |
| **CI/CD** | GitHub Actions |
| **Development** | GitHub Codespaces, Dev Containers |

---

## 📁 Repository Structure

```text
DriftLens/
│
├── ml_engine/          # Independent ML computation engine
│   └── tests/          # ML engine unit tests
│
├── backend/            # FastAPI application
│   ├── app/            # Backend application code
│   └── tests/          # API and integration tests
│
├── frontend/           # React + TypeScript application
│
├── sdk/                # Python SDK
│   └── tests/          # SDK tests
│
├── scripts/            # Benchmark and utility scripts
├── docs/               # Technical documentation
├── .devcontainer/      # Codespaces configuration
├── .github/            # GitHub Actions configuration
│
├── .env.example        # Environment configuration
├── LICENSE             # MIT License
└── README.md           # Project documentation
```

---

## ⚙️ Quick Start

### Option 1 — Docker Compose (Recommended)

**Prerequisites:** Git, Docker and Docker Compose.

```bash
git clone https://github.com/Denish2410/DriftLens.git
cd DriftLens

cp .env.example .env
```

Set `DRIFTLENS_SECRET_KEY` in `.env` to a long, randomly generated value.

```bash
docker compose up --build
```

### Application Endpoints

| Service | URL |
|:---|:---|
| 🖥️ Web Application | http://localhost:5173 |
| ⚡ Backend API | http://localhost:8000 |
| 📚 Interactive API Docs | http://localhost:8000/api/v1/docs |

### Option 2 — Local Development

Install project dependencies:

```bash
pip install -e ".[dev]"
```

Start infrastructure:

```bash
docker compose up -d postgres redis
```

Generate an application secret:

```bash
export DRIFTLENS_SECRET_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
```

Start the backend:

```bash
cd backend
alembic upgrade head
uvicorn app.main:app --reload
```

In a separate terminal, from the repository root:

```bash
cd frontend
npm ci
npm run dev
```

### Option 3 — GitHub Codespaces

The repository includes a preconfigured development container with:

- Python 3.12
- Node.js 22
- PostgreSQL
- Redis

Open the repository in GitHub Codespaces and follow the local development commands.

### Background Job Configuration

By default, background jobs execute through an in-process thread pool.

For separate RQ workers, configure:

```bash
export DRIFTLENS_JOB_BACKEND=rq
```

Start a worker in an appropriately configured environment:

```bash
rq worker driftlens
```

📚 [Deployment Guide](docs/DEPLOYMENT.md)

---

## 🧪 Try the Demo

Explore the core capabilities using the built-in customer churn dataset.

| Step | Action |
|:---:|:---|
| **01** | Register and create a new project |
| **02** | Open Dataset Studio and generate the customer churn demo |
| **03** | Register a binary classifier in Model Registry |
| **04** | Train model version `v1` through Retraining |
| **05** | Run stress tests using `gaussian_noise` and `mean_shift` |
| **06** | Explore robustness curves and failure boundaries |
| **07** | Investigate the Vulnerabilities map |
| **08** | Generate drifted data in Simulation Lab |
| **09** | Compare distributions in Drift Explorer |

```mermaid
flowchart LR
    A[Generate Dataset] --> B[Train Model]
    B --> C[Simulate Drift]
    C --> D[Stress Test]
    D --> E[Analyze Failures]
    E --> F[Investigate Findings]

    style A fill:#2563eb,color:#fff
    style F fill:#047857,color:#fff
```

---

## ⚡ Performance Benchmarks

Measured execution times from the repository's benchmark script.

<div align="center">

| Workload | Execution Time |
|:---|---:|
| Drift analysis — 10,000 × 10 numerical features | **0.10 s** |
| Drift analysis — 100,000 × 10 numerical features | **0.98 s** |
| Stress testing — 45 trials on 1,250 rows | **3.0 s** |

</div>

### Benchmark Configuration

| Parameter | Configuration |
|:---|:---|
| Environment | Linux x86-64 container |
| CPU | 2 vCPU |
| Python | 3.13 |
| Hardware Acceleration | CPU only |
| Drift Methods | KS, PSI, Wasserstein, PCA |
| Stress Test Model | Random Forest |
| Stress Test Design | 3 scenarios × 5 severities × 3 trials |

### Reproduce the Results

```bash
python scripts/run_benchmarks.py
```

> These are measured results from a specific execution environment, not universal performance guarantees. Results may vary depending on hardware, dataset characteristics, and configuration.

📚 [Detector Benchmarks & Caveats](docs/DETECTOR_BENCHMARKS.md)

---

## 🧪 Testing & Quality

DriftLens includes automated testing across its ML engine, backend, SDK, frontend, and browser workflows.

| Test Suite | Reported Passing Tests |
|:---|---:|
| ML Engine Unit Tests | 211 |
| Backend API & Integration Tests | 48 |
| Python SDK Tests | 4 |
| Frontend Unit Tests | 18 |
| Browser End-to-End Tests | 2 |
| **Total** | **283** |

Backend integration and browser workflows use a real PostgreSQL environment.

### Continuous Integration

GitHub Actions runs the following quality checks:

- Python linting with Ruff
- Python test suites
- PostgreSQL integration tests
- ESLint
- TypeScript validation
- Vitest
- Frontend production build
- Dependency security audits

📚 [Testing Strategy](docs/TESTING.md)

---

## 🧠 Engineering & Research Principles

DriftLens is built around five core principles.

| Principle | Implementation |
|:---|:---|
| **Statistical Validity** | Appropriate statistical methods and multiple-testing corrections |
| **Reproducibility** | Controlled experiments, repeated trials and documented evaluation |
| **Transparency** | Explicit measured, estimated and unavailable metric states |
| **Explainability** | Feature-level evidence and investigation priorities |
| **Reliability** | Automated tests, incident lifecycle and audit trails |

### No Fabricated Results

DriftLens explicitly distinguishes between:

- **Measured:** Results calculated from executed computations.
- **Estimated:** Clearly identified estimates with documented assumptions.
- **Unavailable:** Metrics that cannot be computed reliably.
- **Unmeasured:** Experiments that have not been executed.

Undefined metrics and missing observations are never silently replaced with fabricated values.

---

## 🎯 Potential Use Cases

| Domain | Application |
|:---|:---|
| 💳 FinTech | Investigate changing fraud patterns |
| 🛒 E-commerce | Monitor customer churn and behavioral models |
| 🏦 Banking | Evaluate credit risk model stability |
| 🏭 Manufacturing | Investigate predictive maintenance model degradation |
| 📊 Data Science | Compare drift detection algorithms |
| ⚙️ MLOps | Investigate production model reliability |
| 🎓 Research | Conduct reproducible drift and robustness experiments |

These are potential application areas, not claims of validated production deployments.

---

## 📚 Documentation

### Getting Started

| Document | Description |
|:---|:---|
| [Project Overview](docs/PROJECT_OVERVIEW.md) | Project goals and capabilities |
| [Architecture](docs/ARCHITECTURE.md) | System design and components |
| [ER Diagram](docs/ER_DIAGRAM.md) | Database relationships |
| [API Reference](docs/API_REFERENCE.md) | REST API documentation |
| [Deployment](docs/DEPLOYMENT.md) | Environment and deployment setup |

### Machine Learning & Research

| Document | Description |
|:---|:---|
| [Drift Theory](docs/DRIFT_THEORY.md) | Foundations of distribution shift |
| [Statistical Methods](docs/STATISTICAL_METHODS.md) | Detection algorithms and methodology |
| [Performance Estimation](docs/PERFORMANCE_ESTIMATION.md) | Label-free estimation and validation |
| [Stress Testing](docs/STRESS_TESTING.md) | Model robustness experiments |
| [Failure Boundaries](docs/FAILURE_BOUNDARIES.md) | Failure threshold analysis |
| [Explainability](docs/EXPLAINABILITY.md) | Feature-level investigation |
| [Detector Benchmarks](docs/DETECTOR_BENCHMARKS.md) | Comparative detector evaluation |
| [Experiment Methodology](docs/EXPERIMENT_METHODOLOGY.md) | Experimental design and reproducibility |

### Engineering & Governance

| Document | Description |
|:---|:---|
| [Model Registry](docs/MODEL_REGISTRY.md) | Model registration and versioning |
| [Dataset Card](docs/DATASET_CARD.md) | Dataset characteristics |
| [Model Card](docs/MODEL_CARD.md) | Model characteristics |
| [Security](docs/SECURITY.md) | Security considerations |
| [Testing](docs/TESTING.md) | Testing strategy |
| [Limitations](docs/LIMITATIONS.md) | Known constraints |
| [Competitive Analysis](docs/COMPETITIVE_ANALYSIS.md) | Related tools and differentiation |
| [Implementation Status](docs/IMPLEMENTATION_STATUS.md) | Current implementation coverage |

---

## ⚠️ Limitations

Drift detection does not automatically imply model degradation.

Similarly, the absence of detected drift does not guarantee that a model remains reliable.

DriftLens provides statistical evidence and investigation tools rather than unconditional guarantees of production model reliability.

Label-free estimates, forecasting intervals, and experimental results must be interpreted within their documented assumptions.

The name **DriftLens** is a working title. Several unrelated projects use similar names. The application name is configurable through `DRIFTLENS_APP_NAME`.

📚 [Detailed Limitations](docs/LIMITATIONS.md)

---

## 🔭 Future Vision — AI Failure Intelligence

DriftLens aims to evolve from a reliability workbench into an AI Failure Intelligence Platform that can discover hidden model weaknesses, anticipate degradation, investigate possible causes, evaluate corrective actions and validate candidate models before deployment.

> **Roadmap status: planned.** Everything in this section is proposed future work. No implementation, benchmark, research result or delivery date is claimed. Priorities are provisional and depend on validation of the existing platform.

### Planned Core Capabilities

| Proposed module | Planned functionality | Intended validation |
|:---|:---|:---|
| Autonomous Failure Discovery | Budget-aware Bayesian and evolutionary search for realistic perturbations, feature interactions and reproducible failure scenarios | Compare against random and grid search on held-out scenarios |
| Model Digital Twin | Versioned simulations of feature dependencies, temporal behavior and plausible operating environments | Evaluate fidelity against held-out observations; report scenario assumptions |
| Failure Early Warning | Estimate future performance-threshold violation risk using drift, quality and performance history | Temporal backtesting, calibration, false alarms and warning lead time |
| Counterfactual Investigation | Constraint-aware minimal input changes, sensitivity and alternative predictions | Check feasibility, prediction validity and stability; avoid causal claims |
| Automated Failure Slice Discovery | Discover hidden low-performing subgroups and feature combinations | Minimum support, multiple-testing correction and held-out confirmation |
| Model Repair Laboratory | Compare retraining, recalibration, threshold tuning, feature removal, reweighting and robust training | Evaluate candidate repairs on independent data, including robustness and regressions |
| Uncertainty Intelligence | Conformal prediction, ensemble disagreement, out-of-distribution detection and abstention | Coverage, calibration and risk-coverage evaluation under explicit assumptions |
| ML Security Testing | Authorized adversarial robustness, synthetic poisoning and backdoor experiments, privacy leakage and extraction-risk assessment | Isolated test environments, reproducible threat models and documented limits |
| Fairness Drift Monitoring | Temporal subgroup disparities, demographic parity, equalized odds, equal opportunity and calibration | Sample support, uncertainty, privacy and authorized sensitive-attribute use |
| LLM & RAG Reliability | Prompt and embedding drift, groundedness, retrieval quality, consistency, safety and version regression | Curated evaluation datasets, human-reviewed samples and evaluator limitations |
| Model Reliability Passport | Versioned model evidence, dataset lineage, checksums, operating limits and release recommendations | Trace every assessment to measured evidence; mark unavailable results |
| Reliability CI/CD Gateway | CLI and configurable model release policies for performance, robustness, calibration and subgroup regression | Deterministic exit codes, reproducible checks and explicit missing-evidence policies |

### Extended Roadmap

| Area | Planned enhancements |
|:---|:---|
| Drift intelligence | Adaptive thresholds, drift fingerprinting, compound drift investigation, custom detector plugins |
| Experimentation | Historical incident replay, experiment sharing, champion-challenger testing, shadow evaluation |
| Learning and data | Active learning, dataset leakage detection, online learning evaluation |
| Investigation | Business impact estimation, causal investigation under explicit assumptions |
| Model coverage | Computer vision and NLP monitoring, model compression and quantization evaluation |
| Integrations | Prometheus metrics, Slack and webhook alerts |
| Reporting | Natural-language investigation grounded in computed evidence, automated research reports |

### Proposed Future Architecture

```mermaid
flowchart TD
    A[Model and Data Ingestion] --> B[Observe: Drift, Performance, Quality, Fairness]
    B --> C[Investigate: Slices, Counterfactuals, Explanations]
    C --> D[Anticipate: Digital Twin, Failure Risk, Uncertainty]
    D --> E[Challenge: Autonomous Search, Stress and Security Tests]
    E --> F[Improve: Repair Lab and Candidate Comparison]
    F --> G[Validate: Reliability Passport and Release Gateway]
    G --> H{Policy satisfied?}
    H -->|Yes| I[Eligible for Human-approved Release]
    H -->|No or insufficient evidence| C
    I --> B
```

This is a conceptual future architecture, not the current system architecture.

### Research Objectives

- Can automated search discover reproducible failures more efficiently than fixed stress-test grids?
- Which monitoring signals provide reliable advance warning of actual performance degradation?
- Can hidden failure slices generalize to independent datasets and later time windows?
- Which repair strategies improve robustness without unacceptable performance or fairness regressions?
- How reliable are uncertainty estimates and simulated operating environments under distribution shift?
- Can evidence-based release policies prevent measurable model regressions?

### Validation Before Expansion

- Reproduce existing automated tests and benchmarks in a clean environment.
- Validate complete browser, API, SDK, ingestion, training, monitoring and reporting workflows.
- Review statistical assumptions, edge cases, data leakage and experiment reproducibility.
- Verify authorization, project isolation, job recovery, persistence and resource limits.
- Record verified results, known failures and limitations before promoting any capability to stable status.

### Provisional Priority

After baseline validation, prioritize autonomous failure discovery, automated failure slice discovery, the model repair laboratory, uncertainty intelligence and the reliability CI/CD gateway. Remaining modules are longer-term research and engineering directions, not delivery commitments.

All future work must preserve the project's distinction between measured, estimated, unavailable and unmeasured results. No fabricated metrics, unsupported causal claims or automatic production deployment of unvalidated models.

---

## 🤝 Contributing

Contributions, bug reports, research discussions, and feature suggestions are welcome.

```bash
git clone https://github.com/Denish2410/DriftLens.git
cd DriftLens

git checkout -b feature/your-feature
```

When contributing:

- Keep ML computations independent of web and database layers.
- Include appropriate tests for new functionality.
- Document statistical assumptions.
- Preserve reproducibility.
- Never fabricate experimental results.
- Follow existing code quality standards.

Open an issue or submit a pull request to contribute.

---

## 📄 License

DriftLens is released under the **MIT License**.

See [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

<div align="center">

### Denish Ahalpara

**AI/ML • Software Engineering • MLOps**

[![GitHub](https://img.shields.io/badge/GitHub-Denish2410-181717?style=for-the-badge&logo=github)](https://github.com/Denish2410)

</div>

---

<div align="center">

### Build models that don't just perform well — but stay reliable.

If you find DriftLens useful, consider giving the repository a ⭐.

**Detect. Investigate. Experiment. Improve.**

[![GitHub Stars](https://img.shields.io/github/stars/Denish2410/DriftLens?style=social)](https://github.com/Denish2410/DriftLens)

</div>
