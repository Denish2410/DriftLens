"""End-to-end experiment flow: demo data -> training -> stress test -> vulnerability map ->
explainability -> simulation -> benchmark -> forecast -> reports."""

import csv
import io

import pytest

from tests.conftest import hdr

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_hours",
    "contract",
    "payment_method",
]


@pytest.fixture
def trained(client, user, project):
    pid = project["id"]
    dv = client.post(
        f"/api/v1/projects/{pid}/datasets/demo?demo=customer_churn&rows=1500", headers=hdr(user)
    ).json()
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "churn", "task": "binary_classification"},
        headers=hdr(user),
    ).json()
    exp = client.post(
        f"/api/v1/projects/{pid}/retraining",
        json={
            "model_id": m["id"],
            "dataset_version_id": dv["id"],
            "algorithm": "logistic_regression",
            "features": FEATURES,
            "categorical_features": ["contract", "payment_method"],
            "target_column": "churned",
            "version": "v1",
            "seed": 1,
        },
        headers=hdr(user),
    )
    assert exp.status_code == 202, exp.text
    e = client.get(
        f"/api/v1/projects/{pid}/experiments/{exp.json()['id']}", headers=hdr(user)
    ).json()
    assert e["status"] == "completed", e["error"]
    return pid, m, dv, e


def test_training_registers_unpromoted_internal_version(client, user, trained):
    pid, m, _dv, e = trained
    assert e["summary"]["promoted"] is False
    assert e["summary"]["test_metrics"]["roc_auc"] > 0.6
    versions = client.get(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions", headers=hdr(user)
    ).json()
    assert versions[0]["source"] == "internal" and len(versions[0]["artifact_sha256"]) == 64
    assert (
        client.get(f"/api/v1/projects/{pid}/models/{m['id']}", headers=hdr(user)).json()[
            "active_version_id"
        ]
        is None
    )


def test_retraining_comparison(client, user, trained):
    pid, m, dv, e = trained
    r = client.post(
        f"/api/v1/projects/{pid}/retraining",
        json={
            "model_id": m["id"],
            "dataset_version_id": dv["id"],
            "algorithm": "random_forest",
            "params": {"n_estimators": 30},
            "features": FEATURES,
            "categorical_features": ["contract", "payment_method"],
            "target_column": "churned",
            "version": "v2",
            "compare_with_version_id": e["summary"]["model_version_id"],
        },
        headers=hdr(user),
    ).json()
    exp = client.get(f"/api/v1/projects/{pid}/experiments/{r['id']}", headers=hdr(user)).json()
    comp = exp["summary"]["comparison"]
    assert comp["evaluated_on"] == "candidate held-out test split"
    assert "roc_auc" in comp["previous"] and "roc_auc" in comp["candidate"]
    table = client.get(
        f"/api/v1/projects/{pid}/models/{m['id']}/comparison", headers=hdr(user)
    ).json()
    assert [t["version"] for t in table] == ["v1", "v2"]


def test_stress_test_vulnerability_and_report(client, user, trained):
    pid, _m, dv, e = trained
    mv = e["summary"]["model_version_id"]
    r = client.post(
        f"/api/v1/projects/{pid}/stress-tests",
        json={
            "model_version_id": mv,
            "dataset_version_id": dv["id"],
            "scenarios": [
                {"perturbation": "gaussian_noise", "features": ["tenure_months"]},
                {"perturbation": "mean_shift", "features": ["usage_hours"]},
            ],
            "severities": [0, 0.5, 1.0],
            "metric": "roc_auc",
            "min_acceptable": 0.72,
            "trials": 2,
        },
        headers=hdr(user),
    )
    assert r.status_code == 202, r.text
    exp = client.get(
        f"/api/v1/projects/{pid}/experiments/{r.json()['id']}", headers=hdr(user)
    ).json()
    assert exp["status"] == "completed", exp["error"]
    assert exp["summary"]["completed_trials"] == 12
    vmap = client.get(
        f"/api/v1/projects/{pid}/experiments/{exp['id']}/vulnerability-map", headers=hdr(user)
    ).json()
    assert len(vmap["rows"]) == 2
    # demo lineage provides an oracle, so mean-shift cells are measured with relabelled data
    shift_cells = vmap["rows"][1]["cells"]
    assert all(c["status"] == "measured" for c in shift_cells)
    cells = client.get(
        f"/api/v1/projects/{pid}/experiments/{exp['id']}/cells"
        f"?scenario=gaussian_noise:tenure_months&severity=1.0",
        headers=hdr(user),
    ).json()
    assert len(cells) == 2 and cells[0]["labels_source"] == "original"
    rep = client.post(
        f"/api/v1/projects/{pid}/reports",
        json={"report_type": "vulnerability", "experiment_id": exp["id"]},
        headers=hdr(user),
    ).json()
    assert rep["content"]["seed"] == 0 and rep["content"]["limitations"]
    html = client.get(
        f"/api/v1/projects/{pid}/reports/{rep['id']}/export?format=html", headers=hdr(user)
    )
    assert html.status_code == 200 and "<table>" in html.text
    assert "default-src 'none'" in html.headers["content-security-policy"]


def test_stress_test_requires_internal_version(client, user, project):
    pid = project["id"]
    m = client.post(
        f"/api/v1/projects/{pid}/models",
        json={"name": "ext", "task": "regression"},
        headers=hdr(user),
    ).json()
    mv = client.post(
        f"/api/v1/projects/{pid}/models/{m['id']}/versions",
        json={"version": "1", "features": ["a"]},
        headers=hdr(user),
    ).json()
    dv = client.post(
        f"/api/v1/projects/{pid}/datasets/demo?demo=house_prices&rows=600", headers=hdr(user)
    ).json()
    r = client.post(
        f"/api/v1/projects/{pid}/stress-tests",
        json={
            "model_version_id": mv["id"],
            "dataset_version_id": dv["id"],
            "scenarios": [{"perturbation": "gaussian_noise", "features": ["a"]}],
            "severities": [0.5],
            "metric": "rmse",
            "min_acceptable": 1,
        },
        headers=hdr(user),
    )
    assert r.status_code == 422
    assert "internal model version" in r.json()["error"]["message"]


def test_explainability_and_simulation(client, user, trained):
    pid, _m, dv, e = trained
    mv = e["summary"]["model_version_id"]
    ex = client.post(
        f"/api/v1/projects/{pid}/explainability",
        json={"model_version_id": mv, "dataset_version_id": dv["id"], "max_rows": 20},
        headers=hdr(user),
    ).json()
    done = client.get(f"/api/v1/projects/{pid}/experiments/{ex['id']}", headers=hdr(user)).json()
    assert done["status"] == "completed", done["error"]
    art = client.get(
        f"/api/v1/projects/{pid}/experiments/{ex['id']}/artifact", headers=hdr(user)
    ).json()
    assert art["shap_reference"]["sample_size"] == 20
    assert len(art["permutation_importance"]["features"]) == len(FEATURES)

    sim = client.post(
        f"/api/v1/projects/{pid}/simulations",
        json={
            "dataset_version_id": dv["id"],
            "perturbation": "missing_injection",
            "features": ["tenure_months"],
            "severity": 0.5,
            "seed": 3,
            "pattern": "sudden",
            "start": 100,
            "name": "missing-tenure",
        },
        headers=hdr(user),
    ).json()
    s = client.get(f"/api/v1/projects/{pid}/experiments/{sim['id']}", headers=hdr(user)).json()
    assert s["status"] == "completed", s["error"]
    assert s["summary"]["label_policy"] == "preserved"
    assert s["summary"]["ground_truth"]["drift_start"] == 100


def test_benchmark_forecast_and_cancel(client, user, project):
    pid = project["id"]
    b = client.post(
        f"/api/v1/projects/{pid}/benchmarks",
        json={
            "detectors": ["ks_test", "page_hinkley"],
            "scenarios": [{"name": "s", "pattern": "sudden", "length": 1200, "drift_start": 600}],
            "eval_seeds": [1, 2],
            "window": 150,
        },
        headers=hdr(user),
    ).json()
    bd = client.get(f"/api/v1/projects/{pid}/experiments/{b['id']}", headers=hdr(user)).json()
    assert bd["status"] == "completed" and "s" in bd["summary"]["rankings_by_scenario"]
    bad = client.post(
        f"/api/v1/projects/{pid}/benchmarks",
        json={
            "detectors": ["ks_test"],
            "scenarios": [{"name": "s"}],
            "eval_seeds": [1],
            "tuning_seeds": [1],
        },
        headers=hdr(user),
    )
    assert bad.status_code == 422

    vals = [0.01 * i for i in range(20)]
    f = client.post(
        f"/api/v1/projects/{pid}/forecasts",
        json={"values": vals, "horizon": 5, "threshold": 0.21},
        headers=hdr(user),
    ).json()
    fd = client.get(f"/api/v1/projects/{pid}/experiments/{f['id']}", headers=hdr(user)).json()
    assert fd["summary"]["available"] is True
    short = client.post(
        f"/api/v1/projects/{pid}/forecasts", json={"values": [0.1, 0.2]}, headers=hdr(user)
    ).json()
    sd = client.get(f"/api/v1/projects/{pid}/experiments/{short['id']}", headers=hdr(user)).json()
    assert sd["summary"]["available"] is False

    done = client.post(
        f"/api/v1/projects/{pid}/experiments/{fd['id']}/cancel", headers=hdr(user)
    ).json()
    assert done["status"] == "completed"  # terminal experiments are unaffected


def test_csv_report_export_is_formula_safe(client, user, project):
    pid = project["id"]
    did = client.post(
        f"/api/v1/projects/{pid}/datasets", json={"name": "q"}, headers=hdr(user)
    ).json()["id"]
    from tests.conftest import upload_csv

    ref = upload_csv(client, user, pid, did, "a,b\n1,x\n2,y\n3,x\n").json()["id"]
    cur = upload_csv(client, user, pid, did, "a,b\n1,=HYPERLINK(1)\n2,y\n3,x\n").json()["id"]
    a = client.post(
        f"/api/v1/projects/{pid}/data-quality",
        json={"reference_dataset_version_id": ref, "current_dataset_version_id": cur},
        headers=hdr(user),
    ).json()
    rep = client.post(
        f"/api/v1/projects/{pid}/reports",
        json={"report_type": "data_quality", "analysis_id": a["id"]},
        headers=hdr(user),
    ).json()
    text = client.get(
        f"/api/v1/projects/{pid}/reports/{rep['id']}/export?format=csv", headers=hdr(user)
    ).text
    cells = [c for row in csv.reader(io.StringIO(text)) for c in row]
    assert not any(c.startswith("=") for c in cells)
    assert any(c.startswith("'=HYPERLINK") for c in cells)
    wrong = client.post(
        f"/api/v1/projects/{pid}/reports",
        json={"report_type": "drift", "analysis_id": a["id"]},
        headers=hdr(user),
    )
    assert wrong.status_code == 422
