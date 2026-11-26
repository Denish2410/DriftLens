import numpy as np
import pandas as pd
import pytest
from scipy import stats

from ml_engine.drift.base import ResultStatus
from ml_engine.drift.category_frequency import UnseenCategoryDetector, compare_category_frequencies
from ml_engine.drift.chi_square import ChiSquareDetector, cochran_rule_satisfied
from ml_engine.drift.jensen_shannon import CategoricalJensenShannonDetector
from ml_engine.drift.total_variation import TotalVariationDetector, total_variation_distance


def _cats(rng, probs, n=2000, labels=("a", "b", "c")):
    return pd.Series(rng.choice(list(labels), n, p=probs))


def test_chi_square_matches_scipy(rng):
    ref, cur = _cats(rng, [0.5, 0.3, 0.2]), _cats(rng, [0.3, 0.3, 0.4])
    r = ChiSquareDetector().detect(ref, cur)
    table = np.vstack([ref.value_counts().sort_index(), cur.value_counts().sort_index()])
    chi2, p, *_ = stats.chi2_contingency(table, correction=False)
    assert r.statistic == pytest.approx(chi2)
    assert r.p_value == pytest.approx(p)
    assert r.drift_detected
    assert 0 < r.effect_size <= 1  # Cramer's V


def test_chi_square_no_drift(rng):
    r = ChiSquareDetector().detect(_cats(rng, [0.5, 0.3, 0.2]), _cats(rng, [0.5, 0.3, 0.2]))
    assert not r.drift_detected


def test_chi_square_pools_sparse_categories(rng):
    # Each rare label alone is too sparse, but pooled they satisfy Cochran's rule.
    ref = pd.Series(["a"] * 100 + ["b"] * 100 + [f"r{i}" for i in range(6)] * 2)
    cur = pd.Series(["a"] * 100 + ["b"] * 100 + [f"s{i}" for i in range(6)] * 2)
    r = ChiSquareDetector().detect(ref, cur)
    assert r.status == ResultStatus.OK
    assert "__other__" in r.details["categories_tested"]


def test_chi_square_not_applicable_when_pooled_bucket_still_sparse():
    ref = pd.Series(["a"] * 100 + ["b"] * 100 + ["r1", "r2"])
    cur = pd.Series(["a"] * 100 + ["b"] * 100 + ["r3"])
    r = ChiSquareDetector().detect(ref, cur)
    assert r.status == ResultStatus.NOT_APPLICABLE
    assert r.p_value is None


def test_chi_square_not_applicable_single_category():
    r = ChiSquareDetector().detect(pd.Series(["x"] * 50), pd.Series(["x"] * 50))
    assert r.status == ResultStatus.NOT_APPLICABLE
    assert r.p_value is None and not r.drift_detected


def test_cochran_rule():
    assert cochran_rule_satisfied(np.array([[5.0, 6.0], [7.0, 8.0]]))
    assert not cochran_rule_satisfied(np.array([[0.5, 6.0], [7.0, 8.0]]))


def test_total_variation_distance():
    assert total_variation_distance(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0
    assert total_variation_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 1
    assert total_variation_distance(np.array([0.6, 0.4]), np.array([0.4, 0.6])) == pytest.approx(
        0.2
    )


def test_tvd_detector_lists_largest_change(rng):
    r = TotalVariationDetector().detect(_cats(rng, [0.6, 0.3, 0.1]), _cats(rng, [0.3, 0.3, 0.4]))
    assert r.drift_detected
    assert r.details["largest_changes"][0]["category"] in {"a", "c"}


def test_categorical_js(rng):
    det = CategoricalJensenShannonDetector()
    assert det.detect(_cats(rng, [0.6, 0.3, 0.1]), _cats(rng, [0.1, 0.3, 0.6])).drift_detected
    assert not det.detect(_cats(rng, [0.6, 0.3, 0.1]), _cats(rng, [0.6, 0.3, 0.1])).drift_detected


def test_unseen_categories_detected():
    ref = pd.Series(["a", "b"] * 50)
    cur = pd.Series(["a"] * 90 + ["z"] * 10)
    r = UnseenCategoryDetector().detect(ref, cur)
    assert r.statistic == pytest.approx(0.1)
    assert r.drift_detected
    assert r.details["unseen_categories"] == [{"category": "z", "count": 10}]
    assert r.details["reference_categories_missing_in_current"] == ["b"]


def test_frequency_comparison_rows():
    rows = compare_category_frequencies(
        pd.Series(["a", "a", "b", "b"]), pd.Series(["a", "c", "c", "c"])
    )
    by_cat = {r["category"]: r for r in rows}
    assert by_cat["c"]["unseen_in_reference"] and by_cat["c"]["relative_change"] is None
    assert by_cat["b"]["missing_in_current"]
    assert by_cat["a"]["relative_change"] == pytest.approx(-0.5)
