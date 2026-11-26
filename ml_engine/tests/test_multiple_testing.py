import pytest

from ml_engine.drift.multiple_testing import adjust_p_values


def test_bonferroni():
    assert adjust_p_values([0.01, 0.04, None], "bonferroni") == [0.02, 0.08, None]


def test_benjamini_hochberg_known_example():
    # Classic example; compare with statsmodels' fdr_bh output.
    from statsmodels.stats.multitest import multipletests

    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205]
    expected = multipletests(p, method="fdr_bh")[1]
    assert adjust_p_values(p) == pytest.approx(list(expected))


def test_bh_is_monotone_and_bounded():
    adj = adjust_p_values([0.9, 0.5, 0.99, 0.01])
    assert all(0 <= a <= 1 for a in adj)
    assert adj[3] <= adj[1] <= adj[0] <= adj[2]


def test_rejects_invalid():
    with pytest.raises(ValueError):
        adjust_p_values([1.2])
    with pytest.raises(ValueError):
        adjust_p_values([0.1], "holm-ish")


def test_all_none_passthrough():
    assert adjust_p_values([None, None]) == [None, None]
