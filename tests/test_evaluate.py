import json

import numpy as np
import pytest

import evaluate as E
from inference import METRICS, rescale


def overconfident(n=4000, factor=3.0):
    """Labels drawn from softmax(z), but the model reports factor * z."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(n, 7)) * 1.5
    y = np.array([rng.choice(7, p=p) for p in E.softmax(z)])
    return z * factor, y


def test_temperature_recovers_the_overconfidence_and_lowers_ece():
    logits, y = overconfident()
    t = E.fit_temperature(logits, y)
    assert t == pytest.approx(3.0, rel=0.1)
    assert E.expected_calibration_error(E.softmax(logits, t), y) < E.expected_calibration_error(E.softmax(logits), y) / 3


def test_ece_is_zero_when_sure_and_right_and_one_when_sure_and_wrong():
    probs = np.eye(7)
    assert E.expected_calibration_error(probs, np.arange(7)) == 0
    assert E.expected_calibration_error(probs, (np.arange(7) + 1) % 7) == 1


def test_mcnemar():
    y = np.zeros(100, int)
    worse = np.r_[np.ones(20, int), np.zeros(80, int)]
    assert E.mcnemar(y, y, y) == 1.0
    assert E.mcnemar(y, y, worse) == pytest.approx(2 * 0.5**20)


def test_bootstrap_interval_contains_the_score():
    y = np.random.default_rng(0).integers(0, 7, 500)
    pred = np.where(np.arange(500) < 350, y, (y + 1) % 7)
    low, high = E.bootstrap_interval(y, pred, E.accuracy, repeats=300)
    assert low < 0.7 < high and high - low < 0.12


def test_rescaling_probabilities_equals_rescaling_logits():
    z = np.random.default_rng(0).normal(size=(5, 7))
    np.testing.assert_allclose(rescale(E.softmax(z), 0.77), E.softmax(z, 0.77))


def test_committed_results_support_the_readme():
    report = json.loads(METRICS.read_text())
    ensemble = report["ensembles"]["ensemble (all 8)"]
    assert ensemble["accuracy"] > max(r["accuracy"] for r in report["models"].values())
    assert ensemble["mcnemar_p_vs_best"] < 0.001
