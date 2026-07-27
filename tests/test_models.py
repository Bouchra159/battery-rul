"""Data-independent tests: windowing and model plumbing."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import calibrate_interval_scale, interval_coverage, rmse  # noqa: E402
from models import make_windows, train_random_forest  # noqa: E402


def test_make_windows_shapes():
    X = np.arange(40, dtype=float).reshape(10, 4)
    y = np.arange(10, dtype=float)
    xw, yw = make_windows(X, y, window=5)
    assert xw.shape == (6, 5, 4)          # 10 - 5 + 1 windows
    assert yw.shape == (6,)
    assert yw[0] == 4 and yw[-1] == 9     # target = last cycle in each window


def test_make_windows_too_short():
    X = np.zeros((3, 4)); y = np.zeros(3)
    xw, yw = make_windows(X, y, window=5)
    assert xw.shape[0] == 0 and yw.shape[0] == 0


def test_random_forest_learns_monotone_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 3 * X[:, 0] + 0.1 * rng.normal(size=200)   # learnable
    rf = train_random_forest(X, y)
    assert rmse(y, rf.predict(X)) < 1.0            # fits the signal


def test_conformal_scale_restores_coverage():
    """Deliberately overconfident (too-small) std should be widened by the
    conformal scale so calibrated coverage reaches ~90%."""
    rng = np.random.default_rng(1)
    y = rng.normal(size=500)
    mean = np.zeros(500)
    std = np.full(500, 0.3)                          # underestimates true spread (1.0)
    raw = interval_coverage(y, mean, std)
    scale = calibrate_interval_scale(y, mean, std, target=0.90)
    cal = interval_coverage(y, mean, std, z=scale)
    assert raw < 0.90                                # raw is overconfident
    assert abs(cal - 0.90) < 0.05                    # conformal fixes it
