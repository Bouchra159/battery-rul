"""Data-independent tests for the second-life grading decision logic."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from screening import GRADES, grade_of, grading_metrics  # noqa: E402


def test_grade_thresholds():
    soh = np.array([0.95, 0.80, 0.79, 0.65, 0.64, 0.30])
    #                A     A     B     B     C     C
    assert list(grade_of(soh)) == [0, 0, 1, 1, 2, 2]
    assert len(GRADES) == 3


def test_perfect_grading_has_no_error():
    soh = np.array([0.95, 0.72, 0.60, 0.85])
    m = grading_metrics(soh, soh.copy())
    assert m["accuracy"] == 1.0
    assert m["over_grade_rate"] == 0.0
    assert m["under_grade_rate"] == 0.0


def test_over_grade_is_predicting_a_better_grade_than_truth():
    true = np.array([0.60, 0.60])   # both truly grade C (recycle)
    pred = np.array([0.85, 0.72])   # predicted A and B — both too optimistic
    m = grading_metrics(true, pred)
    assert m["over_grade_rate"] == 1.0     # every prediction is unsafe over-grade
    assert m["under_grade_rate"] == 0.0


def test_confusion_matrix_totals():
    true = np.array([0.95, 0.72, 0.60])
    pred = np.array([0.95, 0.60, 0.60])
    m = grading_metrics(true, pred)
    assert np.array(m["confusion"]).sum() == len(true)


def test_fleet_impact_and_scaling():
    """Impact math: healthy cells produce reuse value and CO2 savings;
    the energy-scaled figure is internally consistent."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from impact import fleet_impact, scale_to_energy
    imp = fleet_impact([0.9, 0.8, 0.5])          # two reusable, one recycle
    assert imp.n_second_life == 2 and imp.n_recycle == 1
    assert imp.value_recovered_usd > 0 and imp.co2_avoided_kg > 0
    scaled = scale_to_energy(imp, target_gwh=100.0)
    assert 0 < scaled["diversion_efficiency_pct"] <= 100
    assert scaled["reused_GWh"] > 0
