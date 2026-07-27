"""Train and persist the production grading model.

The leave-one-cell-out experiment (run.py) measures honest generalization. For
serving, we instead fit one model on *all* clean cells and save it, so the API
can grade a new battery. Artifacts: the fitted scaler + Random Forest, the
feature order, and the reuse-grade thresholds.

Usage:  python src/train_production.py   ->  artifacts/grading_model.joblib
"""
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from data_prep import FEATURE_COLS, PROJECT_ROOT, cell_arrays, usable_cells
from models import train_random_forest
from screening import GRADES

ARTIFACTS = PROJECT_ROOT / "artifacts"
GRADE_THRESHOLDS = {"A": 0.80, "B": 0.65}    # A: SOH>=0.80, B: >=0.65, else C


def main() -> None:
    cells = usable_cells()
    X = np.vstack([cell_arrays(c)[0] for c in cells])
    y = np.concatenate([cell_arrays(c)[1] for c in cells])
    scaler = StandardScaler().fit(X)
    model = train_random_forest(scaler.transform(X), y)

    ARTIFACTS.mkdir(exist_ok=True)
    out = ARTIFACTS / "grading_model.joblib"
    joblib.dump({
        "scaler": scaler,
        "model": model,
        "features": FEATURE_COLS,
        "grade_thresholds": GRADE_THRESHOLDS,
        "grade_labels": GRADES,
        "trained_on_cells": cells,
    }, out)
    print(f"trained on {len(cells)} cells, {len(y)} cycles")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
