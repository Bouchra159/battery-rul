"""Tests for the grading service — skipped until the model artifact is built."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

pytest.importorskip("fastapi")
_have_model = (ROOT / "artifacts" / "grading_model.joblib").exists()
needs_model = pytest.mark.skipif(
    not _have_model, reason="run src/train_production.py to build the model")


@needs_model
def _client():
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT / "serve"))
    import app as service
    return TestClient(service.app)


@needs_model
def test_health_and_schema():
    c = _client()
    assert c.get("/health").json()["status"] == "ok"
    body = c.get("/schema").json()
    assert "ambient_temp" in body["features"]
    assert body["grade_thresholds"]["A"] > body["grade_thresholds"]["B"]


@needs_model
def test_grade_a_synthetic_healthy_cell():
    """A long, high-voltage discharge (healthy cell) should grade well and
    return a valid SOH and grade."""
    c = _client()
    n = 200
    payload = {
        "voltage": list(np.linspace(4.1, 3.2, n)),
        "current": [-2.0] * n,
        "temperature": list(np.linspace(24, 38, n)),
        "time": list(np.linspace(0, 3600, n)),
        "ambient_c": 24.0,
        "fraction": 1.0,
    }
    r = c.post("/grade", json=payload).json()
    assert 0.0 <= r["state_of_health"] <= 1.2
    assert r["grade"] in ("A", "B", "C")
    assert r["recommendation"]


@needs_model
def test_grade_rejects_malformed_input():
    c = _client()
    bad = {"voltage": [4.0, 3.9], "current": [-2.0], "temperature": [25.0],
           "time": [0.0], "ambient_c": 24.0}
    assert c.post("/grade", json=bad).status_code == 422
