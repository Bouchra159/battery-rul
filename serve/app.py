"""Battery second-life grading service.

Submit a (partial) discharge measurement of a used cell and receive its estimated
State of Health and reuse grade — the fast triage decision a recycling or storage
operation makes, in one HTTP call instead of an hour-long capacity test.

Run:
    python src/train_production.py            # once, builds artifacts/grading_model.joblib
    uvicorn serve.app:app --port 8000
Docker:
    docker build -t battery-grader . && docker run -p 8000:8000 battery-grader

Repo: https://github.com/Bouchra159/battery-rul
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from data_prep import curve_feature_vector  # noqa: E402
from impact import fleet_impact, scale_to_energy  # noqa: E402

ART = PROJECT_ROOT / "artifacts" / "grading_model.joblib"
if not ART.exists():
    raise RuntimeError("Missing artifacts/grading_model.joblib — run "
                       "`python src/train_production.py` first.")
BUNDLE = joblib.load(ART)
SCALER, MODEL = BUNDLE["scaler"], BUNDLE["model"]
FEATURES, THRESH, LABELS = BUNDLE["features"], BUNDLE["grade_thresholds"], BUNDLE["grade_labels"]

app = FastAPI(title="Second-Life Battery Grader",
              description="Estimate State of Health and reuse grade from a "
                          "(partial) discharge curve — no full capacity test.")


class Discharge(BaseModel):
    """One full discharge curve of a used cell. (The partial-diagnostic speed
    result in screening.py needs a model trained on partial data; this service
    grades from a full discharge, which the production model is trained for.)"""
    voltage: list[float] = Field(..., description="Voltage_measured samples (V)")
    current: list[float] = Field(..., description="Current_measured samples (A)")
    temperature: list[float] = Field(..., description="Temperature_measured samples (C)")
    time: list[float] = Field(..., description="Time samples (s), same length")
    ambient_c: float = Field(24.0, description="Ambient temperature (C)")


def _grade(soh: float) -> tuple[str, str]:
    if soh >= THRESH["A"]:
        return "A", LABELS[0]
    if soh >= THRESH["B"]:
        return "B", LABELS[1]
    return "C", LABELS[2]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "trained_on_cells": len(BUNDLE["trained_on_cells"])}


@app.get("/schema")
def schema() -> dict:
    return {"features": FEATURES, "grade_thresholds": THRESH, "grades": LABELS}


@app.post("/grade")
def grade(d: Discharge) -> dict:
    n = len(d.voltage)
    if not (len(d.current) == len(d.temperature) == len(d.time) == n) or n < 5:
        raise HTTPException(422, "voltage/current/temperature/time must be equal-"
                                 "length arrays of at least 5 samples")
    feats = curve_feature_vector(d.voltage, d.current, d.temperature, d.time,
                                 d.ambient_c)
    x = np.array([[feats[f] for f in FEATURES]], float)
    soh = float(np.clip(MODEL.predict(SCALER.transform(x))[0], 0.0, 1.2))
    grade, label = _grade(soh)
    return {
        "state_of_health": round(soh, 3),
        "grade": grade,
        "grade_label": label,
        "recommendation": {"A": "high-value reuse", "B": "second-life storage",
                           "C": "send to recycling"}[grade],
        "note": "triage estimate; confirm borderline cells (SOH near 0.65) with a full test",
    }


def _grade_one(d: "Discharge") -> dict:
    feats = curve_feature_vector(d.voltage, d.current, d.temperature, d.time, d.ambient_c)
    x = np.array([[feats[f] for f in FEATURES]], float)
    soh = float(np.clip(MODEL.predict(SCALER.transform(x))[0], 0.0, 1.2))
    g, _ = _grade(soh)
    return {"state_of_health": round(soh, 3), "grade": g}


@app.post("/grade-batch")
def grade_batch(cells: list[Discharge]) -> dict:
    """Grade a whole batch of retired cells and return the fleet triage split
    plus the economic / CO2 impact of the reuse decision (see impact.py)."""
    if not cells:
        raise HTTPException(422, "provide a non-empty list of discharges")
    graded = [_grade_one(d) for d in cells]
    sohs = [g["state_of_health"] for g in graded]
    imp = fleet_impact(sohs)
    counts = {k: sum(g["grade"] == k for g in graded) for k in "ABC"}
    return {
        "fleet_size": len(graded),
        "grade_counts": counts,
        "impact_this_batch": imp.as_dict(),
        "impact_scaled_100GWh_2030": scale_to_energy(imp),
        "cells": graded,
    }
