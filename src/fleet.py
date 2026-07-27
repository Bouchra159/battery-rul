"""Fleet batch grading — the operational use: score a whole batch of retired
cells at once, triage them, and report the business impact.

A recycler or storage integrator does not grade one cell; they receive pallets of
retired packs. This module grades every usable cell (using each cell's latest
observed discharge as its intake test), applies a safety triage rule, and reports:
  * the reuse / recycle / needs-confirmatory-test split,
  * economic and CO2 impact (see impact.py),
  * economic + CO2 impact scaled to real annual EV-retirement volume (GWh).

Usage:  python src/fleet.py
Outputs: results/fleet_report.json, results/fleet_grades.png
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from data_prep import PROJECT_ROOT, cell_arrays, usable_cells
from impact import fleet_impact, scale_to_energy
from models import train_random_forest
from screening import GRADES, grade_of

RESULTS = PROJECT_ROOT / "results"
# Cells whose estimated SOH lands near the reuse/recycle boundary can't be graded
# confidently (the model does not resolve the B/C line) -> send for a full test.
TRIAGE_BAND = (0.60, 0.72)


def grade_fleet():
    """Leave-one-cell-out estimate of each cell's *current* (latest) SOH, then
    grade + triage the fleet. Returns per-cell rows and the SOH list."""
    cells = usable_cells()
    data = {c: cell_arrays(c) for c in cells}
    rows, soh_now = [], []
    for test in cells:
        fit = [c for c in cells if c != test]
        Xtr = np.vstack([data[c][0] for c in fit])
        ytr = np.concatenate([data[c][1] for c in fit])
        sc = StandardScaler().fit(Xtr)
        rf = train_random_forest(sc.transform(Xtr), ytr)
        # the cell's most recent discharge = its intake measurement
        x_latest = sc.transform(data[test][0][-1:])
        soh = float(np.clip(rf.predict(x_latest)[0], 0.0, 1.2))
        g = "ABC"[int(grade_of(np.array([soh]))[0])]
        needs_test = TRIAGE_BAND[0] <= soh <= TRIAGE_BAND[1]
        rows.append({"cell": test, "ambient_C": int(data[test][4]),
                     "soh_estimate": round(soh, 3), "grade": g,
                     "decision": "confirm with full test" if needs_test
                     else {"A": "reuse (high value)", "B": "reuse (second-life)",
                           "C": "recycle"}[g]})
        soh_now.append(soh)
    return rows, soh_now


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows, soh_now = grade_fleet()
    imp = fleet_impact(soh_now)

    grades = [r["grade"] for r in rows]
    n_confirm = sum(r["decision"] == "confirm with full test" for r in rows)
    report = {
        "fleet_size": len(rows),
        "grade_counts": {g: grades.count(g) for g in ("A", "B", "C")},
        "needs_confirmatory_test": n_confirm,
        "impact_this_fleet": imp.as_dict(),
        "impact_scaled_100GWh": scale_to_energy(imp),
        "assumptions": {
            "cell_nominal_Wh": 7.4, "secondlife_value_per_kWh_usd": 60.0,
            "manufacturing_kg_CO2_per_kWh": 75.0, "secondlife_min_soh": 0.65},
        "cells": rows,
    }
    (RESULTS / "fleet_report.json").write_text(json.dumps(report, indent=2))

    # figure: grade distribution + scaled impact callout
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    counts = [grades.count(g) for g in ("A", "B", "C")]
    bars = ax.bar(["A: high-value", "B: second-life", "C: recycle"], counts,
                  color=["#2ca02c", "#1f77b4", "#d62728"])
    ax.bar_label(bars)
    ax.set_ylabel("cells"); ax.set_title("Fleet grading outcome (18 real retired cells)")
    s = report["impact_scaled_100GWh"]
    ax.text(0.98, 0.95,
            f"Scaled to ~100 GWh/yr retired (2030):\n"
            f"{s['diversion_efficiency_pct']}% of energy diverted to reuse\n"
            f"{s['reused_GWh']:,} GWh returned to second life\n"
            f"${s['value_recovered_usd_M']:,.0f}M recovered\n"
            f"{s['co2_avoided_tonnes']:,.0f} t CO2 avoided",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="#f5f5f5", ec="#999"))
    fig.tight_layout(); fig.savefig(RESULTS / "fleet_grades.png", dpi=140); plt.close(fig)

    print(f"Fleet of {report['fleet_size']} retired cells graded:")
    print(f"  grades: {report['grade_counts']}  | flagged for full test: {n_confirm}")
    print(f"  impact (this fleet): {imp.as_dict()}")
    print(f"  scaled to ~100 GWh/yr retired (2030): {report['impact_scaled_100GWh']}")
    print(f"\n[saved] {RESULTS/'fleet_report.json'} + fleet_grades.png")


if __name__ == "__main__":
    main()
