"""Second-life battery grading: the real-world decision this model enables.

When electric-vehicle batteries retire (~70-80% State of Health) they are not
waste — at 60-80% SOH they are valuable for stationary solar / grid / off-grid
storage. Before reuse each pack must be *graded*, and the industry-standard grade
is a full constant-current capacity test that takes roughly an hour per cell and
does not scale to the millions of cells the EV wave will retire.

This module turns the SOH estimator into that grading decision and quantifies the
value proposition:

  1. GRADE  — map estimated SOH to a reuse decision (A: high-value reuse,
              B: second-life storage, C: recycle) and measure how often the
              grade is right, and — critically — how often the model *over-grades*
              (passes a weaker cell as stronger), which is the unsafe error.
  2. SPEED  — estimate SOH from only the first fraction of the discharge (a fast
              partial diagnostic) instead of a full capacity test, and show how
              little accuracy is lost. That is the actual saving: minutes, not
              an hour, per cell.

All models are trained leave-one-cell-out (graded cells are ones the model has
never seen — exactly a recycler's situation). Random Forest is used throughout;
it is the robust performer on this tabular problem.

Usage:  python src/screening.py
Outputs: results/grading.json, results/grading_confusion.png, results/screening_speed.png
"""
import json
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from data_prep import PROJECT_ROOT, cell_arrays, usable_cells
from models import train_random_forest

RESULTS = PROJECT_ROOT / "results"

# Reuse-grade thresholds on State of Health (used-battery grading).
GRADES = ["A: high-value reuse", "B: second-life storage", "C: recycle"]


def grade_of(soh: np.ndarray) -> np.ndarray:
    """Map SOH -> grade index (0=A best, 2=C recycle)."""
    g = np.full(len(soh), 2, int)          # default C
    g[soh >= 0.65] = 1                      # B
    g[soh >= 0.80] = 0                      # A
    return g


def loo_soh_predictions(frac: float, with_meta: bool = False):
    """Leave-one-cell-out RF SOH predictions pooled over all held-out cells,
    using a partial-discharge diagnostic of length `frac`. Returns (true, pred),
    plus per-sample (cell, ambient_C, cycle) metadata when with_meta=True."""
    cells = usable_cells()
    data = {c: cell_arrays(c, frac) for c in cells}    # X, soh, rul, idx, amb
    y_true, y_pred, meta = [], [], []
    for test in cells:
        fit = [c for c in cells if c != test]
        Xtr = np.vstack([data[c][0] for c in fit])
        ytr = np.concatenate([data[c][1] for c in fit])
        sc = StandardScaler().fit(Xtr)
        rf = train_random_forest(sc.transform(Xtr), ytr)
        Xte, yte = data[test][0], data[test][1]
        y_true.append(yte)
        y_pred.append(rf.predict(sc.transform(Xte)))
        if with_meta:
            amb = int(data[test][4]); idx = data[test][3]
            meta.extend((test, amb, int(cy)) for cy in idx)
    true, pred = np.concatenate(y_true), np.concatenate(y_pred)
    return (true, pred, meta) if with_meta else (true, pred)


def save_cycle_predictions(path):
    """Persist per-cell-per-cycle grading results for the SQL analytics layer."""
    import csv
    true, pred, meta = loo_soh_predictions(1.0, with_meta=True)
    gt, gp = grade_of(true), grade_of(pred)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "ambient_c", "cycle", "true_soh", "pred_soh",
                    "true_grade", "pred_grade"])
        for (cell, amb, cyc), ts, ps, a, b in zip(meta, true, pred, gt, gp):
            w.writerow([cell, amb, cyc, round(float(ts), 4), round(float(ps), 4),
                        "ABC"[a], "ABC"[b]])


def grading_metrics(true_soh, pred_soh) -> dict:
    gt, gp = grade_of(true_soh), grade_of(pred_soh)
    n = len(gt)
    accuracy = float(np.mean(gt == gp))
    # over-grade = predicted a BETTER grade than reality (index lower) — the
    # unsafe error: a recycle/marginal cell passed as reuse-ready.
    over = float(np.mean(gp < gt))
    under = float(np.mean(gp > gt))
    conf = np.zeros((3, 3), int)
    for a, b in zip(gt, gp):
        conf[a, b] += 1
    return {"n": n, "accuracy": round(accuracy, 3),
            "over_grade_rate": round(over, 3), "under_grade_rate": round(under, 3),
            "confusion": conf.tolist()}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def plot_confusion(conf, filename):
    conf = np.array(conf)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(conf, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(["A", "B", "C"]); ax.set_yticklabels(["A", "B", "C"])
    ax.set_xlabel("predicted grade"); ax.set_ylabel("true grade")
    ax.set_title("Second-life grading (full discharge)")
    for a in range(3):
        for b in range(3):
            ax.text(b, a, conf[a, b], ha="center", va="center",
                    color="white" if conf[a, b] > conf.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(filename, dpi=140); plt.close(fig)


def plot_speed(rows, filename):
    fracs = [r["frac"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(7.5, 4.4))
    ax1.plot(fracs, [r["soh_rmse"] * 100 for r in rows], "-o", color="#1f77b4")
    ax1.set_xlabel("fraction of discharge used (fast partial diagnostic)")
    ax1.set_ylabel("SOH RMSE (%)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.invert_xaxis()
    ax2 = ax1.twinx()
    ax2.plot(fracs, [r["grading_accuracy"] * 100 for r in rows], "-s", color="#d62728")
    ax2.set_ylabel("grading accuracy (%)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_title("Faster screening vs. accuracy: less discharge, minutes not an hour")
    fig.tight_layout(); fig.savefig(filename, dpi=140); plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)

    # 1) grading on the full-discharge model
    true_full, pred_full = loo_soh_predictions(frac=1.0)
    grading = grading_metrics(true_full, pred_full)
    grading["soh_rmse"] = round(rmse(true_full, pred_full), 4)
    grading["true_grade_mix"] = {GRADES[k]: int(v) for k, v in
                                 sorted(Counter(grade_of(true_full)).items())}

    # 2) speed sweep: partial-discharge diagnostics
    typical_full_seconds = float(np.median([
        cell_arrays(c)[0][:, 1].max() for c in usable_cells()]))  # discharge_time feat
    rows = []
    for frac in [1.0, 0.5, 0.33, 0.25, 0.15]:
        t, p = loo_soh_predictions(frac)
        m = grading_metrics(t, p)
        rows.append({"frac": frac, "soh_rmse": round(rmse(t, p), 4),
                     "grading_accuracy": m["accuracy"],
                     "over_grade_rate": m["over_grade_rate"],
                     "est_minutes": round(frac * typical_full_seconds / 60, 1)})

    save_cycle_predictions(RESULTS / "predictions.csv")
    plot_confusion(grading["confusion"], RESULTS / "grading_confusion.png")
    plot_speed(rows, RESULTS / "screening_speed.png")
    out = {"grading_full_discharge": grading, "speed_sweep": rows,
           "grade_thresholds": {"A": "SOH>=0.80", "B": "0.65<=SOH<0.80", "C": "SOH<0.65"}}
    (RESULTS / "grading.json").write_text(json.dumps(out, indent=2))

    print("=== Second-life grading (full discharge) ===")
    print(f"  cells graded (leave-one-cell-out): {grading['n']} cycle-samples")
    print(f"  grade mix (true): {grading['true_grade_mix']}")
    print(f"  grading accuracy: {grading['accuracy']*100:.1f}%")
    print(f"  over-grade (unsafe) rate: {grading['over_grade_rate']*100:.1f}%  |  "
          f"under-grade (conservative): {grading['under_grade_rate']*100:.1f}%")
    print("\n=== Fast partial-diagnostic screening ===")
    print(f"  {'discharge used':>15}{'~minutes':>10}{'SOH RMSE':>10}{'grading acc':>13}{'over-grade':>12}")
    for r in rows:
        print(f"  {int(r['frac']*100):>13}% {r['est_minutes']:>9}{r['soh_rmse']*100:>9.1f}%"
              f"{r['grading_accuracy']*100:>12.1f}%{r['over_grade_rate']*100:>11.1f}%")
    print(f"\n[saved] {RESULTS/'grading.json'} + grading_confusion.png + screening_speed.png")


if __name__ == "__main__":
    main()
