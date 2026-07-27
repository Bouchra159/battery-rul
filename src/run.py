"""Cross-cell State-of-Health estimation on the real NASA battery cells.

Primary task: estimate a cell's State of Health (SOH = capacity / initial
capacity) from the shape of its discharge curves (voltage / current / temperature
summaries) plus ambient temperature — WITHOUT using the measured capacity as an
input, so it is a genuine health-estimation problem, not a tautology.

Protocol: leave-one-cell-out over every quality-filtered cell. The model is
trained on all other cells and tested on a completely unseen battery — the
honest test of generalization to new hardware. Results are reported overall and
broken down by ambient temperature so cross-condition transfer is transparent.

Usage:  python src/run.py
Outputs: results/metrics.json + figures.
"""
import json
from collections import defaultdict

import numpy as np
from sklearn.preprocessing import StandardScaler

from data_prep import (BENCHMARK_CELLS, EOL_SOH, PROJECT_ROOT, cell_arrays,
                       usable_cells)
from evaluate import (mae, plot_by_temperature, plot_capacity, plot_soh, rmse)
from models import (make_windows, predict_lstm, train_lstm,
                    train_random_forest)

RESULTS = PROJECT_ROOT / "results"


def main() -> None:
    cells = usable_cells()
    data = {c: cell_arrays(c) for c in cells}          # X, soh, rul, idx, amb
    RESULTS.mkdir(exist_ok=True)

    per_cell, soh_plot = {}, {}
    by_temp_rf, by_temp_lstm = defaultdict(list), defaultdict(list)

    for test_cell in cells:
        rest = [c for c in cells if c != test_cell]
        fit_cells, val_cell = rest[:-1], rest[-1]
        amb = data[test_cell][4]

        scaler = StandardScaler().fit(np.vstack([data[c][0] for c in fit_cells]))

        def feats(c):
            return scaler.transform(data[c][0]), data[c][1]     # X_scaled, SOH

        # --- Random Forest on per-cycle features ---
        Xf = np.vstack([scaler.transform(data[c][0]) for c in fit_cells])
        yf = np.concatenate([data[c][1] for c in fit_cells])
        rf = train_random_forest(Xf, yf)
        Xte, yte = feats(test_cell)
        rf_pred = rf.predict(Xte)

        # --- LSTM on cycle windows ---
        xw_fit = np.vstack([make_windows(*feats(c))[0] for c in fit_cells])
        yw_fit = np.concatenate([make_windows(*feats(c))[1] for c in fit_cells])
        xw_val, yw_val = make_windows(*feats(val_cell))
        xw_te, yw_te = make_windows(*feats(test_cell))
        model = train_lstm(xw_fit, yw_fit, xw_val, yw_val, y_scale=1.0)
        lstm_pred = predict_lstm(model, xw_te, y_scale=1.0)

        rf_e, lstm_e = rmse(yte, rf_pred), rmse(yw_te, lstm_pred)
        per_cell[test_cell] = {
            "ambient_C": int(amb), "n_cycles": int(len(yte)),
            "rf":   {"rmse_soh": round(rf_e, 4), "mae_soh": round(mae(yte, rf_pred), 4)},
            "lstm": {"rmse_soh": round(lstm_e, 4), "mae_soh": round(mae(yw_te, lstm_pred), 4)},
        }
        by_temp_rf[int(amb)].append(rf_e); by_temp_lstm[int(amb)].append(lstm_e)
        win = len(Xte) - len(yw_te)
        soh_plot[test_cell] = {"cycle": data[test_cell][3][win:], "y_true": yw_te,
                               "rf": rf_pred[win:], "lstm": lstm_pred}

    rf_all = [m["rf"]["rmse_soh"] for m in per_cell.values()]
    lstm_all = [m["lstm"]["rmse_soh"] for m in per_cell.values()]
    canon = [c for c in BENCHMARK_CELLS if c in per_cell]
    summary = {
        "protocol": f"leave-one-cell-out SOH estimation over {len(cells)} real "
                    f"NASA cells across {len(by_temp_rf)} ambient temperatures",
        "cells": cells,
        "soh_rmse_all_cells": {
            "rf":   {"mean": round(float(np.mean(rf_all)), 4), "median": round(float(np.median(rf_all)), 4)},
            "lstm": {"mean": round(float(np.mean(lstm_all)), 4), "median": round(float(np.median(lstm_all)), 4)},
        },
        "soh_rmse_by_temperature_rf": {
            f"{t}C": round(float(np.mean(v)), 4) for t, v in sorted(by_temp_rf.items())},
        "canonical_4cell_soh_rmse_rf":
            round(float(np.mean([per_cell[c]["rf"]["rmse_soh"] for c in canon])), 4),
    }

    with open(RESULTS / "metrics.json", "w") as f:
        json.dump({"per_cell": per_cell, "summary": summary}, f, indent=2)
    plot_capacity({c: (data[c][3], data[c][1]) for c in cells}, EOL_SOH,
                  RESULTS / "capacity_fade.png")
    plot_soh({c: soh_plot[c] for c in canon}, RESULTS / "soh_predictions.png")
    plot_by_temperature(by_temp_rf, by_temp_lstm, RESULTS / "rmse_by_temperature.png")

    print(json.dumps(summary, indent=2))
    print("\nper-cell SOH RMSE (%):")
    for c, m in per_cell.items():
        print(f"  {c} ({m['ambient_C']:>2}C): RF {m['rf']['rmse_soh']*100:>5.1f}  "
              f"LSTM {m['lstm']['rmse_soh']*100:>5.1f}")
    print(f"\n[saved] {RESULTS/'metrics.json'} + figures")


if __name__ == "__main__":
    main()
