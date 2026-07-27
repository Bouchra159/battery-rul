"""Metrics, conformal calibration, and plots for battery RUL prediction."""
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def interval_coverage(y, mean, std, z=1.645):
    lo, hi = mean - z * std, mean + z * std
    return float(np.mean((y >= lo) & (y <= hi)))


def calibrate_interval_scale(y_cal, mean_cal, std_cal, target=0.90):
    """Split-conformal: the target-quantile of normalized residuals
    |y - mean|/std on a calibration set gives the multiplier s such that
    mean +/- s*std has ~target coverage on exchangeable data."""
    scores = np.abs(y_cal - mean_cal) / np.maximum(std_cal, 1e-6)
    return float(np.quantile(scores, target))


def plot_soh(cells: dict, filename):
    """Predicted vs. true SOH trajectory for each held-out cell."""
    n = len(cells)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6), squeeze=False)
    for ax, (cell, d) in zip(axes[0], cells.items()):
        ax.plot(d["cycle"], d["y_true"], "k-", lw=1.6, label="true SOH")
        ax.plot(d["cycle"], d["rf"], "--", color="#d62728", lw=1.2, label="Random Forest")
        ax.plot(d["cycle"], d["lstm"], "-", color="#1f77b4", lw=1.4, label="LSTM")
        ax.set_title(f"{cell} (held out)")
        ax.set_xlabel("discharge cycle"); ax.set_ylabel("State of Health")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)


def plot_by_temperature(by_temp_rf: dict, by_temp_lstm: dict, filename):
    """Mean SOH RMSE per ambient temperature — shows cross-condition transfer."""
    temps = sorted(by_temp_rf)
    x = np.arange(len(temps)); w = 0.38
    rf = [100 * np.mean(by_temp_rf[t]) for t in temps]
    lstm = [100 * np.mean(by_temp_lstm[t]) for t in temps]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.bar(x - w / 2, rf, w, color="#1f77b4", label="Random Forest")
    ax.bar(x + w / 2, lstm, w, color="#d62728", label="LSTM")
    for i, (a, b) in enumerate(zip(rf, lstm)):
        ax.text(i - w / 2, a, f"{a:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w / 2, b, f"{b:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{t} C\n({len(by_temp_rf[t])} cells)" for t in temps])
    ax.set_ylabel("mean SOH RMSE (%)")
    ax.set_title("Cross-cell SOH error by ambient temperature")
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)


def plot_capacity(cells_soh: dict, eol, filename):
    """Real SOH-fade curves across all cells (normalized per cell, so cells at
    different temperatures and capacities are comparable)."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for cell, (cyc, soh) in sorted(cells_soh.items()):
        ax.plot(cyc, soh, lw=1.3, alpha=0.85, label=cell)
    ax.axhline(eol, color="k", ls=":", lw=1.2, label=f"end-of-life (SOH {eol})")
    ax.set_xlabel("discharge cycle"); ax.set_ylabel("State of Health (capacity / initial)")
    ax.set_title("Real Li-ion State-of-Health fade — NASA cells across operating temperatures")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(filename, dpi=140)
    plt.close(fig)
