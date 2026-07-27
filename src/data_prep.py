"""Load the NASA Li-ion Battery Data Set and build per-cycle SOH/RUL features.

The dataset (NASA Ames Prognostics Center of Excellence) contains real 18650
Li-ion cells cycled through repeated charge / discharge / impedance operations
until end-of-life, across four ambient temperatures (4, 22, 24, 43 C). Each
discharge cycle reports the measured capacity (Ah), which fades as the cell
ages — a genuine *real-hardware* run-to-failure problem, not a simulation.

Design choices that let us use *all* quality cells, not just the canonical four:

  * Target = **State of Health normalized per cell**: SOH = capacity / C0, where
    C0 is the cell's own initial (fresh) capacity. This removes the temperature
    and nameplate differences that make raw capacity incomparable across cells,
    so a healthy cold cell and a healthy warm cell both start at SOH = 1.
  * Features = summary statistics of each discharge cycle's voltage / current /
    temperature curves **plus ambient temperature** — deliberately NOT the
    measured capacity, so SOH estimation is not circular (in practice you infer
    health from partial cycle data without a full capacity test).
  * Quality filter: a usable cell has >= 40 discharge cycles and an overall
    *decreasing* capacity trend (cells whose capacity increases are corrupted
    reference-cycle artifacts, e.g. B0033/B0039, and are dropped).

RUL (discharge cycles until SOH first falls below EOL_SOH) is derived as a
secondary target for the cells that actually reach end of life.
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

EOL_SOH = 0.70              # end-of-life at 70% of initial capacity
MIN_CYCLES = 40
BENCHMARK_CELLS = ["B0005", "B0006", "B0007", "B0018"]   # canonical 24 C set

FEATURE_COLS = ["ambient_temp", "discharge_time", "v_mean", "v_min",
                "temp_max", "temp_mean", "i_mean", "time_below_3v2"]


def _mat_path(cell: str) -> Path:
    hits = list(DATA_DIR.rglob(f"{cell}.mat"))
    if not hits:
        raise FileNotFoundError(f"{cell}.mat not found under {DATA_DIR}. "
                                "Run src/get_data.py first.")
    return hits[0]


def curve_feature_vector(voltage, current, temperature, time, ambient_temp,
                         frac: float = 1.0) -> dict:
    """Compute the model's features from raw discharge measurements — no capacity
    needed. Shared by training and the serving API so they match exactly.
    `frac` < 1 uses only the first fraction of the discharge (fast diagnostic)."""
    v = np.asarray(voltage, float); i = np.asarray(current, float)
    temp = np.asarray(temperature, float); t = np.asarray(time, float)
    if frac < 1.0 and len(v) > 5:
        k = max(5, int(frac * len(v)))
        v, i, temp, t = v[:k], i[:k], temp[:k], t[:k]
    below = t[v < 3.2]
    return {
        "ambient_temp": float(ambient_temp),
        "discharge_time": float(t[-1] - t[0]) if len(t) > 1 else 0.0,
        "v_mean": float(v.mean()), "v_min": float(v.min()),
        "temp_max": float(temp.max()), "temp_mean": float(temp.mean()),
        "i_mean": float(i.mean()),
        "time_below_3v2": float(below[-1] - below[0]) if len(below) > 1 else 0.0,
    }


def _cycle_features(c: dict, frac: float = 1.0) -> dict | None:
    """Per-discharge-cycle features + measured capacity label (for training)."""
    d = c.get("data", {})
    if "Capacity" not in d:
        return None
    feats = curve_feature_vector(
        d["Voltage_measured"], d["Current_measured"], d["Temperature_measured"],
        d["Time"], c.get("ambient_temperature", 24), frac)
    feats["capacity"] = float(np.ravel(d["Capacity"])[0])
    return feats


def load_cell(cell: str, frac: float = 1.0) -> list[dict]:
    """Ordered per-discharge-cycle records: features, capacity, soh, rul.
    `frac` < 1 computes features from only the first fraction of each discharge
    (fast partial diagnostic); the SOH/RUL labels are unaffected."""
    mat = loadmat(str(_mat_path(cell)), simplify_cells=True)[cell]
    cycles = mat["cycle"]
    if isinstance(cycles, dict):
        cycles = [cycles]
    recs = [r for c in cycles if c.get("type") == "discharge"
            and (r := _cycle_features(c, frac)) is not None]
    if not recs:
        return recs
    caps = np.array([r["capacity"] for r in recs])
    c0 = float(np.median(np.sort(caps)[-3:]))       # robust fresh capacity

    # Remove isolated measurement artifacts: some cycles log a near-zero
    # capacity (interspersed reference/impedance discharges) that spikes far
    # from the local trend. Drop cycles deviating > 20% of C0 from a centered
    # rolling median — this cleans the target without touching genuine fade.
    keep = []
    for i in range(len(caps)):
        lo, hi = max(0, i - 2), min(len(caps), i + 3)
        if abs(caps[i] - float(np.median(caps[lo:hi]))) <= 0.20 * c0:
            keep.append(i)
    recs = [recs[i] for i in keep]
    caps = caps[keep]
    if len(recs) == 0:
        return recs
    for n, r in enumerate(recs):
        r["cycle"] = n
        r["soh"] = r["capacity"] / c0
    # RUL to the first cycle at/under end-of-life SOH (else to end of record).
    soh = caps / c0
    hit = np.where(soh <= EOL_SOH)[0]
    eol = int(hit[0]) if len(hit) else len(recs) - 1
    for r in recs:
        r["rul"] = max(eol - r["cycle"], 0)
    return recs


def _is_usable(recs: list[dict]) -> bool:
    if len(recs) < MIN_CYCLES:
        return False
    soh = np.array([r["soh"] for r in recs])
    # A real cell starts fresh (SOH ~ 1) and degrades monotonically-with-noise.
    # Drop two corruption patterns in the raw archive:
    #  (1) does not start fresh (randomized/reference-cycle cells, e.g. B0055);
    #  (2) capacity collapses to near-zero then *recovers* — a physically
    #      impossible sustained-artifact block (e.g. B0034/B0036/B0042) that a
    #      pointwise median filter cannot remove.
    starts_fresh = soh[0] >= 0.85 and np.median(soh[:5]) > np.median(soh[-5:])
    recovers_from_death = soh.min() < 0.30 and soh[-1] > 0.60
    return starts_fresh and not recovers_from_death


def usable_cells() -> list[str]:
    """All cells in data/ that pass the quality filter, sorted by name."""
    names = sorted({p.stem for p in DATA_DIR.rglob("*.mat")})
    out = []
    for c in names:
        try:
            if _is_usable(load_cell(c)):
                out.append(c)
        except Exception:
            pass
    return out


def cell_arrays(cell: str, frac: float = 1.0):
    """Return (X features, soh, rul, cycle_index, ambient_temp) for one cell.
    `frac` < 1 uses a partial-discharge diagnostic for the features."""
    recs = load_cell(cell, frac)
    X = np.array([[r[k] for k in FEATURE_COLS] for r in recs], float)
    soh = np.array([r["soh"] for r in recs], float)
    rul = np.array([r["rul"] for r in recs], float)
    idx = np.array([r["cycle"] for r in recs], int)
    amb = float(recs[0]["ambient_temp"]) if recs else float("nan")
    return X, soh, rul, idx, amb


if __name__ == "__main__":
    cells = usable_cells()
    print(f"{len(cells)} usable cells: {cells}\n")
    print(f"{'cell':7}{'amb C':>6}{'cyc':>5}{'SOH0':>6}{'SOHend':>7}{'reachEoL':>9}")
    for c in cells:
        X, soh, rul, idx, amb = cell_arrays(c)
        reached = "yes" if soh.min() <= EOL_SOH else "no"
        print(f"{c:7}{amb:>6.0f}{len(idx):>5}{soh[0]:>6.2f}{soh[-1]:>7.2f}{reached:>9}")
