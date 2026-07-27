"""Tests against the real NASA cells — skipped automatically until data is present."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_prep import (BENCHMARK_CELLS, DATA_DIR, EOL_SOH,  # noqa: E402
                       FEATURE_COLS, cell_arrays, load_cell, usable_cells)

_have_data = any(DATA_DIR.rglob("B0005.mat"))
needs_data = pytest.mark.skipif(
    not _have_data, reason="run src/get_data.py to extract the NASA .mat files")


@needs_data
def test_usable_cells_multiple_temperatures():
    cells = usable_cells()
    assert len(cells) >= 12                       # far more than the canonical 4
    assert set(BENCHMARK_CELLS).issubset(cells)   # canonical cells always pass
    temps = {cell_arrays(c)[4] for c in cells}
    assert len(temps) >= 3                         # spans several ambient temps


@needs_data
@pytest.mark.parametrize("cell", BENCHMARK_CELLS)
def test_cell_soh_starts_fresh_and_degrades(cell):
    X, soh, rul, idx, amb = cell_arrays(cell)
    assert X.shape[1] == len(FEATURE_COLS)
    assert "capacity" not in FEATURE_COLS          # non-circular: capacity excluded
    assert soh[0] >= 0.9                            # fresh cell starts near SOH 1
    assert np.median(soh[:5]) > np.median(soh[-5:])  # degrades overall


@needs_data
def test_artifact_filter_removes_zero_capacity_spikes():
    """After cleaning, no cell should contain a near-zero SOH cycle wedged
    between healthy neighbours (the reference-cycle measurement artifact)."""
    for cell in usable_cells():
        _, soh, _, _, _ = cell_arrays(cell)
        for i in range(1, len(soh) - 1):
            if soh[i] < 0.2:                        # a near-dead reading ...
                # ... must not be flanked by healthy cycles (that would be a spike)
                assert not (soh[i - 1] > 0.5 and soh[i + 1] > 0.5)


@needs_data
def test_rul_reaches_zero_for_cells_hitting_eol():
    X, soh, rul, idx, amb = cell_arrays("B0005")
    assert soh.min() <= EOL_SOH                     # B0005 crosses end-of-life
    assert rul.min() == 0
    assert (np.diff(rul) <= 0).all()                # RUL counts down
