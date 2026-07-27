# Benchmark & protocol note — how to read the ~5% SOH RMSE

Battery State-of-Health results are only comparable when the **evaluation
protocol** matches. Most published NASA-battery numbers and this project's
numbers are measured differently, so they are not directly comparable — this
note makes the difference explicit.

## Two very different protocols

| | Typical published papers | This project |
|---|---|---|
| Train / test split | **Within a cell**: fit on B0005's early cycles, predict B0005's later cycles | **Across cells**: train on other cells, predict a *completely unseen* cell |
| What is tested | Interpolating one battery's own trajectory | Generalizing to a new battery |
| Difficulty | Easier — the model has seen this exact cell | Harder — zero data on the test cell |
| Typical SOH RMSE | ~1–3% | **~5%** (this repo) |

Reported within-cell figures for B0005/6/7/18 in the literature are often
**~0.01–0.03 SOH RMSE** (e.g. CEEMDAN-Transformer-DNN and hybrid
decomposition + ML models). Those are strong results, but on the easier
within-cell task. This project deliberately reports the harder **cross-cell**
number because "estimate the health of a battery you have never seen" is the
question that matters for a fleet or a new production unit.

## This project's numbers (leave-one-cell-out, 18 real cells)

| Model | SOH RMSE (mean) | SOH RMSE (median) |
|---|---|---|
| Random Forest | 5.4% | 5.1% |
| LSTM | 4.7% | 3.4% |
| Random Forest, canonical 4 cells (B0005/6/7/18) | 5.0% | — |

Both models estimate an unseen cell's SOH to ~5% from discharge-curve features
alone (no measured capacity input). The LSTM, once trained with mini-batching to
avoid mean-collapse, slightly leads overall.

## Honesty notes
- **Comparability:** do not compare the 5% here to a paper's 1% without checking
  whether the paper is within-cell. They measure different things.
- **Feature choice:** measured capacity is excluded from the inputs on purpose —
  including it would make SOH estimation near-tautological.
- **Data cleaning:** 18 of the archive's ~26 cells pass documented quality filters
  (see `data_prep.py`); the rest are different-protocol or corrupted cells and are
  dropped transparently, not silently.

## References (context for within-cell figures)
- Various (2023–2026), *RUL/SOH prediction on NASA B0005–B0018*, e.g.
  CEEMDAN-Transformer-DNN and signal-decomposition + ML hybrids — report ~1–3%
  within-cell SOH/capacity RMSE. Confirm the exact protocol in each paper before
  quoting.
