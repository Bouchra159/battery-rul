# Model Card — Battery State-of-Health Estimator (NASA Li-ion)

Following the Mitchell et al. (2019) framework.

## Model details
- **Developer:** Bouchra Daddaoui ([github.com/Bouchra159](https://github.com/Bouchra159))
- **Task:** Estimate a lithium-ion cell's State of Health (SOH = capacity /
  initial capacity) from the shape of its discharge curves, without a direct
  capacity measurement.
- **Models:** Random Forest on per-cycle curve features; single-layer LSTM on
  5-cycle windows of the same features. Both are trained leave-one-cell-out.
- **Inputs:** per discharge cycle — discharge duration, voltage mean/min,
  temperature max/mean, mean current, time below 3.2 V, and ambient temperature.
- **Output:** estimated SOH (dimensionless, ~1.0 fresh → 0.7 end-of-life).
- **Framework:** scikit-learn + PyTorch (CPU).

## Intended use
- **Primary:** demonstrate real-hardware battery prognostics — health estimation
  that generalizes to an unseen cell — with an honest evaluation protocol.
- **In scope:** 18650-format Li-ion cells cycled under conditions resembling the
  NASA Battery Data Set (4–43 °C, standard charge/discharge).

## Out-of-scope / do not use for
- **Real battery-management or safety decisions.** Trained on a public research
  dataset of a few cells; not validated for any deployed pack or chemistry.
- **Chemistries / formats outside the training distribution**, or operating
  conditions far from 4–43 °C.
- **Absolute lifetime guarantees** — SOH is estimated with ~5% RMSE on unseen
  cells; treat it as an indicator, not a certified measurement.

## Training data
- **Source:** NASA Ames PCoE Battery Data Set (real 18650 Li-ion, run to failure).
- **Cells used:** 18 that pass documented quality filters (fresh start,
  artifact/median cleaning, no physically-impossible capacity recovery), spanning
  4 °C (8 cells), 24 °C (6), 43 °C (4).
- **Target:** SOH normalized per cell by robust initial capacity.

## Evaluation
- **Protocol:** leave-one-cell-out — train on all other cells, test on an unseen
  cell.
- **Metric:** SOH RMSE. Overall RF 5.4% / LSTM 4.7% (mean); canonical 4-cell RF
  5.0%. See [`BENCHMARK.md`](BENCHMARK.md) and README for the per-temperature
  breakdown.

## Limitations & ethical considerations
- **Cross-condition variance:** error is lowest at 43 °C (~1.6%) and higher at
  4/24 °C (~6%); performance is not uniform across operating regimes.
- **Small, heterogeneous dataset:** a few dozen cells from mixed protocols;
  results may not transfer to other cell designs or usage patterns.
- **Uncertainty not calibrated here:** unlike the turbofan companion project,
  this dataset lacks enough exchangeable units to calibrate 90% intervals
  reliably; SOH is reported as a point estimate.
- **Cost asymmetry:** over-estimating SOH (calling a weak cell healthy) is the
  dangerous error in a real system; a deployment threshold should be set
  conservatively by the operator, not from RMSE alone.

## Reference
Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). *Model Cards for Model
Reporting.* FAT*.
