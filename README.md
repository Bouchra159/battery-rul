# Second-Life Battery Grading — Fast Health Screening on Real NASA Li-ion Cells

![tests](https://github.com/Bouchra159/battery-rul/actions/workflows/ci.yml/badge.svg)

![Real Li-ion capacity fade](results/capacity_fade.png)

**The problem.** When electric-vehicle batteries retire (~70–80% State of Health)
they are not waste — at 60–80% SOH they are valuable for stationary solar, grid,
and off-grid storage. But before reuse every pack must be **graded**, and the
industry-standard grade is a full constant-current capacity test that takes
**~1 hour per cell** and does not scale to the millions of cells the EV wave is
about to retire.

**This project** is an end-to-end decision system that grades a used battery it
has **never seen before**, from a **fast partial discharge** instead of the full
hour-long test:

> data pipeline (real NASA cells) → SOH estimation (ML) → SQL analytics →
> reuse-grade decision (A: high-value reuse / B: second-life storage / C: recycle)

Built on **18 real NASA Li-ion cells** cycled to failure across three
temperatures — real hardware, not simulation. The fade curves above show genuine
measurement noise and capacity-regeneration spikes no simulator reproduces.

## Results

**Health estimation** (leave-one-cell-out — always an unseen cell): a Random
Forest and an LSTM both reach **~5% SOH RMSE** from discharge-curve features
alone, with **no direct capacity measurement**.

**Grading decision** (the output an operator acts on): **78.6% grade accuracy**
on unseen cells. Honest limits: the model is strong on the high-value A-vs-B call
but the rare recycle tier (only 34 samples, SOH just under the B/C line) is not
resolved — so an **unsafe over-grade rate of 14.4%** means borderline-low cells
still need a confirmatory test. It is a **fast triage tool, not a replacement**
for verification on marginal cells.

**Speed — the value proposition.** Estimating SOH from only the first quarter of
the discharge cuts the diagnostic from **~59 min to ~15 min (4× faster)** while
grade accuracy holds at ~71%:

![Speed vs accuracy](results/screening_speed.png)

| Discharge used | ~Time | SOH RMSE | Grade accuracy |
|---|---|---|---|
| 100% (full capacity test) | 59 min | 6.1% | 78.6% |
| 25% (fast partial diagnostic) | 15 min | 6.8% | 71.3% |

At fleet scale this is the win: triage most cells in minutes, reserve the slow
full test for the ambiguous ones.

![Grading confusion matrix](results/grading_confusion.png)

## Fleet grading & real-world impact

A recycler does not grade one cell — they receive pallets. `fleet.py` grades the
whole batch, applies a **safety triage rule** (cells near the reuse/recycle line
are flagged for a confirmatory test rather than guessed), and quantifies the
**economic and environmental impact** of the reuse-vs-recycle decision the grader
drives.

On the 18 real retired cells: **11 A / 5 B / 2 C, 3 flagged for confirmatory
test**, an 88.9% second-life diversion rate. Scaled to the ~100 GWh of EV
batteries projected to retire annually around 2030 (illustrative, assumptions
stated in `impact.py`):

| Scaled to ~100 GWh/yr retired | Value |
|---|---|
| Energy diverted to second life | **~74 GWh** |
| Resale value recovered | **~$4.5 B** |
| CO₂ avoided vs new manufacturing | **~5.6 M tonnes** |

![Fleet grading & impact](results/fleet_grades.png)

The service exposes this as `POST /grade-batch` — submit a batch of discharges,
get back per-cell grades plus the fleet triage split and impact.

## The engineering (data → ML → SQL → decision)

- **Data pipeline** (`data_prep.py`) — parse real NASA `.mat` cells; transparent
  quality filters (fresh-start, rolling-median artifact removal, drop cells whose
  capacity physically-impossibly recovers) reduce a messy 26-cell archive to 18
  clean cells across 4/24/43 °C. SOH is normalized per cell so cells of different
  capacity and temperature are comparable; features are discharge-curve summaries
  **excluding** measured capacity, so estimation is genuine inference.
- **Models** (`models.py`) — Random Forest and an LSTM (mini-batch training to
  avoid mean-collapse), evaluated leave-one-cell-out.
- **SQL analytics layer** (`db.py`) — a two-table relational store queried with
  **window functions** (LAG-based degradation rate, RANK, moving-average health
  trajectories), **CTEs**, and **CASE** business logic that expresses the reuse-grade
  rule directly in SQL. Ranks fastest-fading cells and surfaces the unsafe
  over-grade rate per temperature — the reporting a real operation runs.
- **Decision layer** (`screening.py`) — SOH → reuse grade, grade accuracy, the
  safety-critical over-grade rate, and the speed/accuracy trade-off.
- **Deployable grading service** (`serve/app.py`, `Dockerfile`) — a FastAPI
  microservice: `POST /grade` a discharge curve, get back SOH, reuse grade and a
  recommendation in one call. Training and serving share the exact same feature
  code (`curve_feature_vector`) so they cannot drift. Containerized.
- **Production hygiene** — 18 unit tests (incl. live API tests), GitHub Actions
  CI, a model card.

```bash
python src/train_production.py                 # fit on all cells -> artifacts/grading_model.joblib
uvicorn serve.app:app --port 8000              # or: docker build -t battery-grader . && docker run -p 8000:8000 battery-grader
curl -s localhost:8000/grade -H 'Content-Type: application/json' -d @discharge.json
# -> {"state_of_health": 0.58, "grade": "C", "recommendation": "send to recycling", ...}
```

> Note: the deployed service grades from a **full** discharge (what the
> production model is trained for). The partial-diagnostic speed result below is
> an offline finding — it needs a model trained on partial data — and points to
> the fast-screening potential, not a claim the live service does it.

## SQL analytics — warehouse-grade

`db.py` models the results the way a data-warehouse team would: a **star schema**
(a `fact_cycle` table at cell × cycle grain + a `dim_cell` dimension) loaded by a
small ETL, then queried with the analytical SQL an analytics engineer writes daily
— **window functions, NTILE cohorting, named windows, CTEs, CASE**. The SQL is
ANSI-standard and portable: it runs here on SQLite and, unchanged, on **Oracle
Database / Autonomous Data Warehouse and MySQL**.

```sql
-- Segment cells into fade-speed cohorts (NTILE), from a per-cell rate the fact
-- table yields via a window function. Cohorting/segmentation = core warehouse work.
WITH stepwise AS (
    SELECT cell, true_soh - LAG(true_soh) OVER (PARTITION BY cell ORDER BY cycle) AS d_soh
    FROM fact_cycle),
rate AS (
    SELECT s.cell, d.ambient_c, -AVG(s.d_soh)*1000 AS fade_per_1000
    FROM stepwise s JOIN dim_cell d ON d.cell = s.cell
    WHERE s.d_soh IS NOT NULL GROUP BY s.cell, d.ambient_c)
SELECT cell, ambient_c, ROUND(fade_per_1000, 2) AS fade_per_1000_cycles,
       NTILE(4) OVER (ORDER BY fade_per_1000) AS fade_quartile     -- 1 slowest, 4 fastest
FROM rate ORDER BY fade_per_1000;
```

`python src/db.py` runs four reports: fade-speed **NTILE cohorts**, a fleet
**reliability/survival curve** (share of cells still reuse-ready as they age), a
**grading-quality breakdown by temperature with a fleet total row** (Oracle
`ROLLUP`; portable `UNION ALL` here), and a **named-window** smoothed trajectory.

## Honest scope

- **Cross-cell, not within-cell.** Published NASA-battery papers usually report
  ~1–3% SOH RMSE by predicting a cell's *own* later cycles. This project does the
  harder, more useful thing — grade an unseen cell — so ~5% is the honest number.
  See [`BENCHMARK.md`](BENCHMARK.md).
- **Triage, not certification.** The 14.4% over-grade rate means this screens and
  prioritizes; it does not replace a confirmatory test on borderline cells.
- **Uncertainty not calibrated here.** Conformal calibration (see the
  [turbofan companion repo](https://github.com/Bouchra159/turbofan-rul), where 100
  test engines give a proper calibration set) needs many exchangeable units; 18
  heterogeneous cells do not support reliable 90% intervals — stated, not hidden.

## Reproduce

```bash
pip install -r requirements.txt
python src/get_data.py          # download + extract the NASA cells (~210 MB, once)
python src/run.py               # leave-one-cell-out SOH; metrics + figures
python src/screening.py         # grading decision + fast-diagnostic speed analysis
python src/fleet.py              # fleet batch grading + economic/CO2 impact
python src/db.py                # SQL analytics report
python src/train_production.py  # fit the served model -> artifacts/grading_model.joblib
uvicorn serve.app:app --port 8000   # the grading API
pytest tests/
```

## Layout

```
src/data_prep.py        # load NASA .mat cells, quality filters, SOH + curve features
src/models.py           # Random Forest + LSTM (mini-batch, early stopping)
src/run.py              # leave-one-cell-out SOH experiment (metrics + figures)
src/screening.py        # second-life grading + partial-discharge speed demo
src/fleet.py            # fleet batch grading + safety triage
src/impact.py           # economic + CO2 impact of the reuse decision
src/db.py               # SQL analytics: window functions, CTEs, CASE grading logic
src/train_production.py # fit + persist the served model
src/evaluate.py         # metrics + capacity-fade / prediction / temperature plots
src/get_data.py         # dataset download/extract helper
serve/app.py            # FastAPI grading microservice
Dockerfile              # container for the service
tests/                  # data-quality, windowing, model and API tests
```
