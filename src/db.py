"""Warehouse-style SQL analytics layer over the battery-grading results.

A reporting layer on top of the ML pipeline, modelled the way a data-warehouse
team would: a small **star schema** (one fact table at cell x cycle grain, one
cell dimension) loaded by a tiny ETL, then queried with the analytical SQL an
analytics engineer writes every day — window functions, NTILE cohorting, named
windows, CTEs, and CASE business logic. The SQL is ANSI-standard and portable:
it runs here on SQLite and, unchanged, on Oracle Database / Oracle Autonomous
Data Warehouse and on MySQL. (Where a richer Oracle dialect helps — PERCENTILE_CONT,
ROLLUP — the Oracle form is given in a comment next to a portable equivalent.)

Build the inputs first:
    python src/run.py         # cell-level metrics -> results/metrics.json
    python src/screening.py   # per-cycle grading  -> results/predictions.csv
then:
    python src/db.py
"""
import csv
import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
DB_PATH = RESULTS / "battery.db"


def build_warehouse() -> sqlite3.Connection:
    """ETL: load metrics.json + predictions.csv into a star schema.
    dim_cell (one row per battery) + fact_cycle (one row per cell x discharge)."""
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE dim_cell (
            cell        TEXT PRIMARY KEY,
            ambient_c   INTEGER,
            n_cycles    INTEGER,
            rf_rmse     REAL,
            lstm_rmse   REAL
        );
        CREATE TABLE fact_cycle (
            cell        TEXT REFERENCES dim_cell(cell),
            cycle       INTEGER,
            true_soh    REAL,
            pred_soh    REAL,
            true_grade  TEXT,
            pred_grade  TEXT,
            PRIMARY KEY (cell, cycle)
        );
    """)
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    con.executemany("INSERT INTO dim_cell VALUES (?,?,?,?,?)",
                    [(c, m["ambient_C"], m["n_cycles"], m["rf"]["rmse_soh"], m["lstm"]["rmse_soh"])
                     for c, m in metrics["per_cell"].items()])
    with open(RESULTS / "predictions.csv") as fh:
        con.executemany("INSERT INTO fact_cycle VALUES (?,?,?,?,?,?)",
                        [(r["cell"], int(r["cycle"]), float(r["true_soh"]), float(r["pred_soh"]),
                          r["true_grade"], r["pred_grade"]) for r in csv.DictReader(fh)])
    con.commit()
    return con


# 1) Segment cells into fade-speed COHORTS with NTILE (Oracle: NTILE(4) OVER ...),
#    joining the fact-derived rate back to the cell dimension.
Q_FADE_QUARTILES = """
WITH stepwise AS (   -- per-row cycle-to-cycle SOH change (window function)
    SELECT cell, true_soh - LAG(true_soh) OVER (PARTITION BY cell ORDER BY cycle) AS d_soh
    FROM fact_cycle
),
rate AS (            -- aggregate the deltas into an average fade rate per cell
    SELECT s.cell, d.ambient_c, -AVG(s.d_soh) * 1000 AS fade_per_1000
    FROM stepwise s JOIN dim_cell d ON d.cell = s.cell
    WHERE s.d_soh IS NOT NULL
    GROUP BY s.cell, d.ambient_c
)
SELECT cell, ambient_c, ROUND(fade_per_1000, 2) AS fade_per_1000_cycles,
       NTILE(4) OVER (ORDER BY fade_per_1000) AS fade_quartile   -- 1=slowest, 4=fastest
FROM rate ORDER BY fade_per_1000;
"""

# 2) Fleet RELIABILITY / survival curve: share of cells still above the reuse
#    threshold (SOH >= 0.80) as the fleet ages — a cohort-retention view.
Q_SURVIVAL = """
WITH by_cycle AS (
    SELECT cycle,
           AVG(CASE WHEN true_soh >= 0.80 THEN 1.0 ELSE 0.0 END) AS share_reuse_ready
    FROM fact_cycle GROUP BY cycle)
SELECT cycle, ROUND(100 * share_reuse_ready, 1) AS pct_reuse_ready
FROM by_cycle WHERE cycle IN (0, 25, 50, 75, 100, 125) ORDER BY cycle;
"""

# 3) Grading accuracy + unsafe over-grade per temperature, with a fleet TOTAL row.
#    (Oracle: GROUP BY ROLLUP(ambient_c); portable form uses UNION ALL for the total.)
Q_GRADE_QUALITY = """
WITH g AS (
    SELECT d.ambient_c,
           CASE WHEN f.pred_grade = f.true_grade THEN 1 ELSE 0 END AS correct,
           CASE WHEN f.pred_grade < f.true_grade THEN 1 ELSE 0 END AS over
    FROM fact_cycle f JOIN dim_cell d ON d.cell = f.cell)
SELECT CAST(ambient_c AS TEXT) AS temperature, COUNT(*) AS n,
       ROUND(100.0*SUM(correct)/COUNT(*), 1) AS accuracy_pct,
       ROUND(100.0*SUM(over)/COUNT(*), 1)    AS unsafe_overgrade_pct
FROM g GROUP BY ambient_c
UNION ALL
SELECT 'ALL', COUNT(*), ROUND(100.0*SUM(correct)/COUNT(*), 1),
       ROUND(100.0*SUM(over)/COUNT(*), 1) FROM g
ORDER BY temperature;
"""

# 4) Smoothed health trajectory via a NAMED WINDOW: 5-cycle moving average plus
#    cycle-over-cycle delta (LAG) — the view a monitoring dashboard binds to.
Q_TRAJECTORY = """
SELECT cycle, ROUND(true_soh, 3) AS true_soh,
       ROUND(AVG(pred_soh) OVER w, 3) AS pred_soh_ma5,
       ROUND(pred_soh - LAG(pred_soh) OVER w, 4) AS delta
FROM fact_cycle WHERE cell = 'B0005'
WINDOW w AS (ORDER BY cycle ROWS BETWEEN 4 PRECEDING AND CURRENT ROW)
ORDER BY cycle LIMIT 8;
"""


def report() -> None:
    con = build_warehouse()

    print("=== Fade-speed cohorts (NTILE quartiles over per-cell fade rate) ===")
    print(f"  {'cell':7}{'amb':>5}{'fade/1k':>10}{'quartile':>10}")
    for r in con.execute(Q_FADE_QUARTILES):
        print(f"  {r[0]:7}{r[1]:>5}{r[2]:>10}{r[3]:>10}")

    print("\n=== Fleet reliability: % of cells still reuse-ready (SOH>=0.80) by age ===")
    for r in con.execute(Q_SURVIVAL):
        print(f"  cycle {r[0]:>3}:  {r[1]:>5}%")

    print("\n=== Grading quality by temperature (+ fleet TOTAL) ===")
    print(f"  {'temp':>5}{'n':>7}{'accuracy':>10}{'over-grade':>12}")
    for r in con.execute(Q_GRADE_QUALITY):
        print(f"  {r[0]:>5}{r[1]:>7}{r[2]:>9}%{r[3]:>11}%")

    print("\n=== B0005 trajectory: 5-cycle MA + cycle delta (named window) ===")
    for r in con.execute(Q_TRAJECTORY):
        print(f"  cycle {r[0]:>3}  true {r[1]}  MA5 {r[2]}  delta {r[3]}")

    disk = sqlite3.connect(DB_PATH)
    con.backup(disk); disk.close()
    print(f"\n[saved] {DB_PATH}")


if __name__ == "__main__":
    report()
