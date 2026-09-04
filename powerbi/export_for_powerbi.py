"""Export the star schema to CSV for Power BI.

Power BI Desktop cannot read SQLite without an ODBC driver, so the two warehouse
tables built by src/db.py are written out as flat CSVs instead. Run this whenever
the pipeline is re-run and the report needs refreshing:

    python src/run.py            # -> results/metrics.json
    python src/screening.py      # -> results/predictions.csv
    python src/db.py             # -> results/battery.db
    python powerbi/export_for_powerbi.py

Then hit Refresh in Power BI Desktop.
"""
import csv
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "results" / "battery.db"
OUT_DIR = Path(__file__).resolve().parent / "data"
TABLES = ("dim_cell", "fact_cycle")


def export() -> int:
    if not DB_PATH.exists():
        print(f"error: {DB_PATH} not found - run 'python src/db.py' first", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        for table in TABLES:
            cur = con.execute(f"SELECT * FROM {table}")
            columns = [d[0] for d in cur.description]
            rows = cur.fetchall()
            path = OUT_DIR / f"{table}.csv"
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(columns)
                writer.writerows(rows)
            print(f"wrote {path.relative_to(PROJECT_ROOT)}: {len(rows)} rows, {len(columns)} cols")
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    sys.exit(export())
