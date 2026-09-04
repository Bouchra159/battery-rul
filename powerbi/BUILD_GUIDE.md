# Power BI report — build guide

Everything except the clicking is done. `data/dim_cell.csv` and `data/fact_cycle.csv` are the
star schema from `src/db.py`, exported so Power BI can read them directly (Power BI Desktop
cannot open SQLite without an ODBC driver — CSV avoids that entirely).

**Time: about an hour.** You are not learning a new concept here. You already built the star
schema in SQL; Power BI is a GUI over that idea plus a formula language.

---

## The data

| Table | Grain | Rows | Columns |
|---|---|---|---|
| `dim_cell` | one row per battery cell | 18 | `cell`, `ambient_c`, `n_cycles`, `rf_rmse`, `lstm_rmse` |
| `fact_cycle` | one row per cell × discharge cycle | 1,821 | `cell`, `cycle`, `true_soh`, `pred_soh`, `true_grade`, `pred_grade` |

Ambient temperatures: 4 °C (8 cells), 24 °C (6 cells), 43 °C (4 cells). Grades are A / B / C,
A best.

---

## Step 1 — Load

1. Install **Power BI Desktop** (free, Microsoft Store or the Microsoft download page).
2. **Home → Get data → Text/CSV** → `powerbi/data/dim_cell.csv` → **Load**.
3. Repeat for `fact_cycle.csv`.

## Step 2 — Model the relationship

Open **Model view** (left sidebar). Drag `dim_cell[cell]` onto `fact_cycle[cell]`.

Confirm it reads **One-to-many (1:\*)**, direction `dim_cell → fact_cycle`. That is a star
schema, and being able to say that sentence out loud is half of what a BI interview is testing.

## Step 3 — Three calculated columns

**Table view → fact_cycle → New column** (once each):

```dax
Grade Rank True = SWITCH(fact_cycle[true_grade], "A", 3, "B", 2, "C", 1)
```

```dax
Grade Rank Pred = SWITCH(fact_cycle[pred_grade], "A", 3, "B", 2, "C", 1)
```

```dax
Over Graded = IF(fact_cycle[Grade Rank Pred] > fact_cycle[Grade Rank True], 1, 0)
```

Over-grading means the model called a cell *healthier* than it is — the failure direction that
actually matters for safety. Being the candidate who measures the dangerous error separately,
rather than quoting one accuracy number, is the point.

## Step 4 — Measures

**Home → New measure**, one at a time:

```dax
Cells = DISTINCTCOUNT(dim_cell[cell])
```
```dax
Cycles Scored = COUNTROWS(fact_cycle)
```
```dax
Avg True SOH = AVERAGE(fact_cycle[true_soh])
```
```dax
SOH RMSE = SQRT(AVERAGEX(fact_cycle, (fact_cycle[pred_soh] - fact_cycle[true_soh]) ^ 2))
```
```dax
Mean Abs Error = AVERAGEX(fact_cycle, ABS(fact_cycle[pred_soh] - fact_cycle[true_soh]))
```
```dax
Grade Accuracy = DIVIDE(
    COUNTROWS(FILTER(fact_cycle, fact_cycle[pred_grade] = fact_cycle[true_grade])),
    COUNTROWS(fact_cycle)
)
```
```dax
Over Grade Rate = DIVIDE(SUM(fact_cycle[Over Graded]), COUNTROWS(fact_cycle))
```
```dax
Avg RF RMSE = AVERAGE(dim_cell[rf_rmse])
```
```dax
Avg LSTM RMSE = AVERAGE(dim_cell[lstm_rmse])
```

Format `Grade Accuracy` and `Over Grade Rate` as **Percentage**, 1 decimal
(select the measure → Measure tools → Format).

## Step 5 — Build the page

Aim for one clean page. Suggested layout:

**Top row — KPI cards** (Card visual, one measure each):
`Cells` · `Cycles Scored` · `SOH RMSE` · `Grade Accuracy` · `Over Grade Rate`

**Middle left — degradation curve** (Line chart):
X = `fact_cycle[cycle]`, Y = `Avg True SOH`, Legend = `dim_cell[cell]`.
Shows every cell fading. This is the visual that makes the dataset legible in one glance.

**Middle right — predicted vs actual** (Scatter chart):
X = `fact_cycle[true_soh]`, Y = `fact_cycle[pred_soh]`, Legend = `dim_cell[ambient_c]`,
Details = `fact_cycle[cell]`. A tight diagonal means a good model; the spread at the low end is
the honest story.

**Bottom left — confusion matrix** (Matrix visual):
Rows = `fact_cycle[true_grade]`, Columns = `fact_cycle[pred_grade]`, Values = `Cycles Scored`.
Conditional formatting → background colour on the values.

**Bottom right — model comparison by temperature** (Clustered bar):
Axis = `dim_cell[ambient_c]`, Values = `Avg RF RMSE` and `Avg LSTM RMSE`.
Answers "does the deep model earn its complexity?" — differently at different temperatures.

**Slicers** (top or side): `dim_cell[ambient_c]` and `dim_cell[cell]`.
Click through them once and watch every visual respond — that cross-filtering is the thing to
demo in an interview.

## Step 6 — Ship the evidence

1. **File → Save as** → `powerbi/battery_grading.pbix`.
2. Screenshot the page → `powerbi/dashboard.png`.
3. Add to the repo README, under the SQL section:

   > **Power BI report** — the same star schema (`dim_cell` / `fact_cycle`) modelled in Power BI
   > with DAX measures for SOH RMSE, grade accuracy and unsafe over-grade rate.
   > ![Power BI dashboard](powerbi/dashboard.png)

4. Commit and push (lowercase, your usual style):
   ```
   git add powerbi && git commit -m "add power bi report over the battery star schema" && git push
   ```

Tell me when `dashboard.png` exists and I will put Power BI on the CV — Automation &
Digitalization line, Data & Analytics line, and this project's bullet.

---

## If you want the certificate too

**Microsoft PL-300 (Power BI Data Analyst).** Moroccan recruiters name Microsoft and IBM
certifications as differentiators, and it is a verifiable artifact rather than a self-claim.
Two to three weeks of evening study once this report is built, because building it covers a
real share of the syllabus. A booked exam date is honest to list as "in progress"; the skill
itself is honest to list the moment step 6 is done.

## What to say about it

Not "I know Power BI." Say:

> "I modelled it as a star schema — one cell dimension, one fact table at cell-by-cycle grain —
> and wrote DAX measures for RMSE, grade accuracy, and separately the over-grade rate, because
> calling a degraded cell healthy is the error that actually costs you. The same schema runs as
> ANSI SQL against Oracle or MySQL; Power BI is just the reporting layer on top."

That answer is about data modelling and about knowing which error matters. It is a different
conversation from "I can make charts", and it is the one that gets you hired.
