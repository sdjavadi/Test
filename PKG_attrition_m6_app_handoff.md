# PKG attrition · model 6 app — handoff (2026-12-01, updated 2026-12-02)

Rebuilt from scratch (the October PKG Insights app files were not reachable from this chat). Standalone attrition app; the
older PKG Insights app (fraud, network) is untouched.

## Files
- `pkg_attrition_v13_m6_app_export.ipynb`: runs after the model 6 notebook in any kernel (reads model 6's files in
  `../metrics/attrition/v13/m6`, not its memory). Writes `bdahd01p_dlcdi1_cdi_tm.pkg_attr_m6_{scores, clients, history,
  backtest, leadbands, stages, labels, signals, modelview, examples, audit, meta}` at 2 copies; prints the
  `INVALIDATE METADATA` statements. Also `m6_app_backtest.csv`, `m6_app_leadbands.csv`.
- `pkg_attrition_m6_app.zip`: `app.py` (Streamlit ≥ 1.35, no sidebar, IBM Plex), `attr6_core.py` (data layer, no Streamlit,
  dbi for Impala; `ATTR6_MODE=demo` runs the same SQL in DuckDB over `demo_data/*.parquet`), README, requirements.
- `pkg_attrition_v13_m6_answers.ipynb` (2026-12-02): answers Haseeb/Alicia's six points from the `pkg_attr_m6_*` tables only
  (Spark reads, no model run, within ACC limits). Writes one self-contained HTML report `OUT_DIR/haseeb/m6_answers_YYYYMMDD.html`
  (answers in brief + sections + PNG charts in `OUT_DIR/haseeb/`). Sections: §1 portfolio alerts (segment column found by value
  "CORPORATE BANKING"/"COMMERCIAL BANKING", TMO book = `tmo_dom_name`, auto-picks the book with most alerts this month; set
  `BOOKS` to choose), first time / back after a gap / continuing, spell lengths; §2 stages; §3 alerts by horizon + exits by
  lead band (recall, $ recall, balance left) + thresholds table; §4 signal groups by onset, model view by month, reason at
  first alert by lead band; §5 examples (early warning, late confident, moved within PNC from the audit, false positive);
  §6 TM revenue first look: revenue exit = last month with revenue > $1 followed by ≥ 3 zero months to the data end, after
  ≥ 3 paying months in the prior 12 (columns tm_billed / tm_analyzed / tm_pxv from the history table), vs deposit exits and
  model 6 alerts, trajectories around both exits. Each section is guarded: a failure is listed in the report, the rest runs.
  Tested end to end on local Spark 3.3.2 with the demo tables.

## Design
- Alert probability `p_alert`: Platt recalibration (logistic on the tree's raw log-odds) fitted on the 10 test months,
  because model 6's isotonic probabilities under-predict ~1.25–1.5× and sit on plateaus. Ranking unchanged. Backtests are on
  the same months (calibrated, not a fresh out-of-time test).
- Stage: early warning = balance ≥ 90% of normal (judged on the balance alone since run 1); else money already leaving.
- Default threshold = lowest grid value with ≤ 1,000 alerts a month at normal ≥ $250K. Grid 3%–70%; floors $0 / 250K / 1M / 10M.
- Portfolio columns: string columns of `pkg_cust_coverage` matching lob / segment / legacy / rm / tmo / banker / officer /
  portfolio / book / team / region / market (dates and flags excluded); listed in `_meta.portfolio_cols`.
- Likely destination from model 6's current list; bank mixes shared by > 2% of listed clients (the population prior) hidden;
  FirstBank labelled as a PNC acquisition.
- Pages: Alerts (threshold or ranked list, months on alert, new only, stage filter, CSV), Portfolio (alerts per month new vs
  continuing, books compared), How reliable (threshold curve and table, lead-time bands, stage precision), Signals (first
  onset by signal and group, model view, examples), Client (charts, reasons, month by month, outcome log).
- Reserved-word-safe SQL: every column quoted by the engine's quote character; no `month` column in app tables (`ym`).

## Open
- Which coverage columns hold the Corporate / Commercial TMO book is unconfirmed (segment values per the cust dim work:
  "Corporate Banking", "Commercial Banking"; TMO = `tmo_dom_name`): the answers notebook prints what it found in §1.
- No real-time scoring in the app (model 6 has 666 features); scores refresh when the notebooks rerun.
- TM revenue definition (with Engin): which column, and the zero rule; §6 of the answers notebook is the first look.
