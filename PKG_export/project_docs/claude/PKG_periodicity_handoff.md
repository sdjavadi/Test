# PKG periodicity (regular payments) — handoff

Notebook `pkg_cust_periodicity.ipynb` (per-v1.1, November 2026). It replaces the periodicity columns that customer
metrics v4.0 carried. Customer metrics v4.1 no longer computes them. **Current version: v1.4 (rebuild pass `_v5`, tables
`pkg_cust_reg_*_v5`); see the v1.4 section below and `PKG_rebuild_v5_handoff.md`.**

## Chain and run order
1. `pkg_edges_refresh`
2. `pkg_reference_data`
3. `pkg_cpty_metrics`
4. `pkg_customer_metrics_v4` (v4.1)
5. `pkg_cust_periodicity`, which reads `pkg_edge_daily`, `pkg_cpty_entity_map_v2`, `pkg_cust_pair_month_v4` and `pkg_cust_dim`

Both build months in order from 2024-01. Each one resumes where it stopped, using a marker written last in each month
plus the build id of the month before.

## Tables (`bdahd01p_dlcdi1_cdi_tm`, partitioned by month)
| table | grain | use |
|---|---|---|
| `pkg_cust_reg_stream` | stream × month (due, live or resumed) | events, bottom-up liquidity, counterparty / bank views |
| `pkg_cust_reg_month` | customer × dir × side × cadence (irregular = the rest) | cadence mix |
| `pkg_cust_reg_total` | customer × dir × side | coverage, expected vs received, next-month and 3-month forecast with intervals |
| `pkg_cust_reg_calib` | calibration group × month | predictor, bias, interval quantiles, stop rates used |
| `pkg_cust_reg_dictionary` | column | definitions |

- **Stream:** customer × direction × counterparty.
- **Side:**
  - `ext`: external counterparty;
  - `int`: another PNC customer;
  - `own`: own-name account at another bank (the self-pay match).

## Method (v1.1)
- **Regular:** same rules as v4.0.
  - at least 4 payment days in the last 24 months;
  - a known cadence (daily, weekly, biweekly, monthly, quarterly);
  - at least 70% of gaps on time.
- **Due:** regular and not stopped at the end of the month before.
- **Expected payments in a month:** projected payment dates, using
  - the usual day of the month for monthly and quarterly streams;
  - the median gap for weekly and biweekly streams;
  - business days × the fill rate for daily streams.
- **Expected dollars:** expected payments × the amount per payment × the bias correction.
- **Amount per payment:** one of 4 predictors:
  - median of the last 3 payments;
  - mean of the history;
  - median of the history;
  - last payment.
- **Calibration** uses earlier months only: 12 months, a 20% hash sample of customers.
  - Groups are tried from fine to coarse:
    1. dir × side × cadence × rail × amount band × spread × edge;
    2. dir × side × cadence × spread × edge;
    3. side × cadence × edge;
    4. side × cadence.
  - A group needs at least 200 rows to be used.
  - Each group picks the predictor with the lowest dollar error after its own bias correction (received ÷ expected).
  - Its interval is p5–p95 of received ÷ corrected expected.
  - **Edge:** a projected date within 3 days of a month boundary. These are the streams whose payment can slip into the next month.
- **Stop rates:** per side × cadence × rail.
- **Forecasts:**
  - Stream `fc1_amt` is next month's amount if the stream continues.
  - `fc3_amt` covers the next 3 months with stop rates applied.
  - In the total and month tables, `fc1_amt` is the stream forecast × the chance the stream continues. Its interval is calibrated on past customer-level forecasts against what came.

## v1.0 results on the cluster (2026-10)
- **Coverage:** expected streams cover about 61–65% of TM dollars, but the median TM customer's coverage is 0. Regular flows are concentrated.
- **Stream intervals:** 89–93% of actuals inside.
- **Customer next-month forecast:**
  - came ÷ forecast 1.00–1.05;
  - dollar error 14.7% (ext in) and 16% (ext out);
  - 91.5–95% inside the interval.
- **Against the v4.0 method:**
  - daily dollar error 19% vs 36%;
  - quarterly 50% vs 130%;
  - monthly within ±10%: 72.5% vs 62%.
- **Problems that led to v1.1:**
  - weekly `fc3` came ÷ forecast 1.32 (too few projected dates);
  - received ÷ expected 1.08–1.11 (under-prediction);
  - median monthly interval width 157% (month-boundary timing).
- **Storage:** stream table 7.8 GB/month; stream state 163 GB per kept month (2 kept).

## v1.1 changes
1. Projected dates per stream raised from 12 to 22, which is enough for a weekly stream over 3 months.
2. Bias correction per calibration group.
3. Predictor chosen per group. This was Saeed's idea: the last payment often beats the median.
4. Edge, rail and amount band added to the calibration groups.
5. Total and month `fc1_amt` include stop rates, and the customer forecast interval is calibrated directly.
6. `exp_v4` dropped.
7. State pruning fixed. v1.0 kept the latest states by name, which would have broken a full rebuild over existing states.

## v1.1 results on the cluster (built 2026-11-10, all 34 months; QA on 2025-11 → 2026-10)
- **Bias fixed at stream level:** received ÷ expected in use 1.00 (daily), 1.03 (weekly), 1.00 (biweekly), 1.02 (monthly), 1.09 (quarterly); raw predictors 1.03–1.48.
- **Edge split works:** stream intervals still 88–94% inside; monthly width 98% away from month edges vs 176% at the edge (v1.0: 157% for all); weekly 66%, biweekly 75% / 114%, quarterly 107% / 115%, daily 123%.
- **Weekly 3-month forecast:** came ÷ forecast 1.32 → 1.16 (ext). Still under, also daily 1.11, int quarterly 1.18. Likely cause: stop rates count stops that later resume (weekly in Oct: 107K stopped, 56K resumed), so p_continue^k is too pessimistic.
- **Predictor chosen by the groups (Oct due streams):** daily mean 99%; weekly mean 61%, med3 26%; biweekly med3 62%, mean 23%, last 14%; monthly last 50%, med3 48%; quarterly mean 43%, last 26%, med3 20%. Calibrated at the finest level for 92–100% of streams.
- **Trade-off found:** per-stream accuracy got worse where many amounts are fixed — within ±10%: monthly 64.9% in use vs 73.5% raw median of last 3 and 74.7% raw last; biweekly 53.8% vs 62.2%. The group bias (p50 1.04–1.13) scales up exact fixed-amount streams to cover a minority that pays more. Totals are unbiased, single streams less exact.
- **Customer next month (stop rates applied):** came ÷ forecast 1.02–1.07, dollar error 16.3% (ext in), 16.8% (ext out), 29.6% / 30.0% (int); 91–96% inside the interval but widths 144–197%. No better than v1.0.
- **Coverage (Oct):** TM dollars from due streams 62.7% ext in, 61.2% ext out, 63% int; median TM customer coverage 0 (in) / 23% (ext out).
- **Events to review:** daily "skipped" fires for 74% of due daily streams in, 62% out (not meaningful for daily); amt_high 6–7% vs amt_low 2–3% of due monthly streams.
- **Storage (logical, as §4 reports it, including space still held by HDFS snapshots):** stream table 16.3 GB/month (v1.0 7.8), state 334 GB counted for 1 kept month (37 GB current files).

## Using v1.1 downstream (no rebuild needed)
- Typical (median-unbiased) expectation per stream = `exp_amt / exp_bias` (the chosen predictor, uncorrected); unbiased totals = `exp_amt` summed. Raw predictors stay in `exp_med3`, `exp_mean`, `exp_med`, `exp_last`.

## v1.2 candidates (need a full rebuild; batch them, decide later)
1. Bias correction for totals only, or let each group choose among raw and corrected predictors.
2. Continuation probability net of resumptions (chance a live stream pays in month k, not chance it never stops).
3. Daily streams: skipped / late defined against the fill rate.
4. amt_high / amt_low thresholds.
5. Customer-level intervals: add keys (share of edge streams, cadence mix) to narrow the 144–197% widths.

## v1.2 (built 2026-11-10 for later use: `pkg_cust_periodicity_v1_2.ipynb`, not run on the cluster yet; full rebuild)
1. **Typical vs expected.** The predictor is chosen on uncorrected dollar error; `exp_amt`, `fc1_amt`, `fc3_amt` per stream are typical amounts (no bias). New `exp_adj` = `exp_amt` × `exp_bias`, `fc1_exp`, `fc3_exp`; the month and total tables sum these.
2. **Forecast multipliers replace stop rates** (`p_continue` dropped): what streams live at the end of a past month paid in the next 1 / 3 months ÷ their typical forecast, per side × cadence × rail (latest `FC_CAL_MONTHS` = 6 months, `FC_CAL_PCT` = 5% of customers). Covers bias, stops, resumptions and timing. Stored in the calib table as level "forecast multiplier".
3. **Daily skipped** = paid on fewer than `DAILY_SKIP_SHARE` = 50% of the expected business days.
4. **amt_low / amt_high** on the month's median payment beyond ± `AMT_EVENT_PCT` = 10% (and beyond 2 × p10 / p90 − median).
5. **Customer intervals** keyed also by the share of expected dollars on edge streams (`edge_share`, `edge_share_next` in the total table), with fallback to the number-of-streams bucket.
- Tested on the planted streams (31 checks pass). Same resource profiles, progress panel, run log and 2-copy writes as v1.1.

## v1.4 results on the cluster (rebuild pass `_v5`, all 33 months, reviewed 2026-11-28; QA month 2026-09)
Method changes v1.2 → v1.4 are in `PKG_rebuild_v5_handoff.md` (burst grouping, rhythm-like class, steady tier, replacement
continuation, streams for TM customers and organisations only).
- **Coverage, TM customers:**

  | side | expected share of dollars (in / out) | with steady | median customer coverage (in / out) | with steady |
  |---|---|---|---|---|
  | ext | 79.6% / 76.4% | 85.4% / 84.1% | 71.0% / 70.7% | 84.8% / 82.8% |
  | int | 80.5% / 80.4% | 86.3% / 86.2% | 4.2% / 56.6% | 60.6% / 89.3% |
  | own | 74.8% / 83.9% | 85.1% / 92.2% | — | — |

  - v1.1 reached about 62%, with a median of 0, so this is up sharply.
  - Customers with a due stream: 59.7% (ext in), 68.5% (ext out).
  - Unmeasured customers (non-TM individuals, totals only): 6.8M customers with $40.7B ext in, and 6.3M with $30.5B ext
    out.
- **Intervals are calibrated:** 87–94% of streams fall inside the 90% interval, and 91–95% of customers.
  - Weak spots: quarterly at the month edge (87.3% inside, 12.6% above); monthly at the edge (9.6% above vs 1.5%
    below); monthly-like at the edge (10.6% above).
  - Widths: 68–167% for scheduled cadences, 205–268% for rhythm-like.
- **Customer next month (`fc1_exp`):** came ÷ forecast 0.95–1.03.
  - Dollar error: 18.7% (ext in), 19.4% (ext out), 31.5% / 32.5% (int).
  - Within ±10%: 31% ext, 31–37% int.
  - Inside the interval: 90.7–95.4%.
- **Streams, next 3 months (`fc3_exp`):**
  - Scheduled cadences are close: ext monthly 0.98 (66% within ±10%), biweekly 0.97 (50%).
  - Rhythm-like streams land within ±10% only 11–14% of the time.
  - Off: int quarterly 1.39; own monthly 0.78; own monthly-like 1.39 (small groups).
- **Typical vs corrected, as designed:** the bias correction centres totals but costs single-stream precision.
  - Monthly: received ÷ expected 1.12 → 1.00, but within ±10% 75.9% → 51.3%.
  - Biweekly: 61.8% → 44.6%.
  - Use `exp_amt` to judge one payment and `exp_adj` / `fc*_exp` for dollar totals.
- **Bias correction looks capped:** bias p90 is exactly 2.00 for daily and the three rhythm-like cadences.
  Dollar-weighted bias 1.02–1.29. Calibration at the finest level for 89.5–99.3% of due streams.
- **Rhythm-like streams flicker (events, 2026-09):**

  | stream | due | stopped | resumed |
  |---|---|---|---|
  | biweekly-like in | 1.77M | 327K | 314K |
  | weekly-like in | 911K | 167K | 244K |
  | monthly-like in | 4.78M | 466K | 307K |
  | biweekly-like out | 1.94M | 494K | 538K |

  Their stops are mostly noise. Downstream users should rely on scheduled cadences, or require a stop to last 2 months.
- **`became_regular` is high:** 721K new regular monthly inflow streams in one month, against 303K stopped. Check
  against the 2026 payment-table break.
- **Steady tier, inflows, 2026-09:**
  - on track: 13.6M streams (usual $697B, paid $738B);
  - below usual: 1.6M ($99B usual, $56B paid);
  - missed: 1.78M ($18.8B usual).
- **Payer-wide stops:** the largest payers stopped paying 12,703, 10,164 and 7,353 customers in 2026-09. Some may be
  payers switching ids: check them against `pkg_net_replacement_consensus` (F3 part 2).
- **Storage (logical):**
  - stream table 288 GB (8.73 GB/month);
  - month 14.9 GB, total 26.0 GB;
  - stream state: §4 reported 293 GB for the 2 months kept, but most of that is HDFS snapshots. After the clean-up
    (2026-11-28) the 2026-09 state is 26.3 GB of current files (842 files), and HDFS snapshots still hold another
    240.5 GB of deleted files until they expire. §4's figure (content summary) counts snapshot space.

## v1.5 candidates (not built)
1. Raise or remove the bias cap for daily and rhythm-like groups; check that it is the cap that binds.
2. For rhythm-like streams, a stop needs 2 silent months, or a stop is confirmed only when no resumption follows.
3. A wider upper quantile for edge streams (monthly, monthly-like, quarterly).

## Customer metrics v4.1
- Same `_v4` tables; every column except the 35 periodicity columns is computed as in v4.0.
- A one-time migration cell (§1a′, `MIGRATE_FROM_V4 = True`) keeps the 34 months v4.0 built. It:
  - backs up the markers;
  - takes the periodicity columns out of the table definition (data files untouched; they are the trailing columns, so Impala's positional reading is safe);
  - deletes the reg stream state;
  - moves the markers to the v4.1 signature.
- The next run builds only new months.
- After the migration, run `INVALIDATE METADATA` in Impala.

## Open items
- **Stream state size** (163 GB per kept month in v1.0; v1.4 about 26 GB of current files per month, plus whatever deleted
  states HDFS snapshots still hold): v1.3 prunes long-silent
  irregular streams and drops `raw_id`. Deriving the business-day index instead of storing it is not done. After a run,
  remove the older state month (clean-up cell, 2026-11-28).
- `amt_high` fires for 6–7% of monthly streams; the threshold needs review.
- Correlate periodicity with customer and counterparty metrics for better predictors.
- Liquidity forecasting: compare bottom-up periodicity against time series.
- FI metrics: expected inflow and outflow per bank, to spot account moves between banks early.
