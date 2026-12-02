# PKG TM customer x month — handoff (built 2026-11-10, v3)

Notebook: `repos/pkg/product/pkg_tm_cust_month.ipynb` (VERSION `tm_cust_month_v3`). Output database `bdahd01p_dlcdi1_cdi_tm`, partitioned by `month` = analysis month 'YYYY-MM' (same meaning as PKG months). 45 months, 2023-01 to 2026-09, every month reconciled exactly. Run log and dictionary under `../metrics/tm_cust_month/`. After a run: `INVALIDATE METADATA` both tables in Impala.

## Division of data (decided 2026-11-10)
- Balances live only in `pkg_dep_cust_month` (from COD `codhd01p_tm.deposit_master`, notebook `pkg_dep_cust.ipynb`). This table keeps TM services and pricing (fees, earnings credit, FTP value, TM analysis accounts, products) plus the customer-fact credit / revenue block.
- `inv_bal` and `avg_bal` here are superseded by the deposit table: do not use them for balance work. They stay in the files for now (rewriting 45 months to drop two columns would cost more space than it saves while the /bdpp/bda snapshots hold deleted files); drop them in the next version (v4). Impala reads parquet by column position, so they cannot simply be hidden in the table definition.
- `ftp_value` stays here (needs the OFS FTP rate; a value measure, not a balance). Earnings credit stays here only (removed from the deposit table).
- `_pkg_tm_staging/cust_fact_month` (staged customer fact, rebuilt by every run) is a duplicate of source data and can be deleted after a build; `_pkg_tm_staging/prod_first_seen` must be kept (first-seen state for the next month).

## Tables
- `pkg_tm_cust_month`: one row per power id per month (about 1.9M in 2023-01 to 3.0M in 2026-09).
  - TM account analysis block: in_ofs / had_ofs_prev / cust_gone, n_acct, n_acct_open, n_acct_new, n_acct_gone, n_acct_closed_in_month, inv_bal (superseded), avg_bal (superseded), analyzed_chrg, waived, eca_used, billed, ecr_amt, ecr_rate_wavg, ecr_rate_max, ftp_value.
  - Customer fact block: n_fact_rows, pd_grade / pd_pct now / 1m / 3m / 12m (worst row), is_default, dhe, wrre, mre, soft_exposure, watchlist_exposure, past_due_days, gross / credit / non-credit / TM revenue 12m, ep_12m, iris_condition / direction / score, credit_exposure_type.
  - Universe: power ids with TM analysis accounts this month or last month, plus pkg_cust_dim TM customers found in the customer fact.
- `pkg_tm_cust_prod_month`: power id x TM product (`prod_desc_ofs`, 78 products) x month: n_service_cd, n_acct, n_rows, n_rows_volume, pxv (price x volume), first_month (counted from 2023-01).

## Sources and rules (all checked 2026-11-08 / 09)
- `clhhd01p_clh.cdm_tm_ofs_bal_analysis_fact_v` (monthly TM account analysis, partitioned by time_key = yyyymmdd): snapshot month M holds the analysis of month M-1 (curnt_mnth_nbr and close dates agree). Account key = bank + appl_id + src_acct_no. acct_dim_key changes every month (7% stable), never use it across months.
- OFS amounts are summed over leaf accounts only (hier_leaf_node <> 'N'): billing-hierarchy parent rows (mostly CAA levels 1-2, no power id, customer keys -1, about 0.7% of own average balance) repeat their children, so raw source totals of billed / investable balance / analyzed charges are about 2x the true amount.
- `clhhd01p_clh.cdm_tm_ofs_revenue_fact_v` (account x service x month, about 23M rows/month): no account number; rows reach their customer through acct_dim_key in the balance table of the same snapshot. Link ladder when that falls below 80%: previous / next balance snapshot, current / period customer key, customer dimension (`cdm_customer_dim_v`, cust_dim_key -> power id), finally the rows' own power id (month flagged partial). Only 2023-08 needed a fallback (customer dimension, 99.9%); no partial months. Revenue linked 99.9-100% every month.
- pxv (revenue fact) matches billed after earnings credit, not gross analyzed charges (2026-08: 121.4M vs billed 122.3M, analyzed 227.5M at source level).
- `clhhd01p_clh.cdm_customer_fact_v`: last as_of_dt of the month, latest FULL load (largest time_key among loads with at least half the rows of the date's largest load). Month-end dates carry two full loads (day of and next day; the second sometimes regenerates cust_dim_keys) plus 20-27 small reloads with zero DHE. The earlier rule (latest version per cust_dim_key) double-counted DHE (2025-09 1.15T, 2026-03 1.25T, 2026-09 843B vs about 719B).
- Decoding: PD grade via `cdm_probability_default_dim_v` (pd_pct is a fraction; 39005 / 39012 = 100% = defaulted; 39013 = not rated), IRIS via `cdm_iris_dim_v`, exposure type via `cdm_cust_credit_expsr_type_dim_v`.

## v3 results (for sanity checks)
- DHE smooth, 513B (2023) rising to 661B (2026-09); no month jumps more than 1.5x against both neighbours.
- Investable balance (leaf) 122B in 2023-01, low about 96B in 2024-04, step up at 2025-01 (98B -> 110B), 116B in 2026-09.
- TM analysis customers (in_ofs) 932K -> 975K; accounts 1.22M -> 1.28M; 10-16K customers lose all accounts per month.
- Product pxv 90M (2023-01) -> 123M (2026-09) per month, smooth.

## Caveats
- Billed is lumpy: periodic billing spikes (2024-03 153M, 2025-06 190M, 2026-07 221M against a 23M (2023) / 45-50M (2025-26) base) and the base doubled around 2024-10 / 2025-01. Use 12-month rolling sums; pxv is the smooth monthly TM revenue measure.
- Customer count steps at 2025-12 (+211K) and 2026-04 (+152K) come from more PKG customers appearing in the customer fact, not new TM customers; use the in_ofs / in_cust_fact flags for trends.
- Revenue row counts are not usage: BRANCH SERVICES DDA rows grew 4.9M -> 8.7M in 2026 with flat revenue (finer service codes). Use pxv and n_rows_volume.
- Account-key link slips from about 93% to 87.5% in 2026 (still above the 80% bar).
- Leaf-only sums would miss charges billed only at a parent and never on a child; judged small (parent totals mirror children).
- Close dates exist only for CAA accounts; DAP closure must be inferred from accounts dropping out (left accounts carry about 0.1% of balances in their last month: money leaves before the account does). Deposit account closures by status (CLOSED / DORMANT) now come from `pkg_dep_cust_month`.

## Next candidates (not built)
- Cash (F4): profile `cdm_tm_cor_trans_agg_v` (branch deposit dollars / units, cash logistics); check whether cash-handling service codes in the revenue fact carry per-$1,000 volumes.
- Credit facilities: `cdm_credit_fact_v`, `cdm_renewing_credits_rltn_v`, `cdm_covenant_fact_v` (line usage, maturity, covenants).
- v4: drop inv_bal / avg_bal; extract candidates from tables already profiled: RM / TMO changes, last_call_dt, min_maturity_dt_key, cust_tenor, cross_sell_pct, lead_bank_name.
- The daily-balance archive idea is dropped: COD deposit_master holds daily balances back to mid-2016.
