---
name: pkg-edge-tables
description: PKG edge tables in cdi_tm (edge_daily/monthly, dedup_5c6c, cpty_month/dim, entity map): columns, build rules, results, notebooks, metric & TPPP plan
sources: [chat]
aliases: [edge tables, pkg_edge_daily, pkg_edge_monthly, pkg_cpty_dim, pkg_cpty_entity_map, edges backfill, customer metric profile, pkg_edges_2024_backfill]
---

## Location and status
- [stated] Database `bdahd01p_dlcdi1_cdi_tm` (location /bdpp/bda/01/str/pub/dlgcdi01pii/bdahd01p_dlcdi1_cdi_tm, 9 TB quota, ~8.5 TB left after backfill); all tables external parquet (snappy), prefix `pkg_`, partitioned by `month` STRING 'YYYY-MM' except dim and map; each month is its own directory registered with ALTER TABLE ADD PARTITION
- [stated] Built from [[neo4j-payments-staging]] (`dsihd01p_dsi.neo4j_payments`); backfill 2024-01 → 2026-08 done 2026-09-28, all 32 months reconciled exactly (source rows and $ after dedup = daily n_txn/amount = monthly amount)
- [stated] Cost: ~10 min/month; ~7 GB/month (daily 2.9, monthly 2.4, cpty_month 1.65, dedup 0.13); 226 GB logical, 677 GB on HDFS (replication 3)
- [stated] Scale per month: ~250M non-card source rows → ~190M daily edges → ~115M monthly edges; ~8.3M customers, ~49M counterparty ids
- [stated] Team-shareable notebook `repos/pkg/code/pkg_edges_2024_backfill.ipynb`: RUN_MONTHS defaults to month_range("2024-01", LAST_COMPLETE); built months skipped unless FORCE; per-month log in `pkg_edge_runlog.csv`; §5 rebuilds dim + entity map, §6 sensitivity check (RUN_SENSITIVITY), §7 prints Impala statements
- [stated] Earlier notebooks: `pkg_edge_build.ipynb` (one-month trial), `pkg_edge_agg_sizing_probe.ipynb`, `pkg_cpty_id_anatomy.ipynb`
- [stated] Impala can read the tables: INVALIDATE METADATA once per new table, REFRESH after each Spark run
- [stated] §5 first failed because dim/map tables kept the trial schema (CREATE IF NOT EXISTS); fixed by dropping and re-creating non-partitioned tables in write_full; §5–§7 rerun successfully on full history 2026-09-28

## Table columns
- [stated] pkg_edge_daily: txn_date DATE, src_id, src_kind (CUST/CPTY), dst_id, dst_kind, category, cpty_id_src (A = unq_cpty_acct_id, B = unq_cpty_id, null for internal), is_self BOOLEAN, amount DECIMAL(18,2), n_txn INT, n_non_usd INT; 8 files/month sorted by src_id, dst_id, txn_date
- [stated] pkg_edge_monthly: same keys without txn_date, plus amount, n_txn, n_non_usd, active_days, first_dt, last_dt
- [stated] pkg_dedup_5c6c: trans_id_drop (6C), trans_id_keep (5C), tier (1 same day, 2 = 6C one day later), dt_drop, dt_keep, acct, amount, cpty_id_drop, cpty_id_keep
- [stated] pkg_cpty_month: cpty_id, cpty_id_src, category, cpty_type, cpty_name, fi, n_txn, amount DECIMAL(22,2)
- [stated] pkg_cpty_dim (one row per cpty_id): cpty_id_src, n_txn, amount, first_month, last_month, active_months, categories (code list), is_payee, is_payer, dominant cpty_name / fi / cpty_type, n_name_variants, is_business, name_is_fi, is_placeholder, name_key
- [stated] pkg_cpty_entity_map: cpty_id, cpty_id_src, ent_l0 (raw id), ent_l1 (6C P2P id folded into its 5C id via dedup pairs, purity ≥ 0.8), ent_l2 ('N:' + md5(name_key) for business-like, non-bank, non-placeholder names, ignoring FI; otherwise ent_l1), rule (identity / crosswalk_6c_5c / business_name)

## Build rules
- [stated] Debit card 8B/8C excluded; customers = current mdm_id (not *_orig); src = mdm_id_pays else counterparty id, dst = mdm_id_receives else counterparty id
- [stated] Counterparty id = unq_cpty_id for 3B/3C/7B/9B (A is only a routing number or null there), unq_cpty_acct_id elsewhere, the other as fallback
- [stated] 5C/6C dedup runs first as one range job: key (date, pnc_dep_acct_receives, |amount|, upper cpty_name), one-to-one pairing ranked by trans_id; tier 2 = 6C dated +1 day; reads one extra day before the range; 6C twin dropped, 5C kept
- [stated] amount = sum |trans_amt|; n_non_usd counts non-USD rows (amounts not converted, pending confirmation); self-transfers kept and flagged is_self
- [stated] No rail column: rail derives from the category number (1–3 ACH, 4 WIRE, 5 RTP_PRT, 6 RTP_P2P, 7 CHECK, 9 PCARD); Fedwire vs CHIPS deliberately not kept
- [stated] Not in the edges but still in the source: trans_id, trans_purpose, merchant fields, mdm_id_*_orig, np_key, the non-chosen counterparty id
- [stated] name_key: upper-case, non-alphanumerics to spaces, legal suffixes removed (N A, INC, LLC, CO, CORP, …), min length 4; placeholder names (BANK ACCOUNT NAME, UNKNOWN, …) and bank-like names (BANK, BANCORP, N A, CREDIT UNION, …) never merged
- [stated] Only hash computed by us is the ent_l2 label; ids, names and trans_ids are stored in clear

## Results so far
- [stated] Trial 2025-01: ent_l2 vs ent_l0 moved per-customer breadth ≥10% for 0.17% (out) / 0.86% (in) of customers, correlation 1.00, top-share moves >5pp < 0.5% → entity resolution not a blocker for customer metrics; churn sensitivity pending on the backfill
- [stated] ent_l1 folds ~190K 6C ids; ent_l2 merged ~2.3M ids; largest merges CIGNA (146K ids), Whatnot, Coinbase; bank names and "BANK ACCOUNT NAME" were merged in the trial and are now excluded
- [stated] Self-transfer share: 4A wires ~34–38%, 1A2 ~10%; non-USD ~1% of wires and 5C
- [stated] Full history (2026-09-28): 252.7M counterparty ids → 249.7M ent_l1 → 246.3M ent_l2; 2.84M ids folded by the 6C→5C crosswalk, 12.1M merged by business name; 12.4M business-like names, 325,610 bank-like and 21,480 placeholder names held out of merges; largest merges CIGNA (258K ids), Whatnot, Rocket Money, Coinbase; bare first names (JOHN, DAVID ~1,200 ids each) wrongly merged → fix in entity map v2
- [stated] Full-history sensitivity ent_l0 vs ent_l2: breadth ≥10% change 0.19% out / 1.10% in, churn 0.66% / 2.46%, correlation ≥ 0.99 → customer metrics use ent_l1
- [stated] Tier-2 5C/6C pairs follow daylight saving time (22–46K/month mid-March → early November, near zero December–February), consistent with one feed converting timestamps with a fixed offset

## Next (graph side)
- [stated] Customer metrics built on these tables are documented in [[pkg-customer-metrics]]
- [stated] Still to do on the edges: hub registry at entity level (ladder P99.9 degree-or-strength plus median-multiple degree, hub classes, exposure), geo (internal per manifest §2.10; PCARD merchant ZIP; locate() estimates), graph metrics (PageRank, HITS, WCC, clustering, core, trophic in Spark; Louvain and betweenness on cuGraph reading edge parquet), entity map v2 (ent_l2_fi, merge evidence, first-name block) before counterparty metrics
- [stated] Counterparty metrics (2026-10): wants full metrics only for counterparties above a transaction-count and/or amount threshold, chosen from distributions in `pkg_cpty_threshold_explore.ipynb`; approved name typer v2 + entity map v2 (`pkg_cpty_entity_map_v2.ipynb`, new table pkg_cpty_entity_map_v2) before building them
- [stated] Counterparty metric eligibility: rejected class-dependent tiered thresholds (name typing is error-prone); wants one simple, explainable dollar rule, with name class used only as a label; going with ≥ $10k over trailing 12 months on ent_l2, slim row for all others; wants the metrics build resumable after failures
- [stated] Done 2026-10-18: entity map v2, canonical FI tables and counterparty metrics for all 32 months — details in [[pkg-counterparty-metrics]]
- [stated] Gaps flagged: returns/reversals (Saeed: treat as not occurring), TM product holdings/segment, balances, outcomes, peer normalization, business-day calendar, source drift checks, governance
- [stated] TPPP use cases (not started): processor-signature features (pass-through, many-to-many, individual payers in / business payees out, small tickets, daily cadence, trans_purpose diversity, names/NAICS like 522320, 541214); profile ~100 registered TPPPs vs matched peers; positive-unlabeled scoring + nearest-neighbor similarity with reason codes into a review queue; prospects from the counterparty-side view, 3B/3C originators, ACH Company ID (to ask), FinCEN MSB list; needs TPPP list with mdm_ids, trans_purpose PII review, returns data

## Customer data conventions (stated 2026-09-28)
- [stated] Customer table `dsihd01p_dsi.neo4j_customer` (latest load_dt per mdm_id); address table `dsihd01p_dsi.neo4j_address` (not used yet); mdm_id is bank-wide, TM uses customer_pwr_id with master_pwr_id as ultimate parent; TM customers (with a customer_pwr_id) are the main population; NAICS populated only for TM customers; no reversals or split transactions; mdm_ids missing from neo4j_customer must never be excluded; metric tables must be self-explanatory (ids, name, NAICS code and description alongside metrics); intra-family flow scope not wanted; TM segment hierarchy exists but not needed for metrics now
- [stated] Full customer-metrics process, tables and columns: [[pkg-customer-metrics]]
- [stated] Decided 2026-10-28 to restart the PKG pipeline clean from the edge notebook (one notebook for backfill + monthly refresh, rebuilt in place, trial on 2026-07/08 first), accepting a full rerun of every downstream table
- [stated] Decided 2026-10-29 for the final edge notebook `pkg_edges_refresh.ipynb`: no non-USD handling (treat every amount as dollars, drop n_non_usd); no merchant or ACH-originator attribute tables; keep amt_min/amt_max on edges because the periodicity use case is needed; reran everything from scratch
- [stated] Decided 2026-10-29 for notebook 2 `pkg_reference_data.ipynb` (pkg_cpty_dim, pkg_cpty_entity_map_v2 with ent_l1 built in, pkg_fi_routing, pkg_fi_name_map, pkg_cust_dim): rebuild every table from all months on each monthly run (accepting full downstream metric rebuilds); include the three pinned fixes (one row per cpty_id in map v2, VACP TREAS / Veterans Affairs bank name → Treasury, space-insensitive name keys for HARLEYDAVIDSON); drop the one-time review sections; customer location from neo4j_address left for later
- [stated] Pipeline order going forward: pkg_edges_refresh → pkg_reference_data → counterparty metrics (pkg_cpty_metrics) → customer metrics; map v1 pkg_cpty_entity_map is no longer updated
