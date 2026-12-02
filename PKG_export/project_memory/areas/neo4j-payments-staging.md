---
name: neo4j-payments-staging
description: Staging payment table dsihd01p_dsi.neo4j_payments — schema, category codes, 5C/6C duplicate finding, crosswalk, field gaps, notebooks
sources: [chat]
aliases: [neo4j_payments, payment table, staging table, transaction table, 5C/6C duplicates]
---

## Table and schema (verified 2026-09)

- [stated] Table `dsihd01p_dsi.neo4j_payments` is the staging/payment table feeding the Neo4j PKG; one row per `trans_id` (verified unique); query it with PySpark only, not Impala/Hive
- [stated] Partitioned by `category` + `trans_dt`; trans_dt is a YYYY-MM-DD string, partitions start 2023-07-01 (~22K partitions); filtering on both prunes partitions
- [stated] Scale: ~1.6B rows and ~$6.6T for Oct 2024–Jan 2025 (~400M rows/month)
- [stated] Columns: trans_id, trans_dt, trans_amt (decimal(19,2), never negative), category, src_syst, payment_rail, cpty_type, mdm_id_pays, mdm_id_receives, pnc_dep_acct_pays, pnc_dep_acct_receives, customer_name_pays, customer_name_receives, unq_cpty_acct_id, cpty_name, cpty_fin_entity_name; all ids are strings
- [stated] Direction: both mdm_ids present = internal; _pays null = counterparty sends to customer (inbound); _receives null = customer pays counterparty (outbound); each mdm_id has one or more pnc_dep_acct
- [stated] Two counterparty ids: unq_cpty_acct_id (A, bank account, usually ABA-account format; null on 7B/8B/8C/9B, only an 8-digit routing number on 3B/3C) and unq_cpty_id (B, 32-hex hash that includes the name, one name per id, on every external row); edges use B for 3B/3C/7B/9B and A elsewhere; cpty_fin_entity_name is the counterparty's bank (never PNC), mapped from ABA; cpty_type values CPTY / MERCHANT / P2P_CPTY / NON_PNC_ACH_ORIGINATOR, only on counterparty rows
- [stated] cpty_name is populated on all external categories except 7C (0%); 7B check payee names are 100% populated; 7C has drawer bank (100%) but no name, 0% on-us (checks drawn on PNC never land in 7C)
- [stated] payment_rail values: ACH, WIRE, RTP_PRT, RTP_P2P, CHECK, DEBIT_CARD_SIGNATURE, PCARD
- [stated] src_syst is populated only for wire (PME, PRT-CHIPS), RTP (PRT / RTP) and debit card (DPI); null for ACH, check and PCARD
- [stated] trans_dt behaves as a posting date on batch rails: no ACH, check or debit-card rows on Saturdays, while RTP and wire have them

## Category codes (24)

- [stated] Letter = direction: A internal, B outbound (…PAYS_CPTY), C inbound (…CPTY_PAYS); category maps 1:1 to the null-based direction for all 24 categories, so it can substitute for the null rule
- [stated] Number = rail family: 1 ACH OrigViaPNC wTPO (1A1 ORIG_PAYS_CUST, 1A2 CUST_PAYS_ORIG, 1B, 1C); 2 ACH OrigViaPNC woTPO (2A, 2B, 2C); 3 ACH OrigViaNONPNC (3B, 3C); 4 WIRE (4A, 4B, 4C); 5 RTP_PRT (5A, 5B, 5C); 6 RTP_P2P (6A, 6B, 6C); 7 CHECK (7A, 7B, 7C); 8 DEBIT_CARD (8B, 8C); 9 PCARD (9B)
- [stated] Wires are ~0.2% of rows but ~54% of dollars; 8B debit card is ~42% of rows but ~0.5% of dollars

## Findings — duplicates (Oct 2024–Jan 2025)

- [stated] 5C.RTP_PRT_CPTY_PAYS and 6C.RTP_P2P_CPTY_PAYS double-record the same inbound payments: same receiving account, amount, date and cpty_name (names agree on 99.89% of amount matches; name-confirmed lift 42× over a ±7-day placebo)
- [stated] Dedup rule: key (date, PNC account, role, amount, upper-cased other-party name), one-to-one pairing; keep 5C, drop 6C. Flags 5.29M 6C rows (21.4% of 6C rows, 24.8% of 6C dollars, $1.59B), = 52% of 5C rows
- [stated] Paired rows differ on trans_id (5C 16-char mixed; 6C 12-char token + date suffix), unq_cpty_acct_id (5C ABA-account `D9-D20`; 6C 3-letter-prefixed alias tokens incl. UUID-shaped), cpty_type (5C `CPTY` vs 6C `P2P_CPTY`), src_syst (PRT vs RTP)
- [stated] Tier 2 (6C stamped one day later than 5C) follows daylight saving time across 2024–2026: ~22–46K pairs/month mid-March→early Nov, ~0 Dec–Feb (likely one feed using a fixed UTC offset); December 2024 flagged share dipped to 17.9% vs ~22.5% other months (unexplained)
- [stated] 6C never carries cpty_fin_entity_name (100% null); 5C FI null 1.4%
- [stated] Crosswalk 6C cpty id → 5C cpty id is ~1:1 (97% of 6C ids map to one 5C id, purity 100%) but covers only 2.4% of unmatched 6C rows; the other ~18.9M unmatched 6C rows ($4.7B) are a separate P2P population with no recoverable FI
- [stated] No duplication found between 5B and 6B (outbound RTP), so outbound features are unaffected
- [stated] Internal-vs-external pairs: P2P pairs (6A↔6B/6C, 5C↔6A) look like coincidence; ACH pairs (2A↔2C, 1A2↔1C, 1A1↔1B…) show amount excess over placebo but 0% exact-name agreement, inconclusive because MDM names vs truncated ACH message names differ; 7A↔7C untestable by name
- [stated] Table has columns beyond the mapped list: unq_cpty_id (32-hex hash, one name per id, populated on all external categories incl. 7B/8B/8C/9B), merchant_id, mdm_id_pays_orig/receives_orig, originating_company, trans_currency, trans_purpose, zelle_recipient_token, merchant_city/state/zip/cat_cd, np_key, category_prefix, hdfs_load_ts; unq_cpty_acct_id is null for 7B, 8B, 8C, 9B and is only an 8-digit routing number for 3B/3C; 7B trans_id `CPC|date|14-digit` tail is a processing sequence, not an account
- [stated] Counterparty id rule chosen for edges: unq_cpty_id for 3B/3C/7B/9B, unq_cpty_acct_id elsewhere

## Notebooks and outputs

- [stated] `repos/pkg/code/pkg_staging_dup_rtp.ipynb` (v1: schema, partitions, category inventory, 5C/6C test, all-pairs collision scan) and `pkg_staging_dup_rtp_v2.ipynb` (v2: name-confirmed pair test, 5C/6C dedup map, cpty-id crosswalk)
- [stated] Output tables live in `bdahd01p_dlcdi1_cdi_tm` (external parquet, partitioned by month): pkg_dedup_5c6c, pkg_edge_daily, pkg_edge_monthly, pkg_cpty_month, pkg_cpty_dim, pkg_cpty_entity_map; backfill 2024-01 → 2026-08 built and reconciled (~226 GB) via team-shareable notebook `pkg_edges_2024_backfill.ipynb` (also readable from Impala after REFRESH)

## Open items

- [stated] asked to remember (2026-11-14, to-do): Saeed may be able to show the code that builds neo4j_payments; questions for it: which ACH types are loaded (credits only, or ACH debits originated/received too — PKG has exactly 80% of the TM channel view's ACH dollars both ways), whether checks paid / controlled disbursement are complete (~50%), which RTP platforms are in (40–54%), why wire out is 89% while wire in is complete, whether on-us / book transfers and MCA accounts are included, and what changed mid-2026 (inflow doubles in 2026-07); details in [[pkg-open-problems]]

- [stated] Done: dedup applied over full history in the edge build ([[pkg-edge-tables]]); 7A↔7C on-us test (0% on-us, so collisions were coincidence); all-category column population and format analysis
- [stated] Still pending: truncation-aware fuzzy name match for ACH internal-vs-external pairs; email to data owners (drafted, not yet confirmed sent) covering the 5C/6C duplicate, the DST-driven tier-2 date shift, 7C missing names, src_syst gaps, unq_cpty_id construction, np_key and mdm_id_*_orig meaning, whether trans_amt is USD-converted, returns/reversals representation, 7B bank-of-first-deposit routing, and source history retention
- [stated] Next focus: build metric profiles for customers, then counterparties, directly from this table; decided to apply the 5C/6C dedup at the start of that pipeline rather than exclude either category
- [stated] Wants the customer metric profile to include customer NAICS, NAICS of transacted counterparties, geolocation, hub detection and hub-connection metrics, with metrics (e.g. flow) split into internal vs external; wire network (Fedwire vs CHIPS) not needed
- [stated] Decided to deduplicate 5C/6C rather than exclude either category; the dedup step goes at the start of the customer/counterparty metric-profile pipeline
- [stated] Edge-aggregate plan for customer/cpty metric profiles and periodicity: parquet `(txn_date, src_id, src_kind, dst_id, dst_kind, category) → amount, n_txn`, customers keyed on mdm_id (not account), category instead of rail; debit card categories (8B/8C) to be dropped since TM focus is businesses and institutions (card dropped); edge tables built in cdi_tm via `pkg_edge_build.ipynb`, one-month trial first, then backfill from 2024-01
- [stated] Personal HDFS space for outputs: hdfs://nameservice1/user/pk36814/ (no space quota on it or any parent; cluster is shared and ~83% full); can also create Hive tables in the team's shared database directory
- [stated] Has write access to Hive database `bdahd01p_dlcdi1_cdi_tm` (cdi_tm; location /bdpp/bda/01/str/pub/dlgcdi01pii/bdahd01p_dlcdi1_cdi_tm, 9 TB space quota); no write access to dsihd01p_dsi (read-only), so output tables go in cdi_tm, not dsi
