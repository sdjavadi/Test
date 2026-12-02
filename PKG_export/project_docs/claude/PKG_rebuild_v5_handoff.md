# PKG rebuild pass — handoff (2026-11-17)

Spec: Claude Doc "PKG Rebuild Spec — Reference Data, Metrics and Periodicity v1.3". All six decisions taken as recommended.
Four notebooks, built from Saeed's latest uploads and tested end to end on synthetic data (local Spark 3.3).

## Table names (2026-11-17)
Every table of this pass ends in `_v5` (`PASS_SUFFIX`), so the tables the apps read stay untouched until the apps move:
`pkg_cpty_dim_v5`, `pkg_cpty_entity_map_v5` (replaces `pkg_cpty_entity_map_v2`), `pkg_fi_routing_v5`, `pkg_fi_name_map_v5`,
`pkg_cust_dim_v5`, `pkg_cpty_replacement_v5`; `pkg_cpty_entity_dim_v5`, `pkg_cpty_metrics_monthly_v5`,
`pkg_cpty_metrics_dictionary_v5`; customer metrics `_v5` tables + view; `pkg_cust_reg_{stream,month,total,calib,dictionary}_v5`.
Old tables to drop once Prospect Finder, TPPP finder and the Data Center app read the `_v5` ones: `pkg_cpty_dim`,
`pkg_cpty_entity_map_v2`, `pkg_fi_routing`, `pkg_fi_name_map`, `pkg_cust_dim`, `pkg_cpty_entity_dim`,
`pkg_cpty_metrics_monthly`, `pkg_cpty_metrics_dictionary`, `pkg_cust_reg_*` (v1.1) and their state folders.

## Run order
1. `pkg_reference_data.ipynb` (v2) — map, flags, replacement map. Review §3 (new `business_pair` merges), §4b (rotators, name groups), §5b (largest replacements; hand-check ~200).
2. `pkg_cpty_metrics.ipynb` (v1.4) — full rebuild (map changed).
3. `pkg_customer_metrics_v5.ipynb` — new `_v5` tables; v4 left untouched. First run with `MAX_MONTHS_PER_RUN = 1` and read `pair_rows_removed` in the run table (decision 5: count before keeping the TM + organisation filter).
4. `pkg_cust_periodicity.ipynb` (v1.4, lighter) — full rebuild of `pkg_cust_reg_*` (new signature).
5. Then `pkg_rail_recon` §12 (coverage table).
6. `pkg_geo_metrics.ipynb` (F2, v1.2) and `pkg_geo_validation.ipynb` — see below.

## Reference data v2
- `business_pair` rule: a key not distinctive by its words, first two words in ≤ `BRAND_PAIR_DF_MAX` (50) distinct keys, ≥ 20 ids at ≥ 3 banks → merges across banks. `ALWAYS_MERGE_KEYS` hand list matches keys that start with a listed name.
- `name_group` (map and `pkg_cust_dim`) from `NAME_GROUPS`: PNC own (`\bPNC\b|^PNCINT`), processors and servicers (rail-recon §9 list + Paycor, Gusto, TriNet, …), other named large accounts. `is_pnc_own` on `pkg_cust_dim`.
- `is_rotator` (map, entity level, `N:` entities only): measured **per customer relationship** — a customer month is split when the customer sees the entity through 2+ banks with top bank < 90%; an entity month is split when split customers carry ≥ 50% of its dollars; rotator = ≥ 3 split months of its last 6. Changed from the spec's entity-level wording because a brand with many ids at many banks (each customer always on one) would otherwise be flagged.
- `pkg_cpty_replacement`: TM customers, outside counterparties, both directions. Stop = steady (≥ 4 of 6) then silent 2 months; start = new in 12 months (from month 6 of history), within ±1 month of the month after the stop; level (mean of first 2 months) within 5% of the old median of last 3; link = shared distinctive word (≥ 4 letters, not generic, not a first name; `last_name` when both are people) or same canonical bank; busy months (new counterparties ≥ 3 and > customer p90) need a business-name or bank link; one-to-one by mutual best score.
- §5b can be rerun alone in a new kernel (Settings, Setup, §0, §5b, §6): first names are saved at `_pkg_reference_first_names_v5`, canonical banks read from the published tables.

**Replacement review (2026-11-17, cluster run):** 19.6M steady stops at TM customers, 222M candidate pairs (~11 per stop).
Hand check of 15 random pairs per link: same_name 15/15, last_name 13/15 (2 same family), name 13/15 (misses linked on
BANK, VISB → word counts now over all distinct names, `REPL_WORD_DF_MAX` = 1000), bank ~6/14 (chance at a big bank).
Bank links stay in `pkg_cpty_replacement_v5` for review but do not count.

**Second review (2026-11-18, rerun after the word-count fix):** 419,579 replacements (bank 225K, same_name 140K, name 50K,
last_name 5K). Sample: name 15/15, same_name 15/15, last_name 8 same person + 6 same family + 1 wrong (linked on INDV),
bank ~5 right / 4 chance / 6 unreadable (blank names). Largest bank links are mostly right (Ceridian → Dayforce 3.5B,
Penney Opco → Catalyst Brands, GM GMC → GM LLC, Wells Fargo Bank → Wells Fargo Bank NA) but not all (Fox Sports →
Universal City Studios, Northern Trust → Great West Casualty, TAFS → C M Life).
Fixes: `REPL_BLOCK_WORDS` (INDV, JOINT, TTEE, FBO, …) never link; new link `first_word` = a bank link whose names open
with the same word, one the start of the other, common words allowed (Clover, Wynn's, Wells Fargo, NCHFA). `REPL_LINKS`
in customer metrics and periodicity = same_name, name, first_word, last_name. Final run 419,463 replacements; Saeed
accepted the remaining false positives (2026-11-18). Corporate renames with different names (Ceridian → Dayforce) still
need a hand list if wanted.

## Counterparty metrics v1.4
`is_rotator` and `name_group` on `pkg_cpty_entity_dim` and every monthly row. §2 split into four saved steps.
Finished 2026-11-18 (33 months, "acc" profile).

## Customer metrics v5
- Table `pkg_cust_metrics_monthly_v5`: keys `mdm_id`, `customer_pwr_id`, `month` + stored metrics. View `pkg_cust_metrics_monthly_v5_view` adds identity (incl. `is_pnc_own`, `name_group`) and the ratios (`avg_ticket`, `ext_share`, `net_flow_*`, `passthrough_ratio`). §5 prints an Impala `CREATE VIEW` in case Impala cannot read the Spark view.
- Dropped `n_hub_t1_*`, `hub_t1_share_*`.
- Net of replacements: `new/retained/lost_cpty_ext_*`, `retention_*`, `new_amt_share_*`, `lost_amt_share_*`, `rec_broken*`. New `cpty_replaced_{dir}` (replacements starting this month).
- Rotator-only banks left out of `lost_fi`, `fi_rec_broken` (+ moved / net / share), and rotators out of `cpty_bank_moved`; new `n_fi_rotator_only_{dir}`; `n_fi`, `n_fi_ach` unchanged.
- New `amt_pnc_own_{dir}`, `amt_processor_{dir}` (ext by map name group, int by customer name group).
- Pair table v5: TM customers and organisations only; `o_biz` dropped; `o_replaced`, `o_rotator`, `o_group` added. Full pair set reconciled to the edges before the filter. Customer × bank table gets `rotator_only`.
- Decision 5 (2026-11-18): filter kept — it removes ~45–51% of pair rows but only 3.4–4.4% of pair dollars.
- Finished 2026-11-19, 33 months reconciled. v4 vs v5 on 2026-09: breadth and bank counts ~identical; `cpty_bank_moved` down ~1/3 (rotator rule).
- Pinned: processors that alternate banks month to month (PayPal, Stripe, ADP Tax, GoodLeap) are not caught by the within-month rotator flag; 0.7–3% of lost / broken banks.

## Periodicity v1.3
v1.2 notebook was not in the upload; its five changes were rebuilt from the handoff notes on the v1.1 upload:
typical vs expected (`exp_adj`, `fc1_exp`, `fc3_exp`; predictor chosen on uncorrected error), forecast multipliers instead of stop rates (`p_continue` dropped; `fc_mult1/3`), daily skipped < 50% of expected business days, `amt_low/high` on the month's median payment ± 10%, customer intervals by edge-share bucket (`edge_share`, `edge_share_next`).
v1.3: burst grouping (≤ 3 days, chained; daily judged on raw days), `cadence_class` scheduled / rhythm-like (no timing events; calibrated apart as `monthly-like` etc.), steady tier (`steady`, `steady_level`, `steady_state`; month/total `n_steady*`, `amt_steady`, `coverage_all`), replacement continuation (`replaced_from`), stream and month tables TM + organisations only, irregular streams silent 175 days pruned from the state, `raw_id` dropped. Reconciles to the edges (pair table is no longer complete).

**v1.4 (lighter, 2026-11-21):** v1.3 ran ~90 min a month on the "acc" profile, so its run was stopped. Streams (payment
days, state, features, events, forecasts) are now built only for TM customers and organisations (`STREAMS_TM_ORG_ONLY`);
everyone else gets a total row with dollars, transactions and active counterparties only (`measured = false`, other
columns NULL; only in months with payments). Calibration lighter: `CALIB_MONTHS` 12 → 6, `CALIB_PCT` 20 → 10.
Payer-wide stops count TM customers and organisations only. Local check (5 months, 60 customers switched to non-TM
individuals): stream, month and measured total rows identical to v1.3 (max relative difference 2e-16); every month still
reconciles to the edges. Expected about half the stream step on the cluster (estimate). New signature: rebuilds from 2024-01.
v1.4.2: fresh Spark session after every month (`NEW_SESSION_EACH_MONTH`), lower UI retention.

## Geo metrics F2 (`pkg_geo_metrics.ipynb`, full run 2026-11-26; v1.2 the final geo change)
Design: Claude Doc "PKG Geo Metrics (F2) — Design for approval" (approved 2026-11-25; "As built" section added). Tables
(not `_v5`-suffixed, new): `pkg_cust_geo` (customer, current state: address, quality, move, kernel, locating class,
inferred location `inf_*`, cell), `pkg_cust_geo_monthly` (TM customers + organisations × month, 24 Block F columns ×2
incl. `_xh` without hubs), `pkg_cpty_geo` (outside entity: point, cell, r50 / r90, p within 50 / 250 km, evidence class).
QA CSVs in `../metrics/geo/`.
- **Address status rule changed in v1.0.1** (v1.0 cut at 5 parties per coordinate removed 31% of TM organisations — houses
  and office suites). Now: ≥ `PLACEHOLDER_MIN` (100) parties on one coordinate = placeholder unless a single post office
  (PO box geocode, one ZIP5); ≥ 5 with several ZIP5 = centroid fallback (placeholder); 5–99 one ZIP5 = `shared_building`
  (usable); APO / DPO states = foreign; PO boxes not used as self-scoring truth. Real placeholders found: 300 and 249
  Fifth Ave (PNC towers), 655 Business Center Dr Ste 250 Horsham (23K TM orgs), registered agents in Wilmington, DPO/APO.
- Result: 93.2% of customers usable (was 80.5%); TM orgs usable ≈ 2.0M (was 1.44M); placeholders ≈ 152K.
- Customer self-scoring (window 2025-11 → 2026-10): beats the footprint prior (median 205 vs 669 km); representative pins
  median 52.6 km; held-out r90 coverage 90.8% (r50 52.2%); `shared_building` scores like `ok`; gate 180 km at 70% hit@50
  (30% of targets); tightest-first k = 1 already 13.8 km on the ≥ 20-neighbour cohort.
- Monthly block: all 34 months (2024-01 → 2026-10) in place with one signature, all reconciled, ≈ 4 min a month.
  Row count steps up ~90K in 2026-06 (same period as the pinned 2026 payment-table break).
- **Validation (`pkg_geo_validation.ipynb` v1.1, 2026-11-26):** located share rises with PNC neighbours (1: 3.8%,
  2–4: 21%, 5–19: 59%, 20–99: 87%, 100+: 99%); 53% of business dollars and 68% of `no_name` dollars sit on located
  entities. Outside test (229K entities name-matched to PNC organisation customers, matched customer left out): the
  customer calibration was ~30 points too confident for outside entities (PIN 58% within 50 km vs 90% promised, ~25% of
  errors over 500 km) even for the cleanest pairs (customer traded with the entity; identical full name). Strict
  leave-one-out (all cloud points within 1 km removed) barely moved customer coverage (PIN r50 50 → 45%), so the customer
  calibration is sound; the gap is selection — entities banking outside PNC sit further from PNC's footprint than their
  PNC neighbours suggest.
- **v1.2 (run 2026-11-26):** `pkg_cpty_geo` radii, probabilities and `evidence_class` come from outside entities
  (name-matched, identical full name or traded with the customer; leave-one-out), binned by PNC-neighbour count
  (1 / 2–4 / 5+) × predicted width, fitted on one hash half and checked on the other (`radius_calibration_outside.csv`,
  `outside_calibration_check.csv`). `evidence_class_customer_cal` keeps the old class; `calibration` names the source.
  `pkg_cust_geo` `inf_*` keeps the customer calibration. Monthly signature unchanged (`MONTHLY_VERSION`), no rebuild.
  Saeed: this is the last geo change.
  - Calibration set 70,024 entities (7,420 traded with their matched customer); fit on 35,016, checked on 35,008.
  - Held-out check: METRO (5,023) inside r50 50.9%, inside r90 89.8%, within 50 km 50.5% vs predicted 51.6%, median
    47.8 km; REGION (8,919) 50.2% / 91.0%, 10.6% vs 10.4%, median 232.7 km; NONE (21,066) 52.9% / 91.7%, 0.4% vs 0.5%,
    median 786.2 km. All on target.
  - No outside-entity bin reaches r50 ≤ 25 km, so **no outside entity is PIN**: metro level is the best the network gives
    for entities banking elsewhere. Classes (new vs customer calibration): METRO 11.57M (6.49M), REGION 19.72M (20.33M),
    NONE 79.34M (79.33M), NO_EVIDENCE 24.42M, PIN 0 (4.48M).
  - Downstream rule: METRO = located; read `p_within_50km` as the real probability; never use the point finer than a
    metro area.
- Open: fair-lending view before any geography-routed use.

## Caveats to keep in mind
- **Look-ahead in replacement netting:** a replacement is qualified with the old counterparty's 2 silent months and the new one's first 2 months, so the net churn columns of month m can use month m+1 information. For the next-state model, lag them or use `cpty_replaced` with care.
- Burst streams keep at most `REG_MAX_DAYS` (26) payment days of history, about 5–8 events for invoice-batch payers.
- Pair table v5 lacks non-TM individuals, so periodicity cannot mark their own-name side; from v1.4 they have no streams at all (totals only).
- Local test speed is no guide to the cluster.
- YARN ACC limits (executor 4g + 1g, driver 4g, app master 4g + 1g, 512 executors): every notebook defaults to `RESOURCE_PROFILE = "acc"`; "standard" (8g + 3g, 2 cores) only nights / weekends.
