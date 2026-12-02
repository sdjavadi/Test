---
name: pkg-open-problems
description: Open problems pinned for PKG productionization — customer metrics v3, bank canonicalization, counterparty map/metrics, edges, governance
sources: [chat]
aliases: [open problems, open items, pinned items, productionization backlog, tech debt]
---

Saeed's backlog of pinned edge cases to revisit when PKG is productionized (prototyping rule: pin, don't chase).

## Customer metrics v3 ([[pkg-customer-metrics]], built 2026-10-19, all 32 months reconciled)
- [stated] Rotator flag (proposed, not built): entities using ≥ 2 banks with top_fi_share < 0.9 in ≥ 3 of trailing 6 months (PayPal, Stripe, Affirm, EarnIn); exclude rotator-only banks from lost_fi / fi_rec_broken and from cpty_bank_moved, keep n_fi / n_fi_ach unchanged, add n_fi_rotator_only and a via_rotator flag in pkg_cust_fi_month; measure share of lost banks at rotator banks first (rebuild only if ≳ 10%)
- [stated] Bank-move logic uses each relationship's main bank only: a lost secondary bank of a multi-bank counterparty is counted as customer-side
- [stated] 2026-08 QA: "main bank changed" table is dominated by processors rotating between their own banks (PayPal ~45K customers each way, symmetric pairs), so cpty_bank_moved mostly measures routing, not moves; counterparty-driven share of lost banks only 0.9% in / 2.2% out
- [stated] ent_l2 merges identical business names across banks, so two unrelated same-name businesses can look like one counterparty moving banks
- [stated] People are not merged at ent_l2 (stay ent_l1 ≈ one account), so an individual changing banks shows as lost + new counterparty
- [stated] ext_business_share redefined by typer v2 (v2 mean 0.15 → v3 0.83, correlation −0.04): retrain any attrition/fraud feature using it; spot-check customers
- [stated] hub_t1 (P99) barely discriminates (median hub_t1_share_out = 1.0 for TM customers); use hub_t2 / hub_t3
- [stated] KEEP_STATES = 2: rebuilding any month except the last needs a full rebuild from 2024-01; a rebuilt edge or counterparty-metrics month makes every later customer month stale
- [stated] assemble step ~2.4 min/month is mostly Spark plan building (400+ withColumn); could be batched
- [stated] After attrition and fraud read the _v3 tables, drop v2 pkg_cust_pair_month and pkg_cust_metrics_monthly (~415 GB on HDFS)

## Bank canonicalization (pkg_fi_canonical)
- [stated] "VACP TREAS 310" switches FI name between US Department of Veterans Affairs and US Department of the Treasury (~10K customers): resolved 2026-10-29 — included as a fix in pkg_reference_data (Veterans Affairs bank name maps to Treasury)
- [stated] Map v2 duplicate cpty_ids and HARLEYDAVIDSON / HARLEY DAVIDSON split: resolved 2026-10-29 in pkg_reference_data (one row per id enforced; space-insensitive name keys)

## Counterparty map / metrics ([[pkg-counterparty-metrics]])
- [stated] Source of duplicate cpty_ids in map v2 not traced (map v1 or cpty_dim); consumers reduce to lowest ent_l2
- [stated] Fannie Mae split into a business and a bank entity (typer name_is_fi); PNC's own entities to exclude from prospect lists
- [stated] hub_med15 uninformative (median eligible degree 1): drop or replace
- [stated] Brands named after people don't merge across banks (found 2026-10-21 in the Prospect Finder app): HARLEY-DAVIDSON is typed business but split into one F: entity per bank (Wells Fargo, BNY Mellon, BMO, Northern Trust, JPMorgan, BofA) — cross-bank N: merge needs a distinctive word (≥ 4 letters, ≤ DF_MAX = 300 distinct keys, not a first name/common word) or ≥ 20 ids per FI (CONC_MIN); HARLEY is a learned first name and DAVIDSON a common surname, so the key fell to within-FI business_name_fi; also HARLEYDAVIDSON (no space) is a separate N: entity because its key differs
- [stated] Candidate map fixes, narrowest first: (1) space-insensitive keys (HARLEYDAVIDSON = HARLEY DAVIDSON); (2) distinctive word pairs — merge across FIs when the exact two-word pair is rare even if each word is common (HARLEY DAVIDSON, JOHN DEERE, MORGAN STANLEY, JOHNSON CONTROLS; FIRST BAPTIST / HOLIDAY INN stay apart); (3) hand-kept always-merge list. Any map change forces rebuilding every downstream metrics table; app-side interim option: "same company at other banks" on the counterparty page via space-insensitive key match
- [stated] To verify on real data: map rows for '%HARLEY%DAVIDSON%' / '%HARLEYDAVIDSON%' grouped by ent_l2, rule, name_key; and count of distinct name_key containing the word DAVIDSON (> 300 expected)

## 2026-08 regular-stop spike (pkg_stop_spike_check) — resolved 2026-11-07
- [stated] Aug 2026 monthly stop rate 6.9% vs ~1.7% usual, not seasonal; spike_v1 read it as payer identity change, but the receiver cut (§5h–§5m) showed it is real: one TM client, United Consumer Financial Service, holds 85% of the extra stops — its monthly payers fell from ~55K to 4.3K (Aug) and ~1K (Sep–Oct), incoming USD ~19.4M → ~5M/month; same id format before and after, named people at their own banks paying USD 10–25. No data problem, no rebuild needed for it; the "replaced" test was fooled by a collector with many same-amount payers
- [stated] Real but small payer identity changes remain (IAM-NPF State Street → Truist, Ohio National → Augustar, Indiana State Carpenters), < 1% of the excess
- [stated] To-do for the next from-scratch rebuild: (1) link a stopped counterparty to its replacement (same customer, same cadence, amount ±5%, starts within weeks, related name or same bank), judged against each receiver's usual flow of new payers so collectors don't fool it; (2) let the entity map merge the same business across banks (F: ids are within one bank, so a payer moving bank becomes a new entity); (3) then rebuild counterparty metrics and customer metrics from 2024-01

## Edges and source data ([[pkg-edge-tables]])
- [stated] 2026-07 / 2026-08 dollar jump ($3.39T / $2.90T vs ~$1.6–1.9T, e.g. "Instl Red Same Day Wire" at BNY Mellon $187B to one customer): decide new feed vs real; §1c pre-flight of the v3 notebook shows it
- [stated] Non-USD amounts are not converted; returns/reversals treated as not occurring; no business-day calendar; no source drift checks

## Storage and cluster ([[cdi-tm-storage]])
- [stated] asked to remember: cdi_tm 9.9 TB quota (size × copies) filled on 2026-11-10 and stopped periodicity v1.1 at 2025-09; clean-up + 2 copies per file decided; periodicity stream state (~37 GB per kept month before copies) is the next thing to shrink if space or speed is short (prune long-silent irregular streams, derive the business-day index, drop raw_id from the state); two YARN kills that afternoon remain unexplained

## Governance (preconditions)
- [stated] Permissible-use compliance review before any prospecting use (Prospect Radar, TPPP prospects); fair-lending view on any geography-routed queue
- [stated] Fraud module pinned items live in the project doc claude/PKG_suspicious_activity_module.md

## Deposit flow reconciliation (pkg_deposit_flow_recon, run 2026-11-14) — raise these when Saeed next updates metrics, rearranges tables or slims notebooks
- [stated] asked to remember: these open questions, and to be reminded of them whenever he updates metrics, rearranges tables or makes a slimmer version of the notebooks; not to be chased now (no payments data-quality rabbit hole)
- [stated] asked to remember: what neo4j_payments leaves out — against the TM channel view `clhhd01p_clh.cdm_tm_cor_trans_agg_v` (same customers and months, 2024-01..2026-08) PKG has ~80% of ACH in and out (exactly 80.0% both ways, looks structural), 101.5% of wire in, 88.7% of wire out, 40–54% of RTP, 80% of check deposits and ~50% of checks paid; the missing rail dollars (~7.9T: 2.6T in, 5.3T out) about match the 8.9T unexplained balance movement and its 38/62 in/out split. Candidates: ACH debits, checks paid / controlled disbursement, some RTP platforms, on-us transfers. Caveat: PKG side was estimated as share_{rail}_{dir} × amt_all_{dir}; confirm the shares are dollar shares
- [stated] asked to remember: cash (logistics, smart safe), merchant services and bank fees are small (~0.3T over 32 months vs 8.9T unexplained) and leave the explained share unchanged (27.9%); bank_fee_debit_amt is stored as negative numbers (recon §4b sign is wrong, ~0.3B)
- [stated] asked to remember: debit card — the recon card step found no card rows in 2026-07/08; card (8B/8C) is excluded from the edges by design, so check which source that step read before concluding card is missing
- [stated] asked to remember: 2026 break in the payment table — deposit customer-months +10% in 2026-01, payment inflow ~2.18T in 2026-07 vs ~0.9T before, unexplained dollar share 13% → 21% in 2026-06..08 (same issue as the 2026-07/08 dollar jump above)
- [stated] asked to remember: MCA accounts are not in codhd01p_tm.deposit_master (per Naren), so payments into or out of MCA accounts look like unexplained flow; is there a way to flag MCA accounts?
- [stated] asked to remember: deposit_master `edw_tda_load_dt` is a string load date and `prev_bus_day_dt` exists — balances may belong to the previous business day; daily check (2% sample, 2026-08) had 42% unexplained at 1 day vs 32% at 3 days, but only 4.4% of days moved with no payment within a day (amounts partly missing, rarely whole events)
- [stated] asked to remember: population gaps from the recon — 43,874 deposit power ids not in pkg_cust_dim; 20.4% of power ids have deposits but no payments; 32.9% are in the TM table only (no deposits, payments or products) — who they are is still open

## Checks and cash — pinned 2026-11-17 (Saeed will ask for the data later)
- [stated] Decided not to bring check data into the payment network until both ends of a check are available; pinned, not to be built now (findings in project doc claude/PKG_check_coverage_findings.md)
- [stated] To ask for later: source of PKG's paid-check payee names and the bank of first deposit for in-clearing checks (missing paid checks ~22.5B/month have no payee), and a lockbox source with remitter detail (~18B/month of deposits not in check_master)
- [stated] Cash to come in as part of the TM metrics (pkg_tm_cust_month), not as payment edges
- [stated] Doesn't expect better check data soon because the OCR project is still under way (2026-11-17)

## Rebuild pass (approved 2026-11-17)
- [stated] Approved going ahead with the one-pass rebuild in the doc "PKG Rebuild Spec — Reference Data, Metrics and Periodicity v1.3" (reference data fixes + flags + stopped-payer replacement map → cpty metrics → customer metrics v5 slim → periodicity v1.3), without further review; notebooks to be edited from the current versions he attaches
- [stated] Decided the rebuild pass must not overwrite tables the apps read (Prospect Finder, Data Center Network Explorer): it writes new `_v5` tables, and the old ones are removed once the whole process is finished (2026-11-17)
- [stated] Approved 2026-11-29, for the next full rebuild: move consensus replacement (now in network publish §4 → pkg_net_replacement_consensus) into reference data, so pkg_cpty_replacement_v5 holds both name-match and consensus replacements and counterparty metrics, customer metrics, periodicity and F3 use it in one pass; its same-bank check reads the bank lookups (fi_routing / cpty dim) instead of counterparty-metrics fi_dom
- [stated] asked to remember (2026-11-28): when the apps' source tables are switched to `_v5`, remove the previous versions — including the v1.1 periodicity tables `pkg_cust_reg_*` (no suffix) and their `_state_` / `_work_` folders
