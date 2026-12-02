# PKG attrition v13 · model 5 — design notes (2026-10-22)

Notebook `pkg_attrition_v13_m5_model.ipynb`, built from model 4 (v3 metrics). Outputs in `../metrics/attrition/v13/m5`, prefix `m5_`, bundle `m5_results.pkl`, report `PKG_Attrition_v13_m5_report.html`. No table is written.

## What is new vs model 4
- **Inputs switched to v3**: `pkg_cust_metrics_monthly_v3` / `_dictionary_v3`; `pay_silent` = no activity (`_act` = 0), not "no row".
- **§3b network features** (families shown as `network · …`), each with level + change vs months −6…−4 (processors and NAICS also vs last 3 months):
  - counterparty health: dollar-weighted metrics of external counterparties from `pkg_cpty_metrics_monthly` (eligible entities; side facing the client);
  - PNC counterparties: their v3 metrics, their deposit balance change / vs normal, and the share of the client's last-6-month dollars with PNC counterparties whose money has left (counted only once the exit is confirmed: `ab_t + KNOWN_LAG ≤ t`);
  - processors: dollars and share with money-movement processors, payroll, card networks, brokerages/TreasuryDirect, banks — by name (regex on `ent_name`) outside PNC, by NAICS prefix (522320/522390, 541214, 523, 5221) inside;
  - NAICS mix: shares of dollars to PNC customers in the top NAICS groups at 2/3/4/6 digits (chosen on labelled months), NAICS-4 entropy, share to NAICS-4 groups new in 6 months;
  - `pkg_attr_cpty_features_monthly` columns when the table exists.
  - Family flows (same power id or master power id) excluded.
  - Monthly results cached under `<cdi_tm location>/_tmp_pkg_attr_m5_cache/{base,nxa,intp}/month=…` with a signature (settings, KEY, client set, customer-dim fingerprint) and per-month input fingerprints; reruns reuse them.
- **Ablation**: a second tree on model 4's features only, same folds/rows/tuning/calibration (`tree_base`, `p_gbm_base`); near-duplicates resolved in favour of model 4's features.
- **2026 forward check**: folds continue past `LAST_LABEL_T`; each month's models train on origins ≤ min(T − 6, LAST_LABEL_T); evaluated on exits observed through `END_T − 2`, compared with test months cut to the same follow-up (§8b).
- **Destination bank (§10b)** from `pkg_cust_fi_month` (out, non-PNC): evidence order own-name account rise › money-movement processor / brokerage rise (bank not visible) › payments-to-bank rise; threshold 10% of normal over exit month and 3 before vs months −9…−4. Ranking model (small GBM) over the client's last-12-month banks + 15 largest competitors, trained on exits ≤ TEST_FIRST, tested on later exits at leads 1 and 3 vs baselines (current top bank, top own-name bank, most common destination).
- **Current list** (last scored month, top K) with power ids, reasons, play and likely destination banks: `m5_10b_current_list_FULL_IDS.csv`.
- Report shows power ids (`SHOW_PWR_IDS`); group name DSI.

## Pre-registered predictions
P1 full AUC ≥ base + 0.005 · P2 dollars ≥ 1.03 × base · P3 network feature in top 25 · P4 processor/NAICS alone AUC ≥ 0.55 · P5 2026 precision within ±30% of matched test · P6 destination top-1 ≥ 50% at lead 1 · P7 model ≥ current top bank + 5 pts at lead 3 · P8 ≥ 40% of departing balance has an identified destination.

## Known limits
- NAICS only for PNC counterparties; processors outside PNC by name only (lower bound).
- A "payments" destination can still be a processor's own bank when the processor is not in the name list.
- First run reads the pair table once per month (cache build); later runs reuse the cache.
