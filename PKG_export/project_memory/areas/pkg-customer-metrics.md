---
name: pkg-customer-metrics
description: PKG customer metrics v2 and v3 in cdi_tm (pkg_cust_dim, pair_month, metrics_monthly, cust_fi_month, dictionary): process, columns, churn state, results, attrition switch, next steps
sources: [chat, cowork]
aliases: [customer metrics, pkg_cust_metrics_monthly, pkg_cust_dim, pkg_customer_metrics_v2, cust metrics, metrics v2, metrics v3, pkg_customer_metrics_v3, pkg_cust_metrics_monthly_v3, pkg_cust_fi_month]
---

## v3 (built 2026-10-19, current version)
- [stated] Notebook `repos/pkg/code/pkg_customer_metrics_v3.ipynb`; writes new tables next to v2 (v2 untouched): `pkg_cust_metrics_monthly_v3` (~2.1 GB/month, 67 GB), `pkg_cust_pair_month_v3` (~2.7 GB/month, 87 GB), `pkg_cust_fi_month` (TM customer × direction × canonical bank, ~0.18 GB/month), `pkg_cust_metrics_dictionary_v3` (covers all three tables: definition, type, empty-value rule, since, v3_change); churn state at `pkg_cust_churn_state_v3`, 2 months kept (~11 GB each)
- [stated] All 32 months (2024-01 → 2026-08) built and reconciled exactly; ~10.7 min/month; map_miss_ids and cpm_miss_cpty 0 every month; ~8.1–8.5M customers, ~1.14–1.30M TM per month
- [stated] Changes vs v2: external counterparties at ent_l2 of pkg_cpty_entity_map_v2 (= ent_id of pkg_cpty_metrics_monthly; ent_l2 merges business names across banks, people stay ent_l1); map reduced to lowest ent_l2 per id; canonical bank per counterparty id per month (pkg_cpty_month largest amount → pkg_fi_routing / pkg_fi_name_map), bank metrics counted at id level; typer v2 name classes for business/person shares; fully dark customers keep a row while a standing relationship or bank is broken
- [stated] New columns: top_fi, pnc_fi_share (PNC as holding bank), selfpay_top_fi, ext_person_share; bank moves cpty_bank_moved, lost_fi_cpty_moved, fi_rec_broken_cpty_moved (sticky until the bank is active again), fi_rec_broken_net (attrition-facing), fi_rec_broken_net_share; hub exposure n_hub_t{1,2,3}, hub_t{1,2,3}_share (hub_tier ≥ k); cpty links n_cpty_elig, elig_share; pair table adds n_fi, o_class, o_fi = largest-dollar canonical bank
- [stated] Counterparty-driven bank change = ≥ 50% (MOVE_SHARE) of the customer's last dollars at a lost/broken bank now flow with the same counterparties at other banks
- [stated] Resume design: month done only with marker carrying config + static-input signature, monthly-input fingerprint and previous month's build id; steps saved to disk; staged → reconciled → moved into place; REBUILD_FROM refuses when the previous state is pruned; pkg_cust_dim reused (BUILD_CUST_DIM = False)
- [stated] v2 vs v3 (2026-08, 1.30M TM customers): n_fi_ach_out changed > 10% for 0.08% (corr 1.000), other bank columns < 3%, external breadth/churn 5–8%, new/lost_cpty_ext_out lower (less false churn); ext_business_share redefined (mean 0.15 → 0.83, corr −0.04)
- [stated] Counterparty-driven share of lost banks 0.9% in / 2.2% out (2026-08); "main bank changed" list dominated by processors rotating among their own banks (PayPal, Affirm, Stripe, EarnIn); open items in [[pkg-open-problems]]
- [stated] Attrition switched to v3 (2026-10-19): pkg_attrition_v13_m4_model.ipynb rerun with MET_TABLE / DICT_TABLE = _v3 tables, OUT_DIR `../metrics/attrition/v13/m4_v3`, and pay_silent redefined as no activity (`_act` = 0) instead of no metrics row; Streamlit app stays on v2 until the model is retrained on v3 features

## v2 (superseded by v3; tables kept until attrition/fraud move to v3)

## Location and status
- [stated] Notebook `repos/pkg/code/pkg_customer_metrics_v2.ipynb` (replaces v1 `pkg_customer_metrics.ipynb`); inputs: [[pkg-edge-tables]] (edge_monthly, edge_daily, cpty_dim, cpty_entity_map) and `dsihd01p_dsi.neo4j_customer`; output database `bdahd01p_dlcdi1_cdi_tm` (external parquet, prefix `pkg_`, partitioned by `month` 'YYYY-MM'); per-month log `pkg_cust_metrics_runlog.csv`
- [stated] Built 2026-09-28 with v2 for 2024-01 → 2026-06, every month reconciled exactly; 2026-07/08 were built by v1 and must be rebuilt: the updated v2 notebook treats a month as done only if its files carry every dictionary column, rebuilds older-version months, then re-registers pkg_cust_pair_month and pkg_cust_metrics_monthly (drop + re-create table definition, re-attach every month), so Impala needs INVALIDATE METADATA, not just REFRESH; rerun with BUILD_CUST_DIM = False was pending when the chat closed
- [stated] Cost: ~6.5–7 min/month; pkg_cust_pair_month ~2.6 GB/month (84 GB for 32 months), pkg_cust_metrics_monthly ~1.7 GB/month (54 GB); churn working state ~11 GB/month, only the latest 2 months kept, at `<db location>/pkg_cust_churn_state/kind={cpty|fi}/month=YYYY-MM` (not a Hive table)
- [stated] Scale: ~8.8–9.1M customers and ~1.23–1.30M TM customers per month (2026-04..06)
- [stated] Setup cell carries two compat shims: NumPy aliases (object0, bool8, int0, uint0, bool) and pandas `DataFrame.iteritems = DataFrame.items` (PySpark 3.3 createDataFrame calls iteritems, removed in pandas 2.0)

## pkg_cust_dim (one row per mdm_id)
- [stated] Columns: mdm_id, customer_pwr_id, master_pwr_id, customer_name, party_type, naics_cd, naics_desc, naics2, naics_status (valid / placeholder / missing), is_tm, pwr_shared, family_size, customer_start_dt, load_dt, n_load_versions, in_neo4j_customer, first_edge_month, last_edge_month
- [stated] Rules: latest load_dt per mdm_id (tie → row with a customer_pwr_id); is_tm = has customer_pwr_id; master_pwr_id = ultimate parent; family_size = customers per master_pwr_id; pwr_shared = customer_pwr_id held by 2+ mdm_ids; every mdm_id seen as a customer in the edges is added even if missing from neo4j_customer (in_neo4j_customer = false); attributes are current-state, applied to all months
- [stated] Results: 23.8M mdm_ids, 3.02M TM, 2.59M master_pwr_ids, latest load_dt 2026-06-12, 99.9% of mdm_ids have several load_dt versions; 12.19M mdm_ids appear in the edges and all are in neo4j_customer (0 edge-only); 6,262 power ids shared by 2+ mdm_ids (12,596 rows flagged pwr_shared), 6,295 mdm_ids had 2+ power ids over history
- [stated] NAICS by TM/party: non-TM O missing 28.6K, non-TM P missing 20.8M, TM O valid 1.85M, TM O placeholder 313K, TM P valid 137K, TM P placeholder 715K; TM families: 83% of TM customers are their own master, family size p50/p90/p99 = 1/3/60, max 5,127

## pkg_cust_pair_month (customer × direction × scope × counterparty, per month)
- [stated] Columns: cust, dir (in/out), scope (int / ext / self), other (ent_l1 for external, mdm_id for internal), amount, n_txn, o_fi, o_biz, o_self, o_is_tm, o_party_type, o_naics2

## pkg_cust_metrics_monthly (one row per customer per month)
- [stated] Identity columns first: mdm_id, customer_pwr_id, master_pwr_id, customer_name, party_type, naics_cd, naics_desc, naics2, naics_status, is_tm, pwr_shared, family_size, customer_start_dt, in_neo4j_customer; then ~120 metrics; every column defined in `pkg_cust_metrics_dictionary` (column, family, scope, direction, definition)
- [stated] Naming `{metric}_{scope}_{dir}`: scope int (other PNC customers) / ext (external counterparties) / self (same mdm_id both sides) / all (int + ext, self excluded); dir in = received, out = paid
- [stated] Flow: amt_/ntxn_{int,ext,self,all}_{in,out}, avg_ticket_{dir}, active_days_{dir} (from daily edges), ext_share_{dir}, net_flow_all, net_flow_ext, passthrough_ratio (min/max of all in vs out)
- [stated] Breadth / concentration: ncpty_{int,ext,all}_{dir}, top1_share_{dir}, hhi_{dir}
- [stated] Churn (12-month lookback, entity level): new_ / reactivated_ / retained_ / lost_cpty_{int,ext}_{dir}; retention_{dir}, new_amt_share_{dir}, lost_amt_share_{dir}; new = not seen in previous 12 months, reactivated = seen in previous 12 but not last month, retained = last month and now, lost = last month not now; history_months (< 12 during 2024)
- [stated] Recurring (attrition v8 definition): rec_standing_{dir} (present in ≥4 of previous 6 months), rec_broken_{dir}, rec_broken_share_{dir}, rec_broken_amt_share_{dir} (using last monthly amount)
- [stated] Banks (external): n_fi_{dir} (all rails), n_fi_ach_{dir} (ACH only = attrition fin_out_n definition), top_fi_share_{dir}, fi_coverage_{dir}; bank churn new_ / reactivated_ / retained_ / lost_fi_{dir}, fi_retention_{dir}, fi_rec_broken_{dir}, fi_rec_broken_share_{dir}
- [stated] Self-pay to own name at other banks: selfpay_amt_{dir}, selfpay_share_{dir}, selfpay_n_fi_{dir}; match = equal normalized names (upper, alphanumeric, legal suffixes removed) or same first 8 characters for organisations only
- [stated] Composition: ext_business_share_{dir}, int_tm_share_{dir}, int_org_share_{dir}; sector of internal counterparties: n_naics2_{dir}, naics2_top_share_{dir}, naics2_entropy_{dir} (null below 5 counterparties with valid NAICS), same_naics2_share_{dir} (null if own NAICS unknown)
- [stated] Rails: share_{ACH,WIRE,RTP_PRT,RTP_P2P,CHECK,PCARD}_{dir}, n_rails_{dir}
- [stated] Empty values: shares NULL when denominator 0; amounts and counts 0; customers whose counterparties all ended last month still get a row

## Build logic
- [stated] Per month: perspective rows (each monthly edge read from payer side as out and payee side as in) → external ids mapped to ent_l1 via entity map, with bank / business-name / name key from pkg_cpty_dim; internal counterparties get TM flag, party type, NAICS2 from pkg_cust_dim → pairs → churn state update → metrics → exact reconciliation (customer in+out dollars across int+ext+self = edge dollars touching customers; one row per mdm_id)
- [stated] Churn state per (cust, dir, scope, other): 12-bit presence mask (bit0 = last month) + last monthly amount, updated once per month (Spark `bit_count`, `shiftleft`); bank state keyed by (cust, dir, bank); build is sequential from HISTORY_START 2024-01, each month needs the previous month's state; FORCE on an old month fails clearly if that state was pruned
- [stated] Counterparties counted at ent_l1 (full-history sensitivity showed ent_l2 changes breadth/churn ≥10% for < 2.5% of customers)

## Decisions and caveats
- [stated] Debit card stays out: in attrition, amt_out_card had 9.3% client-month coverage, was ineligible as a signal and not in the shipped blocks; unknown whether attrition totals (amt_out, n_out) included card, so do a one-month side-by-side check when swapping this table in as the attrition feature source
- [stated] Not yet built: geo, graph centrality (PageRank, HITS, Louvain …), periodicity/cadence, TPPP features, corporate-family scope (not wanted)

## Next steps (continue in other chats)
- [stated] Attrition: use pkg_cust_metrics_monthly as the payment feature source instead of the raw payment table; join on customer_pwr_id (watch pwr_shared); ld_/md_ transforms stay model-side
- [stated] TPPP look-alikes: Streamlit prototype with Plotly scatter (user-chosen metric axes; TM customers with valid NAICS blue, ~100 registered TPPPs red, hover name / power id / NAICS, click toggles green into a table below, NAICS 2–6 digit filters); suggested additions: precomputed parquet extract of TM customers with 3- or 6-month average metrics (window not yet chosen), Scattergl with point cap keeping all red/green points, log / within-NAICS percentile axis options, offline nearest-TPPP similarity score, verdict column saved as future labels, Streamlit ≥ 1.35 for on_select, access-controlled host
- [stated] Entity map v2 before counterparty metrics: ent_l2_fi, merge evidence, block bare first-name keys (JOHN, DAVID)
- [stated] Frequency family for customer metrics v4 (2026-11-04): aimed at contagion risk — whether a customer's behaviour changes when a regular incoming payment is delayed or stops, and how that differs for daily / weekly / monthly cadences; wants to test how often regular payments keep the same amount and how to handle irregular amounts; regularity analysis (share regular, incoming / outgoing / book-to-book) comes before building the metrics
- [stated] Wants the contagion analysis to draw on general customer metrics + periodicity + network metrics together (2026-11-05)
- [stated] Going with customer metrics v4 = v3 + periodicity family in one monthly table (new _v4 tables next to v3, v3 untouched); network metrics come later as a separate quarterly table joined for the contagion study (2026-11-05)
- [stated] Changed course (2026-11-08): periodicity metrics move to a separate table built by their own notebook; once that is validated, a one-time step drops the periodicity columns from the v4 customer metrics, and the customer-metrics notebook is updated so later runs (including from scratch) no longer compute periodicity
- [stated] Note for the expected-amount method (2026-11-08): on the examples seen, the last payment value works better than the median; keep in mind that the best expected amount may depend on source / destination type, cadence, payment rail, frequency, amount range and how regular the source's amounts are — choose the predictor per segment rather than one rule for all
- [stated] Later idea (not now): for a more accurate predictor, bring customer metrics and counterparty metrics in and study how the periodicity metrics correlate with them
