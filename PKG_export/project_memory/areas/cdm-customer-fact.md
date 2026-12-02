---
name: cdm-customer-fact
description: Exploring clhhd01p_clh.cdm_customer_fact_v for default-probability, credit-exposure and revenue data to bring next to PKG (started 2026-11-08)
sources: [chat]
aliases: [cdm_customer_fact_v, customer fact, cdm customer fact, clh customer fact]
---

- [stated] Started 2026-11-08 while periodicity metrics are pending: data exploration of `clhhd01p_clh.cdm_customer_fact_v`, looking for columns indicating default probability, direct credit exposure, and revenue PNC makes from the customer; first notebook = understand the columns
- [stated] Going with TM customer × month tables in cdi_tm (pkg_tm_cust_month, pkg_tm_cust_prod_month) built from CDM TM account analysis + customer fact: start from analysis month 2023-01, product level = prod_desc_ofs, customers without a power id left out (2026-11-09)
- [stated] Needs granular daily deposit data for contagion risk analysis (to pinpoint payment / deposit distress); going with `codhd01p_tm.deposit_master` (COD) as the daily balance source instead of the earlier `dsihd01p_dsi.lap_dsi_universe_optimized` used for the attrition app and report (2026-11-10)
- [stated] Going with deposit tables from deposit_master in cdi_tm: pkg_dep_cust_month and pkg_dep_cust_daily (organisations only), from 2023-01 (2026-11-10); going with the scope widened from PKG customers to every current CDM customer power id, with an in_pkg flag (2026-11-10)
- [stated] Prefers deposit/balance data from any source kept separate from TM data, for simplicity and consistency (2026-11-10)
- [stated] With cdi_tm space running out, main concern is not storing duplicate data (2026-11-10)
- [stated] "GLCC" (GL cost center hierarchy) is what the team refers to as its own customer segmentation (2026-11-10)
- [stated] RMs and GLCC segments are not for model training; wants them available (possibly in the customer dim) so the deposit attrition app can filter by segment and RM; will profile the segment and RM tables before deciding where they go (2026-11-10)
- [stated] Going with the agreed storage layout (2026-11-10): RM / segment as current and last-known columns added to pkg_cust_dim (no new dim table); cash and channel columns from cdm_tm_cor_trans_agg_v folded into pkg_tm_cust_month v4 (no separate cash table); one view joining the monthly tables for the app
- [stated] Wants simple names for the GL cost center roll-up levels (e.g. "segment") and wants market included alongside segment in the app filters, as it is valuable (2026-11-10)
- [stated] Going with `clhhd01p_clh.cust_pwr_id_curnt_dim_keys` as the current RM source and a separate pkg_cust_coverage table (one row per power id, RM/banker/TMO + segment) instead of changing pkg_cust_dim; no ZIP-based market (2026-11-10)
- [stated] Trusts the CDM customer tables more than the neo4j customer table; only mdm_id is missing there, and a CDM table maps it (2026-11-10)
- [stated] The step jumps in pkg_dep_cust_month (2025-12 and 2026-06: new / dormant / closed account spikes) come from an acquisition (2026-11-10)
- [stated] "DHE" = direct hard exposure; it is a metric the team already has for its customers (said 2026-11-11 during [[datacenter-project]]) — don't ask what it means
