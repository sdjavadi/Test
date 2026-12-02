---
name: overview
description: Payment Knowledge Graph (PKG) at PNC — purpose, infrastructure, active workstreams, and what's next
sources: [backfill, chat]
aliases: [PKG, Payment Knowledge Graph, pkg]
---

## Purpose & context

- [stated] Saeed is a Senior Data Scientist at PNC Bank on the Treasury Management (TM) Data Science team
- [stated] His group is called DSI: use "DSI" (not "Data Science") as the group name in reports and deliverables
- [stated] Primary focus is the Payment Knowledge Graph (PKG) — a graph database of B2B payment flows between PNC customers, stored in Neo4j and processed through a GPU-accelerated analytics pipeline
- [stated] Core goals: generate actionable intelligence for TM Sales, Risk, and product teams; build Streamlit applications for internal analysts (prototyped then handed to an internal dev team via FastAPI); demonstrate graph-native analytical capabilities to stakeholders
- [stated] Secondary use cases include fraud/AML detection
- [stated] The project is always called "Payment Knowledge Graph (PKG)" — never "Payment Knowledge Network (PKN)" — in all work and communications

## Infrastructure and environment

- [stated] Neo4j graph database; GPU cluster (cuDF/cuGraph/cuPy, up to 60GB GPU memory); PySpark on JupyterHub/Cloudera
- [stated] Cluster Spark is 3.3.2 (Cloudera SPARK3): functions added in Spark 3.4+ (e.g. `F.pmod`) are unavailable, so PySpark code must target 3.3
- [stated] Versions (2026-09): Spark 3.3.2.3.3.7190.0-91, pandas 2.3.3, numpy 2.2.6, Python 3.10, conda env `new_default`; `spark.catalog.getDatabase` is missing (use `DESCRIBE DATABASE`); IPython `!` commands expand `$var`/`{var}` from the notebook namespace; `hdfs dfs -rm` has no `-q`
- [stated] Standard Spark session config: yarn queue `root.ua.CIB-AMG.spark`, executor and driver memory 4g, maxResultSize 4g, executor memoryOverhead 2g, dynamicAllocation.maxExecutors 512 (more needs ACC code review), Kryo serializer, Arrow enabled
- [stated] Edge tables for customer/counterparty metrics (built 2024-01 → 2026-08 in cdi_tm) are documented in [[pkg-edge-tables]]; customer metrics built on them (pkg_cust_dim, pkg_cust_metrics_monthly, dictionary) in [[pkg-customer-metrics]]
- [stated] PySpark 3.3 `createDataFrame` from pandas calls `DataFrame.iteritems`, removed in pandas 2.0: setup cells also need `pd.DataFrame.iteritems = pd.DataFrame.items` (and Series) next to the NumPy shim
- [stated] Cloudera SPARK3 PySpark is older than the NumPy in conda env `new_default`: `toPandas()` fails with "numpy has no attribute 'object0'" (empty results / Arrow path); wants every PySpark notebook's setup cell to include the NumPy alias compat shim (object0, bool8, int0, uint0, bool) so the error never recurs
- [stated] Impala/Hive is the analytical data store; database `dsihd01p_dsi`; Hive tables prefixed `bdahd01p_dlcdi1_cdi_tm`
- [stated] HDFS paths under `pk36814`; local output paths under `sa15474`
- [stated] Impala interface: `dbi.db_get_query(sql, dsn="DSN=bdpimp04-impala;", pool="root.CIB-AMG_Impala", conn_options={"SocketTimeout": 0})`
- [stated] Notebooks and modules live at `repos/pkg/code/`
- [stated] Output paths: `../metrics/node/`, `../metrics/graph/`, `../metrics/dist/`, `../metrics/community/`, `../metrics/roles/`
- [stated] Key libraries: cuDF, cuGraph, PySpark, sklearn, jellyfish/rapidfuzz (Jaro-Winkler, first-token blocking), Plotly, PyVis/st-link-analysis
- [stated] Cytoscape.js wrapper (st-link-analysis) recommended over PyVis for bidirectional event handling
- [stated] Application stack: Streamlit (light theme, IBM Plex font, no sidebar layout) → FastAPI handoff to internal dev team
- [stated] The Streamlit app environment has scikit-learn
- [stated] External reference data: FDIC Summary of Deposits, NCUA data (FI Pinning Registry for counterparty geolocation)
- [stated] Data stores also include HDFS and monthly parquet/CSV snapshots
- [stated] Saeed has no write access to Neo4j but can create Hive tables; Neo4j is fed from the Hive payment table by Spark ingestion jobs that take weeks to months
- [stated] The staging/payment table feeding Neo4j is `neo4j_payments` (one row per `trans_id`): direction comes from nulls on `mdm_id_pays`/`mdm_id_receives` (both present = internal) or equivalently from `category`; counterparties keyed by `unq_cpty_acct_id` with `cpty_name`, `cpty_fin_entity_name` (already mapped from ABA), `cpty_type`; `src_syst` = source system; full schema, category codes and the confirmed 5C/6C duplicate finding are in [[neo4j-payments-staging]]
- [stated] Client hierarchy: account(s) → customer → master (a master holds one or more customers); the master id is `rltn_pwr_id`; an RM name is assigned to each customer

## Current state — active workstreams

- [stated] The PKG pipeline is in active production-quality development across several interconnected workstreams
- [stated] Deposit attrition early warning (PKG Attrition v7): calendar-time risk framework using rolling-origin discrete-time hazard modeling, converting event-time analysis into a monthly alert queue for TM Sales; v7 produced an HTML manager brief and feature roadmap
- [stated] Graph metrics pipeline: full suite of node-level metrics in production — weighted HITS, trophic levels, counterparty cohort memory (16-bit bitmasks), clustering coefficients, NAICS hierarchy decomposition, counterparty composition metrics with entity typing, community-level metrics with lifecycle tracking, five named behavioral role taxonomies (consolidated to 21 labels)
- [stated] Key modules: `pkg_pipeline.py`, `pkg_custom_metrics.py`, `pkg_roles.py`, `pkg_customers.py`, `pkg_geo_metrics.py`, `pkg_runtime.py`
- [stated] Counterparty (CPTY) network extension: C2C snapshot pipeline complete; CPTY network (`CPTY_PAYS`) being extended with a two-tier architecture — customer-side rollups as groupbys, true graph work on a filtered bipartite subgraph after hub removal
- [stated] CPTY scale challenge: counterparty population can reach ~half a billion with heavily skewed degree distribution
- [stated] CPTY metrics approach (2026-09): compute directly from the Hive payment table in Spark and store as Hive tables, rather than waiting for Neo4j ingestion and exporting CSV via Cypher to GPU; plan is monthly 1-hop metrics for customers over both customer and counterparty relationships, 2024 to present, adding periodicity, payment-rail, and geo metrics
- [stated] Deposit attrition panel (Tiers 0–2 + Diagnostics): four modules built — `deposit_panel_builder.py`, `pkg_deposit_tier1.py`, `pkg_deposit_tier2.py`, `pkg_deposit_diagnostics.py`
- [stated] Deposit panel verdict: C2C graph is a coincident indicator, not a leading one at current coverage; deposit-only model (freeze AUC ~0.905) is a shippable early-warning capability; all modules designed to rerun cleanly when counterparty data lands
- [stated] Subrogation network detection: two notebooks built — `pkg_subrogation_network.ipynb`, `pkg_subrogation_ensured.ipynb` — with hub removal as a critical preprocessing step and an auditable hub registry (payroll processors, payment processors, claims processors, etc.)

## On the horizon

- [stated] Counterparty data integration: PAYS_CPTY ingestion is upcoming; CptyFinEntity is a future milestone; these enable on-us ratio, wallet-share metrics, counterparty embeddedness, and a Prospect Radar use case for TM Sales
- [stated] A compliance review of permissible use of customer transaction data for non-customer prospecting is a governance precondition before any Prospect Radar demo
- [stated] For attrition queue economics, RM call cost is treated as zero from now on (calls are the RMs' job); queue size is a capacity question
- [stated] Saeed has prior entity-resolution work on counterparty names, estimated to find 10–20% more self-payment transactions than exact name matching
- [stated] Attrition open items: competitor-vs-contraction segmentation unanswered; onset of four signals sits outside the 12-month observation window; weighted stacking model untested; full queue design pending
- [stated] Edge rhythm/periodicity module: EDA notebook (`pkg_edge_rhythm_eda.py/.ipynb`) built; next step is for Saeed to run it and return with survival curves and relative-deviation distributions to finalize thresholds, then build `pkg_edge_rhythm.py` as a proper pipeline module
- [stated] Behavioral twins / customer similarity system: feature store architecture designed (v1–v4 blocks); skeleton and validation harness to be built against v1 features; deferred pending periodicity and deposit data
- [stated] GNN / temporal graph research: three candidate directions identified (residualized structural surprise, relationship dissolution as a hazard problem, encoder vs. hand-engineered feature comparison); no active development yet
- [stated] Two main TM use cases for PKG: (1) detect customers actually doing third-party payment processing (TPPP) but registered differently, from behavior or names, using ~100 registered TPPPs as reference; (2) find TPPP prospects among counterparties from names and behavior
- [stated] Attrition restarted from scratch (v13, 2026-09) using only the deposit data and `pkg_cust_metrics_monthly` as features (deposit `cust_pwr_id` ↔ `customer_pwr_id`, deposit `rltn_pwr_id` = `master_pwr_id`), data 2024-01 → 2026-08; payment table not needed; wants tree models (XGBoost or similar), which signal fires when before exit, and RM-facing example clients; 30% balance rule dropped entirely; qualification windows left flexible to Claude's judgment
- [stated] Don't create tables unless necessary (cdi_tm may be used when one is needed)
- [stated] Attrition v13 (2026-09) is being taken to RM managers: a shareable Plotly HTML report plus a Streamlit prototype (signal-card tab + customer-detail tab) reading Impala, with the model moved from the notebook to a Streamlit app server for real-time scoring
- [stated] LightGBM is installed in conda env `new_default` (2026-09)
- [stated] Customer attrition model considered done for now (2026-10); next use case is a fraud module (pass-through, funnels, structuring) built on the customer metrics, with a signal-card page of top suspicious cases and a clickable customer profile explaining why; still weighing whether to merge it with the attrition app or keep separate apps (different stakeholders); prototyping phase aimed at demoing metric and network-analysis capability; ego-network visualization (built in another chat) is eventually to be merged with these into one product
- [stated] Counterparty metrics (2026-10): wants a simple, explainable eligibility rule for which counterparties get full metrics (e.g. a single dollar threshold) rather than class-dependent tiered thresholds, because name-based business/person categorization is an inherent error source
- [stated] Counterparty metrics, entity map v2 and canonical FI built for 2024-01 → 2026-08 (2026-10-18), see [[pkg-counterparty-metrics]]; customer metrics v3 built 2026-10-19 (all 32 months, `_v3` tables, see [[pkg-customer-metrics]]) and attrition m4 rerun on v3; next are separate tables keyed by mdm_id × month for payment frequency (daily edges), location (customer side) and network metrics (quarterly snapshots); pinned edge cases in [[pkg-open-problems]]
- [stated] Cannot write tables using Impala (Impala access is read-only for him; tables are created from Spark)
- [stated] Building a general Streamlit prospect-finding app over counterparties (filters on bank/FI, size, newness, growth; dedicated counterparty page with accounts, banks, merged names, client industries and network graph); first draft 2026-10-20, refined iteratively; decided (2026-10-20) TPPP discovery is NOT part of it and will get its own separate app later
- [stated] Attrition (2026-10-23): decided to stick with model 4 (on v3 metrics) rather than model 5 with counterparty features, for simplicity; a teammate asked for a reworked business-facing HTML briefing for Treasury Management
- [stated] Oct 2026 brainstorm produced a prioritized use-case portfolio (P1: deposit leakage, payee consensus, product whitespace, RM client card, counterparty NAICS), five foundations (periodicity, geo, network metrics, plus cash deposits/withdrawals and product holdings per TM customer to request) and a dependency graph: see [[pkg-opportunity-map]]
- [stated] New workstream (2026-11-11): data centers project — Streamlit payment graph of data centers and their connected customers/counterparties from an Excel workbook, with risk contagion analysis wanted later: see [[datacenter-project]]
- [stated] 2026-12-01: preparing a two-page memo for an upcoming PKG QBR; frames PKG's four main use cases as risk contagion, fraud detection, prospect analysis and customer attrition
- [stated] Calls the combined Streamlit app (attrition, suspicious activity, payment network and a shared customer page) the "PKG insight app"
- [stated] Decided (2026-12-01) to run PKG as four standalone apps: contagion risk, prospect finder, customer attrition and fraud (the fraud module split out of the PKG insight app)
