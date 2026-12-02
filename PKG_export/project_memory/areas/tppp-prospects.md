---
name: tppp-prospects
description: TPPP (third-party payment/payroll processor) prospect detection — source of registered TPPP clients, existing scatter-explorer notebook
sources: [chat]
aliases: [TPPP, TPPP prospects, TPPP look-alikes, third-party payment processor, tppp_scatter_explorer]
---

- [stated] Working on detecting TPPP prospects using [[pkg-customer-metrics]] and [[pkg-counterparty-metrics]] (started Oct 2026)
- [stated] Registered TPPP clients come from `dsihd01p_dsi.vector_customer` where customer_type = 'Third-Party Payment/Payroll Processor', latest load_date snapshot, cust_pwr_id normalised to a 10-digit string with leading zeros (~100 power ids)
- [stated] Existing notebook `repos/vector/TPPP/tppp_scatter_explorer_v2.ipynb` (averages metrics per customer over 2026-01 to 2026-08)
- [stated] "Prospects" means counterparties (outside companies), not existing PNC clients
- [stated] Web crawling of prospect websites is blocked inside PNC; considering exporting prospect lists to Claude for external enrichment (is it a TPPP, confidence)
- [stated] The TPPP use case has two tasks: (1) find PNC customers behaving like registered TPPP customers, (2) find good TPPP prospects; there is a team behind the TPPP use case that receives the results
- [stated] Meeting the TPPP team around 2026-10-22; plans to build a Streamlit app for them by then (app environment has Impala access but no Spark); already knows who will review the results
- [stated] Building a general Streamlit prospect-finding app over counterparties; changed mind (2026-10-20): TPPP discovery stays out of it and will be a separate app later
- [stated] Idea for later: infer a counterparty's NAICS from the NAICS of the PNC customers it transacts with
- [stated] Started the separate TPPP prospect Streamlit app (2026-10-21); going with scoring inside the app from examples (registered TPPPs' outside accounts, known processors, reviewer-confirmed) rather than reading the notebook's output table
