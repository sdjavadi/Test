---
name: pkg-opportunity-map
description: PKG use-case portfolio from the Oct 2026 brainstorm — priorities P1–P3, foundations F1–F5 to build or request, dependency findings, GNN stance, governance gates, the two HTML deliverables
sources: [cowork]
aliases: [opportunity map, use-case roadmap, use case dependencies, dependency graph, PKG brainstorm, foundations F1-F5]
---

## Context and deliverables
- [stated] Brainstorm (2026-10-26/27) on what PKG can bring the bank, especially Treasury Management, given the data and assets built so far
- [stated] Accepted deliverables: `PKG_opportunity_map.html` (priority × graph-nativeness grid, idea cards with difficulty/gate/data, foundation dependency table) and `PKG_usecase_dependencies.html` (interactive layered graph: built → foundations/inputs → stage-1 → stage-2 use cases; click to trace needs/unlocks, focus by priority, "ready now")
- [stated] Both files share the numbering #1–#23 below
- [stated] Saved to the project docs: `claude/PKG_opportunity_map.html`, `claude/PKG_usecase_dependencies.html` and a text summary with the full table, `claude/PKG_opportunity_map_summary.md`

## Priorities
- [stated] P1: #1 deposit leakage / repatriation list (recurring flows to own-name accounts at other banks; fastest dollar win) · #2 payee consensus fraud check (BEC / vendor bank change: a real move shows for all payers, fraud for one) · #3 product whitespace from rails and counterparty types · #4 RM client card + value ledger (90-day pilot with one RM team) · #5 counterparty NAICS imputation (view-matched; staircase prior → propagation → GBM → GNN only if headroom)
- [stated] P2: #6 credit early warning · #7 shock exposure ("who is exposed to X"; Change Healthcare Feb 2024 replay as demo) · #8 product propensity (lookalikes + adoption diffusion) · #9 idle cash → liquidity products · #10 cash-intensive view (sales and AML outputs kept separate) · #11 network value / on-us anchor score · #12 merger-disruption prospecting · #13 "pays like what it says" mismatch · #14 counterparty location / size band / entity type · #15 growth split (same payers paying more vs new payers) · #16 B2B payments nowcast by NAICS × region
- [stated] P3: #17 embedding lift test · #18 co-payee GNN · #19 contagion test · #20 payment-network market map · #21 counterparty-native fraud signals · #22 client-facing TM portal insights · #23 counterparty directory as an enterprise asset
- [stated] Skipped: transferring customer fraud scores to counterparties; GNN as a decision model for fraud/AML/attrition; modelled dollar value for counterparties (use observed floor + FDIC SOD market-share scaling instead); community detection for segmentation, ring/layering at monthly grain, standalone geo corridors
- [stated] Lead the "only the graph can do this" story with #2 and #5 (the two high on both value and graph-nativeness); #6 is likely the largest value beyond TM

## Foundations
- [stated] Plans to add: F1 periodicity metrics, F2 geo-location metrics (customer + counterparty), F3 network metrics (customer + counterparty), F4 cash deposit/withdrawal transactions of TM customers, F5 products each customer uses
- [stated] Build F1 → F2 → F3 in order; request F4 and F5 early since other teams own the data; F5 matters most (without it whitespace lists pitch products clients already hold); keep product holding, usage volume and start date
- [stated] Fraud-claim labels (fraud claims, unauthorized ACH returns R10/R29) are an input to request: needed to backtest #2 and for #21

## Dependency findings
- [stated] Ready now (every hard prerequisite built): #1, #5, #7, #11, #12, #15, #16, #19, #23
- [stated] P1 is blocked only by F5 and fraud-claim labels; #4 also needs #1 and #3 first
- [stated] F2 unlocks the most (3 use cases need it, 3 improved); F5 and fraud-claim labels each gate 3; #5 is the use-case hub (#13 and #18 need it; it improves #7, #16, #17)

## GNN stance (brainstorm conclusions)
- [stated] Little value as decision models here (scarce or rule-derived labels, median counterparty degree ~1, monthly snapshots, weak explainability); worthwhile for attribute imputation where labels come free: NAICS first, location second, then product holdings, entity type, next-month edges
- [stated] Customer → counterparty transfer must be view-matched: train on customers' on-us slice with edges subsampled to counterparty degree; "what a node is" transfers, "how much it does" doesn't
- [stated] Mean aggregation is wrong given locatability's "selection beats averaging": use attention / learned weights; group folds by master power id
- [stated] Drift: customers = attrition + contagion test; counterparty growth must separate same-payer growth from PNC churn; industry/LOB drift = aggregate nowcast, no GNN
- [stated] #17 embedding lift test is the cheap way to settle the GNN question with evidence

## Gates (working guesses, not a compliance read)
- [stated] #1, #3, #4, #8, #9, #11 use clients' own flows (likely simpler governance); prospecting items (#5 for prospects, #12, #14, #15, #20) wait on the permissible-use review; #2 pools data across clients and needs its own check; #10 AML side, #13, #21 are Compliance-owned

## To do after the customer work: FI (bank) metrics (2026-11-07)
- [stated] Idea: FI-level metrics, especially expected regular inflow / outflow per external bank, built on the periodicity analysis; investigate after the customer metrics work is done (not to branch off now)
- [stated] Purpose 1, early warning: spot when a group of external accounts at bank X moves to banks Y and Z — early account closures as a storm signal of bank X distress (Silicon Valley Bank case)
- [stated] Purpose 2, prospecting: if that happens, find bank X's former clients looking for a new home and win them to PNC — needs an efficient way to see where its customers went, using the periodicity analysis (regular streams that stop at X and restart from Y / Z)

## Contagion / shock cascade (2026-11-03)
- [stated] Wants a contagion / failure-cascade analysis (AI-bubble burst, bond-market crash, other macro shocks) covering AI-exposed counterparties, FIs and hedge funds, with delayed payments as an early signal and backtests on past smaller shocks such as the 2026 oil-price shock's effect on transportation and airlines; preparing the prerequisites first, then returning to it
- [stated] Contagion phase 1 (2026-11-09): test both orders (payment-behaviour change before credit downgrade and the reverse), include deposit decline among the candidate signals, and do a comprehensive exploration of correlation / causation across the available attributes (customer metrics, periodicity, TM deposit / product / credit tables); going with a written signal-panel spec for approval before building

## Liquidity forecasting (2026-11-08)
- [stated] Liquidity stakeholders want reliable predictions of customer inflow / outflow for at least the next month, ideally the next quarter and beyond; weighing regularity-based forecasting vs plain time series vs GNN / embeddings using network structure
- [stated] Asked to keep this as a use case and collect findings along the way; taken up after the extended periodicity metrics are settled
- [stated] Planned steps: (1) coverage — share of each customer's inflow / outflow dollars in regular streams, by segment, size, side (int/ext), rail, and how much month-to-month swing the regular part explains; (2) backtest bake-off for next month and next quarter, customer and bank level: last month / same month last year baselines, time series on totals, regular schedule + irregular time series, GBM with schedule + network features
- [stated] Findings so far (asked to remember): regular streams = 11% of incoming / 30% of outgoing streams but ~80% / ~69% of dollars (irregular ~20% / ~31% of dollars); median TM customer has no regular incoming stream (n_reg_in p50 = 0); forecast check (2% sample, judged 2025-11 → 2026-10): next payment on time 88–91% daily–monthly, 78% quarterly; ACH ~90% on time, checks 71%, RTP skips 13–18%; median of last 3 payments beats the 26-payment median for weekly–monthly amounts (monthly within ±5%: 73% vs 62%); error grows with spread (MAD / median), so spread must sit next to the median; projected payment dates fix quarterly expected dollars (dollar error 140% → 32%); mean, not median, for daily and internal totals; stops for good explain only 2–11% of monthly dollar error; 90% month-total interval undercovers (67–81%) and needs empirical calibration; incoming external customer dollars predictable within ~13%
- [stated] Liquidity limits: PKG has flows, not balances or credit lines; card and cash flows missing; internal (book) transfers net out at bank level, so the bank view needs external flows
- [stated] Network view: payer-wide stops and scenario propagation (shock payer X → customers' lost scheduled flows) done by direct graph propagation and network features in a GBM; temporal GNN only if the embedding lift test (#17) shows gain
- [stated] Example break for backtests: United Consumer Financial Service (TM org) lost ~70% of incoming collections in 2026-08 (payers ~55K → ~1–4K/month, USD ~19.4M → ~5M/month) and stayed down; held 85% of the 2026-08 extra monthly stops
- [stated] Status 2026-11-25: F2 geo metrics notebook (pkg_geo_metrics) built, full-history run under way; moved on to F3 network metrics (customers and counterparties), going with a probe notebook (pkg_network_probe) first
