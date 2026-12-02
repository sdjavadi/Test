# PKG opportunity map: summary (October 2026)

Text companion to `claude/PKG_opportunity_map.html` (priority × graph-nativeness map) and `claude/PKG_usecase_dependencies.html` (interactive dependency graph). Open the HTML files in a browser. Both use the same numbering #1–#23.

## Takeaways
- **Fastest dollar win:** #1 deposit leakage list. Data is ready, it uses clients' own flows, and every line carries a dollar figure.
- **Lead the "only the graph can do this" story with:** #2 payee consensus and #5 counterparty NAICS, the only two ideas high on both value and graph-nativeness.
- **Largest value beyond TM:** #6 credit early warning. Needs periodicity metrics (F1) first.
- **Request now:** F5 product holdings, F4 cash transactions and fraud-claim labels. Other teams own them. Without F5, whitespace lists pitch products clients already hold.

## Dependency findings
- **Ready now** (every hard prerequisite is built): #1, #5, #7, #11, #12, #15, #16, #19, #23.
- **P1 is blocked only by** F5 product holdings and fraud-claim labels. #4 also needs #1 and #3 first.
- **Unlocks the most:** F2 geo metrics (3 use cases need it, 3 improved). F5 and fraud-claim labels each gate 3. #5 is the use case others build on (#13 and #18 need it; it improves #7, #16, #17).

## Foundations and inputs
| ID | Item | Status | Notes |
|---|---|---|---|
| F1 | Periodicity metrics | Build 1st | Own table, mdm_id × month; EDA built, thresholds pending |
| F2 | Geo metrics (customer + counterparty `locate()`) | Build 2nd | Emit cell + radius + probability; fair-lending view for geography-routed uses |
| F3 | Network metrics (customer + counterparty) | Build 3rd | Quarterly snapshots; hubs excluded via hub_tier 2/3 |
| F4 | Cash deposits and withdrawals (TM customers) | Request access | Closes the fraud module's cash in → wire out blind spot |
| F5 | Product holdings and usage | Request access | Keep holding, usage volume and start date |
| L | Fraud-claim labels | Request from fraud ops | Fraud claims, unauthorized ACH returns (R10/R29); backtest for #2, labels for #21 |

## Use cases
Built assets referenced: edge tables, entity map + canonical FI, customer metrics v3, counterparty metrics, deposit balances, attrition model m4, TPPP finder, ego-network view.

| # | Pri | Idea | Graph | Difficulty | Needs | Improved by | Gate | Ready now |
|---|---|---|---|---|---|---|---|---|
| 1 | P1 | Deposit leakage / repatriation list | Not graph | Low | Customer metrics v3 | — | Client's own data | ✓ |
| 2 | P1 | Payee consensus fraud check (BEC / vendor bank change) | Graph-only | Medium | Edge tables; entity map + canonical FI; fraud-claim labels | F1 | Cross-client data check | |
| 3 | P1 | Product whitespace from rails and counterparty types | Graph-enhanced | Low | Customer metrics v3; F5 | — | Client's own data | |
| 4 | P1 | RM client card + value ledger | Graph-enhanced | Medium | Attrition m4; ego-network view; #1; #3 | F3, F4, F5, #11 | Inherits from components | |
| 5 | P1 | Counterparty NAICS imputation (view-matched) | Graph-only | Medium | Customer metrics v3; entity map | F1 | Prospecting review for prospect use | ✓ |
| 6 | P2 | Credit early warning from payments | Graph-enhanced | Med–High | F1 | F4 | Credit-side ownership | |
| 7 | P2 | Shock exposure queries ("who is exposed to X") | Graph-only | Low–Med | Edge tables | F2, #5 | Internal use | ✓ |
| 8 | P2 | Product propensity (lookalikes + adoption diffusion) | Graph-enhanced | Medium | F5 | #3 | Client's own data | |
| 9 | P2 | Idle cash → liquidity products | Not graph | Low–Med | Deposit balances; F1 | #1 | Client's own data | |
| 10 | P2 | Cash-intensive business view | Not graph | Medium | F4 | — | Own data for sales; Compliance-owned for AML | |
| 11 | P2 | Network value / on-us anchor score | Graph-enhanced | Medium | Customer metrics v3 | F3 | Client's own data | ✓ |
| 12 | P2 | Merger-disruption prospecting | Not graph | Low | Entity map + canonical FI; counterparty metrics | — | Prospecting review | ✓ |
| 13 | P2 | "Pays like what it says" mismatch | Graph-only | Medium | #5; F2 | — | Compliance-owned | |
| 14 | P2 | Counterparty location, size band, entity type | Graph-only | Medium | F2; counterparty metrics | — | Prospecting review; fair-lending view | |
| 15 | P2 | Growth split (same payers vs new payers) | Not graph | Low | Counterparty metrics | — | Prospecting review | ✓ |
| 16 | P2 | B2B payments nowcast by NAICS × region | Not graph | Low–Med | Customer metrics v3 | F2, #5 | Internal use | ✓ |
| 17 | P3 | Embedding lift test | Graph-only | Medium | F3; attrition m4 | #5, TPPP finder, F5 | — | |
| 18 | P3 | Co-payee GNN (bipartite, edge-aware, attention) | Graph-only | High | #5 | F1 | Same as enrichment | |
| 19 | P3 | Contagion test (counterparty change → customer drift) | Graph-only | Medium | Attrition m4; counterparty metrics | — | — | ✓ |
| 20 | P3 | Payment-network market map | Graph-enhanced | Medium | F2 | — | Prospecting review; fair-lending / CRA view | |
| 21 | P3 | Counterparty-native fraud signals | Graph-enhanced | Medium | Fraud-claim labels | #2 | Compliance-owned; never in the prospect app | |
| 22 | P3 | Client-facing insights in TM portal | Graph-enhanced | High | #2 | F1, customer metrics v3 | Client-facing review | |
| 23 | P3 | Counterparty directory as an enterprise asset | Graph-enhanced | Medium | Entity map + canonical FI | F2 | Per consumer | ✓ |

## Skipped
- Transferring customer fraud scores to counterparties: typologies need the full ledger.
- GNN as a decision model for fraud, AML or attrition: labels scarce or rule-derived, 1-hop features already carry the signal, weak explainability.
- Modelled dollar value for counterparties: visibility share is unknown; use the observed floor plus market-share scaling (FDIC SOD).
- Community detection for segmentation, ring/layering at monthly grain, standalone geo corridors.

## GNN stance
- Useful for attribute imputation where labels come free: NAICS first, location second, then product holdings, entity type, next-month edges.
- Customer → counterparty transfer must be view-matched: train on customers' on-us slice, with edges subsampled to counterparty degree. "What a node is" transfers; "how much it does" doesn't; fraud scores don't.
- Selection beats averaging (locatability v3), so use attention or learned weights, not mean aggregation. Group folds by master power id; keep `naics_imputed` separate.
- #17 embedding lift test is the cheap way to settle the GNN question with evidence.

*Gate is a working guess at which review applies, not a compliance read. Prospecting use of counterparty data is pending the permissible-use review.*
