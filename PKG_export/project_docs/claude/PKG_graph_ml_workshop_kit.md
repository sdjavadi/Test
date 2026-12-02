# Graph ML workshop kit (built 2026-11-04 for the 2026-11-06 session)

Three-hour graph ML session for bank data analysts. Throughline: what the account view cannot see. Lenses: micro (ego networks), meso (communities), macro (centrality, paths).

## Deliverables
- Deck "Graph ML for Payment Networks" (Claude Slides artifact, 55 slides after the 2026-11-05 revision, speaker notes on every slide; slides 3 and 54 hold placeholders for the real community map PNG)
- Instructor guide (Claude Doc): setup checklist, run of show, planted answers, fact-checked stories with sources, cut list, governance
- Participant cheatsheet (Claude Doc)
- `graph_ml_workshop_kit.zip`: four lab notebooks + `labkit.py`, synthetic data (`data/`, seed 7), generator `paygraph_synth.py`, README
- `pkg_community_map_workshop.ipynb`: real-data community map for the demo (reads `bdahd01p_dlcdi1_cdi_tm.pkg_edge_monthly` and `pkg_cust_dim`; B2B customer-to-customer, one month; hub removal P99.9 degree-or-strength; cuGraph Leiden, igraph or NetworkX fallback; outputs under `../metrics/community/workshop_map`; `SHOW_NAMES = False`)

## Deck modules (revision of 2026-11-05)
1. Vocabulary (synonyms, neighbourhoods, ego graph, in/out-degree), basics and paths
2. Centrality and PageRank
3. Hubs first: our own hub types (processors, other banks' and ledger accounts, insurers, government, payroll, utilities, acquirers), hub effects, detect-classify-decide
4. Local structure and fraud: path from a known fraud case, spreading suspicion from SAR-like seeds (toy graph)
5. Communities (modularity definition and resolution slides dropped)
6. Beyond iid: why rows are not independent, link prediction, churn ladder, "how much connections are worth", similarity look-alikes
7. Contagion (AI build-out stall, bond-market break, delayed payments, oil-price backtest) and geography (counterparty locatability, market gaps, branch siting)
8. Embeddings, pitfalls, tools, real map, takeaways
New figures come from `build/make_figures2.py`.

## Labs
1. Basics, hubs, shortest paths, degree / betweenness / PageRank (PageRank by hand)
2. Local structure: overlap coefficient r / min(in, out), funnels, pass-through, round trips, payee consensus
3. Karate club, modularity, Louvain resolution slider, ecosystems, half-year community events
4. Link prediction, graph features in a churn model, FastRP, GraphSAGE forward pass, SGC sector imputation

## Results on the shipped synthetic data (quoted in the slides)
- Hubs: 6 payment-infrastructure hubs; 3.9 hops between businesses without hubs, 2.0 with
- Hub effects: hubs sit on 94% of shortest paths and are the top 6 by PageRank; business pairs within 2 hops 96% with hubs vs 7% without; top-1,000 similar pairs that are real peers 50% vs 95%; 20 failures reach 100% vs 73% within 2 hops; Louvain ARI about 0.85 either way
- Shape rules → with timing evidence: funnels 10 → 6, pass-through 32 → 10, loops 15 → 5; all planted cases kept, all look-alikes cleared
- Spreading suspicion (toy graph, personalized PageRank from 3 seeds): 12 of 13 hidden ring members in the top 13; 9 of 10 non-adjacent members found
- Communities: modularity about 0.72; ARI 0.86 at resolution 1, 0.96 at resolution 2; regions 94–100% pure, sectors 37–61%
- Half-year events: one merge, one birth, one shrink (48% of members stopped trading, internal dollars −55%, typical member −22%)
- iid: 3-month churn 6% with no departed partners, 7% under 10% of trading dollars, 16% at 10–30%, 34% above 30%
- Churn AUC 0.756 account only → 0.799 + one hop → 0.830 + network
- Link prediction: common neighbours about 6% precision at 200 vs 0.25% random
- Contagion: shocked data-centre ecosystem 106 businesses; 55 / 53 / 43 stressed at 1 / 2 / 3 hops (20% revenue threshold, hubs removed)
- FastRP neighbours of a pass-through: 0 of 5 pass-throughs; role-feature neighbours 5 of 5
- Sector imputation: 21% guess, 35% own, 37% neighbours, 60% SGC

## Testing
Labs and the real-data notebook were run end to end on Python 3.10, pandas 2.3.3, numpy 2.2.6 (real notebook also on Spark 3.3.2 against fake tables built from the synthetic data, and Part B alone without Spark).
