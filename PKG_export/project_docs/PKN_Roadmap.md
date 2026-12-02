# Payment Knowledge Network (PKN) — Strategic Application Roadmap
**PNC Bank · Treasury Management | Data Science**
*Version 1.0 — March 2026*

---

## 1. Executive Summary

The Payment Knowledge Network (PKN) stored in Neo4j is a unique, proprietary asset owned by Treasury Management. It encodes behavioral, relational, and temporal signals across ~10M PNC customers and hundreds of millions of counterparty accounts, connected by hundreds of millions of directed, time-stamped payment edges. Many of the insights derivable from this graph are **fundamentally inaccessible through tabular/SQL analysis alone** — making graph-native applications the key differentiator in this roadmap.

This document organizes all identified use cases by phase, maps them to teams, quantifies their business value, and surfaces the key challenges to delivery.

---

## 2. Strategic Pillars

| Pillar | Description | Primary Beneficiary |
|---|---|---|
| **Payment Intelligence** | Understanding *how* money flows — patterns, rails, timing, volume | Corporate Client Analytics, Liquidity |
| **Relationship Intelligence** | Understanding *who* is connected to whom and how strongly | Correspondent Banking, TM Sales |
| **Risk & AML Intelligence** | Detecting suspicious structural patterns in the payment graph | Fraud, AML, Compliance |
| **Predictive Intelligence** | Forecasting behavior, recommending products, detecting change | TM Sales, Product Mgmt |
| **Operational Intelligence** | Monitoring shifts, anomalies, and settlement patterns in near real-time | Payment Operations |

---

## 3. Use Case Inventory & Priority Table

> **Legend — Business Value:** ★★★ High | ★★ Medium | ★ Low  
> **Legend — Graph-Native:** 🔷 Only solvable with graph | 🔶 Enhanced by graph | ⬜ Could be done without graph  
> **Legend — Status:** ✅ Built | 🔨 In Progress | 📋 Planned | 🔭 Future/Research

| # | Use Case | Primary Team(s) | Business Value | Priority | Complexity | Data Ready? | Graph-Native | Status | Key Challenges / Limitations |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Enhanced Graph Explorer** — interactive ego-graph visualization of corporate payment flows | Corporate Analytics, TM Sales | ★★★ | P0 | Low | ✅ Yes | 🔶 | ✅ Built | Hub nodes pollute viz; need hub exclusion list; PyViz scalability limits |
| 2 | **Payment Rail Shift Monitor** — alert when a customer's ACH/Wire/R2P/Check mix changes significantly month-over-month | Payment Operations, Risk | ★★★ | P0 | Low-Med | ✅ Yes | ⬜ | 🔨 In Progress | Baseline definition varies by NAICS; need threshold calibration; alert fatigue risk |
| 3 | **Funnel & Pass-Through Detector** (Motif Finder) — identify structural funnels (N-to-1 flow, low spread) | Fraud / AML | ★★★ | P0 | Low | ✅ Yes | 🔷 | ✅ Built | Precomputed metrics are snapshot-based; hub exclusion critical; false positives from payroll/treasury structures |
| 4 | **Label Diffusion / SAR Propagation** — ranked customer list from seed set using graph-aware PageRank | Fraud / AML | ★★★ | P0 | Med | ✅ Yes (snapshot) | 🔷 | ✅ Built | Sensitive data upload concern; snapshot staleness; needs secure ingestion pipeline |
| 5 | **NAICS Industry Payment Segmentation** — cluster customers by payment behavior within and across industries | Corporate Analytics, Product | ★★★ | P1 | Med | ✅ Yes | 🔶 | 📋 Planned | NAICS field has unknowns (-1\|UNKNOWN); needs cleaning; cross-industry payments need special handling |
| 6 | **Ring Detection** — identify cyclic payment loops (A→B→C→A) indicating potential circular transactions | Fraud / AML | ★★★ | P1 | Med | ✅ Yes | 🔷 | 📋 Planned | Computationally expensive at scale; hub nodes create false ring paths; need time-window constraint |
| 7 | **Layering Detection** — trace multi-hop payment chains that obscure beneficial ownership | Fraud / AML | ★★★ | P1 | Med-High | ✅ Yes | 🔷 | 📋 Planned | Path explosion at >3 hops; hub nodes break traversal; needs amount decay / velocity logic |
| 8 | **Geospatial Payment Corridor Analysis** — map payment flows by geography; identify regional concentration or anomalies | Liquidity, Correspondent Banking | ★★ | P1 | Med | ✅ Yes | 🔶 | 📋 Planned | geoLocation sparsity; no counterparty geolocation yet (pre-CptyFinEntity); city-level resolution only |
| 9 | **Corporate Client Relationship Scoring** — rank clients by network centrality, payment volume, and connection breadth for TM sales | TM Sales, Relationship Mgmt | ★★★ | P1 | Med | ✅ Yes | 🔷 | 📋 Planned | Hub node bias on centrality scores; needs business-rule normalization; NAICS-aware scoring preferred |
| 10 | **Liquidity & Cash Flow Pattern Mining** — identify clients with predictable inflow/outflow cycles for liquidity product targeting | Liquidity & Cash Mgmt | ★★★ | P1 | Med | ✅ Yes | 🔶 | 📋 Planned | Monthly time_key granularity limits intra-month precision; need multi-year trend; seasonality by NAICS |
| 11 | **Counterparty Ecosystem Mapping** — full bipartite graph of PNC customers + external counterparties; identify shared counterparties | Correspondent Banking, Risk | ★★★ | P2 | Med | ⚠️ Partial (CPTY_PAYS only) | 🔷 | 📋 Planned | PAYS_CPTY not yet ingested; cptyNamePrmry sparse; no CptyFinEntity yet; hundreds of millions of nodes = query cost |
| 12 | **Interbank Flow Intelligence** — analyze flows to/from known banking hub nodes (WesBanco, Capital One, etc.) | Correspondent Banking | ★★ | P2 | Med | ⚠️ Partial | 🔷 | 📋 Planned | Requires CptyFinEntity linkage (upcoming); hub node identification currently manual |
| 13 | **Community Detection for Client Segmentation** — detect cohesive payment communities (e.g., local supply chains, business ecosystems) | Corporate Analytics, Product | ★★ | P2 | High | ✅ Yes | 🔷 | 📋 Planned | Louvain/Leiden at 10M nodes needs GPU or partitioned execution; community stability across months; labels need business interpretation |
| 14 | **Cross-Selling / Product Recommendation (Graph-Based)** — find customers structurally similar to known product adopters | TM Sales, Product | ★★★ | P2 | High | ✅ Yes | 🔷 | 📋 Planned | Cold start for new products; graph similarity != product fit; needs ground truth from CRM; regulatory approval for ML-driven recommendations |
| 15 | **Payment Velocity & Behavioral Drift Detection** — flag customers whose payment graph structure changes significantly over time (new hubs, rail switches, volume spikes) | Risk, Payment Operations | ★★★ | P2 | High | ✅ Yes | 🔶 | 📋 Planned | Needs graph-diff logic month-over-month; defining "normal" is customer-class-specific; alert routing unclear |
| 16 | **GNN-Based Anomaly Detection** — train Graph Neural Network on payment graph to embed customers; outliers = anomalous | Fraud / AML | ★★★ | P3 | Very High | ✅ Yes | 🔷 | 🔭 Future | Needs labeled training data (SAR list); GPU pipeline for inference; model explainability for compliance; productionization path complex |
| 17 | **Link Prediction (Future Relationship Forecasting)** — predict which customers are likely to form new PAYS relationships; used for network expansion or anomaly pre-alerting | TM Sales, Fraud | ★★ | P3 | Very High | ✅ Yes | 🔷 | 🔭 Future | Needs historical edge creation data; positive/negative sampling strategy; class imbalance; no clear deployment path yet |
| 18 | **Full Payment Ecosystem Intelligence** — end-to-end view: PNC Customer ↔ Counterparty ↔ Financial Institution (CptyFinEntity) | Correspondent Banking, Liquidity | ★★★ | P3 | Very High | ❌ Not yet (awaits PAYS_CPTY + CptyFinEntity) | 🔷 | 🔭 Future | Blocked on two data ingestion milestones; counterparty name quality; hundreds of millions of nodes require partitioned traversal |

---

## 4. Phased Roadmap

### Phase 0 — Demonstrate & Impress *(Current, Q1 2026)*

**Goal:** Show Treasury Management teams what graph-native analysis can do that tabular tools cannot. Build credibility and buy-in. Surface quick wins.

| Deliverable | Description | Target Audience |
|---|---|---|
| Enhanced Graph Explorer v1 | Hub exclusion, rail filtering, timeframe selection, parallel vs. aggregated edges | TM Sales, Corporate Analytics |
| Motif Finder Demo | Funnel/pass-through visualization with PyViz; show the visual "funnel collapse" | Fraud, AML, TM Leadership |
| Label Diffusion Demo | Ranked customer list from seed IDs; present concept, flag data security concern | Fraud Team |
| Payment Rail Distribution Dashboard | Bar/line charts of ACH vs. Wire vs. R2P vs. Check by customer segment and time | Payment Operations |

**Key risk:** Hub nodes (~100K degree) break visualizations. Mitigation: build and cache hub exclusion list from precomputed degree metrics before demos.

---

### Phase 1 — Treasury Value Layer *(Q2–Q3 2026)*

**Goal:** Deliver measurable value to Treasury Management's core workflows. Transition from demo to analytical tool used regularly by at least one team.

| Deliverable | Description | Data Dependency |
|---|---|---|
| Payment Rail Shift Monitor | Monthly comparison of channel mix per customer; flag deviations by NAICS peer group | PAYS (available) |
| NAICS Segmentation Module | Cluster payment behavior by industry; compare intra- vs. cross-industry flow dominance | PAYS + NAICS cleaning |
| Corporate Client Relationship Scorer | Centrality + volume + diversity score; export ranked list for TM sales | PAYS (available) |
| Geospatial Payment Corridor Map | Choropleth + flow arcs by customer geoLocation; filterable by NAICS and rail | PAYS + geoLocation |
| Ring & Layering Detector (v1) | Cypher-based pattern queries with time-window constraints; return candidate list + viz | PAYS (available) |
| Hub Node Registry | Identified, labeled, and scored list of hub nodes for use across all modules | Precomputed metrics |

**Architecture note for Phase 1:** All modules remain Streamlit + Neo4j (Cypher). Begin designing a **Python API layer** (FastAPI) to decouple business logic from Streamlit UI in anticipation of dev team handoff.

---

### Phase 2 — Ecosystem Expansion *(Q4 2026 – Q1 2027)*

**Goal:** Expand the graph with PAYS_CPTY and CptyFinEntity data. Unlock counterparty-level intelligence. Begin community detection and cross-selling foundations.

| Deliverable | Description | Data Dependency |
|---|---|---|
| Counterparty Ecosystem Viewer | Bipartite viz: PNC Customer ↔ Counterparty; shared counterparty detection | PAYS_CPTY ingestion ✅ |
| Interbank Flow Dashboard | Flow analysis to/from known financial institutions | CptyFinEntity linkage |
| Community Detection Module | Louvain/Leiden on PAYS graph; label communities by NAICS + geography | GPU server; full PAYS |
| Liquidity Cycle Profiler | Identify clients with regular inflow/outflow cycles; flag deviations | PAYS multi-year |
| Cross-Selling Prototype | Graph-similarity candidates using community + centrality features | CRM ground truth needed |
| Python API Layer (v1) | FastAPI endpoints wrapping core graph queries + algorithms; dev team integration | Architecture investment |

---

### Phase 3 — Predictive & ML Intelligence *(2027+)*

**Goal:** Apply GNN and graph ML to encode the full PKN into embeddings. Enable predictive use cases: anomaly detection, link prediction, product recommendation at scale.

| Deliverable | Description | Dependency |
|---|---|---|
| GNN Anomaly Detector | Node2Vec or GraphSAGE trained on PKN; outlier scoring for AML | Labeled data (SARs); GPU pipeline |
| Behavioral Drift Detector | Graph-diff engine comparing monthly snapshots; flag structural change | Multi-year snapshot archive |
| Link Prediction Engine | Predict new PAYS relationships forming; use for TM sales targeting | Historical edge creation log |
| Full Ecosystem Intelligence | End-to-end PNC ↔ Counterparty ↔ FinEntity traversal and analytics | All data milestones complete |
| Dev Team API Handoff | Full productionization of Phase 1–2 algorithms as versioned APIs | Phase 2 API layer maturity |

---

## 5. Architecture

### Current Architecture (Phase 0)
```
Neo4j (PKN)
    │
    ▼ Cypher via neo4j Python driver
Pandas DataFrame
    │
    ▼
NetworkX Graph
    │
    ▼ Node/edge styling
PyViz / Streamlit UI
─────────────────────────
Hadoop / Impala (Lab Tables)
    │
    ▼
Pandas / snapshot-based algorithms
(Label Diffusion, Motif Finder)
```

### Target Architecture (Phase 1–2)
```
Neo4j (PKN) ◄──────────────────────────┐
    │                                  │
    ▼ Cypher                           │ Write-back (scores, labels)
Graph Query Layer (Python)             │
    │                                  │
    ▼                                  │
FastAPI (Python API)  ◄── Internal Web Framework (Dev Team)
    │
    ├── /graph/explore        → ego-graph, neighbors
    ├── /graph/motif          → funnel/ring/layering patterns
    ├── /graph/score          → centrality, relationship scores
    ├── /graph/monitor        → rail shift, behavioral drift
    └── /graph/community      → segmentation results
    │
    ▼
Streamlit (Prototyping UI)
─────────────────────────
Hadoop / Impala (Lab Tables) — precomputed node metrics
    │
    ▼
Snapshot graph (NetworkX / GPU-accelerated)
    │
    ▼
GNN / PageRank / Community Detection (GPU Servers)
```

### Key Architectural Decisions

| Decision | Recommendation | Rationale |
|---|---|---|
| Hub node exclusion | Cache hub list (degree > 10K) in Impala; inject as exclusion filter in all Cypher queries | Prevents query timeout and viz pollution |
| Edge aggregation | Always offer both modes: single aggregated edge + parallel monthly edges | Different use cases need different views |
| Time filtering | Always filter on `time_key` range before traversal | Multi-layered graph; unbounded queries will time out |
| Python API layer | Build FastAPI service early (Phase 1) | Critical for dev team handoff; avoids rewriting everything in another language |
| GPU-accelerated algorithms | Use cuGraph (RAPIDS) for community detection and PageRank at scale | 10M+ nodes + 100M+ edges; NetworkX will not scale |
| Snapshot vs. live | Keep snapshot (H2 2025) for heavy algorithms; use Neo4j live for exploratory queries | Balance freshness vs. compute cost |
| Sensitive data | Do NOT store SAR/seed files in app; implement server-side secure file ingestion endpoint | Current blocker for Label Diffusion productionization |

---

## 6. Data Availability Timeline

| Data Asset | Status | Impact on Use Cases |
|---|---|---|
| PAYS (Jan 2024 – Dec 2025) | ✅ Complete | Enables all P0/P1 use cases |
| CPTY_PAYS | ✅ Ingested | Counterparty inbound analysis |
| PAYS_CPTY | ⏳ Upcoming (months) | Unlocks full counterparty ecosystem (UC #11, #18) |
| CptyFinEntity linkage | ⏳ Future release(s) | Unlocks interbank intelligence (UC #12, #18) |
| Precomputed node metrics (Impala) | ✅ Available | Hub exclusion, Motif Finder, Label Diffusion |
| Labeled risk data (SARs) | ⚠️ Access gated | Required for GNN training (UC #16) |

---

## 7. Cross-Cutting Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Hub node pollution** in queries/viz | High — breaks all graph modules | Build and cache hub exclusion registry; expose toggle in UI |
| **Query timeout** on unbounded traversals | High — Neo4j will not return results | Always enforce time_key range + max hops + amount threshold |
| **Sensitive data (SARs)** in Streamlit | High — compliance/security violation | Design secure server-side ingestion endpoint; no file uploads to browser |
| **PAYS_CPTY ingestion delay** | Medium — blocks Phase 2 counterparty use cases | Proceed with CPTY_PAYS-only analysis; design schema to be symmetrical |
| **NAICS data quality** (-1\|UNKNOWN, ******) | Medium — degrades segmentation quality | Build NAICS imputation logic using payment behavior (graph-based NLP or similarity) |
| **Dev team handoff complexity** | High — Python graph algorithms hard to recreate in another framework | Build FastAPI layer early; document all algorithm APIs; prototype API in Phase 1 |
| **Scalability of community detection** | High — Louvain on 10M nodes + 100M edges will OOM on CPU | Use cuGraph on GPU servers; partition by time_key window first |
| **Explainability for compliance** | High — GNN black-box outputs not audit-ready | Pair GNN scores with rule-based explanations; graph motif as evidence |

---

## 8. Summary: Quick-Reference Priority Matrix

| Priority | Use Cases | Timeline | Notes |
|---|---|---|---|
| **P0** — Do now | #1 Enhanced Graph Explorer, #3 Funnel/Motif, #4 Label Diffusion, #2 Rail Monitor | Q1 2026 | Already built or near-complete; focus on polish + hub exclusion |
| **P1** — High value, unblocked | #5 NAICS Segmentation, #6 Ring Detection, #7 Layering, #8 Geospatial, #9 Client Scoring, #10 Liquidity Patterns | Q2–Q3 2026 | All use PAYS data (available); medium complexity; highest TM value |
| **P2** — Awaits data | #11 Counterparty Ecosystem, #12 Interbank, #13 Community Detection, #14 Cross-Selling, #15 Behavioral Drift | Q4 2026 – Q1 2027 | Blocked on PAYS_CPTY / CptyFinEntity; begin architecture now |
| **P3** — Research / ML | #16 GNN Anomaly, #17 Link Prediction, #18 Full Ecosystem Intelligence | 2027+ | Requires labeled data, GPU pipeline, and API productionization maturity |

---

*Document prepared for internal use — PNC Treasury Management, Data Science*
