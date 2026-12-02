---
name: learnings
description: PKG validated findings, data constraints, and modeling verdicts that would be costly to relearn
sources: [backfill]
aliases: []
---

## Data constraints

- [stated] Pre-2024 data is excluded as unreliable — a permanent constraint motivating difference-in-differences normalization rather than long historical baselines
- [stated] The graph is 82% individual/household nodes at P99_9 — earlier geographic and TM analyses were run on a predominantly retail population; the B2B subgraph (~300K nodes) is the correct TM-relevant target
- [stated] Coverage gates apply to all analytics: ~12% of the deposit book is graph-visible; coverage must be reported separately from findings and never conflated with signal quality
- [stated] `naics_observed` and any future `naics_imputed` must remain permanently separate columns to avoid circularity
- [stated] The NAICS field is a composite `code|description` string with placeholders injected by Cypher coalesce; entity_type (not placeholder presence) determines classification precedence

## Graph methodology

- [stated] Hub removal is critical before any network analysis
- [stated] Percentile-based hub detection fails when hubs cluster at similar degree; the median-multiple rule (15× median degree) is more robust
- [stated] Carrier↔law-firm payment direction is the subrogation signal (firm→insurer = recovery, insurer→firm = defense panel) — opposite logic from carrier↔carrier balanced reciprocity

## Monthly-granularity limitations

- [stated] Check kiting detection is candidate-generation only (not confirmation) at monthly aggregation
- [stated] Continuous-time GNN methods (TGN, TGAT, JODIE) are architecturally mismatched to the snapshot structure
- [stated] The 5×5 rail conversion matrix is killed: at monthly aggregation, proportional attribution reduces it to the outer product of already-stored marginals — no additional information

## Attrition findings (validated)

- [stated] `fin_out_n` (distinct institutions paid) is the best single signal at every horizon
- [stated] Defensible payment lead over balance is 2 months on dense features
- [stated] An unweighted combined score never beats `fin_out_n` alone; the stacking verdict is only proven for unweighted count
- [stated] Fewer payments (not smaller ones) drives volume decline
- [stated] Net-flow-negative share climbs monotonically
- [stated] Cheque and RTP go first; ACH is the sticky rail
- [stated] The incumbent 30% balance-decline rule fails entirely for ~36% of attriters

## Bug classes

- [stated] ORIGIN_START bug class: rolling-origin loops require offset-from-minimum month indexing, not absolute month index values; assertions should catch this loudly
