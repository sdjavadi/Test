# PKG suspicious-activity module — v2 spec (prototype)

Built by `pkg_fraud_signals_v2.ipynb` from `pkg_cust_metrics_monthly` (pass-through, funnel, spike), `pkg_edge_daily`
(split payments), `pkg_cust_pair_month` (round-trip, corporate-family flows) and deposit balances
(`dsihd01p_dsi.lap_dsi_universe_optimized`, pass-through only). Writes `pkg_fraud_signals`, `pkg_fraud_history`,
`pkg_fraud_evidence` in `bdahd01p_dlcdi1_cdi_tm`; §8 of the notebook holds diagnostics. Intermediates are written to
`_tmp_pkg_fraud_*` parquet folders and read back (keeps Spark plans short; v2's first run hit driver heap without it), then deleted.

**Status of a flag:** a payment pattern worth a review, not evidence of wrongdoing. Not to be discussed with the client.
App access restricted to Compliance / AML and leadership (tipping-off risk).

## Screening
TM organizations with money in + out ≥ $300k over 3 months. Left out: individuals, PNC's own entities, banks and bank
holding companies, payment processors, payroll companies, Fannie Mae / Freddie Mac / Home Loan Banks, public administration.
Money moved within the corporate family (same master power id) and to own accounts elsewhere is removed before
pass-through and funnel.

## Patterns
| Pattern | Rule | Score |
|---|---|---|
| Pass-through | in ≈ out ≥ 90% (3 mo), ≥ 85% in 2 of 3 months; balance ≤ 5 days of inflow and ≥ $1k | pass-through, turnover, flow percentiles |
| Funnel | ≥ 20 payers/mo; ≥ 10 payers per payee; top recipient ≥ 50%; in ≈ out ≥ 70% | fan-in, concentration, ticket-ratio percentiles |
| Split payments | ≥ 10 payments within 10% under $10k; ≥ 3× under vs over; z ≥ 4; ≥ 3 split days | lopsidedness, count, split days |
| Sudden spike | month ≥ $250k, ≥ 10× normal, ≥ 50% new counterparties; normal month ≥ $25k, active 5 of prior 6 | jump size, new share (law firms, trusts, landlords × 0.6) |
| Round-trip | ≥ $250k and ≥ 25% of money out comes back; hub counterparties (two-way with ≥ 10 PNC clients) and finance/insurance left out | 50 + share + flow pctl (processors × 0.5) |

Peers: size band × industry (NAICS 3 → 2, else whole size band). Tiers by review capacity, per pattern and month:
High = top 50 scoring ≥ 70, Elevated = next 150 scoring ≥ 50, rest Watch.

## History
- v1 real run (2026-08): 156k screened, 9,155 flagged, 89% High. Drivers: spikes from entities with no payment history
  (60% of spikes; client-tenure shortcut), individuals, PNC's own entities and processors/government/GSEs at the top of
  dollars, intra-family cash concentration and swept accounts in pass-through, hub relationships in round-trip.
- v2 real run (2026-08): 132k screened; per typology 0.2–0.5% flagged (pass-through 491, funnel 675, split 269,
  spike 719, round-trip 484); ~50 High and ~150 Elevated per typology. Family-flow and zero-balance blocks gone; spikes
  all have 4–6 active months and a ≥ $10k normal month. Remaining noise is industry-level ordinary business (below).

## 📌 Pinned for later
- Funnel: down-weight when the main recipient is a common aggregator (physicians, dentists, religious orgs, landlords dominate funnel).
- Very large corporates (top size band, near-zero days held: treasury structures) still reach High in pass-through/funnel.
- Round-trip still catches gas stations (fuel brand both ways), utilities, universities/health systems.
- Spike: trusts/estates, law firms, landlords still lead (discounted, not excluded).
- Possible coverage change around 2026-06 (cohort active in exactly 2 of the prior 6 months).
- Balances per power id vs flows per payment entity.
- Sole proprietors may sit under individuals; name/NAICS-based exclusions.
- Capacity and thresholds to agree with Compliance; cycles longer than 2 nodes.
