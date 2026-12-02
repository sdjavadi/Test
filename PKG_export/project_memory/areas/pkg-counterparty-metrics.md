---
name: pkg-counterparty-metrics
description: PKG counterparty metrics, entity map v2, canonical FI (bank names) in cdi_tm — tables, rules, results, lessons, next steps (Oct 2026)
sources: [cowork]
aliases: [cpty metrics, pkg_cpty_metrics_monthly, canonical FI, pkg_fi_canonical, pkg_fi_routing, entity map v2, pkg_cpty_entity_map_v2, counterparty metrics]
---

## Tables and notebooks (cdi_tm, built 2026-10-17/18, history 2024-01 → 2026-08)
- [stated] `pkg_cpty_entity_map_v2.ipynb` → `pkg_cpty_entity_map_v2` (typer v2 name_class: business/person/bank/unknown/numeric_name/placeholder/no_name; ent_l2 merges N:/F:/D:); has some duplicate cpty_ids, so always reduce to one row per id (lowest ent_l2); source of duplicates not yet traced (map v1 or cpty_dim)
- [stated] ent_l2 merge rules (business keys = cleaned name, legal words removed): N: = across FIs when the key has a distinctive word (≥ 4 letters, used by ≤ DF_MAX = 300 distinct keys, not a first name / legal / org / generic word) or averages ≥ CONC_MIN = 20 ids per FI, rule business_name; F: = within one FI only (md5(key | FI)), rule business_name_fi, for generic keys like FIRST BAPTIST CHURCH; D: = digit-only names on digits + FI, rule numeric_fi; people, banks, placeholders stay at ent_l1. Names shown for an entity come from pkg_cpty_month per account, so one account can carry several payee names (e.g. SNECMA and SAFRAN AIRCRAFT ENGINES on one Société Générale account). Known gap in [[pkg-open-problems]]: brands named after people (HARLEY-DAVIDSON) stay split per bank
- [stated] `pkg_fi_canonical.ipynb` → `pkg_fi_routing` (canonical name per routing = its latest-month name, spellings unified within a routing only) and `pkg_fi_name_map` (raw → canonical only when one canonical holds ≥ 90% of the name's $; ambiguous names like FIRSTBANK, PREMIER BANK, CHOICE kept raw); canonical FI = routing prefix → name map → raw name
- [stated] FI rules: FI_FIXES = {ALLLY BANK → ALLY BANK}; fintech partner names ("… WITH UMB BANK") and "X ADO / A DIVISION OF Y" map to the bank; truncated parent names completed (TOWNEBAN → TOWNEBANK); §4b checks all months and §4b-3 labels each remaining bank swap as a counterparty moving its account or a bank rename
- [stated] `pkg_cpty_metrics.ipynb` → `pkg_cpty_entity_dim`, `pkg_cpty_metrics_monthly` (98 columns, partitioned by month), `pkg_cpty_metrics_dictionary`; resumable (signature markers, steps saved to disk, exact reconciliation per month to edge totals)
- [stated] Eligibility: ≥ $10k both directions over trailing 12 months on ent_l2 → full metric set; slim row for every entity active this month or last; name class and hub tier are labels only; direction is the counterparty's view (_in = receives from PNC customers)
- [stated] Handoff for the next phase saved as project doc `claude/PKG_customer_metrics_v3_handoff.md`

## Results
- [stated] All 32 months built and reconciled exactly; 5–17 min/month; ~60–64M entity rows/month, eligible levels at 16–18M/month from 2025 (≈ 99% of $); median eligible degree is 1, so hub_med15 is uninformative (use hub_tier, exact P99/P99.9/P99.99 cut-offs)
- [stated] Top entities 2026-08: Visa/Mastercard settlement, Stripe (pays 51K PNC customers), ADP, Paychex, Dayforce, Paycom, Empower, Fannie Mae, Home Depot — processors already visible for TPPP prospecting
- [stated] Canonical FI removes 0.8–1.4% of lost-bank events per month across all months; big renames handled (Comerica→Fifth Third, Cadence/Veritex→Huntington, Webster→Santander, HTLF→UMB, Umpqua/Pacific Premier→Columbia, Ent→Wings, Marine Bank→ELGA, Dogwood→TowneBank); remaining swaps are single counterparties moving banks (ClickPay, Cinergy Metronet, AFBA, Credibly) and are left as real
- [stated] Underlying lost-bank rate is ~0.8 per TM customer link per month (intermittent payments), so attrition should use recurring-bank breaks rather than month-to-month losses
- [stated] Open checks: monthly $ jump in 2026-07/08 ($3.39T/$2.90T vs ~$1.6–1.9T, e.g. "Instl Red Same Day Wire" at BNY Mellon $187B to one customer); Fannie Mae split into business and bank entities; PNC's own entities to exclude from prospect lists; sector columns ~99% NULL by design (need ≥ 5 valid-NAICS customers)

## Lessons (apply to every metrics build)
- [stated] Lookups joined to edge rows must be one row per key (duplicate map ids inflated 2024-01); picks must be deterministic and materialised once (a max_by tie evaluated twice duplicated entities); tail percentiles computed exactly (approxQuantile 1e-4 is as wide as the P99.99 tail); settle inputs (FI tables, map) before long runs because any input change rebuilds from 2024-01; no `$` in Jupyter markdown

## Next (agreed direction)
- [stated] Customer metrics v3 in a new chat (canonical FI, counterparty-driven bank-change flag, map v2, hub exposure, links to the cpty table, self-transfer bank metrics), then separate tables keyed by id × month for payment frequency (daily edges), location (customer side, per locatability manifest) and network metrics (quarterly snapshots)
- [stated] Candidate products: TPPP prospect list from the cpty table (needs registered TPPP list, known processor names, target processor types), competitor-bank / self-transfer metrics, merger-disruption watch list
