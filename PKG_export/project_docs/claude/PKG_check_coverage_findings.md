# PKG check coverage — findings (pkg_check_recon v1.1, 2026-11-17)

Window 2024-01 .. 2026-10. Sources: `cdihd01p_cdi.check_master` (one row per `tran_id`, all Debit / Financial, ~35-45M items and ~100B a month), PKG (`neo4j_payments` category 7 / edges), TM channel view `cdm_tm_cor_trans_agg_v`.

## Relationship between the sources
- Every PKG check (7A, 7B, 7C) is a check_master item: same `tran_id`, amount and date (100%).
- Checks paid: check_master = view `check_disbursement_amt` (100.0% dollars, 100.1% count, 96% of customer-months within 1%). PKG holds 49.6% of dollars, 35% of count.
- Checks deposited: PKG ≈ check_master (PKG misses only 5.6%); both hold ~60% of view lockbox + remote + branch.

## Checks paid (drawer is a PNC TM customer) — the big gap
- Missing: 67% of rows, 52% of dollars, ~7.5M checks and ~22.5B a month. Small checks more often (69% under 500, 44% at 50K+).
- Almost all of it is "PNC Checks InClearing (Debit)", Image Cash Letters: PKG holds 30.8% of these rows.
- check_master has no payee for these: payee name filled on 3.7% of paid rows; the credit routing / account is a PNC clearing account (routing 620001049, a handful of accounts hold 97% of missing rows, ~10M rows each). PKG's 7B counterparty has a payee name (100%) that check_master does not carry (0%) and no account id: PKG takes the payee name from another source (likely payee positive pay) and keeps only checks that have one.
- So the missing paid checks can be added to customer outflow, but not as edges to a known payee unless another field gives the payee's bank (bank of first deposit).
- Who: 1.26M customers; 518K have no paid check in PKG at all; 680K would gain > 25% of outflow, 416K > 50%. Small customers hit hardest (under 1K a month: 62% of outflow missing; 1M+: 3%). Sectors: finance / insurance (52) holds 38% of missing dollars; largest shares of sector outflow in 11 agriculture (29%), 81 other services (17%), 72 accommodation / food (15%), 23 construction (13%). Top drawers: Progressive Casualty (95B, 26M checks, PKG sees 7%), PNC Bank entities, Empower, MassMutual, TriWest, UnitedHealthcare, ADP Client Trust, City of Cleveland.
- Mapping for the edge build: the PNC account maps to one mdm id for 100% of missing checks.

## Checks deposited
- PKG misses 5.6% (~1.4B a month); payer routing / account known (valid ABA 99.6%, ~1.36 rows per key): addable as 7C edges.
- Lockbox is not in check_master at all (lockbox-only customer-months: check_master 0.1% of view). Lockbox = 36% of view check deposits (~18B a month): the payers of lockbox checks never reach PKG. Top: WM Corporate Services, Empower, Dell, Universal Services of America, Ferguson, Penske, Aetna, Paychex, Cigna, Republic Services. Needs the lockbox source.
- Remote deposit capture is fully in check_master (103%, 96% of customer-months within 5%).
- `branch_dep_amt` is mostly checks: teller items = 87% of branch-only dollars (the rest likely cash).

## "neither" side (no power id on either side)
- 80% missing, ~24B a month: Non-PNC checks in image cash letters with no Hogan account (likely correspondent clearing for other banks) and PNC checks of non-TM customers clearing. Mostly not TM customer activity.

## Open
- Confirm the source of PKG's 7B payee names (positive pay?) and whether check_master has the presenting / BOFD bank for in-clearing items.
- Lockbox source table for remitter detail.
- Fix in the bundled rebuild: missing deposits as 7C edges; missing paid checks as customer outflow (payee unknown).
