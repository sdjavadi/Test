# PKG contagion phase 1 — findings (v3 to v4.2 runs, 2026-11-14/16)

Notebook `pkg_contagion_p1.ipynb`, data 2024-01 → 2026-08, events 2025-01 → 2026-05. Spec and build notes: Claude Doc "PKG Contagion Phase 1 — Signal-Panel Spec". Effects are event minus 3 matched controls (same month, NAICS2, inflow decile, another master), cluster bootstrap by master. v3.3+ writes `p1_report.html` to the output folder.

**Words for repeating payments (v3.9, used across PKG from now on).**
- **Steady:** paid in ≥ 8 of the last 12 months and ≥ 4 of the last 6, at a stable monthly level, whatever the days. This study's "regular payer".
- **Recurring:** paid in ≥ 4 of the last 6 months (customer metrics `rec_*`, the outgoing split of this study).
- **Scheduled:** the periodicity tables found a rhythm (daily, weekly, biweekly, monthly, quarterly) and can say when the next payment is due.
- Avoid "regular" (ambiguous) and "casual" (a steady multi-million relationship can be unscheduled).

**Event definition.** Two levels.
- Stream level: a steady payer breaks when its net shortfall over e−1..e+1 is ≥ 50% of its expected amount (stop, skip, short), or grows when it pays ≥ 50% above expected in e and e+1. A new payer counts only when paid in e, e+1 and e+2 after 6 silent months.
- Customer level: lost dollars minus gained dollars ≥ 10% of the customer's baseline monthly inflow from all payers; headline = 20%+, operating customers, non-hub payers (PNC entities count as hubs; own accounts at other banks excluded as payers).
- Second definition on all inflow: total inflow ≥ 30% below (above) its 6-month average over e and e+1, with e−1 near normal.
- Coverage: TM organisations above the inflow floor without any steady payer are 16.6% of organisations but 2.2% of inflow (2026-08).

## Events
- 356M steady stream-months; 44.7M breaks, 25% removed as timing shifts; ~607K stream events cancelled as family moves; 432K related-payer stream-months dropped.
- Headline: ~47.6K loss and ~21.3K gain events; payer-wide only ~4% / ~6% (gates fail for a payer-wide headline). 15% share their main payer and month with another event.
- Pre-trend gates: loss outgoing dollars −7.9% at month −1 (outflow starts falling before income), gain incoming −13.6% at month −1 (part of a gain is catch-up after a missed month).

## What a shock changes (headline, month +3, loss / gain)
| Outcome | Loss | Gain |
|---|---|---|
| Incoming dollars | −38% | +32% |
| Outgoing dollars | −28% | +23% |
| Outgoing dollars to recurring payees | −33% | +14% |
| Outgoing dollars to other payees | −12% | +26% |
| Average balance | −26% | +27% |
| Recurring payees not paid | +5 pp | n.s. |
| TM revenue, trailing 12m | −3% | +6% |
| PD, default, past due | no clear move in 6 months | past due −0.2 |

**Pass-through** (outflow change ÷ inflow change, +3): loss 67%, gain 75%; robust to payer-month weights and payer clusters. All-inflow events: loss 60%, gain 68%. A loss travels down the customer's recurring supply chain first.

## Per 10% of income (§5e regression, average customer, +3)
- Loss: income −7.7%, outflow −5.6%, recurring payees −8.4%, other payees −1.3%, balance −5.0%, recurring payees unpaid +0.85 pp.
- Gain: income +8.8%, outflow +6.1%, recurring payees +4.7%, other payees +6.6%, balance +6.0%.
- Traits (loss outflow, low → high): bigger events pass on proportionally less; stops more than shortfalls; higher steady share of income passes on less; balance buffer absorbs; customers with money in from own accounts elsewhere pass on more. Gains: new payers pass on far more than existing payers growing.

## Self-payment (§5f)
- 8% (9%) of TM organisations with money in (out) from own-name accounts at other banks; large 34% / 35%.
- Losses with self-payment before are larger (income −46% vs −38%, outflow −44% vs −26%): multi-bank customers shifting activity away from PNC.

## Order (§5b)
- Losses: outgoing payment count, days with payments, payees paid and one-off spending move ~3 months before; recurring payees −2; inflow, balances at 0. Payer-wide non-hub losses: a 1–2 month lead.
- Open: the answer sheet lists incoming dollars at onset −3 for single-link losses; check the §5b onset table before writing a timing claim.

## Who absorbs and who spreads (§5c)
- Balance buffer low / middle / high third pass on 91% / 74% / 68%; recurring payees unpaid +11 / +4 / +2.5 pp.

## Seasonality, payer cadence, irregular income (§5g, v3.8)
- **Seasonality small:** ~7% seasonal excess for losses (~5% gains). Without repeats pass-through 69% (all 67%). Repeats pass on less: an expected loss is absorbed.
- **Cadence matters:** losing a daily or weekly payer passes on 79%; monthly 56%; not scheduled 67%. Monthly gains are hardly passed on.
- **Irregular income absorbs better:** low third of irregular share passes on 73%, high third 57%.

## Event definitions (§5h, v4.0 / v4.2)
Loss definitions, same cell-mean controls (same month, sector, inflow decile, no loss under any definition), no netting of gains, consecutive months can repeat (so "current" = 153K events, pass-through 60%, not the headline 67%). Compare rows with each other.
| Definition | Events | Income | Outflow | Recurring payees | Pass-through | Still down 20%+ at +3 |
|---|---|---|---|---|---|---|
| current (steady 8/12, 50%, 20%) | 153K | −54.5% | −37.5% | −50.2% | 60% | 49% |
| recurring 4/6 | 343K | −49.3% | −28.2% | −29.9% | 49% | 50% |
| loose 3/6, average level | 346K | −52.3% | −33.2% | −35.9% | 54% | 52% |
| long tenure 11/12 | 81K | −59.7% | −46.8% | −59.9% | 70% | 51% |
| shortfall 30% / 80% | 196K / 100K | −48.4 / −63.4% | −32.0 / −46.1% | −45.4 / −57.6% | 58% / 61% | 48% / 50% |
| stops only | 46K | −80.3% | −66.1% | −74.5% | 66% | 54% |
| stops after 11/12 | 23K | −86.8% | −77.1% | −84.2% | 73% | 55% |
| customer 10% / 30% | 251K / 110K | −38.9 / −63.6% | −27.3 / −43.8% | −42.8 / −54.7% | 65% / 57% | 45% / 52% |
- Every definition: large, significant effects (pass-through 49–73%). **Tenure drives pass-through**: losing an established relationship passes on more and cuts the supply chain harder (buy-till-you-die intuition confirmed). Looser rules double the events but only 35–45% overlap with the current rule and pass on ~50%: mostly noise. Stops > shortfalls; bigger shocks pass on proportionally less. About half of events are dips under any definition.
- 11th definition (surprise, v4.2 run with the v1.2 table): pass-through 96%, still down at +3 44% (lowest of all). Event count and effects not yet reviewed. Treat with caution: the surprise event is very sensitive to the amount-variance assumption (see below).

## Edge-state benchmark (`pkg_edge_state_benchmark.ipynb`, 10% sample of TM organisations, train as-of ≤ 2025-10, test later)
- v1.0 dropped every stream from another PNC customer (empty own-account flag treated as own account). Fixed in v1.1: 7.54M streams, int segments 0.57M.
- BG/BB per segment: α, β < 1 (relationships mostly near-always or near-never pay); a live relationship pays ~41% of months, ends ~3% a month (1M+ outside payers 51%, 1.3%; int 100K–1M 55%, 1.2%).
- P(pays next month), AUC / log loss: steady rule 0.877 / 0.52; **BG/BB 0.906 / 0.262**; history logistic 0.895 / 0.263; history + BG/BB 0.911 / 0.250; + network 0.914 / 0.246. BG/BB alone predicts 21.3% paying vs 18.2% observed; full model calibrated by decile.
- **BG/BB generalises across relationship types:** within-class AUC 0.73–0.79 for steady, frequent-uneven, occasional and rare.
- **Network inputs:** lift AUC +0.003, log loss −0.0045. Strongest: customer's other streams missing (−0.37 per sd, present 90%), customer's income ratio (+0.19), payer missing its other PNC payees (−0.16, present 18%). The payer's own income (upstream shock) is visible for only 3% of streams and adds ~nothing: most payers are outside PNC.
- **Amounts are the hard part.** Next amount when it pays: median of last 3 WAPE 26% (came ÷ predicted 1.10); regression on logs 42%; v1.1 regression with smearing 125% (came ÷ expected 0.45, a bug). Dollar-weighted, the next amount of streams with a median under 10K is ~2× that median: the dollars of small streams come from occasional big jumps (lumpy payments), which history cannot time.
- **Surprise as an event is unstable.** v1.2 (median × segment factor, 3-month level calibrated): whole-population came ÷ expected 0.87–0.99 (gate PASS), but test-month level drifts 0.74 → 1.00, amount variance hits the cap for most segments, and the event (≤ −20%, z ≤ −2) fires in 0.6% of customer-months (v1.1: 28%) and catches 2% of current-like events. One assumption change moves it by 40×: not usable as a binary event.

## Status (2026-11-16)
- Descriptive study complete; score prototype (credit warning useful, income flag an explainer). Findings hold across 10 hand-built definitions.
- Stuck point: tuning a universal binary event (surprise) through amount and variance assumptions. Proposed way out: drop binary events for phase 2; use the continuous deviation (came − expected per customer-month) with month fixed effects, and estimate pass-through as a slope with tenure, cadence and buffer interactions.
- `pkg_regularity_coverage.ipynb` (see `PKG_regularity_coverage.md`): periodicity misses the business middle; revisit before relying on it.
