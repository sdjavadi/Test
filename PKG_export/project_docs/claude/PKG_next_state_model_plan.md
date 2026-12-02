# PKG next-state model — parked plan (2026-11-16)

**Status: parked.** Come back after, in this order: (1) missing-data investigation, (2) slimmer metrics, (3) periodicity v1.3, (4) network metrics (F3) and location metrics (F2). Then build once, on the re-measured inputs. Horizon: **one month ahead**.

**Goal.** Predict each TM organisation's state next month from everything known at the end of this month: first a gradient-boosted model (GBM) on customer-month features, then a GNN that learns to weight each incoming stream by its sender's attributes. The GNN must beat the GBM with neighbour features to earn its place (embedding lift test, opportunity map #17). The same model answers the liquidity team's next-month inflow / outflow ask.

## What happens to the current notebooks
| Notebook | Status | What carries forward |
|---|---|---|
| `pkg_contagion_p1` v4.2 | Frozen as the phase 1 deliverable (report `p1_report.html`) | Findings below; events become **test slices** (shock months) and the source of the pass-through check; not model inputs |
| `pkg_edge_state_benchmark` v1.2 | Frozen | BG/BB fit per segment and the (segment, x, t_x, n) lookup become the BG/BB feature builder; §6 deviation table becomes a continuous feature; binary surprise event retired |
| `pkg_regularity_coverage` v1.0 | Input to slimmer metrics and periodicity v1.3 | History classes (steady, scheduled, frequent-uneven, occasional, rare) as feature buckets |

Open items from phase 1 to settle when slimming: onset timing claim (§5b, incoming at −3 for single-link losses), names for ~16K outside payers (`pkg_cpty_entity_dim` keyed by ent_id ≠ ent_l2), surprise row in §5h (pass-through 96%, not reviewed), app wording (steady / scheduled / occasional / rare).

## Lessons from phase 1 and the benchmark, as design choices
1. **Pass-through is 50–70% and asymmetric** (loss 67%, gain 75%; new payers pass on more than growing ones): separate features for shortfall and excess, not one signed number.
2. **Bigger shocks pass on proportionally less:** model ratios / logs; trees handle the curvature.
3. **Tenure drives pass-through** (11 of 12 then stop: 73% vs recurring 4/6: 49%): split inflow dollars by relationship tenure / strength (BG/BB below).
4. **Cadence matters** (daily / weekly 79%, monthly 56%): split inflow by cadence.
5. **Balance buffer absorbs** (91 / 74 / 68% by buffer third): balance ÷ monthly outflow, days negative.
6. **Irregular income absorbs better:** irregular share of inflow as a feature.
7. **Outflow moves before inflow** (outflow −7.9% at month −1; payment count, days with payments and payees paid ~3 months before): lags 1–3 of own outflow, count and payee breadth.
8. **About half of losses recover by +3; gains follow a dip** (catch-up): last month's and last 3 months' deviation, so the model can learn reversal.
9. **Seasonality small (~7%) but real:** month of year, same month last year ratio.
10. **Second hop peaks at month +1:** fits a one-month horizon; payee-side features matter.
11. **Strongest network signal is the customer's own other streams going missing** (−0.37 per sd); payer missing its other PNC payees next (−0.16).
12. **Payer income is visible for 3% of streams only:** describe payers by their PNC-facing behaviour (breadth, trend, missing payees, stress flag), not their income.
13. **Keep special payers apart:** hubs / PNC entities, processors, related payers, own accounts at other banks, timing shifts (25% of breaks), family moves.
14. **Amounts are lumpy:** small streams' next amount ~2× their median, dollar-weighted. Median of last 3 beats mean and regression; use log ratios as targets; report error by size band.
15. **Credit barely moves in 6 months** (PD n.s.; past-due switch-on rare): at one month, expect little; keep as a separate yes/no target and judge by top-1% hit rate, not AUC.
16. **Upstream / self-payment:** money in from own accounts elsewhere changes behaviour (multi-bank customers); selfpay features.

## BG/BB as feature engineering (yes)
Per stream from the benchmark lookup, then summed per customer and month (both incoming payers and outgoing payees):
- **Expected dollars next month:** Σ P(pays) × median of last 3 paid; split by history class, cadence, int / ext, sender industry.
- **Deviation:** came − expected this month and over the last 3 months (shortfall and excess separately), and as a share of usual inflow.
- **Dollars at risk:** Σ (1 − P(alive)) × usual amount; dormant-but-alive mass.
- **Uncertainty:** Σ P(1 − P) × amount² (spread of next month's inflow).
- **Strength-weighted concentration:** HHI of expected dollars, share from the top expected payer.
- **Payer health:** per payer, average P(alive) across its PNC payees; per customer, expected dollars from payers whose health is falling.
- Fit BG/BB parameters on training months only; trees do not need P calibrated.

## Feature inventory to revisit (source → family)
- **Customer metrics v3** (`pkg_cust_metrics_monthly_v3`, ~120 columns): flows by scope, breadth, concentration, churn, recurring standing / broken, banks, self-pay, composition, rails. Slim first.
- **Periodicity v1.3:** scheduled dollars by cadence, next due date vs month end, on-time rate, amount spread.
- **Regularity classes** (coverage notebook): steady / scheduled / frequent-uneven / occasional / rare dollars.
- **BG/BB:** as above.
- **Counterparty metrics** (`pkg_cpty_metrics_monthly`): payer / payee size, breadth, trend, entity type; NAICS (imputed, #5).
- **Network metrics (F3, to build):** degree, PageRank / centrality, second-hop exposure, share of inflow from stressed payers (contagion §7c).
- **Location metrics (F2, to build):** customer and counterparty region, distance, regional shocks.
- **Deposits** (`lap_dsi_universe_optimized`): average / lowest balance, days negative, buffer ratio.
- **Credit** (`cdm_customer_fact_v`): PD, DPD, DHE, exposure.
- **TM revenue, products (F5 requested).**
- **Customer static:** NAICS, size, party type, family size, tenure at PNC.
- **Seasonality:** month of year, same month last year.

## Targets (one month ahead, change against own baseline)
Inflow; total outflow; outflow to recurring payees; average balance; net flow; days with negative balance; credit switch-on (yes / no, rare).

## Evaluation
- Time split (train ≤ a cut month, test later); group by master power id.
- Baselines: last month carried forward; own-history-only GBM. Report network lift separately.
- Slices: all customer-months; phase 1 shock months (loss and gain events); size bands; history classes.
- Mechanism check: cut inflow 10% and read predicted outflow change; should land near 50–70% and vary with tenure, cadence and buffer.

## GNN (after the GBM)
Single step first: attention over a customer's incoming streams, with edge features (BG/BB P, amount, tenure, cadence) and sender features; predict the customer's next-month state. Whole-network rollout only after that works. Check GPU / PyTorch Geometric availability on the cluster. Median counterparty degree ~1 and external senders seen only through their PNC payments.
