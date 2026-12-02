# PKG signal panel — spec for approval (draft 2026-11-10)

**Purpose.** Contagion phase 1 explores which stress signals come first.
- Within one customer: does payment behaviour change before a downgrade, or the other way round? Where do deposits fit?
- Between connected customers: does a signal in a payer lead signals in its payees?

The **signal panel** is the base for both. It has one row per customer × month, with the onset flag and the underlying value of each signal. Nothing here is built until this spec is approved.

## 1. Scope

**Customers**
- TM customers with a one-to-one power ID: `is_tm` and not `pwr_shared` in `pkg_cust_dim`. That is about 1.2–1.3M a month.
- The panel key is `customer_pwr_id`, with `mdm_id` kept for joins to PKG tables.
- Credit signals only apply to customers in the customer fact with a PD (`in_cust_fact = 1` and `pd_pct_now` not null). The panel flags them as `is_rated`.

**Months**
- Onsets run 2024-07 → 2026-09.
- The 6-month baselines reach back to 2024-01 for PKG and to 2023 for TM.
- The panel ends where `pkg_tm_cust_month` ends (2026-09).
- Periodicity streams need about 4 payments before they count as regular, so 2024-07 is the first month with stable stream signals.

**Explore vs confirm**
- Customers are split into two halves by `pmod(xxhash64(customer_pwr_id), 2)`.
- We explore on half A, write down the findings, then confirm on half B.
- 2026 months are checked separately as a time hold-out.

## 2. How a signal is defined
- **State** `S(c, m)` is the signal's condition this month, with a value column kept next to it, so severity can be changed later without a rebuild.
- **Onset** = state on in month m, and off in each of the previous 3 months, while the customer was observable (data present) in those 3 months. Only onsets enter the lead–lag analysis, so persistent states such as "always late" don't count every month.
- **Declines** compare a **3-month average (m−2..m) with the 6 months before it (m−8..m−3)**. Single months are too noisy; billed and quarterly items, for example, spike.
- **Materiality floor:** the baseline must be at least 10k a month for flow and deposit signals, and expected regular dollars at least 5k a month for stream signals. Below that, the state is NULL, not 0.
- **Two severity levels.** The panel flags onsets at the moderate level. Severe onsets are derived in the analysis from the value column.

## 3. Signals

**A. Paying behaviour as payer** — periodicity v1.1, `pkg_cust_reg_stream`, `dir = out`, due streams, weighted by `exp_amt`

| id | state | moderate / severe |
|---|---|---|
| A1 pays late | dollar share of due outgoing streams with `late` or `skipped` | ≥ 25% / ≥ 50% |
| A2 pays less | dollar share with `amt_low` | ≥ 25% / ≥ 50% |
| A3 stops paying | `exp_amt` of `stopped` streams ÷ `exp_amt` of due streams | ≥ 20% / ≥ 40% |

**B. Receiving as payee** — periodicity v1.1, `dir = in`

| id | state | moderate / severe |
|---|---|---|
| B1 inflow shortfall | `received_share` (= `amt_due` / `exp_amt`) in `pkg_cust_reg_total`, ext + int | ≤ 0.8 / ≤ 0.6 |
| B2 paid late | dollar share of due incoming streams `late` or `skipped` | ≥ 25% / ≥ 50% |
| B3 payer collapse | due incoming stream `stopped` with `payer_wide`, share of incoming `exp_amt` | ≥ 10% / ≥ 25% |

**C. Flows** — customer metrics v4.1, `pkg_cust_metrics_monthly_v4`

| id | state | moderate / severe |
|---|---|---|
| C1 inflow falls | 3-month `amt_all_in` vs 6-month baseline | ≤ 0.7× / ≤ 0.5× |
| C2 outflow falls | same on `amt_all_out` | ≤ 0.7× / ≤ 0.5× |
| C3 net drain | 3-month sum of `net_flow_all` ÷ baseline 3-month inflow | ≤ −25% / ≤ −50% |
| C4 relationships break (in) | `rec_broken_amt_share_in` | ≥ 25% / ≥ 50% |
| C5 relationships break (out) | `rec_broken_amt_share_out` | ≥ 25% / ≥ 50% |
| D1 money to own name elsewhere | 3-month `selfpay_amt_out` vs baseline, and ≥ 20% of baseline outflow | ≥ 2× / ≥ 4× |

**E. Deposits** — `pkg_tm_cust_month` (leaf-account amounts)

| id | state | moderate / severe |
|---|---|---|
| E1 balance drawdown | 3-month `inv_bal` vs 6-month baseline | ≤ 0.7× / ≤ 0.5× |
| E2 accounts leaving | `n_acct_gone` + `n_acct_closed_in_month` ÷ last month's `n_acct` | ≥ 25% / ≥ 50% |
| E3 relationship gone | `cust_gone` = 1 | event |

**F. Products and TM revenue** — `pkg_tm_cust_prod_month`

| id | state | moderate / severe |
|---|---|---|
| F1 product dropped | a `tm_product` with `pxv` in each of the 3 previous months, absent 2 months running; onset at the first absent month | 1 product / ≥ 2 products or ≥ 25% of `pxv` |
| F2 TM revenue falls | 3-month Σ `pxv` vs 6-month baseline | ≤ 0.7× / ≤ 0.5× |

**G. Credit** — `pkg_tm_cust_month`, rated customers only

| id | state | moderate / severe |
|---|---|---|
| G1 PD up | `pd_pct_now` > `pd_pct_1m`. PD values, not grade codes, so no grade order is needed | any increase / ≥ 2× `pd_pct_3m` |
| G2 past due | `past_due_days` | ≥ 30 / ≥ 90 |
| G3 watchlist | `watchlist_exposure` > 0 | event |
| G4 industry risk worsening | `iris_direction` changes to the worsening value | event |
| G5 exposure up | 3-month `dhe` vs 6-month baseline | ≥ 1.25× / ≥ 1.5× |
| G6 default | `is_default` 0 → 1 | event |

**Relocation labels.** These are not signals. They are used in the analysis to tell benign stops from distress:
- `cpty_bank_moved_{in,out}` and `lost_fi_cpty_moved_{in,out}`: the counterparty moved its bank;
- D1: the customer is moving its own money.

## 4. Network exposure (for notebook 3; defined here so the panel carries the keys)

**Payer-side exposure of customer c in month m**
- Σ over c's incoming counterparties of (their share of c's inflow over m−6..m−1) × 1[the counterparty has onset X in m].
- Built from `pkg_cust_pair_month_v4`.

**Internal counterparties** (`scope = int`, `other` = `mdm_id`) carry every signal family, including credit.

**External counterparties** only carry an entity-level behaviour signal, built from all their PNC payees:
- the share of the entity's due outgoing streams to PNC customers that are late, skipped or stopped this month;
- at least 5 PNC payees;
- moderate ≥ 25%, severe ≥ 50%.

**Payee-side exposure** is the mirror: c's outgoing counterparties, weighted by c's outflow share.

**Natural experiments:** payer-wide collapses (B3 at entity level, e.g. United Consumer Financial 2026-08). Their timing is outside the payees' control.

## 5. Output table (new; needs approval)

`pkg_signal_panel` in `cdi_tm`, partitioned by month. Columns:
- **Keys:** `customer_pwr_id`, `mdm_id`, `half` (A or B).
- **Flags:** `is_rated`, `is_borrower` (`dhe` > 0).
- **Matching attributes:** `naics2`, `party_type`, a size band from baseline inflow.
- **Per signal:** `<id>_val` (value), `<id>_on` (moderate state, 0/1/NULL) and `<id>_onset` (0/1).

It follows the usual resumable pattern: marker, signature, previous build id.

**QA:** for every signal and month,
- customers observable;
- state rate;
- onset rate;
- a top-20 sanity list for the latest month.

This shows dead or flooded signals before any lead–lag work.

## 6. Analysis plan (notebooks 2 and 3, after the panel is checked)
1. **Same customer, lead–lag curves.** For each ordered pair (X, Y) and lag k = −6..+6: P(Y onset at m+k | X onset at m), against the rate in matched customers without an X onset in m. Matching: same month, `naics2`, size band, and `is_rated`. The matrix of peak lags shows which signal leads, and by how much. Severe thresholds are checked as robustness.
2. **Key orders to settle:**
   - payment behaviour (A) vs credit (G), both directions;
   - deposits (E1) vs credit (G);
   - deposits vs flows (C);
   - E1 + G5 together (drawing credit while deposits fall).
3. **Placebo:** each X onset date is shifted to a random month of the same customer. Real curves must beat the placebo curves.
4. **Multiple testing:** about 25 signals → about 600 ordered pairs × 13 lags. Use Benjamini–Hochberg on half A. Only findings that hold on half B and on 2026 are reported as results.
5. **Network:** the same curves with the network exposure as X and the customer's own onsets as Y. Then the natural experiments.

## 7. To confirm before building
1. **Population:** TM, one-to-one power ID, as above?
2. **Thresholds and floors** in section 3, or changes?
3. **`iris_direction`:** which value means worsening. The panel notebook will list the values seen; until then G4 stays off.
4. **`dhe`:** drawn or committed exposure? If committed, G5 reads "more credit granted", not "more drawn".
5. **Customer halves** for explore and confirm, plus 2026 as a time check?
