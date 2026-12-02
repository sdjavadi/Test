# PKG suspicious activity

Streamlit app over the tables written by the fraud signals notebook (`pkg_fraud_signals`, `pkg_fraud_history`,
`pkg_fraud_evidence` in `bdahd01p_dlcdi1_cdi_tm`) and the shared PKG tables. Read-only, Impala through the in-house `dbi`
module. No model runs in the app.

A flag is a payment pattern worth a review, not evidence of wrongdoing. **Restrict access to Compliance / AML and
leadership** (tipping-off risk) with `FRAUD_ACCESS`.

## Files
| File | What it holds |
|---|---|
| `fraud_core.py` | settings, SQL, the five patterns (rules, evidence sentences, ordinary explanations), signal and counterparty logic, case summary. No Streamlit, so the dev team can wrap it in FastAPI |
| `app.py` | the three pages and their charts |
| `demo_data/` | synthetic copies of the seven tables for demo mode |
| `.streamlit/config.toml` | light theme |

## Pages
| Page | What it shows |
|---|---|
| **Suspicious activity** | Signal cards for five patterns (pass-through, funnel account, split payments, sudden spike, round-trip): tier, score, $ involved, the evidence lines, an ordinary explanation. Filters by pattern, tier, new, $ involved, name/id. |
| **Payment network** | Any client's payers and payees, one hop: network map (PNC clients clickable, flagged ones ringed) or flow diagram, and follow-the-money to a PNC counterparty. |
| **Client** | One client: the suspicious-activity tab (what we see, rule checks, peers, score heatmap, payment profile, counterparties, case summary download, reviewer's note) and the payment network tab. |

## Data
| Reads | Built by |
|---|---|
| `pkg_fraud_signals`, `pkg_fraud_history`, `pkg_fraud_evidence` | the fraud signals notebook |
| `pkg_edge_monthly`, `pkg_cust_dim`, `pkg_cpty_dim`, `pkg_cust_metrics_monthly` | the PKG build |

The signal tables come from the v2 build (through 2026-08). Until the fraud notebook is rerun on v5, keep reading the
earlier `pkg_cust_metrics_monthly` and `pkg_cust_dim`. Table names are in `TABLES` at the top of `fraud_core.py`.

## Run
`pip install -r requirements.txt`, make `dbi.py` importable, then `streamlit run app.py`.

Environment variables (all optional):
- `FRAUD_ACCESS`: Posit Connect user names or groups, comma-separated, allowed to open the app. Empty = everyone.
- `FRAUD_MODE=demo`: synthetic data in `demo_data/`, no data access (needs `duckdb`).
- `FRAUD_START=network` or `customer`: landing page.
- `FRAUD_DB`: database.
- `FRAUD_FEEDBACK`: path of the reviewer-note log (default `fraud_review_log.csv` next to the app). On Posit Connect point it
  to a persistent folder.
