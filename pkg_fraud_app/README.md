# PKG suspicious activity — standalone app

Split out of the PKG client insight app (2026-12-01). Three pages: **Suspicious activity** (signal cards for five
patterns: pass-through, funnel account, split payments, sudden spike, round-trip), **Payment network** (any client's
payers and payees, one hop) and **Customer** (the suspicious-activity lens and the network lens for one client).

A flag is a payment pattern worth a review, not evidence of wrongdoing. **Restrict access to Compliance / AML and
leadership** (tipping-off risk): set `access` in `pkg_app/config.py` (Posit Connect users or groups per module; empty
list = everyone).

## Data (`bdahd01p_dlcdi1_cdi_tm`, read-only through `dbi`)
| Reads | Built by |
|---|---|
| `pkg_fraud_signals`, `pkg_fraud_history`, `pkg_fraud_evidence` | `pkg_fraud_signals_v2.ipynb` |
| `pkg_edge_monthly`, `pkg_cust_dim`, `pkg_cpty_dim`, `pkg_cust_metrics_monthly` | the PKG build |

The signal tables come from the v2 build (through 2026-08). Refreshing them on the v5 metrics means rerunning the fraud
notebook on v5; until then keep `pkg_cust_metrics_monthly` and `pkg_cust_dim`.

## Run
`pip install -r requirements.txt` (Streamlit ≥ 1.65), make `dbi.py` importable, then `streamlit run streamlit_app.py`.
`PKG_APP_MODE=demo` runs on synthetic data with no data access; `PKG_APP_START=network` or `customer` changes the landing page.
Reviewer notes are appended to `fraud_review_log.csv` (`fraud_feedback_path` in the config; on Posit Connect point it to a
persistent folder).
