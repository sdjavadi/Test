# PKG attrition · early warning (model 6)

Streamlit app over the tables written by `pkg_attrition_v13_m6_app_export.ipynb` (prefix `pkg_attr_m6_` in
`bdahd01p_dlcdi1_cdi_tm`). Read-only, Impala through the in-house `dbi` module. No model runs in the app: scores,
reasons and backtests are computed by the notebooks.

## Pages
| Page | What it shows |
|---|---|
| **Alerts** | Clients on alert this month: probability, normal balance, balance vs normal, stage (early warning / money already leaving), months on alert, top three reasons, likely destination, portfolio columns. Click a row to open the client. CSV download. |
| **Portfolio** | Alerts per month for the chosen book (new vs still on alert, early vs leaving, money at stake), and this month compared across books (any portfolio column: LOB, segment, RM, TMO …). |
| **How reliable** | For each probability threshold, on the 10 test months: alerts a month, precision, clients and dollars caught, median months ahead, balance left at the first alert; caught exits by lead time; early warnings vs money already leaving. |
| **Signals** | Which signals and signal groups separate leavers from stayers first; what drives the score as the exit nears; the model report's examples. |
| **Client** | Search by power id or name. Probability history against the threshold, balance vs its normal level, payments in / out, TM revenue and charges, reasons, month by month, and an outcome note (appended to `attr6_feedback_log.csv`). |

The settings bar (month, alert by probability or by ranked list, threshold, minimum normal balance, portfolio) applies to every page.

## Run
1. Run `pkg_attrition_v13_m6_app_export.ipynb` once after the model 6 notebook (≈ 10–20 min), then in Impala run the
   `INVALIDATE METADATA` statements its last cell prints.
2. `pip install -r requirements.txt`; make `dbi.py` importable.
3. `streamlit run app.py`

Environment variables (all optional): `ATTR6_DB` (database), `ATTR6_FEEDBACK` (path of the outcome log; on Posit Connect point
it to a persistent folder), `ATTR6_MODE=demo` (bundled synthetic test data in `demo_data/`, needs `duckdb`).

## Definitions
- **Probability**: chance the money leaves within 6 months (full exit, or balance below 5% of normal for 3 months). Model 6's
  score recalibrated once on the test months (Platt), so a threshold means what it says; ranking unchanged.
- **Early warning**: balance still ≥ 90% of normal and the top reason is not the balance itself falling (balance change or
  volatility, deposit FTP value, drawdown). Otherwise **money already leaving**.
- **Months on alert**: consecutive months on alert ending in the chosen month; 1 = new.
- **Likely destination**: shown only when the client's own payments point to a bank; the population-wide bank mix is hidden.
