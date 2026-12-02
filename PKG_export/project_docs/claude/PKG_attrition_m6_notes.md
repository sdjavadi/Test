# PKG attrition · v13 model 6 — design notes (2026-12-01)

Notebook: `pkg_attrition_v13_m6_model.ipynb` (31 cells, m5 structure). Outputs: `../metrics/attrition/v13/m6/` (`PKG_Attrition_v13_m6_report.html`, `m6_results.pkl`, `m6_scores_FULL_IDS.parquet`, `m6_*.csv`). Working files (parquet, overwritten on a rerun, safe to delete): `<cdi_tm location>/_tmp_pkg_attr_m6/{feat,new_data,model_frame}`, written at 2 copies.

## What changed from model 5
| Area | Model 6 |
|---|---|
| Deposits | `pkg_dep_cust_month` (COD daily balances, monthly). History from 2023-01 (`DEP_T0 = -12`), scoring from 2024-01 (t = 0). A client's history starts at its first month with an open account; power ids never with an open account are left out. |
| Balance | `dep_bal_mean + bal_sweep_off_mean` (dep_bal excludes off-balance-sheet sweep). Guards: dep_bal_mean = sum of on-balance-sheet buckets (≥ 90% of rows) and does not already include the sweep. |
| Live | `n_acct_eom_open > 0`; dormant accounts count as open (guard ≥ 99%). |
| Population | C&IB LOB + blank-LOB TM organisations; excludes FIRST BANK legacy and PNC's own entities (`is_pnc_own`). BBVA legacy kept. |
| Masking | Exits dated 2025-12 or 2026-06 (account conversions) are not labels; their 6 months before the exit are removed from the model frame. |
| Payments | `pkg_cust_metrics_monthly_v5` + dictionary v5; m5's counterparty / processor / NAICS network block dropped. |
| New families (prefix `new · `) | periodicity (`reg_*`), network F3 (`nm_*`, `ns_*`, no community fields), geo F2 (`_xh`), TM credit and fees (`tm_*`), TM products (`tp_*`). Network/geo read through each power id's main mdm (largest total flow). Tables that end early are carried forward up to 2 months. Kept in a narrow new-data frame (`NEWF`) joined to the model frame in §4. |
| RM coverage | **Check only** (`COVERAGE_IN_MODEL = False`): `pkg_cust_coverage` is today's assignment (stayers reassigned, leavers keep the old RM). Shown in §6b table 6j. |
| Ablation | Tree on model-4 features vs tree on all features (AUC by month, pooled AUC, dollars at 1,000 calls with paired bootstrap); family SHAP shares; best single feature per family. |
| §7 audit | Family check: other members of the master-power-id family gained 50–150% of the client's drop from normal (sibling balance 7–12 months before the exit → the 3 months from the exit) ⇒ "moved within PNC". |
| Destinations | Processor evidence from v5 `amt_processor_out`; FI table `pkg_cust_fi_month_v5`. |
| Driver memory (4g, Kryo 128m) | Feature / new-data / model frames written as parquet and read back; training sample capped at `TRAIN_MAX = 250,000` rows (weighted back); pruning on `PRUNE_ROWS = 60,000` rows; wide collects (scoring a month, training sample, SHAP sample) repartitioned into `TOPD_PARTS = 400` pieces so no task result overflows the Kryo buffer. §5 saves every scored client-month to `m6_scores_FULL_IDS.parquet`. |

## Run log
- **Run 1 (2026-12-01):** §3b driver OutOfMemory → fixed with the parquet working files (v2).
- **Run 2:** §5 failed with Kryo buffer overflow (one task result ~6.6 MB over the 128m buffer while collecting a month of ~60K clients × 666 features) → fixed with repartitioned collects (v3).
- **Run 3 (v3, complete, 169 min):** 337,437 power ids; 55–72K money-still-here clients a month (~$114–124B); base rate 3.99%; 720 features built → 666 kept (235 new). Tree AUC 0.805 pooled (simple 0.779, model-4 features 0.777), all features beat model-4 features in 10 of 10 months (0.793–0.830). At 1,000 calls, α = 0.5: $15.2B/yr reached of $17.8B departing (85.7%), precision 22.7% (model-4 features 16.5%); all features − model-4 features +$0.91B/yr (95% $0.55–1.32B). α = 0: precision 40.5%, client recall 17.1%. 2026 forward check precision 18.7% vs 16.0% at same follow-up, AUC 0.898. Family SHAP: TM credit and fees 19.4%, network 15.3%, periodicity 8.4%, TM products 4.2%, geo 3.4% (new data 50.7% of attribution, 13 in top 25). Top features: `ns_core_number` 5.3% (flat over time: who leaves, not when), `tm_ftp__d3` 3.8% (late: contribution 0.09 → 1.12 in the last 2 months), family balances, `tp_n_prod`, `tm_dhe`. Predictions: P1–P5, P7, P8 held; P6 failed (1.47×) although §8f shows 2025-12 tree precision 20.2% within the other months' range — check the P6 calculation. Destination top-1 81.4% at lead 1 (current top bank 71.2%), 43.1% at lead 3; 43.8% of departing dollars with an identified bank.
- Findings to act on: calibration under-predicts by ~1.25–1.5× in every decile (isotonic fitted on recent months; base rate rose to 4.4–5.2% in 2025-10..2026-01) and the calibrated probabilities sit on a few plateaus (95.0%, 54.2%, 21.8%) — needs recalibration before probability-threshold alerts; deposit FTP value (`tm_ftp*`) is a balance measure and should count as drain-in-progress, not an early signal (77.9% of first alerts have a TM credit/fee top reason); destination fallback "JPMC 34% · BoA 27% · Wells 16%" is the population prior, not client evidence, and should be hidden; FirstBank (PNC acquisition) and Freddie Mac appear as destinations; §10 "false alarm" example drained to 45% of normal without a balance exit; half of reached clients are first alerted 1 month before.
- Open (pinned): exits spike in February and August; P(return | ≥ 2 non-live months) still ~33% after the grid fix (gaps mid-history).

## Next
- App export (`pkg_attr_app_features`, `pkg_attr_app_history`, `attr_model_bundle.joblib`) with plain names for the new features.
- Follow-up notebook on `m6_scores_FULL_IDS.parquet`: TMO portfolio views, early vs already-draining split, precision / recall / lead time by lead range, signal-group order, threshold alerts (after recalibration).
- **Next version — TM's definition of leaving:** revenue goes to zero and stays there. Candidates: monthly Σ `pxv` (`pkg_tm_cust_prod_month`), `billed` / `analyzed_chrg`, 12-month revenues (lag ~12 months). Check earnings credit pushing pxv to zero for active clients, how long "stays zero" must last, overlap with deposit exits.
