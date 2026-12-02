# PKG apps — status (2026-12-02)

Four standalone Streamlit apps, all reading Impala through `dbi` (read-only):

| App | Package | Reads | Notes |
|---|---|---|---|
| Contagion risk (Data Center Network Explorer) | `dc_network_app_v7.zip` | v5 tables with fallback | handoff `claude/PKG_datacenter_app_handoff.md` |
| Prospect Finder | `prospect_finder_v5.zip` (draft 5) | v5 set (`pkg_cpty_metrics_monthly_v5`, `pkg_cpty_entity_dim_v5`, `pkg_cust_pair_month_v5`, `pkg_cpty_entity_map_v5`, `pkg_cust_dim_v5`) when all are readable with the needed columns, else the earlier set (v2 map / v3 pair); bank lookups v5 one by one; `pkg_cpty_month`, `pkg_edge_monthly` unchanged | the four entity tables switch together (entity ids must match); latest month from the data, default period last 8 months; "Has an account at PNC" renamed "Same name as a PNC client" |
| Customer attrition (model 6) | `pkg_attrition_m6_app.zip` + `pkg_attrition_v13_m6_app_export.ipynb` | `pkg_attr_m6_*` | handoff `claude/PKG_attrition_m6_app_handoff.md` |
| Suspicious activity (fraud) | `pkg_fraud_app_v2.zip` (2026-12-02) | `pkg_fraud_signals/_history/_evidence`, `pkg_edge_monthly`, `pkg_cust_dim`, `pkg_cpty_dim`, `pkg_cust_metrics_monthly` (v2) | same layout as attrition: `fraud_core.py` (settings, SQL, patterns, logic; no Streamlit) + `app.py` (pages) + `demo_data/` parquet (FRAUD_MODE=demo runs the same SQL in DuckDB); pages Suspicious activity / Payment network / Client; Streamlit ≥ 1.65; access by `FRAUD_ACCESS` env var (users/groups; whole app); "View as" preview dropped; fixed client pickers (follow-the-money opened a label, new network search did not switch) |

Open: the fraud signal tables are from the v2 build (through 2026-08); refreshing on v5 needs `pkg_fraud_signals_v2.ipynb` rerun on v5 metrics, after which v2 `pkg_cust_metrics_monthly` / `pkg_cust_dim` can be dropped.
