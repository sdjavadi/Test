# Prospect Finder (draft 5)

Draft 5: reads the rebuilt `_v5` tables when they are all there (counterparty metrics, entity dim, entity map, pair
table, customer dim switch together because their entity ids must match; bank lookups one by one), otherwise the earlier
tables. The latest month comes from the data; the default period is the last 8 months. "Has an account at PNC" is now
"Same name as a PNC client".

This app lists outside companies (counterparties) that PNC clients pay or are paid by. You filter the list, then
open a counterparty to see its network with PNC clients, its clients and their industries, its accounts, banks and
the names it appears under, and its activity month by month.

```
streamlit run app.py
```

It reads Impala through `dbi` and never writes to it. It needs `streamlit` ≥ 1.35 to open a counterparty by
clicking a row or a chart point (older versions fall back to a dropdown), plus `pandas`, `numpy` and `plotly`.

## Files

| File | What it holds |
|---|---|
| `prospect_core.py` | configuration, SQL, filters and presets, and the graph layout. It has no Streamlit code, so the dev team can wrap it in FastAPI |
| `app.py` | the list page (filters, presets, list, chart) and the counterparty page (network, PNC clients, accounts/banks/names, month by month) |
| `.streamlit/config.toml` | light theme |

## Definitions used on the page

- **Per-month figures:** averages over the months the counterparty was active in the period.
- **Change in PNC clients:** average PNC clients a month in the last 3 months of the period vs the 3 months before.
  A counterparty with none in the earlier 3 months counts as new.
- **First seen:** the first month it moved money with any PNC client. History starts 2024-01.
- **Same name as a PNC client:** its cleaned name matches a PNC client (any client, TM or not). A name check, not an
  account lookup.
- **Bank today:** the bank of its main account in its last active month.
- **Search:** a box at the top of every page finds counterparties by their entity name (all words, any order), whatever the
  filters, among counterparties with at least 3 PNC clients a month in the period.
- **Month by month:** charts from the counterparty metrics table. Each chart appears only if its columns exist.
- **Presets:** each one resets the filters, then sets a few of them. The filters show exactly what was set.

## Check on the first run

- **Bank names:** the canonical bank name on the counterparty page needs the routing-number column of
  `pkg_fi_routing`. The app picks a column whose name contains "rout". If none fits, it falls back to the name map,
  then to the raw bank name.
- **Reserved words:** `month`, `dir` and `scope` are written in backticks in every query.
- **Logs:** query times go to the server log only, not to the page.
