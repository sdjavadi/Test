# Prospect Finder (general counterparty prospecting app): handoff

Branch of the PKG work for the **general prospect app**. TPPP prospecting is a separate app with its own handoff
(`claude/PKG_tppp_finder_handoff.md`); keep TPPP content out of this one.

**To start the new chat:** attach `prospect_finder_v5.zip` and say "Prospect Finder: see the handoff doc
`claude/PKG_prospect_finder_handoff.md`."

## What it is
A Streamlit app that lists outside companies (counterparties) PNC clients pay or are paid by. Users filter the list,
then open a counterparty to see its network with PNC clients, its clients and their industries, its accounts, banks
and names, and its activity month by month. "Prospects" means counterparties, never existing PNC clients.
Prospecting use is pending the permissible-use review.

## Environment and hard rules
- Impala only, through the in-house `dbi`: `dbi.db_get_query(sql, dsn="DSN=bdpimp04-impala;",
  pool="root.CIB-AMG_Impala", conn_options={"SocketTimeout": 0})`. **Read-only**: the user cannot create tables in
  Impala; anything persistent is built in Spark notebooks.
- Reserved words (`month`, `dir`, `scope`) are always backticked (`Q` helper in `prospect_core.py`).
- The UI shows no queries, table names or data-source notes. No "lenses" and no About section.
- Streamlit ≥ 1.35 for clickable rows and chart points; compatibility shims `WIDE` (width="stretch" vs
  use_container_width) and `SELECTABLE`. Light theme, IBM Plex, no sidebar.
- Thousands separators on every number (pandas Styler in the `table()` helper; sorting keeps numbers).
- `prospect_core.py` has no Streamlit code, so the dev team can wrap it in FastAPI later.
- Client names are internal; account numbers are masked.

## Files (in the zip)
| File | What it holds |
|---|---|
| `prospect_core.py` | config (tables, period, limits), SQL, universe preparation, `Filters` + `PRESETS`, counterparty queries, graph layouts, search, audit log |
| `app.py` | list page (search, filters with presets, KPIs, List and Chart tabs, both selectable) and counterparty page (Network, PNC clients with mdm_id, Accounts/banks/names, Month by month) |
| `.streamlit/config.toml` | light theme |
| `README.md` | user-facing notes (draft 4, includes the user's own edits) |

Navigation: `?cpty=<ent_id>` in `st.query_params`; a `nav` counter changes widget keys to clear stale selections;
filter state persists across pages.

## Tables read (bdahd01p_dlcdi1_cdi_tm)
`pkg_cpty_metrics_monthly` (universe, month-by-month panels), `pkg_cpty_entity_dim` (`pnc_match_n`),
`pkg_cust_pair_month_v3`, `pkg_cust_dim`, `pkg_cpty_entity_map_v2` (account → ent_l2), `pkg_cpty_month`
(names per account), `pkg_edge_monthly`, `pkg_fi_routing`, `pkg_fi_name_map` (canonical bank).

## Key definitions
- Period default 2026-01 to 2026-08 (`DEFAULT_START`, `LAST_MONTH`; `period(start, end)`); history starts 2024-01.
- Universe: eligible rows, name_class business/unknown, ≥ 3 PNC clients a month; figures are averages over active months.
- Change in PNC clients: last 3 months vs the 3 before; "new" if none before. First seen = first month with any PNC client.
- Has an account at PNC = cleaned name equals a PNC organisation's (`pnc_match_n > 0`). It is a name check, not an
  account lookup.
- Presets: None, Largest by money, Widest reach, New counterparties, Growing fast, No PNC account. Each resets the
  filters then sets a few.
- Names: one account can carry several names (from `pkg_cpty_month`), e.g. SNECMA / SAFRAN AIRCRAFT ENGINES.

## Open items
- Rename "Has an account at PNC" to something like "Same name as a PNC client" (it is a name match).
- NAICS inference from client legs (a counterparty's likely industry from its PNC clients' NAICS): idea for later.
- Data checks inherited from the metrics work: 2026-07/08 dollar jump; Fannie Mae split into two entities; PNC's
  own entities to exclude; brands named after people stay split per bank.
- `prospect_core.py` is also copied into the TPPP app. If you change it here, copy the change there (and vice versa).
