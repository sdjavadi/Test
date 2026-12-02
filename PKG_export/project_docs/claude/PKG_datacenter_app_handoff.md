# Data Center Network Explorer (Streamlit app): handoff

Draft 7, 2026-11-29 (draft 6 on 2026-11-28, draft 5 on 2026-11-13, drafts 1–4 on 2026-11-12). Branch of the PKG work for the data center / AI-adjacent exposure project
(workbook `Datacenter Table Structure (v3).xlsx` from Denisa Teodorescu's team, Confidential). The contagion study
comes later; this app is the first tool: the payment network around the workbook's companies, with regularity and credit.

**To start a new chat:** attach `dc_network_app_v7.zip` and say "Data Center Network Explorer: see the handoff doc
`claude/PKG_datacenter_app_handoff.md`."

## Status
- Tested on mock data only (DuckDB standing in for Impala): core tests, every page through Streamlit's test runner,
  and a real-browser run (upload, select, Update, hover, click a node, export HTML and PNG, open pages) on
  Streamlit 1.35 / pandas 2.1 and Streamlit 1.67 / pandas 3.1. Also with only the required tables and columns present.
- **Running on the cluster since 2026-11-12** (Saeed, RStudio Workbench): workbook upload and match, the network and
  the customer page work on real data. Not yet reported back: how long the name search at upload takes
  (`NAME_MONTHS = 12`), how long reading `pkg_cust_reg_stream` takes (`REG_LOOKBACK = 12`), the counterparty page.
- **Speed: done (Saeed, 2026-11-30).** Draft 7 on the cluster is fast enough: per-node reads, disk cache, latest-row
  stream SQL and the vectorized node description fixed the slow loads and redraws. No further speed work planned.

## Draft 2 changes (Saeed's review of draft 1)
1. **Update button** (removed in draft 7). The network page controls only edit a draft; the database is read when *Update the network* is
   pressed (`st.session_state["applied"]` holds the drawn state; a note shows when draft and picture differ).
   "Show its network" on a node applies at once. Detail pages still read on change.
2. **Multiselects grow** with the chosen names and show them in full (CSS for both Streamlit markups: BaseWeb tags
   up to ~1.4x, `stMultiSelectTagsContainer` in newer versions). The two pickers sit on their own wide row.
3. **Export:** *Download as HTML* (self-contained, interactive); PNG through the camera button on the picture
   (no server-side image library needed).
4. **Unique names:** pickers list one entry per company name (`parties().gkey` = name key); a company under several
   workbook ids is one selection (draft 4: split into its PNC side and outside side).
5. **Chart rule of thumb (applies to every PKG app from now on):** money in / out over time = bars above zero in
   green and below zero in red; deposits = bars for the month-end balance, lines for the other measures.

## Draft 3 change (first run on the cluster, CoreWeave)
- **A company seen two ways.** CoreWeave's network showed payments but its page showed none: its two PNC customer
  records have credit (DHE 171M, PD 3.41%) and no payments; all its flows run through accounts at other banks matched
  by name. Draft 3 showed both sides on one page; draft 4 replaced that with separate nodes and pages.

## Draft 4 changes (Saeed's rule, 2026-11-12)
- **Rule: PNC customers and outside accounts are never merged into one node.** Outside accounts may be combined with
  each other; PNC customers may be combined through master power id (family toggle); never the two together.
  `dc_core.focus_split` turns a workbook company into `<key>|pnc` (diamond, "(PNC)") and `<key>|out` (square,
  "(outside)"), or `<key>|none` (hollow diamond) when found neither way. `Focus.side` records it.
- Clicking a selected node opens the page of its side: PNC → customer page (`?sel=`), outside → counterparty page
  (`?osel=`; a group of counterparty entities gets a "Counterparties in this group" tab and pair-table monthly totals,
  `dc_core.group_trend`). Each page links to the other side (`companion_key`).
- Workbook overlay lines start from the first side that carries the workbook id (PNC side before outside side).
- Picker names carry no status label any more.
- Dollar amounts in chips and markdown are written as `&#36;` (two `$` turned text into a formula).
- Navigation: the page shown is kept in the session (`route()`); the address is read only at session start and is a
  mirror afterwards. On Streamlit 1.35 the address could stay on the old page after "Back", and the next click
  reopened that page. The mirror can still lag on 1.35; the page shown is right.
- Equinix / CoreWeave: their PNC side has credit but no payment rows (as the check notebook found: only 17 of 68 PNC
  data center entities have payment metrics); their flows are on the outside side.

## Draft 5 changes (2026-11-13)
- **Layout:** a neighbour shared by several selected nodes now sits between them, off the line that joins them (it was
  on an inner ring, so e.g. CoreWeave (outside) → Dell ran behind CoreWeave (PNC)). A workbook line starts from the
  side of the company that has payments with that neighbour.
- **Risk view (first draft, Saeed asked for ideas "to try", existing data only)**, under the network; functions in
  the last section of `dc_core.py`:
  - `dependents`: PNC customers paid by the selection, share of their money in from it (`cust_totals` reads
    `pkg_cust_metrics_monthly_v4`: `amt_int_* + amt_ext_*`, else `amt_all_*`), DHE, PD now and 12 months ago (`pd_at`),
    state of the regular stream from the selection. Customer level. Runs on a button (extra reads).
  - `scenario`: stop-payment screen, first round + optional second round (`round2_pairs`; linear pass-through: a
    customer that lost x% of its money in pays x% less to everyone). Caps `RISK_R1_CAP` 300, `RISK_R2_CAP` 3,000.
  - `concentration`: top-1 / top-5 payer and payee shares of the selection, split by workbook relationship.
  - `stream_alerts`: late / overdue / stopped regular streams with the selection; neighbours in default or past due.
  - Tested on mock contractors with known dependence (0.9 × 0.7 = 0.63 for a sub-contractor, etc.).
- CoreWeave (PNC): 2 customers, DHE 171M, PD 3.41% (grade 10), no payments; all its flows on the outside side
  (thick regular stream to Dell Technologies). Workbook lists a long row of banks as its financing parties.

## Draft 6 (2026-11-28): the team's feedback, the `_v5` tables and network metrics
- **Base:** the cluster was running draft 4, plus the sections Saeed copied in from draft 5; the Risk view was not in
  it. Draft 6 was built on those files, transcribed from the editor, and keeps every change made on the cluster.
  The draft 5 layout fix was redone.
- **Tables:**
  - `_v5` throughout. `dc_core.TABLE_CHOICES` lists the candidates per key: the first readable one is used, else the
    older table.
  - The choice is cached for 6 h (restart after publishing).
  - The `_v5` pair table is TM customers and organisations only.
  - Periodicity v1.4 statuses are mapped to the four line states. Rhythm-like streams show "-like" cadences and are
    never late; steady-only streams get the cadence "steady".
- **Workbook reader:** also reads relationship % (`parse_pct`: "5%", "0.05" and "5" all give 0.05; UKN gives NaN),
  assignment, loan type and off-balance sheet.
  - `amount_kind` labels what the figure measures: payments (TDH), commitment (Financing), tenant revenue (Customer in
    Offerings), MW (loan type), exposure (Scorecards / Survey), other.
- **One dotted line per relationship type.** Colours, validated (CVD passes only with the dash patterns):
  - Customer violet `#6250d6`, dot;
  - Supplier teal `#0a9396`, dash;
  - Financing gold `#b07d00`, longdash;
  - Equity magenta `#c2448a`, dashdot;
  - Data Center blue `#1c5cab`, longdashdot.

  More on these lines:
  - Several types between the same pair bend apart (`wb_rank`).
  - Width follows the workbook figure, compared only within its kind (priority: commitment, tenant revenue, exposure,
    payments; MW and other figures keep a fixed width).
  - The hover lists every figure with its kind, the %, off-balance sheet, and whether payments were seen.
- **`Graph.wb_rel`:** one row per (selected node, party, type, role). Role `dc` means the selected node is the data
  center; `party` means it is the second-order party. A pair of two selected nodes is kept once, from the data center
  side, with payments between them taken from the inner edges.
- **Tiles "What the workbook lists for the selected data centers"** (role `dc` only):
  - Customers: paid to the selection.
  - Suppliers: paid by the selection.
  - Financing: commitments.
  - Equity: count, or amount if any.
  - DHE.
  - Off-balance sheet: workbook column.
  - Indirect: placeholder.
- **Filters:**
  - Relationship types (`o_types`) and "Workbook parties only" (`o_wbonly`, `GraphOpts.wb_only`) in More filters.
  - A filter box above every table (`ui.filter_box`; a ticked row is traced back through the kept index).
- **Back:** a page history (`hist`, 30 deep). `go_to` pushes the current page; `go_back` pops. Detail pages have Back
  and Network buttons; the network page shows Back when there is history.
- **Data centers of a party:** the node panel lists the data centers the workbook links a party to, found by workbook
  id or else by name key. "Show it with these N data centers" sets those parents plus the party as a second-order
  selection, and draws.
- **Layout:** neighbours linked to the same selected nodes are spread on an arc in the direction of those nodes. When
  the selected nodes sit opposite each other, the arc is split over both sides of the line joining them.
- **Network metrics F3** (optional tables):
  - The hover and neighbour table show the rank (PageRank percentile), trophic level, bridge, and stressed payer.
  - The customer page gets a Network tab: rank, trophic level, stressed inflow and second-hop exposure, turnover,
    and the community labelled weak. A picker appears for families.
  - The counterparty page gets chips and a rank chart.
- **Tested on mock data:**
  - core;
  - every page through Streamlit's test runner (Streamlit 1.35 / pandas 2.1);
  - a real-browser run: upload, select, Update, click Microsoft, "Show it with these 3 data centers", table filter,
    Network tab, counterparty chips.
- **Open for the Monday meeting with the workbook team:**
  - bubble size by % (about 70% UKN; meaning varies by type);
  - one node per company (the draft 4 rule);
  - Renewables / Hyperscalers-indirect layout for indirect exposure;
  - equity amounts;
  - which column says what the "%" means.

## Draft 7 (2026-11-29): Saeed's review of draft 6
- **Instant network:** no Update button; any change of selection or option redraws (reads are cached).
  `st.session_state["applied"]` is still set to the state drawn, for `find_focus`.
- **Workbook links off by default** (`o_overlay` False). The toggle help says the dotted lines come from the file and
  every other line is PNC payment data. Reason: the workbook team seemed to think the graph is built from the
  workbook's dollar figures; it is not (no workbook figure is drawn as a payment).
- **"With several selected nodes, show"** (`o_scope`: All neighbours / Shared neighbours only / Selected nodes only;
  `GraphOpts.shared_only`, `GraphOpts.selected_only`) replaces the "Shared only" toggle. Selected nodes only: no
  neighbours, only payments and workbook lines between selected nodes. The table keeps every neighbour.
- **Speed (cluster: streams read 147–225 s, 2M rows for Cavalry; session near its 4 GB limit):** `reg_sql` returns the
  latest row per stream (ROW_NUMBER in Impala) and drops never-regular, non-steady streams; ego and streams are read
  and disk-cached per selected node and merged (`dc_core.merge_ego`), so adding a node reads only that node; one
  query per key at a time (per-key lock), unique temp files.
- **Customer search:** exact mdm id / Power ID / parent Power ID only (name search removed: too slow).
- **Workbook layer (Saeed, 2026-11-30):** workbook lines only between nodes in the picture; hollow nodes only with
  "Listed parties with no payments" (`o_wbnopay`, `GraphOpts.wb_nopay`) and only for parties with no payments with the
  selection (`Graph.wb_nodes`: workbook id → neighbour nodes before any filter); draft 6 drew filtered-out parties as
  hollow, so parties in the data looked missing.
- **Kept in the picture** (`pins`, `GraphOpts.pins`): from a ticked workbook-table row ("Show it in the picture" /
  "Add it to the selection") or a ticked neighbour; pinned nodes bypass row and node filters and the top N.
- **Rerun speed:** `build_graph` described each neighbour in a Python loop (12 s / 9,000 neighbours, and the source
  of thousands of "Mean of empty slice" warnings); now `_describe_nodes` (whole-table, identical output) and numeric
  month maxima: ~0.8 s. The session keeps the last 4 graphs (`cached_graph`, key = selection, period, options, tabs,
  types, workbook). Warnings filtered in app.py; "page drawn in N s" logged. Status box (`ui.start_status`, hook
  `dc.SQL_HOOK`) shows the table being read, skipped inside st.cache functions (replay would break).
- **Name matching:** `KEY_SYNONYMS` (leading THE dropped; National Association / ASSN / NATL / INTL / SVCS / MFG) in
  `name_key` and `sql_name_key` (checked equal on test names); placeholder ids also matched to PNC customers by name
  (`cust_name_sql`, organisations, ≤ `NAME_CUST_MAX_FAMILIES` = 3 families per name; idmap level "name");
  `KEY_VERSION` in the match cache key.
- **Neighbour table optional:** a toggle (off by default), rows top 200 / top 1,000 / all (CSV always complete),
  "Neighbours of" all selected nodes (amounts summed; "selected nodes linked") or one of them (`Graph.per_focus`:
  neighbour × selected node × flow). `ui.table` raises the pandas styler cell limit when a table needs it.
- **Payment timeline** (event plot; Saeed liked fig6 of the check notebook) in the Regular payments tab of the customer
  and counterparty pages: the 20 largest streams by 12-month dollars among the filtered ones (`TIMELINE_TOP`), one tick
  per payment day, coloured by state now, cadence and state at the right end ("-like" visible). Payment days from
  `pkg_edge_daily` (`dc_core.stream_days`: two queries, out and in; outside accounts folded to their lowest ent_l2,
  own-account edges left out). Covers the page's period.
- **Disk cache** (`ui.disk_cache`): ego, streams, links between neighbours, payment days, counterparty clients and
  accounts are pickled under `cache/reads/<function>/` (6 h, 300 files per function, last 2 results in memory). The
  key includes the table names in use. Holds client data, like the name-match cache.
- **"Neighbours shown" is exact with Workbook links on too:** draft 6 pinned every listed party beyond the top N (up to
  60 + 25 hollow), which made Cavalry (136 parties) unreadable on the cluster. Workbook lines now go only to drawn
  neighbours; hollow nodes are capped at half of N (3 to 25); a note counts the parties left out and points to
  "Workbook parties only", which ranks them.
- Tested on mock data (new mock table `pkg_edge_daily`): core, Streamlit test runner (network, selected only, table
  per node, customer and counterparty pages, back history), real browser for the timeline.

## Ideas not built yet (existing data only; pick after the contagion study)
- Portfolio screen: run the dependence analysis over every data center in the workbook at once, to list PNC customers
  not in the workbook that depend on data centers ("hidden" AI-adjacent exposure).
- Event replay: the network month by month around a past stop or default (daily edges for exact timing).
- Buffers: deposit balance and drawdown of the dependents (`pkg_dep_cust_month`) next to the money they would lose.
- Pass-through measured from history (what dependents' outflows did after a payer stopped) to replace the linear
  assumption in `scenario`; expected vs received from the periodicity tables as the stop signal.
- Family-level dependence; third round; outside counterparties as carriers (pair table seen from the other side).
- A monthly watchlist table of the warning signs for the workbook companies (built in Spark, read by the app).

## Files (in the zip)
| File | What it holds |
|---|---|
| `dc_core.py` | No Streamlit: workbook reader, matching (`Match`), selections (`Focus`), queries, `build_graph`, layout |
| `dc_ui.py` | Style, formats, `table()` helper, cached reads, `draw_graph`, `line_chart`, `flow_bars`, `deposit_chart`, export |
| `app.py` | Network page and router (`?cust=<mdm>`, `?fam=<master power id>`, `?sel=<key>` PNC side, `?cpty=<ent_id>`, `?osel=<key>` outside side) |
| `dc_pages.py` | Customer page and counterparty page |
| `.streamlit/config.toml`, `README.md`, `requirements.txt`, `.gitignore` | theme, user notes |

Same hard rules as the Prospect Finder: Impala only through `dbi.db_get_query`, read-only; reserved words backticked;
no queries or table names in the UI; thousands separators everywhere; core module free of Streamlit; account numbers
masked; `WIDE` / `SELECTABLE` shims.

## Tables read (bdahd01p_dlcdi1_cdi_tm), draft 7
Required: `pkg_cust_dim_v5`, `pkg_cust_pair_month_v5`. Optional (each part of the app hides if missing; optional
columns are used only when DESCRIBE shows them):
- `pkg_cpty_metrics_monthly_v5`, `pkg_cust_metrics_monthly_v5`, `pkg_cust_reg_stream_v5`, `pkg_cpty_entity_map_v5`,
  `pkg_fi_routing_v5`, `pkg_fi_name_map_v5`;
- `pkg_cpty_month`, `pkg_tm_cust_month`, `pkg_dep_cust_month`;
- F3: `pkg_cust_net_snapshot`, `pkg_cpty_net_snapshot`, `pkg_cust_net_monthly`;
- `pkg_edge_daily` (payment timeline only).

For each key, the older table (`pkg_cust_dim`, `_v4`, `_v2` …) is the fallback until it is dropped.

## Design decisions (agreed with Saeed)
- **Selection:** workbook tabs (all or some) → data centers (as parents or as borrowing entities) and second-order
  parties, one or many; plus any PNC customer by search; plus any node by click ("Show its network" / "Add").
- **Family level by default**, switch to single customer (one toggle for selected nodes and neighbours).
- **Matching:** Power ID → `pkg_cust_dim` (customer, parent, siblings); name → exact cleaned key against
  `pkg_cpty_metrics_monthly.ent_name` (same key as the check notebook). Both routes are used together. Result cached
  on disk per workbook + month (`cache/`, holds client names, kept out of git).
- **Network:** top-N neighbours by dollars + one "others" node; node size and line width by square root of dollars;
  one arrow per direction; regular = solid coloured by state (green on schedule, orange + triangle late/overdue, red +
  cross stopped), casual = dashed grey, workbook relationship = dotted violet (toggle), neighbour-to-neighbour links =
  thin grey on their own scale (toggle). Hover: regular → total + median payment; casual → amount only; `$`, no cents.
- **Regularity:** stored `pkg_cust_reg_stream` is the truth (latest row per stream in the look-back; "not regular" or
  dropped without a stop = casual). A line with several streams takes the state of its largest regular stream.
- **Filters:** period 3/6/12/24, direction, regularity, neighbour type, minimum $, hide people, hide hubs (tier ≥ 2;
  workbook companies always kept), shared neighbours only (2+ selected nodes).
- **Customer page:** payments per month, counterparties, regular payments, credit (DHE, PD, past due, watchlist,
  other exposures), deposits (optional), workbook rows.
- **Counterparty page:** Prospect Finder tabs (network, PNC clients with mdm id, accounts / banks / names, month by
  month) + regular payments + workbook rows.

## Open items
- Rail filter on the network (pair table has no rail; needs account-level edges + entity map).
- Counterparty search by name.
- A selected company's outside accounts are combined (draft 4); outside neighbours are still one node per counterparty
  group (e.g. Microsoft can appear as three).
- Stored vs on-the-fly periodicity for the app: decide after seeing the stream-table read speed on the cluster
  (fallback: a small extract table for the workbook's pairs).
- From the check notebook, still open: ~443M of TDH links not found (Aligned / Everest, QTS, Stack, Crusoe,
  DataBank), the two Holt Texas links, CoreWeave → Dell wire figure to verify, questions for Denisa.
- Predictive / contagion layers come after the contagion study.
