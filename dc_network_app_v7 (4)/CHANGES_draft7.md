# Data Center Network Explorer: draft 7 (2026-11-29)

Built on draft 6. Replace `app.py`, `dc_core.py`, `dc_ui.py` and `dc_pages.py`; nothing else changes.

## Network page
1. **No Update button.** The network is drawn as soon as something is selected and redrawn whenever a selection or an
   option changes. Reads are cached (see 5), so switching options back and forth does not query Impala again.
2. **Workbook links are off by default.** Turn them on to see the dotted lines from the workbook file. Every other
   line is PNC payment data, and the toggle's help now says so.
3. **One choice instead of two toggles** (shown when two or more nodes are selected): "With several selected nodes,
   show" = All neighbours / Shared neighbours only / Selected nodes only. "Selected nodes only" draws no neighbours,
   only the payments (and, with Workbook links on, the workbook relationships) between the selected nodes; a note says
   so, and another one appears when nothing links them. "Neighbours shown" is greyed out in that case.
4. **"All neighbours and amounts" is now optional and capped.**
   - A toggle, off by default: the table is not built or sent to the browser unless asked for. The picture never
     needed it.
   - "Rows": top 200 (default), top 1,000 or all rows. The CSV download always has every row. Large tables no longer
     hit the pandas styler cell limit.
   - "Neighbours of" (two or more selected nodes): all selected nodes together, or one of them. "All" sums the amounts
     over every selected node, and "selected nodes linked" says how many of them each neighbour deals with. One node
     gives only its neighbours, with its own amounts.
   - A caption under the controls says which of these the table shows.

5. **Workbook links: lines only between nodes in the picture.**
   - "Neighbours shown" is exact, Workbook links on or off. Draft 6 drew every listed party beyond the top N.
   - Parties with no payments with the selection in the period are a separate option: **"Listed parties with no
     payments"** (More filters) draws them as hollow diamonds (the largest by workbook figure, at most half of N).
     A party that has payments but is filtered out (shared only, top N …) is never drawn hollow any more; draft 6 did
     that, which is why parties that are in the data looked "not in the data".
   - A note counts the listed parties with payments that are not drawn, and says how to bring one in.
5b. **"Show it in the picture" (kept in the picture).**
   - Tick a row in the workbook table: "Show it in the picture" keeps that party drawn whatever the filters (shared
     only, top N, people, hubs, Selected nodes only), or "Add it to the selection" makes it a selected node.
   - The same button is on a neighbour ticked in the neighbours table.
   - Kept nodes are listed under the selection with ✕ to let them go ("Let all go").
5c. **Better name matching to the payment data.**
   - Names: a leading "The" is dropped and common abbreviations are written out before matching ("National
     Association" / "Natl Assn" / "N.A." = NA, ASSN = ASSOCIATION, NATL, INTL, SVCS, MFG). So "PNC Bank, National
     Association" = "PNC BANK NATIONAL ASSN", "The Toronto-Dominion Bank" = "TORONTO DOMINION BANK".
   - Workbook ids with no Power ID match (XX / DCM placeholders) are now also matched to **PNC customers** by name
     (organisations; a name shared by more than 3 families is left unmatched). Their status reads "PNC customer
     (name match)".
   - The match is redone once on the next upload of the workbook (the name rule is part of its cache key). The extra
     customer-name search reads the customer table once; it is remembered afterwards.

6. **Adding a node is faster.**
   - Each selected node is read and cached on its own, then merged. Adding a node reads only that node; the others come
     from the cache.
   - The stream read (the slow part on the cluster: 147 s and 225 s, 2M rows for Cavalry) now returns one row per
     stream, its latest month, computed in Impala. Streams never regular in the look-back are left out unless steady;
     they would show as casual anyway. Same states and cadences as before on the test data.
   - Two reruns asking for the same read now wait for one query instead of running it twice. This also fixes the
     "disk cache write … No such file or directory" warning: both reruns wrote the same temporary file.
7. **"Find any PNC customer" takes exact ids only:** an mdm id, a Power ID or a parent Power ID (which lists the
   family). The name search scanned every customer name and was too slow.

8. **Faster redraws (clicks, toggles, Selected nodes only / Shared neighbours).** The slow part was not the disk
   cache, which holds only database reads. Every rerun rebuilt the graph, and that described every neighbour in a
   per-node loop: 12 s for 9,000 neighbours. That loop was also what printed "Mean of empty slice" thousands of times.
   - Neighbour descriptions are now computed for all nodes at once, and month maxima as numbers: about 0.8 s for 9,000
     neighbours instead of 6 s, with identical results (compared column by column on the test data).
   - The last 4 graphs built are kept in the session, so a click on a node or a ticked row redraws without rebuilding.
     Graphs are not cached on disk.
9. **Quieter log.** The library warnings ("Mean of empty slice", pandas' SQLAlchemy note, FutureWarnings) are
   switched off, so the `sql …` timing lines are readable. A "page drawn in N s" line follows each rerun.
10. **"Reading …" box** at the top right while a large read runs: what is read, the table and the seconds so far.
    It covers the payments around the selection, the streams, the payment days, links between neighbours, and a
    counterparty's clients and accounts. Smaller cached lookups do not show it (Streamlit cannot draw from inside them).

## Regular payments (customer page and counterparty page)
- **Payment timeline (an event plot):** one row per stream, one tick per payment day, coloured by the stream's state
  now (on schedule / late or overdue / stopped / no longer regular), with the cadence and state written at the right
  end, so "-like" cadences are visible. The largest 20 streams by 12-month dollars, among the streams that pass the
  State / Cadence / Direction filters. It covers the period chosen at the top of the page (choose 24 for two years).
- Rows read "pays → name" / "paid by ← name" on the customer page and "payer → payee" on the counterparty page.
- Reads the daily edge table `pkg_edge_daily` (txn_date, src_id, dst_id, amount, n_txn, month; is_self used when
  present) for those 20 streams only. Outside accounts are folded into their entity with the entity map (lowest
  ent_l2 per account, as in the metrics). If the daily table cannot be read, the tab says so and the rest works.

## Caching on disk
- The reads that can bring many rows are kept on disk instead of in memory: the payments around a selection, the
  stream states, the links between neighbours, the payment days, a counterparty's PNC clients and accounts.
- Files go under `cache/reads/<function>/` (or `$DC_APP_CACHE/reads/`), next to the name-match cache. Like it, they
  hold client data, so keep the folder out of git and off shared drives.
- Results expire after 6 hours (same as before). At most 300 files per function are kept, oldest removed first.
  Only the last 2 results per function stay in memory.
- Small lookups (calendar, names, family, credit) stay in Streamlit's memory cache.

## Tables read (new)
`pkg_edge_daily` (optional: only the payment timeline uses it).
