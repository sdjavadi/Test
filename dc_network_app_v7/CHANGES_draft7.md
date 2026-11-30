# Data Center Network Explorer: draft 7 (2026-11-29)

Built on draft 6. Replace `app.py`, `dc_core.py`, `dc_ui.py` and `dc_pages.py`; nothing else changes.

## Network page
1. **No Update button.** The network is drawn as soon as something is selected and redrawn whenever a selection or an
   option changes. Reads are cached (see 5), so switching options back and forth does not query Impala again.
2. **Workbook links are off by default.** Turn them on to see the dotted lines from the workbook file. Every other
   line is PNC payment data, and the toggle's help now says so.
3. **New toggle "Selected only"** (shown when two or more nodes are selected): only the selected nodes and the payments
   between them, no neighbours. With Workbook links on, only relationships between selected nodes are drawn. A note
   says so, and another one appears when there are no payments between them. "Neighbours shown" is greyed out while it
   is on. "Shared only" stays as before.
4. **"All neighbours and amounts" is now optional and capped.**
   - A toggle, off by default: the table is not built or sent to the browser unless asked for. The picture never
     needed it.
   - "Rows": top 200 (default), top 1,000 or all rows. The CSV download always has every row. Large tables no longer
     hit the pandas styler cell limit.
   - "Neighbours of" (two or more selected nodes): all selected nodes together, or one of them. "All" sums the amounts
     over every selected node, and "selected nodes linked" says how many of them each neighbour deals with. One node
     gives only its neighbours, with its own amounts.
   - A caption under the controls says which of these the table shows.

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
