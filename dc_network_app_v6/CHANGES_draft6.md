# Data Center Network Explorer: draft 6 (2026-11-28)

Built on the draft 4 files running on the cluster (transcribed from the editor), keeping every change made there.
Replace `app.py`, `dc_core.py`, `dc_ui.py` and `dc_pages.py`; `.streamlit/`, `README.md` and `requirements.txt` are unchanged.

## Tables
- The app reads the `_v5` tables: `pkg_cust_dim_v5`, `pkg_cust_pair_month_v5`, `pkg_cust_metrics_monthly_v5`,
  `pkg_cpty_metrics_monthly_v5`, `pkg_cpty_entity_map_v5`, `pkg_fi_routing_v5`, `pkg_fi_name_map_v5`, and
  `pkg_cust_reg_stream_v5` (periodicity v1.4). `pkg_cpty_month`, `pkg_tm_cust_month` and `pkg_dep_cust_month` are as before.
- When a `_v5` table cannot be read, the older one is used (`dc_core.TABLE_CHOICES`), so the switch can happen before
  the old tables are dropped. The choice is cached for 6 hours: restart the app after publishing new tables.
- The `_v5` pair table holds TM customers and organisations only, so non-TM individuals no longer appear as PNC
  customers in the network (they still appear as outside counterparties).
- Periodicity v1.4 statuses are read as:
  - live / resumed / paid → on schedule;
  - overdue → late or overdue;
  - stopped → stopped;
  - not scheduled → not regular.

  Rhythm-like streams show as "monthly-like" and so on, and never as late. Steady relationships with no schedule show
  the cadence "steady".
- Network metrics F3, optional (hidden when missing): `pkg_cust_net_snapshot`, `pkg_cpty_net_snapshot`, `pkg_cust_net_monthly`.

## Changes asked for in the team's feedback
1. **One workbook line per relationship type** (Customer, Supplier, Financing, Equity, Data Center).
   - Each type has its own colour and dash pattern, and a legend entry.
   - Several types between the same pair bend apart.
   - The hover shows every workbook figure with what it measures (payments, lender commitment, tenant revenue, MW,
     exposure), the relationship % ("not given" for UKN), off-balance sheet, and whether payments were seen.
2. **Line width by the workbook figure**, compared only with figures of the same kind. MW and unlabelled figures keep a
   fixed width.
3. **Relationship-type filter** (More filters): drives the lines, the tiles and the workbook table. Also in More filters:
   "Workbook parties only", which keeps only neighbours the workbook lists for the selection.
4. **Tiles: "What the workbook lists for the selected data centers"**:
   - Customers: paid to the selection.
   - Suppliers: paid by the selection.
   - Financing: commitments.
   - Equity.
   - Direct exposure (DHE).
   - Off-balance sheet: workbook column.
   - Indirect: not read yet (different tab layout).

   Each tile's help gives the workbook figures and how many parties had payments.
5. **Filter box above every table**: neighbours, workbook rows, counterparties, regular payments, PNC clients, accounts.
6. **Back button**: a history of pages, as in a browser, plus a "Network" button on each detail page.
7. **Data centers of a second-order party**:
   - Click a neighbour, or a selected party: the panel lists the data centers the workbook links it to, found by
     workbook id or else by name.
   - "Show it with these N data centers" draws it with all of them.

## Also new
- The shared-neighbour layout from draft 5: a neighbour shared by several selected nodes sits between them, on both
  sides of the line that joins them.
- **Network metrics in the hover and tables.** The hover and the neighbour table show:
  - the payment-network rank (PageRank percentile);
  - the trophic level;
  - bridge entities;
  - outside entities paying PNC clients 30%+ less than usual.
- **Customer page: Network tab.** It shows:
  - the rank over time and the trophic level;
  - inflow from stressed payers and second-hop exposure;
  - counterparty turnover;
  - the community, labelled weak.
- **Counterparty page.** It shows its rank, bridge and stress chips, and a rank chart under Month by month.
- Payments between two selected nodes count in the workbook tiles. A relationship between two selected nodes is
  kept once, from the data center's side.

## Not done (questions for the Monday meeting)
- Bubble size by relationship %: about 70% of rows are UKN, and the % means different things by type.
- One node per company (PNC side and outside side merged): needs your decision on the draft-4 rule.
- Indirect exposure: the Renewables and Hyperscalers-indirect tabs have a different layout.
- Equity amounts: none in the workbook.
