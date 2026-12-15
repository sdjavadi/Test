# Data Center Workbook Map v2 (2026-12-15)

The data center team's wishlist of 2026-12-10, for the new workbook "C&I CPM_Data Center Project.xlsx". Replace `app.py`
and `wb_core.py` (README and this note updated). Still reads only the uploaded file.

1. **3rd order tab** is read: its lines link a second-order party to its own parties (level "3rd order"). The Source /
   Data Source column is kept. Offtaker is a relationship type (lime dash-dot line). Off-balance sheet is read as a label.
2. **Summary tiles above the picture** for the clicked company, else the picked data centers: Suppliers, Customers,
   Equity, Financing, Offtakers; then Direct exposure (DHE), Indirect, Off-balance sheet, Borrower PD.
3. **Bring in a company's relationships:** click Nvidia in the CoreWeave picture; the side panel offers "Bring in its
   relationships", which draws Nvidia's 3rd order list and any other data center that lists it, around Nvidia. The
   CoreWeave–Nvidia line stays.
4. **← Back** in the picture undoes the last click or bring-in, step by step.
5. **Relationships in this picture:** its own section with Source and Level columns, filters (name, relationship,
   source, level), Sort by, and an option to include the lines that can be brought in.
6. Audrey's team's table: out of scope (Saeed, 2026-12-15).

## To confirm with the workbook team
- DHE and Borrower PD: the workbook seen has no such columns. The app reads them from any tab with a Power ID column and a
  column named DHE / PD (e.g. added to the Company ID Library); otherwise those two tiles stay empty.
- Indirect = lines whose Relationship Assignment says "Indirect" (the sample rows read "Non-Delineated").
- Off-balance sheet = lines whose Off-Balance Sheet label is not "Not off B/S", at their loan amount.
- The relationship tiles add up every kind of dollar figure listed (payments, commitments, revenue); MW is left out.

## Tested
Mock workbooks in the new layout (with and without DHE / PD columns) and in the old layout, in a real browser on
Streamlit 1.35: upload, pick CoreWeave, tiles, click Nvidia, bring in, Back twice, table filters, HTML export; no page errors.
