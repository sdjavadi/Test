# Data Center Workbook Map

Upload the data center workbook and see its companies and relationships as one interactive network. Only the uploaded
file is read: no database, no PNC payment data, nothing stored.

    pip install -r requirements.txt
    streamlit run app.py

## Files
| File | What it holds |
|---|---|
| `app.py` | The page: upload, choices, the network picture, HTML / CSV downloads |
| `wb_core.py` | The workbook reader (from the Data Center Network Explorer, draft 8), the DHE / PD columns reader and the network build. No Streamlit |
| `static/vis-network.min.js` | The network library (vis-network 9.1.9, Apache-2.0 / MIT), bundled so the app needs no internet |
| `.streamlit/config.toml` | Dark theme, 50 MB upload limit |

## How the workbook becomes a network
- **Tabs read:** the 2nd order list (a "Master Power ID" and a "Second Order" header) and the 3rd order list ("Second
  Order" and "Third Order" headers). The header row is found in the first 15 rows; columns are matched by header text.
  Tabs named glossary / library / id master are skipped as relationship tabs.
- **One node per company:** a company listed under several ids or tabs is one bubble (ids grouped by a cleaned name key).
  A data center's entities are folded into their parent company unless "Show data center entities separately" is on.
- **Lines:** each workbook line links the company it is listed for (2nd order list: the data center entity, or the
  parent when the entity is blank or the Default DC bucket; 3rd order list: the second-order party) to the party listed.
  Lines between the same two companies and type are combined; their amounts are summed within their kind only.
- **Colour = relationship type:** Customer violet, Supplier teal, Financing amber, Equity pink, Offtaker lime (dash-dot),
  Data Center blue; Parent → entity dashed grey. Colours checked for a dark page and colour-blind readers.
- **Arrows = the way money goes:** a customer pays, a supplier is paid, a lender lends, an offtaker buys the output.
  Equity and Data Center lines have no arrow.
- **Rings:** bright thick ring = data center; solid ring = PNC client (real 10-digit Power ID); dashed ring = not a PNC
  client. Picked data centers glow.

## Summary tiles (above the picture)
For the clicked company, else the picked data centers (added up; PD the highest).
- Row 1: **Suppliers, Customers, Equity, Financing, Offtakers**: the workbook figures added up over the parties listed for
  it (MW left out), with how many are listed and how many have a figure.
- Row 2: **Direct exposure (DHE)** and **Borrower PD** from DHE / PD columns when the workbook has them (any tab: a
  "Power ID" column and a column named DHE / PD to its right), else DHE from lines whose loan type says DHE, else empty;
  **Indirect exposure**: lines whose Relationship Assignment says Indirect; **Off-balance sheet**: lines whose Off-Balance
  Sheet column is not "Not off B/S" (leases not yet commenced, purchase commitments …), at their amount.

## Using the picture
- Hover a company: only it and its direct neighbours stay lit. Click: keep that view, show its summary tiles and list its
  relationships on the right (its own list first, then "Listed as … by"). Click empty space to clear.
- **Bring in its relationships:** a clicked company with more lines in the workbook (its 3rd order list, other data
  centers that list it) shows a button that draws them around it. **← Back** undoes the last click or bring-in.
- Drag any company; *Rearrange* lets the layout settle again; *Fit* shows all. *Find a company*, *PNG*, *Download as
  HTML* (keeps hover, tiles and bring-in).
- Choices: data centers to start from (empty = whole workbook) and whether to add everything listed for their parties;
  tabs; relationship types; bubble size; minimum links per company.

## Relationships in this picture
A table under the picture with Source and Level (2nd / 3rd order) columns, filters (name, relationship, source, level),
Sort by, and a switch to also list the lines a click can bring in. CSV download.
