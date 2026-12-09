# Data Center Workbook Map

Upload the data center workbook and see its companies and relationships as one interactive network. Only the uploaded
file is read: no database, no PNC payment data, nothing stored.

    pip install -r requirements.txt
    streamlit run app.py

## Files
| File | What it holds |
|---|---|
| `app.py` | The page: upload, choices, the network picture, HTML / CSV downloads |
| `wb_core.py` | The workbook reader (copied unchanged from the Data Center Network Explorer, draft 7) and the network build. No Streamlit |
| `static/vis-network.min.js` | The network library (vis-network 9.1.9, Apache-2.0 / MIT), bundled so the app needs no internet |
| `.streamlit/config.toml` | Dark theme, 50 MB upload limit |

## How the workbook becomes a network
- **Tabs read:** every tab with a "Master Power ID" and a "Second Order" header (the header row is found in the first 15
  rows; columns are matched by header text, so their order may differ per tab). Other tabs are skipped.
- **One node per company:** a company listed under several ids or tabs is one bubble (ids grouped by a cleaned name key).
  A data center's entities are folded into their parent company unless "Show data center entities separately" is on.
- **Lines:** each workbook line links its data center (the entity, or the parent when the entity is blank or the Default
  DC bucket) to the second-order party. Lines between the same two companies and type are combined; their amounts are
  summed within their kind only (payments, commitment, tenant revenue, exposure, MW are never added together).
- **Colour = relationship type:** Customer violet, Supplier teal, Financing amber, Equity pink, Data Center blue;
  Parent → entity dashed grey (only with entities shown). Colours checked for a dark page and colour-blind readers.
- **Arrows = the way money goes:** a customer pays the data center, the data center pays a supplier, a lender lends to
  it. Equity and Data Center lines have no arrow (the workbook does not say which way).
- **Rings:** bright thick ring = data center; solid ring = PNC client (has a real 10-digit Power ID); dashed ring = not a
  PNC client (made-up DCM / DCC / XX ids). Picked data centers glow.
- **Bubble size:** number of companies linked (default), or the total amount of one kind listed on the company's lines.
- **Line width:** square root of the amount listed, compared only with amounts of the same kind.

## Using the picture
- Hover a company: only it and its direct neighbours stay lit. Click: keep that view and list its relationships on the
  right (click a name there to jump to it). Click empty space to clear. Double-click to zoom to a company.
- Drag any company; the layout settles once and then stays put. *Rearrange* lets it settle again; *Fit* shows all.
- *Find a company* searches by name. *PNG* saves the picture; *Download as HTML* saves an interactive copy that opens in
  any browser.
- Choices: data centers to start from (empty = whole workbook) and whether to add their parties' other data centers;
  tabs; relationship types; bubble size; minimum links per company.
