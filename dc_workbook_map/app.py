"""Data Center Workbook Map: upload the data center workbook and see its companies and relationships as one network.

    streamlit run app.py

Reads only the uploaded file (no database). One node per company: a company listed under several ids or tabs is one
bubble, and a data center's entities are folded into their parent company unless shown separately. Workbook logic is
in wb_core.py; this file is the page and the picture."""
import html as _html
import json
import pathlib

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import wb_core as w

st.set_page_config(page_title="Data Center Workbook Map", page_icon="🕸️", layout="wide")
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
WIDE = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}
HERE = pathlib.Path(__file__).parent
VIS_JS = (HERE / "static" / "vis-network.min.js").read_text(encoding="utf-8")
HEIGHT = 760
ALL = "Whole workbook"

st.markdown("""<style>
.block-container {padding-top: 2.2rem; max-width: 1600px;}
div[data-baseweb="select"] span[data-baseweb="tag"] {max-width: none;}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Reading the workbook…", max_entries=4)
def load(data: bytes) -> w.Book:
    return w.build_links(w.read_workbook(data))


# =============================================================================== the picture (vis-network, bundled)
PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__</title><style>
html,body{margin:0;background:#0f1216;color:#e5e7eb;font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:13px}
#head{padding:10px 14px 0 14px;display:__HEAD__} #head b{font-size:16px} #head span{color:#9aa3b2;margin-left:10px}
#wrap{display:flex;height:__H__}
#net{flex:1;position:relative;background:radial-gradient(circle at 50% 42%,#1b212b 0%,#0f1216 72%);border-radius:10px;overflow:hidden}
#canvas{position:absolute;inset:0}
#bar{position:absolute;top:10px;left:10px;z-index:5;display:flex;gap:6px;align-items:center}
#bar input{background:#1a1f27;border:1px solid #333b47;color:#e5e7eb;border-radius:8px;padding:6px 10px;width:230px;font:inherit}
#bar button{background:#1a1f27;border:1px solid #333b47;color:#e5e7eb;border-radius:8px;padding:6px 10px;cursor:pointer;font:inherit}
#bar button:hover{border-color:#6b7280}
#side{width:310px;margin-left:10px;padding:4px 6px 4px 12px;overflow:auto;border-left:1px solid #242a33}
#side h3{margin:4px 0 2px 0;font-size:16px} .muted{color:#9aa3b2} .tag{display:inline-block;border:1px solid #3a4250;border-radius:10px;
padding:1px 8px;margin:4px 4px 0 0;font-size:11.5px} .rel{margin:10px 0 2px 0;font-weight:600}
.row{display:flex;justify-content:space-between;gap:8px;padding:3px 0;border-bottom:1px solid #1f252e;cursor:pointer}
.row:hover{background:#1a1f27} .row .amt{color:#cbd2dc;white-space:nowrap}
.sw{display:inline-block;width:22px;height:0;border-top:3px solid;vertical-align:middle;margin-right:6px}
#legend{display:flex;flex-wrap:wrap;gap:6px 18px;padding:10px 4px 2px 4px;font-size:12px;color:#cbd2dc}
#legend .it{white-space:nowrap} .dot{display:inline-block;width:12px;height:12px;border-radius:50%;vertical-align:middle;margin-right:6px}
div.vis-tooltip{background:#1a1f27 !important;color:#e5e7eb !important;border:1px solid #3a4250 !important;border-radius:8px !important;
font-family:inherit !important;font-size:12.5px !important;padding:8px 10px !important;max-width:360px;white-space:normal !important;
box-shadow:0 4px 14px rgba(0,0,0,.45)}
</style></head><body>
<div id="head"><b>__TITLE__</b><span>__SUB__</span></div>
<div id="wrap"><div id="net"><div id="bar"><input id="q" list="names" placeholder="Find a company"><datalist id="names"></datalist>
<button id="fit" title="Show the whole picture">Fit</button><button id="relayout" title="Let the companies settle again">Rearrange</button>
<button id="png" title="Save the picture as a PNG">PNG</button></div><div id="canvas"></div></div><div id="side"></div></div>
<div id="legend"></div>
<script>__VIS__</script>
<script>
const D = __DATA__;
const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const money = (x, k) => x == null ? "" : (k === "MW" ? x.toLocaleString("en-US", {maximumFractionDigits: 1}) + " MW"
                                                    : "$" + Math.round(x).toLocaleString("en-US"));
const el = h => { const d = document.createElement("div"); d.innerHTML = h; return d; };
const byId = {}; D.nodes.forEach(n => byId[n.id] = n);
const MEAN = D.types;
const BASE_OP = D.edges.length > 150 ? 0.4 : 0.7;          // calmer at rest when there are many lines; full colour on hover

// ---- nodes: bright thick ring = data center; solid ring = PNC client (has a Power ID); dashed ring = not a PNC client
function nodeStyle(n, dim) {
  const border = dim ? "#262c35" : (n.dc ? "#f3f4f6" : (n.pnc ? "#aab3c2" : "#6b7280"));
  const bg = dim ? "#13171d" : (n.dc ? "#26303f" : "#1c222b");
  return {color: {background: bg, border: border, highlight: {background: bg, border: "#ffffff"}, hover: {background: bg, border: "#ffffff"}},
          font: {color: dim ? "rgba(229,231,235,0.10)" : "#e5e7eb", size: n.dc ? 15 + Math.round(n.size / 5) : 11 + Math.round(n.size / 9),
                 face: "IBM Plex Sans, Segoe UI, Arial", strokeWidth: dim ? 0 : 3, strokeColor: "#0f1216", bold: n.dc ? {color: dim ? "rgba(229,231,235,0.10)" : "#ffffff"} : undefined}};
}
function tipNode(n) {
  let h = "<b>" + esc(n.label) + "</b><br><span class='muted'>" + (n.dc ? "Data center" : "Party") + " · " +
          (n.pnc ? "PNC client (Power ID)" : "not a PNC client") + "</span>";
  h += "<br>Companies linked: " + n.links;
  const a = Object.entries(n.amounts || {}); if (a.length) h += "<br>" + a.map(([k, v]) => esc(k) + ": " + esc(v)).join("<br>");
  if (n.parts && n.parts.length) h += "<br><span class='muted'>Includes: " + n.parts.map(esc).join(", ") + "</span>";
  return el(h);
}
const nodes = new vis.DataSet(D.nodes.map(n => Object.assign({id: n.id, label: n.label, size: n.size, shape: "dot",
  borderWidth: n.dc ? 3 : 1.6, borderWidthSelected: n.dc ? 4 : 2.5, shapeProperties: {borderDashes: n.pnc || n.dc ? false : [4, 3]},
  shadow: n.sel ? {enabled: true, color: "rgba(147,197,253,0.85)", size: 26, x: 0, y: 0} : {enabled: false},
  title: tipNode(n)}, nodeStyle(n, false))));

// ---- lines: colour = relationship type; several types between two companies bend apart
const pairN = {};
const E = D.edges.map((e, i) => {
  const k = [e.a, e.b].sort().join("|"); const r = pairN[k] = (pairN[k] || 0) + 1; return Object.assign({id: i, rank: r - 1}, e); });
function tipEdge(e) {
  const A = byId[e.from], B = byId[e.to];
  let h = "<b>" + esc(A.label) + "</b> " + (e.arrow ? "&rarr;" : "&mdash;") + " <b>" + esc(B.label) + "</b><br>";
  const p = byId[e.b]; h += esc(e.type) + ": " + esc(p.label) + " " + esc(MEAN[e.type] || "") ;
  const f = Object.entries(e.figs || {}); if (f.length) h += "<br>" + f.map(([k, x]) => "Listed " + esc(k) + ": " + money(x, k)).join("<br>");
  if (e.pct != null) h += "<br>Relationship %: " + (e.pct * 100).toLocaleString("en-US", {maximumFractionDigits: 1}) + "%";
  if (e.offbs != null) h += "<br>Off-balance sheet: " + money(e.offbs, "");
  if (e.loan) h += "<br>Loan type: " + esc(e.loan);
  h += "<br><span class='muted'>" + e.tabs.map(esc).join(", ") + " · " + e.rows + " workbook line" + (e.rows > 1 ? "s" : "") + "</span>";
  return el(h);
}
const edges = new vis.DataSet(E.map(e => ({id: e.id, from: e.from, to: e.to, width: e.width,
  color: {color: e.color, opacity: BASE_OP, highlight: e.color, hover: e.color},
  arrows: e.arrow ? {to: {enabled: true, scaleFactor: 0.55}} : {to: {enabled: false}},
  dashes: e.type === "Parent" ? [6, 5] : false,
  smooth: {enabled: true, type: e.rank % 2 ? "curvedCCW" : "curvedCW", roundness: 0.10 + 0.12 * Math.floor(e.rank / 2 + 0.5)},
  title: tipEdge(e)})));

const net = new vis.Network(document.getElementById("canvas"), {nodes, edges}, {
  physics: {solver: "forceAtlas2Based", forceAtlas2Based: {gravitationalConstant: -140, centralGravity: 0.008, springLength: 210,
            springConstant: 0.04, avoidOverlap: 1}, stabilization: {iterations: 500, fit: true}},
  interaction: {hover: true, tooltipDelay: 120, hideEdgesOnDrag: false, multiselect: false},
  edges: {selectionWidth: 0, hoverWidth: 0.6}});
net.on("stabilizationIterationsDone", () => net.setOptions({physics: false}));   // settled: nodes stay put, drag still works
net.on("beforeDrawing", ctx => { ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = "#0f1216";
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height); ctx.restore(); });

// ---- highlight: hover a company = it and its direct neighbours; click = keep it; click empty space = clear
let pinned = null;
function focusOn(id) {
  const keep = new Set(net.getConnectedNodes(id)); keep.add(id); const ke = new Set(net.getConnectedEdges(id));
  nodes.update(D.nodes.map(n => Object.assign({id: n.id}, nodeStyle(n, !keep.has(n.id)))));
  edges.update(E.map(e => ({id: e.id, color: {color: e.color, opacity: ke.has(e.id) ? 1 : 0.04, highlight: e.color, hover: e.color}})));
}
function clearFocus() {
  nodes.update(D.nodes.map(n => Object.assign({id: n.id}, nodeStyle(n, false))));
  edges.update(E.map(e => ({id: e.id, color: {color: e.color, opacity: BASE_OP, highlight: e.color, hover: e.color}})));
}
function pin(id, zoom) {
  pinned = id; focusOn(id); side(id); net.selectNodes([id]);
  if (zoom) net.focus(id, {scale: Math.max(net.getScale(), 0.9), animation: {duration: 500}});
}
net.on("hoverNode", p => { if (pinned == null) focusOn(p.node); });
net.on("blurNode", () => { if (pinned == null) clearFocus(); });
net.on("click", p => { if (p.nodes.length) pin(p.nodes[0], false); else if (!p.edges.length) { pinned = null; clearFocus(); side(null); net.unselectAll(); } });
net.on("doubleClick", p => { if (p.nodes.length) pin(p.nodes[0], true); });

// ---- side panel: the clicked company and its relationships
function side(id) {
  const S = document.getElementById("side");
  if (id == null) {
    const ndc = D.nodes.filter(n => n.dc).length;
    S.innerHTML = "<h3>" + D.nodes.length.toLocaleString("en-US") + " companies</h3><div class='muted'>" + ndc + " data centers · " +
      D.edges.length.toLocaleString("en-US") + " relationships from " + D.n_lines.toLocaleString("en-US") + " workbook lines</div>" +
      "<p>Hover a company to see only its direct links. Click it to keep that view and list its relationships here; " +
      "click empty space to clear. Drag a company to move it; scroll to zoom.</p><p class='muted'>Bubble size: " + esc(D.size_by) +
      ".<br>Line width: the amount listed in the workbook, compared only with amounts of the same kind.</p>";
    return;
  }
  const n = byId[id];
  let h = "<h3>" + esc(n.label) + "</h3>" + "<span class='tag'>" + (n.dc ? "Data center" : "Party") + "</span>" +
          "<span class='tag'>" + (n.pnc ? "PNC client" : "not a PNC client") + "</span>";
  h += "<div class='muted' style='margin-top:6px'>Workbook ids: " + n.ids.map(esc).join(", ") + "</div>";
  if (n.parts && n.parts.length) h += "<div class='muted'>Includes: " + n.parts.map(esc).join(", ") + "</div>";
  if (n.tabs.length) h += "<div class='muted'>Tabs: " + n.tabs.map(esc).join(", ") + "</div>";
  const groups = {};
  E.filter(e => e.a === id || e.b === id).forEach(e => { const o = e.a === id ? e.b : e.a;
    (groups[e.type] = groups[e.type] || []).push({o: o, e: e}); });
  for (const t of Object.keys(groups)) {
    const rows = groups[t].sort((x, y) => (y.e.amount || 0) - (x.e.amount || 0));
    h += "<div class='rel'><span class='sw' style='border-color:" + rows[0].e.color + "'></span>" + esc(t) + " (" + rows.length + ")</div>";
    for (const r of rows) h += "<div class='row' data-id='" + esc(r.o) + "'><span>" + esc(byId[r.o].label) + "</span><span class='amt'>" +
                                money(r.e.amount, r.e.kind) + "</span></div>";
  }
  S.innerHTML = h;
  S.querySelectorAll(".row").forEach(r => r.onclick = () => pin(r.dataset.id, true));
}
side(null);

// ---- legend
const L = document.getElementById("legend");
const types = [...new Set(D.edges.map(e => e.type))];
L.innerHTML = types.map(t => { const e = D.edges.find(x => x.type === t);
    return "<span class='it'><span class='sw' style='border-color:" + e.color + (t === "Parent" ? ";border-top-style:dashed" : "") + "'></span>" +
           esc(t) + " <span class='muted'>" + esc(MEAN[t] || "") + "</span></span>"; }).join("") +
  "<span class='it'><span class='dot' style='border:3px solid #f3f4f6;background:#26303f'></span>Data center</span>" +
  (D.nodes.some(n => n.sel) ? "<span class='it'><span class='dot' style='border:3px solid #f3f4f6;background:#26303f;box-shadow:0 0 10px 3px rgba(147,197,253,.85)'></span>Picked</span>" : "") +
  "<span class='it'><span class='dot' style='border:2px solid #aab3c2;background:#1c222b'></span>PNC client</span>" +
  "<span class='it'><span class='dot' style='border:2px dashed #6b7280;background:#1c222b'></span>Not a PNC client</span>" +
  "<span class='it muted'>Arrows: the way money goes (customers pay, suppliers are paid, lenders lend)</span>";

// ---- search, fit, rearrange, PNG
const dl = document.getElementById("names");
D.nodes.map(n => n.label).sort().forEach(x => { const o = document.createElement("option"); o.value = x; dl.appendChild(o); });
document.getElementById("q").addEventListener("change", ev => {
  const n = D.nodes.find(x => x.label.toLowerCase() === ev.target.value.trim().toLowerCase()); if (n) pin(n.id, true); });
document.getElementById("fit").onclick = () => net.fit({animation: {duration: 500}});
document.getElementById("relayout").onclick = () => { net.setOptions({physics: true}); net.stabilize(300); };
document.getElementById("png").onclick = () => {
  const c = document.querySelector("#canvas canvas"); const a = document.createElement("a");
  a.href = c.toDataURL("image/png"); a.download = "workbook_map.png"; document.body.appendChild(a); a.click(); a.remove(); };
</script></body></html>"""


def page_html(G: dict, title: str, sub: str, standalone: bool) -> str:
    data = dict(G, types={t: s[2] for t, s in {**w.TYPE_STYLE, w.PARENT: w.PARENT_STYLE}.items()})
    js = json.dumps(data, default=lambda o: None).replace("</", "<\\/")
    return (PAGE.replace("__VIS__", VIS_JS).replace("__DATA__", js)
                .replace("__TITLE__", _html.escape(title)).replace("__SUB__", _html.escape(sub))
                .replace("__HEAD__", "block" if standalone else "none")
                .replace("__H__", "calc(100vh - 110px)" if standalone else f"{HEIGHT}px"))


# =============================================================================== the page
st.title("🕸️ Data Center Workbook Map")
st.caption("Upload the data center workbook to see its companies and relationships as one network. "
           "Only the file is read: no PNC payment data, nothing is stored.")
up = st.file_uploader("Workbook (.xlsx)", type=["xlsx", "xlsm"])
if up is None:
    st.info("Choose the workbook to start. Every tab with a 'Master Power ID' and a 'Second Order' header is read.")
    st.stop()
try:
    B = load(up.getvalue())
except Exception as e:                                       # a file in another layout: say what was looked for
    st.error(f"This file could not be read as the data center workbook: {e}")
    st.stop()

c1, c2 = st.columns([3, 1.3], vertical_alignment="bottom") if _V >= (1, 36) else st.columns([3, 1.3])
ents = st.session_state.get("o_ents", False)
CH = w.center_choices(B, entities=ents)
names = dict(zip(CH.key, CH.name))
pick = c1.multiselect("Data centers", list(names), format_func=lambda k: names.get(k, k), placeholder=ALL,
                      help="Leave empty for the whole workbook, or pick one or more data centers to see their relationships.")
hops = c2.radio("Show", ["Direct relationships", "Also their parties' other data centers"], horizontal=False, disabled=not pick,
                help="With data centers picked: their own parties only, or also the other data centers those parties work with.")
d1, d2, d3, d4 = st.columns([1.6, 1.6, 1.3, 1.0])
tabs = d1.multiselect("Tabs", B.tabs, default=B.tabs)
types = d2.multiselect("Relationship types", B.types, default=B.types)
size_by = d3.selectbox("Bubble size", w.size_choices(B),
                       help="Number of companies linked, or the total amount listed in the workbook of one kind "
                            "(amounts of different kinds, such as dollars and MW, are never added together).")
min_links = d4.number_input("Companies with at least … links", 1, 50, 1, help="Hide companies linked to fewer companies than this "
                            "(picked data centers are always shown).")
e1, e2, _ = st.columns([1.6, 1.6, 2.9])
ents = e1.toggle("Show data center entities separately", key="o_ents", help="Off: a data center's legal entities are one bubble "
                 "with their parent company. On: each entity is its own bubble, linked to its parent by a dashed line.")
parents = e2.toggle("Parent → entity lines", value=True, disabled=not ents)

v = w.View(tabs=tabs or None, types=types or None, centers=pick or None, hops=2 if hops.startswith("Also") else 1,
           min_links=int(min_links), parents=parents, entities=ents, size_by=size_by)
if not tabs or not types:
    st.warning("Pick at least one tab and one relationship type.")
    st.stop()
G = w.network(B, v)
if not G["nodes"]:
    st.info("Nothing to draw with these choices.")
    st.stop()

ndc = sum(n["dc"] for n in G["nodes"])
sub = (f"{up.name} · {len(G['nodes']):,} companies ({ndc:,} data centers) · {len(G['edges']):,} relationships · "
       + (", ".join(names.get(k, k) for k in pick) if pick else ALL.lower()))
components.html(page_html(G, "Data Center Workbook Map", sub, standalone=False), height=HEIGHT + 70, scrolling=False)
x1, x2 = st.columns([1, 4], vertical_alignment="center") if _V >= (1, 36) else st.columns([1, 4])
x1.download_button("Download as HTML", page_html(G, "Data Center Workbook Map", sub, standalone=True),
                   file_name="workbook_map.html", mime="text/html", **WIDE)
x2.caption(f"{sub}. The HTML file opens in any browser and keeps hover, drag and search. "
           + (f"{B.dropped:,} workbook lines name no data center or no party and are not drawn." if B.dropped else ""))

with st.expander("Relationships in this picture", expanded=False):
    nm = {n["id"]: n["label"] for n in G["nodes"]}
    T = pd.DataFrame([{"data center": nm[e["a"]], "party": nm[e["b"]], "relationship": e["type"],
                       "amount listed": w.fmt_amount(e["amount"], e["kind"] or "other") if e["amount"] is not None else "",
                       "amount kind": e["kind"] or "", "relationship %": f"{e['pct']:.0%}" if e["pct"] is not None else "",
                       "tabs": ", ".join(e["tabs"]), "workbook lines": e["rows"]} for e in G["edges"]])
    st.dataframe(T, hide_index=True, **WIDE)
    st.download_button("Download as CSV", T.to_csv(index=False), file_name="workbook_relationships.csv", mime="text/csv")
