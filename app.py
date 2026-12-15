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
ALL = "Pick one or more data centers"

st.markdown("""<style>
.block-container {padding-top: 2.2rem; max-width: 1600px;}
div[data-baseweb="select"] span[data-baseweb="tag"] {max-width: none;}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Reading the workbook…", max_entries=4)
def load(data: bytes) -> w.Book:
    return w.build_links(w.read_workbook(data), w.read_credit(data))


@st.cache_data(show_spinner="Building the picture…", max_entries=16)
def build(file_key: str, view: tuple, _book: w.Book) -> dict:
    """The network for one view, kept per file and choices (a table filter or a rerun does not rebuild it)."""
    return w.network(_book, w.View(*view))


# =============================================================================== the picture (vis-network, bundled)
PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__</title><style>
html,body{margin:0;background:#0f1216;color:#e5e7eb;font-family:'IBM Plex Sans','Segoe UI',Arial,sans-serif;font-size:13px}
#head{padding:10px 14px 0 14px;display:__HEAD__} #head b{font-size:16px} #head span{color:#9aa3b2;margin-left:10px}
#tiles{padding:4px 2px 10px 2px;min-height:150px}
#tiles .ttl{font-size:15px;margin:0 0 8px 2px} #tiles .ttl b{font-size:17px}
.trow{display:grid;gap:8px;margin-bottom:8px} .r1{grid-template-columns:repeat(5,minmax(0,1fr))} .r2{grid-template-columns:repeat(4,minmax(0,1fr))}
.tile{background:#161b22;border:1px solid #262c35;border-radius:10px;padding:8px 12px}
.tile .lb{color:#9aa3b2;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tile .v{font-size:19px;font-weight:600;margin-top:2px;font-variant-numeric:tabular-nums}
.tile .s{color:#7c8696;font-size:11.5px;margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tile .na{color:#6b7280;font-weight:400}
#wrap{display:flex;height:__H__}
#net{flex:1;position:relative;background:radial-gradient(circle at 50% 42%,#1b212b 0%,#0f1216 72%);border-radius:10px;overflow:hidden}
#canvas{position:absolute;inset:0}
#bar{position:absolute;top:10px;left:10px;z-index:5;display:flex;gap:6px;align-items:center}
#bar input{background:#1a1f27;border:1px solid #333b47;color:#e5e7eb;border-radius:8px;padding:6px 10px;width:230px;font:inherit}
button{background:#1a1f27;border:1px solid #333b47;color:#e5e7eb;border-radius:8px;padding:6px 10px;cursor:pointer;font:inherit}
button:hover{border-color:#6b7280} button:disabled{opacity:.4;cursor:default;border-color:#333b47}
button.go{border-color:#3b82f6;margin-top:10px;width:100%}
#side{width:320px;margin-left:10px;padding:4px 6px 4px 12px;overflow:auto;border-left:1px solid #242a33}
#side h3{margin:4px 0 2px 0;font-size:16px} .muted{color:#9aa3b2} .tag{display:inline-block;border:1px solid #3a4250;border-radius:10px;
padding:1px 8px;margin:4px 4px 0 0;font-size:11.5px} .rel{margin:10px 0 2px 0;font-weight:600}
.row{display:flex;justify-content:space-between;gap:8px;padding:3px 0;border-bottom:1px solid #1f252e;cursor:pointer}
.row:hover{background:#1a1f27} .row .amt{color:#cbd2dc;white-space:nowrap} .row small{color:#7c8696}
.sw{display:inline-block;width:22px;height:0;border-top:3px solid;vertical-align:middle;margin-right:6px}
#legend{display:flex;flex-wrap:wrap;gap:6px 18px;padding:10px 4px 2px 4px;font-size:12px;color:#cbd2dc}
#legend .it{white-space:nowrap} .dot{display:inline-block;width:12px;height:12px;border-radius:50%;vertical-align:middle;margin-right:6px}
div.vis-tooltip{background:#1a1f27 !important;color:#e5e7eb !important;border:1px solid #3a4250 !important;border-radius:8px !important;
font-family:inherit !important;font-size:12.5px !important;padding:8px 10px !important;max-width:380px;white-space:normal !important;
box-shadow:0 4px 14px rgba(0,0,0,.45)}
</style></head><body>
<div id="head"><b>__TITLE__</b><span>__SUB__</span></div>
<div id="tiles"></div>
<div id="wrap"><div id="net"><div id="bar"><button id="back" title="Undo the last click: a company brought in or picked">&larr; Back</button>
<input id="q" list="names" placeholder="Find a company"><datalist id="names"></datalist>
<button id="fit" title="Show the whole picture">Fit</button><button id="relayout" title="Let the companies settle again">Rearrange</button>
<button id="png" title="Save the picture as a PNG">PNG</button></div><div id="canvas"></div></div><div id="side"></div></div>
<div id="legend"></div>
<script>__VIS__</script>
<script>
const D = __DATA__;
const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const money = (x, k) => x == null ? "" : (k === "MW" ? x.toLocaleString("en-US", {maximumFractionDigits: 1}) + " MW"
                                                    : "$" + Math.round(x).toLocaleString("en-US"));
const num = x => Number(x).toLocaleString("en-US");
const el = h => { const d = document.createElement("div"); d.innerHTML = h; return d; };
const byId = {}; D.nodes.forEach(n => byId[n.id] = n);
const MEAN = D.types, COLOR = D.colors;
const said = (t, a) => esc(MEAN[t] || "").replace("the listing company", "<b>" + esc(a) + "</b>");

// ---- what is drawn: the lines of this view at first; a company's other lines are brought in on request
const pairN = {};
const E = D.edges.map((e, i) => {
  const k = [e.a, e.b].sort().join("|"); const r = pairN[k] = (pairN[k] || 0) + 1; return Object.assign({id: i, rank: r - 1}, e); });
const shownN = new Set(D.nodes.filter(n => n.in).map(n => n.id));
const shownE = new Set(E.filter(e => e.in).map(e => e.id));
const BASE_OP = shownE.size > 150 ? 0.4 : 0.7;          // calmer at rest when there are many lines; full colour on hover

// ---- nodes: bright thick ring = data center; solid ring = PNC client (has a Power ID); dashed ring = not a PNC client
function nodeStyle(n, dim) {
  const border = dim ? "#262c35" : (n.dc ? "#f3f4f6" : (n.pnc ? "#aab3c2" : "#6b7280"));
  const bg = dim ? "#13171d" : (n.dc ? "#26303f" : "#1c222b");
  return {color: {background: bg, border: border, highlight: {background: bg, border: "#ffffff"}, hover: {background: bg, border: "#ffffff"}},
          font: {color: dim ? "rgba(229,231,235,0.10)" : "#e5e7eb", size: n.dc ? 15 + Math.round(n.size / 5) : 11 + Math.round(n.size / 9),
                 face: "IBM Plex Sans, Segoe UI, Arial", strokeWidth: dim ? 0 : 3, strokeColor: "#0f1216", bold: n.dc ? {color: dim ? "rgba(229,231,235,0.10)" : "#ffffff"} : undefined}};
}
function more(id) { return E.filter(e => !shownE.has(e.id) && (e.a === id || e.b === id)); }
function others(id) { return new Set(more(id).map(e => e.a === id ? e.b : e.a).filter(k => !shownN.has(k))); }
function tipNode(n) {
  let h = "<b>" + esc(n.label) + "</b><br><span class='muted'>" + (n.dc ? "Data center" : "Party") + " · " +
          (n.pnc ? "PNC client (Power ID)" : "not a PNC client") + "</span>";
  h += "<br>Companies linked in the workbook: " + n.links;
  const a = Object.entries(n.amounts || {}); if (a.length) h += "<br>" + a.map(([k, v]) => esc(k) + ": " + esc(v)).join("<br>");
  if (n.parts && n.parts.length) h += "<br><span class='muted'>Includes: " + n.parts.map(esc).join(", ") + "</span>";
  const m = others(n.id).size; if (m) h += "<br><span class='muted'>Click, then &ldquo;Bring in its relationships&rdquo;: " + m + " more compan" + (m > 1 ? "ies" : "y") + "</span>";
  return el(h);
}
const visNode = n => Object.assign({id: n.id, label: n.label, size: n.size, shape: "dot",
  borderWidth: n.dc ? 3 : 1.6, borderWidthSelected: n.dc ? 4 : 2.5, shapeProperties: {borderDashes: n.pnc || n.dc ? false : [4, 3]},
  shadow: n.sel ? {enabled: true, color: "rgba(147,197,253,0.85)", size: 26, x: 0, y: 0} : {enabled: false},
  title: tipNode(n)}, nodeStyle(n, false));

// ---- lines: colour = relationship type; several types between two companies bend apart
function tipEdge(e) {
  const A = byId[e.from], B = byId[e.to];
  let h = "<b>" + esc(A.label) + "</b> " + (e.arrow ? "&rarr;" : "&mdash;") + " <b>" + esc(B.label) + "</b><br>";
  h += esc(e.type) + ": " + esc(byId[e.b].label) + " " + said(e.type, byId[e.a].label);
  const f = Object.entries(e.figs || {}); if (f.length) h += "<br>" + f.map(([k, x]) => "Listed " + esc(k) + ": " + money(x, k)).join("<br>");
  if (e.pct != null) h += "<br>Relationship %: " + (e.pct * 100).toLocaleString("en-US", {maximumFractionDigits: 1}) + "%";
  if (e.assign) h += "<br>Assignment: " + esc(e.assign);
  if (e.offbs_label) h += "<br>Off-balance sheet: " + esc(e.offbs_label) + (e.offbs != null ? " (" + money(e.offbs, "") + ")" : "");
  else if (e.offbs != null) h += "<br>Off-balance sheet: " + money(e.offbs, "");
  if (e.loan) h += "<br>Loan type: " + esc(e.loan);
  if (e.sources.length) h += "<br>Source: " + e.sources.map(esc).join(", ");
  h += "<br><span class='muted'>" + (e.levels.length ? e.levels.join(", ") + " list · " : "") + e.rows + " workbook line" + (e.rows > 1 ? "s" : "") + "</span>";
  return el(h);
}
const visEdge = e => ({id: e.id, from: e.from, to: e.to, width: e.width,
  color: {color: e.color, opacity: BASE_OP, highlight: e.color, hover: e.color},
  arrows: e.arrow ? {to: {enabled: true, scaleFactor: 0.55}} : {to: {enabled: false}},
  dashes: e.type === "Parent" ? [6, 5] : (e.dash || false),
  smooth: {enabled: true, type: e.rank % 2 ? "curvedCCW" : "curvedCW", roundness: 0.10 + 0.12 * Math.floor(e.rank / 2 + 0.5)},
  title: tipEdge(e)});

const nodes = new vis.DataSet(D.nodes.filter(n => shownN.has(n.id)).map(visNode));
const edges = new vis.DataSet(E.filter(e => shownE.has(e.id)).map(visEdge));
const net = new vis.Network(document.getElementById("canvas"), {nodes, edges}, {
  physics: {solver: "forceAtlas2Based", forceAtlas2Based: {gravitationalConstant: -140, centralGravity: 0.008, springLength: 210,
            springConstant: 0.04, avoidOverlap: 1}, stabilization: {iterations: 500, fit: true}},
  interaction: {hover: true, tooltipDelay: 120, hideEdgesOnDrag: false, multiselect: false},
  edges: {selectionWidth: 0, hoverWidth: 0.6}});
net.on("stabilizationIterationsDone", () => net.setOptions({physics: false}));   // settled: nodes stay put, drag still works
net.on("beforeDrawing", ctx => { ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = "#0f1216";
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height); ctx.restore(); });

// ---- highlight: hover a company = it and its direct neighbours; click = keep it; click empty space = clear
let pinned = null; const hist = [];
const backBtn = document.getElementById("back");
const updBack = () => backBtn.disabled = !hist.length;
function focusOn(id) {
  const keep = new Set(net.getConnectedNodes(id)); keep.add(id); const ke = new Set(net.getConnectedEdges(id).map(String));
  nodes.update([...shownN].map(k => Object.assign({id: k}, nodeStyle(byId[k], !keep.has(k)))));
  edges.update([...shownE].map(i => ({id: i, color: {color: E[i].color, opacity: ke.has(String(i)) ? 1 : 0.04, highlight: E[i].color, hover: E[i].color}})));
}
function clearFocus() {
  nodes.update([...shownN].map(k => Object.assign({id: k}, nodeStyle(byId[k], false))));
  edges.update([...shownE].map(i => ({id: i, color: {color: E[i].color, opacity: BASE_OP, highlight: E[i].color, hover: E[i].color}})));
}
function pin(id, zoom, noHist) {
  if (!noHist && id !== pinned) hist.push({kind: "pin", prev: pinned});
  pinned = id; focusOn(id); side(id); tiles(id); net.selectNodes([id]); updBack();
  if (zoom) net.focus(id, {scale: Math.max(net.getScale(), 0.9), animation: {duration: 500}});
}
function unpin(noHist) {
  if (!noHist && pinned != null) hist.push({kind: "pin", prev: pinned});
  pinned = null; clearFocus(); side(null); tiles(null); net.unselectAll(); updBack();
}
net.on("hoverNode", p => { if (pinned == null) focusOn(p.node); });
net.on("blurNode", () => { if (pinned == null) clearFocus(); });
net.on("click", p => { if (p.nodes.length) pin(p.nodes[0], false); else if (!p.edges.length && pinned != null) unpin(); });
net.on("doubleClick", p => { if (p.nodes.length) pin(p.nodes[0], true); });

// ---- bring in a company's own relationships (its 3rd order list, other data centers that list it ...); Back undoes
function expand(id) {
  const add = more(id); if (!add.length) return;
  const newN = [...new Set(add.flatMap(e => [e.a, e.b]))].filter(k => !shownN.has(k));
  const p = net.getPositions([id])[id]; const R = Math.min(140 + 18 * newN.length, 520);
  newN.forEach((k, i) => { const t = 2 * Math.PI * i / Math.max(newN.length, 1) - Math.PI / 2;
    nodes.add(Object.assign(visNode(byId[k]), {x: p.x + R * Math.cos(t), y: p.y + R * Math.sin(t)})); shownN.add(k); });
  add.forEach(e => shownE.add(e.id)); edges.add(add.map(visEdge));
  hist.push({kind: "expand", nodes: newN, edges: add.map(e => e.id), prev: pinned});
  refresh(); pin(id, false, true);
  net.fit({nodes: [id, ...newN], animation: {duration: 500}});
}
function back() {
  const h = hist.pop(); if (!h) return;
  if (h.kind === "expand") { edges.remove(h.edges); h.edges.forEach(i => shownE.delete(i)); nodes.remove(h.nodes); h.nodes.forEach(k => shownN.delete(k)); refresh(); }
  if (h.prev == null || !shownN.has(h.prev)) unpin(true); else pin(h.prev, false, true);
  updBack();
}
backBtn.onclick = back;

// ---- summary tiles above the picture: the clicked company, else the picked data centers
const TT = D.tile_types, TLAB = {Supplier: "Suppliers", Customer: "Customers", Equity: "Equity", Financing: "Financing", Offtaker: "Offtakers"};
function tile(label, value, sub, help, color) {
  return "<div class='tile' title='" + esc(help || "") + "'><div class='lb'>" + (color ? "<span class='sw' style='width:14px;border-color:" + color + "'></span>" : "") +
         esc(label) + "</div><div class='v'>" + value + "</div><div class='s'>" + (sub || "&nbsp;") + "</div></div>";
}
function tiles(id) {
  const T = document.getElementById("tiles");
  const who = id != null ? [byId[id]] : D.nodes.filter(n => n.sel);
  if (!who.length) { T.innerHTML = "<div class='ttl muted'>Click a company (or pick data centers above) to see its summary here.</div>"; return; }
  const ts = who.map(n => n.tiles).filter(t => t);
  const name = who.length === 1 ? "<b>" + esc(who[0].label) + "</b>" : "<b>" + who.length + " picked data centers</b> <span class='muted'>(" + who.map(n => esc(n.label)).join(", ") + ")</span>";
  let h = "<div class='ttl'>Summary for " + name + (ts.length ? "" : " <span class='muted'>· the workbook lists no relationships for it</span>") + "</div><div class='trow r1'>";
  for (const t of TT) {
    const s = ts.reduce((a, x) => a + (x[t] ? x[t].sum : 0), 0), n = ts.reduce((a, x) => a + (x[t] ? x[t].n : 0), 0),
          nf = ts.reduce((a, x) => a + (x[t] ? x[t].nfig : 0), 0), k = [...new Set(ts.flatMap(x => x[t] ? x[t].kinds : []))];
    h += tile(TLAB[t] || t, money(s, ""), n ? num(n) + " listed" + (nf < n ? " · " + num(nf) + " with a figure" : "") : "none listed",
              "Workbook figures added up over the listed " + (TLAB[t] || t).toLowerCase() + " (MW left out)" + (k.length ? ". Kinds added: " + k.join(", ") : ""), COLOR[t]);
  }
  h += "</div><div class='trow r2'>";
  const sumOf = f => { const v = ts.map(x => x[f]).filter(x => x != null); return v.length ? v.reduce((a, b) => a + b, 0) : null; };
  const dhe = sumOf("dhe"), ind = sumOf("indirect"), off = sumOf("offbs");
  const pds = ts.map(x => x.pd).filter(x => x != null), pd = pds.length ? Math.max(...pds) : null;
  const labs = [...new Set(ts.flatMap(x => x.offbs_labels || []))];
  const NA = "<span class='na'>&mdash;</span>";
  const where = D.credit === "loan type" ? "lines whose loan type says DHE" : "the workbook's DHE column";
  h += tile("Direct exposure (DHE)", dhe != null ? money(dhe, "") : NA, dhe != null ? "" : (D.credit ? "none listed" : "not in the workbook"),
            D.credit ? "From " + where + (who.length > 1 ? ", added up" : "") : "The workbook has no DHE column");
  h += tile("Indirect exposure", ind != null ? money(ind, "") : money(0, ""), ts.reduce((a, x) => a + (x.n_indirect || 0), 0) + " line(s) with assignment 'Indirect'",
            "Workbook figures on lines whose Relationship Assignment says Indirect");
  h += tile("Off-balance sheet", off != null ? money(off, "") : money(0, ""), labs.length ? labs.join(", ") : "none listed",
            "Lines whose Off-Balance Sheet column is not 'Not off B/S' (leases not yet commenced, purchase commitments ...), at their amount");
  h += tile("Borrower PD", pd != null ? (pd * 100).toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2}) + "%" : NA,
            pd != null ? (who.length > 1 ? "highest of the picked" : "") : (D.credit === "columns" ? "none listed" : "not in the workbook"),
            D.credit === "columns" ? "From the workbook's PD column" : "The workbook has no PD column");
  T.innerHTML = h + "</div>";
}

// ---- side panel: the clicked company and its relationships
function side(id) {
  const S = document.getElementById("side");
  if (id == null) {
    const ndc = [...shownN].filter(k => byId[k].dc).length;
    S.innerHTML = "<h3>" + num(shownN.size) + " companies</h3><div class='muted'>" + ndc + " data centers · " +
      num(shownE.size) + " relationships</div>" +
      "<p>Hover a company to see only its direct links. Click it to keep that view, see its summary above and list its relationships here; " +
      "a company with more relationships in the workbook can bring them in. Click empty space to clear; &larr; Back undoes. Drag a company to move it; scroll to zoom.</p>" +
      "<p class='muted'>Bubble size: " + esc(D.size_by) + ".<br>Line width: the amount listed in the workbook, compared only with amounts of the same kind.</p>";
    return;
  }
  const n = byId[id];
  let h = "<h3>" + esc(n.label) + "</h3>" + "<span class='tag'>" + (n.dc ? "Data center" : "Party") + "</span>" +
          "<span class='tag'>" + (n.pnc ? "PNC client" : "not a PNC client") + "</span>";
  h += "<div class='muted' style='margin-top:6px'>Workbook ids: " + n.ids.map(esc).join(", ") + "</div>";
  if (n.parts && n.parts.length) h += "<div class='muted'>Includes: " + n.parts.map(esc).join(", ") + "</div>";
  if (n.tabs.length) h += "<div class='muted'>Tabs: " + n.tabs.map(esc).join(", ") + "</div>";
  const m = others(id), ml = more(id);
  if (ml.length) h += "<button class='go' id='expand'>Bring in its relationships (" + (m.size ? num(m.size) + " more compan" + (m.size === 1 ? "y" : "ies") + ", " : "") +
                      num(ml.length) + " line" + (ml.length > 1 ? "s" : "") + ")</button>";
  const groups = {};
  // its own list first (it is the listing company), then the companies that list it ("Listed as a supplier by")
  E.filter(e => shownE.has(e.id) && (e.a === id || e.b === id)).sort((x, y) => (x.a === id ? 0 : 1) - (y.a === id ? 0 : 1)).forEach(e => {
    const o = e.a === id ? e.b : e.a, g = e.a === id || e.type === "Parent" ? e.type : "Listed as " + e.type.toLowerCase() + " by";
    (groups[g] = groups[g] || []).push({o: o, e: e}); });
  for (const t of Object.keys(groups)) {
    const rows = groups[t].sort((x, y) => (y.e.amount || 0) - (x.e.amount || 0));
    h += "<div class='rel'><span class='sw' style='border-color:" + rows[0].e.color + "'></span>" + esc(t) + " (" + rows.length + ")</div>";
    for (const r of rows) h += "<div class='row' data-id='" + esc(r.o) + "'><span>" + esc(byId[r.o].label) +
                                (r.e.sources.length ? " <small>" + r.e.sources.map(esc).join(", ") + "</small>" : "") +
                                "</span><span class='amt'>" + money(r.e.amount, r.e.kind) + "</span></div>";
  }
  S.innerHTML = h;
  S.querySelectorAll(".row").forEach(r => r.onclick = () => pin(r.dataset.id, true));
  const b = document.getElementById("expand"); if (b) b.onclick = () => expand(id);
}

// ---- legend and search follow what is drawn
const LG = document.getElementById("legend"), dl = document.getElementById("names");
function refresh() {
  const types = [...new Set([...shownE].map(i => E[i].type))];
  LG.innerHTML = types.map(t => { const e = E.find(x => x.type === t);
      const dash = t === "Parent" ? ";border-top-style:dashed" : (e.dash ? ";border-top-style:dotted" : "");
      return "<span class='it'><span class='sw' style='border-color:" + e.color + dash + "'></span>" +
             esc(t) + " <span class='muted'>" + esc((MEAN[t] || "").replace("the listing company", "the company it is listed for")) + "</span></span>"; }).join("") +
    "<span class='it'><span class='dot' style='border:3px solid #f3f4f6;background:#26303f'></span>Data center</span>" +
    (D.nodes.some(n => n.sel) ? "<span class='it'><span class='dot' style='border:3px solid #f3f4f6;background:#26303f;box-shadow:0 0 10px 3px rgba(147,197,253,.85)'></span>Picked</span>" : "") +
    "<span class='it'><span class='dot' style='border:2px solid #aab3c2;background:#1c222b'></span>PNC client</span>" +
    "<span class='it'><span class='dot' style='border:2px dashed #6b7280;background:#1c222b'></span>Not a PNC client</span>" +
    "<span class='it muted'>Arrows: the way money goes (customers pay, suppliers are paid, lenders lend)</span>";
  dl.innerHTML = ""; [...shownN].map(k => byId[k].label).sort().forEach(x => { const o = document.createElement("option"); o.value = x; dl.appendChild(o); });
}
refresh(); side(null); tiles(null); updBack();

// ---- search, fit, rearrange, PNG
document.getElementById("q").addEventListener("change", ev => {
  const n = D.nodes.find(x => shownN.has(x.id) && x.label.toLowerCase() === ev.target.value.trim().toLowerCase()); if (n) pin(n.id, true); });
document.getElementById("fit").onclick = () => net.fit({animation: {duration: 500}});
document.getElementById("relayout").onclick = () => { net.setOptions({physics: true}); net.stabilize(300); };
document.getElementById("png").onclick = () => {
  const c = document.querySelector("#canvas canvas"); const a = document.createElement("a");
  a.href = c.toDataURL("image/png"); a.download = "workbook_map.png"; document.body.appendChild(a); a.click(); a.remove(); };
</script></body></html>"""


def page_html(G: dict, title: str, sub: str, standalone: bool) -> str:
    sty = {**w.TYPE_STYLE, w.PARENT: w.PARENT_STYLE}
    data = dict(G, types={t: s[2] for t, s in sty.items()}, colors={t: s[0] for t, s in sty.items()})
    js = json.dumps(data, default=lambda o: None).replace("</", "<\\/")
    return (PAGE.replace("__VIS__", VIS_JS).replace("__DATA__", js)
                .replace("__TITLE__", _html.escape(title)).replace("__SUB__", _html.escape(sub))
                .replace("__HEAD__", "block" if standalone else "none")
                .replace("__H__", "calc(100vh - 300px)" if standalone else f"{HEIGHT}px"))


# =============================================================================== the page
st.title("🕸️ Data Center Workbook Map")
st.caption("Upload the data center workbook to see its companies and relationships as one network. "
           "Only the file is read: no PNC payment data, nothing is stored.")
up = st.file_uploader("Workbook (.xlsx)", type=["xlsx", "xlsm"])
if up is None:
    st.info("Choose the workbook to start. The 2nd order list (a 'Master Power ID' and 'Second Order' columns) and the 3rd "
            "order list ('Second Order' and 'Third Order' columns) are read; the glossary and the ID library are skipped.")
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
                      help="Pick one or more data centers to see their relationships. "
                           "Click a company in the picture to bring in its own relationships (for example its 3rd order list).")
hops = c2.radio("Show", ["Direct relationships", "Also their parties' other relationships"], horizontal=False, disabled=not pick,
                help="With data centers picked: their own parties only, or also everything else the workbook lists for those parties "
                     "(other data centers, their 3rd order list).")
d1, d2, d3, d4 = st.columns([1.6, 1.6, 1.3, 1.0])
tabs = d1.multiselect("Tabs", B.tabs, default=B.tabs)
types = d2.multiselect("Relationship types", B.types, default=B.types)
size_by = d3.selectbox("Bubble size", w.size_choices(B),
                       help="Number of companies linked, or the total amount listed in the workbook of one kind "
                            "(amounts of different kinds, such as dollars and MW, are never added together).")
min_links = d4.number_input("Companies with at least … links", 1, 50, 1, help="Hide companies linked to fewer companies than this "
                            "(picked data centers are always shown).")
e1, e2, e3 = st.columns([1.6, 1.6, 2.9])
ents = e1.toggle("Show data center entities separately", key="o_ents", help="Off: a data center's legal entities are one bubble "
                 "with their parent company. On: each entity is its own bubble, linked to its parent by a dashed line.")
parents = e2.toggle("Parent → entity lines", value=True, disabled=not ents)

whole = e3.toggle("Show the whole workbook", key="o_whole", help="Draws every company and relationship at once. "
                  "Slow on a large workbook; picking data centers is quicker.")
if not tabs or not types:
    st.warning("Pick at least one tab and one relationship type.")
    st.stop()
if not pick and not whole:            # v2.1: nothing is drawn until data centers are picked (the start stays light)
    st.info("Pick one or more data centers above to draw their relationships, or turn on **Show the whole workbook**.")
    st.stop()
view = (tuple(tabs), tuple(types), tuple(pick) if pick else None, 2 if hops.startswith("Also") else 1, int(min_links),
        parents, ents, size_by)
G = build(f"{up.name}|{up.size}|{hash(up.getvalue())}", view, B)
if not G["nodes"]:
    st.info("Nothing to draw with these choices.")
    st.stop()

shown = [n for n in G["nodes"] if n["in"]]
ndc = sum(n["dc"] for n in shown)
sub = (f"{up.name} · {len(shown):,} companies ({ndc:,} data centers) · {sum(e['in'] for e in G['edges']):,} relationships · "
       + (", ".join(names.get(k, k) for k in pick) if pick else "whole workbook"))
components.html(page_html(G, "Data Center Workbook Map", sub, standalone=False), height=HEIGHT + 250, scrolling=False)
x1, x2 = st.columns([1, 4], vertical_alignment="center") if _V >= (1, 36) else st.columns([1, 4])
x1.download_button("Download as HTML", page_html(G, "Data Center Workbook Map", sub, standalone=True),
                   file_name="workbook_map.html", mime="text/html", **WIDE)
x2.caption(f"{sub}. The HTML file opens in any browser and keeps hover, drag, search, the summary and bringing in relationships. "
           + (f"{B.dropped:,} workbook lines name no company on one side and are not drawn. " if B.dropped else "")
           + ("" if B.credit else "DHE and Borrower PD are not columns in this workbook, so those two tiles stay empty."))

# ---- the relationships as a table, with filters
st.subheader("Relationships in this picture")
R_all = w.relationships(G, only_in=False)
R = R_all[R_all["in the picture"] == "yes"]
f0, f1, f2, f3, f4 = st.columns([1.6, 1.4, 1.2, 1.0, 1.3])
q = f0.text_input("Find a name", placeholder="company or party", key="r_q")
r_types = f1.multiselect("Relationship", sorted(set(R_all.relationship)), key="r_types", placeholder="All")
r_src = f2.multiselect("Source", sorted({s.strip() for x in R_all.source for s in x.split(",") if s.strip()}), key="r_src", placeholder="All")
r_lvl = f3.multiselect("Level", sorted({s.strip() for x in R_all.level for s in x.split(",") if s.strip()}), key="r_lvl", placeholder="All")
SORTS = {"Amount, largest first": (["amount"], [False]), "Listed for (A–Z)": (["listed for", "party"], [True, True]),
         "Party (A–Z)": (["party", "listed for"], [True, True]), "Relationship": (["relationship", "amount"], [True, False]),
         "Source": (["source", "amount"], [True, False]), "Level": (["level", "amount"], [True, False])}
r_sort = f4.selectbox("Sort by", list(SORTS), key="r_sort")
g1, _ = st.columns([2, 4])
if g1.toggle("Also lines you can bring in by clicking", key="r_all",
             help="Off: the lines drawn at first. On: also every other line of the workbook (under the chosen tabs and types) "
                  "that a click on a company can bring into the picture."):
    R = R_all
if len(R):
    m = pd.Series(True, index=R.index)
    if q.strip():
        ql = q.strip().lower()
        m &= R["listed for"].str.lower().str.contains(ql, regex=False) | R["party"].str.lower().str.contains(ql, regex=False)
    if r_types:
        m &= R.relationship.isin(r_types)
    if r_src:
        m &= R.source.map(lambda x: any(s.strip() in r_src for s in x.split(",")))
    if r_lvl:
        m &= R.level.map(lambda x: any(s.strip() in r_lvl for s in x.split(",")))
    cols, asc = SORTS[r_sort]
    T = R[m].sort_values(cols, ascending=asc, na_position="last", key=lambda s: s.str.lower() if s.dtype == object else s)
    st.caption(f"{len(T):,} of {len(R):,} lines" + (" (in the picture at first)" if not st.session_state.get("r_all") else ""))
    show = T.assign(**{"amount": [w.fmt_amount(a, k or "other") for a, k in zip(T.amount, T["amount kind"])],
                       "relationship %": T["relationship %"].map(lambda x: f"{x:.0%}" if pd.notna(x) else ""),
                       "off-B/S amount": T["off-B/S amount"].map(lambda x: w.fmt_amount(x, "") if pd.notna(x) else "")})
    lead = ["listed for", "party", "relationship", "amount", "source", "level"]
    rest = [c for c in show.columns if c not in lead and (c != "in the picture" or st.session_state.get("r_all"))]
    rest = [c for c in rest if show[c].astype(str).str.strip().ne("").any()]          # empty columns hidden
    st.dataframe(show[lead + rest], hide_index=True, **WIDE)
    st.download_button("Download as CSV", T.to_csv(index=False), file_name="workbook_relationships.csv", mime="text/csv")
else:
    st.info("No relationships to list.")
