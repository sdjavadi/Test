"""
Data Center Network Explorer (draft 1): who pays and is paid by the data centers in the workbook.

Pages in one script:
  network       upload the workbook, pick data centers / parties (or find any PNC customer), see the payment
                network around them: regular and casual flows, workbook relationships, credit snapshot
  customer      one PNC customer or family: payments, counterparties, regular payments, credit, deposits
  counterparty  one outside counterparty: network, PNC clients, accounts / banks / names, month by month
Run:  streamlit run app.py        (reads Impala through dbi; logic in dc_core.py)
"""
from __future__ import annotations

import hashlib
import logging
import warnings

import numpy as np
import pandas as pd
import streamlit as st

import dc_core as dc
import dc_ui as ui

# Library warnings that only fill the log (and hide the timing lines): empty means, pandas' note about the dbi
# connection, and pandas deprecation notes.
for _msg in ("Mean of empty slice", "All-NaN slice encountered", "pandas only supports SQLAlchemy", "invalid value encountered"):
    warnings.filterwarnings("ignore", message=_msg)
warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(page_title="Data Center Network Explorer", layout="wide", initial_sidebar_state="collapsed")
logging.basicConfig(level=logging.INFO)
ui.inject_css()
ui.inject_pointer()
_status = ui.start_status()
_t_page = __import__("time").time()

# ------------------------------------------------------------------------- state (survives a visit to another page)
# Draft 7: every change on the network page redraws at once (no Update button). st.session_state["applied"] keeps the
# state last drawn, so pages opened from the network can find its selected nodes.
SCOPES = ["All neighbours", "Shared neighbours only", "Selected nodes only"]
DEFAULTS = {"f_tabs": [], "f_level": "Parents", "f_dc": [], "f_so": [], "o_len": dc.DEFAULT_LEN, "o_top": 25, "o_dir": "Both ways",
            "o_reg": "All", "o_kinds": ["PNC customers", "Outside counterparties"], "o_min": 0, "o_family": True, "o_people": True,
            "o_hubs": True, "o_between": False, "o_overlay": False, "o_scope": "All neighbours", "o_wbnopay": False, "pins": [], "o_types": [], "o_wbonly": False, "q": ""}
APPLY_KEYS = [k for k in DEFAULTS if k != "q"] + ["extra"]
for k, v in DEFAULTS.items():
    st.session_state[k] = st.session_state[k] if k in st.session_state else (list(v) if isinstance(v, list) else v)
st.session_state.setdefault("nav", 0)
st.session_state.setdefault("up_n", 0)
st.session_state.setdefault("extra", [])        # selections added by search or by a click on the network
st.session_state.setdefault("applied", None)    # the state the picture is drawn from
MAX_FOCUS = 20                                  # selected nodes drawn (a workbook company can take two: PNC side and outside side)


def snapshot() -> dict:
    return {k: (list(st.session_state[k]) if isinstance(st.session_state[k], list) else st.session_state[k]) for k in APPLY_KEYS}


ROUTE_KEYS = ("cust", "fam", "sel", "cpty", "osel")


def route() -> dict:
    """The page shown. Read from the address once, when the session starts (so links and a browser refresh work); after
    that the session decides. Some Streamlit versions keep sending an old address with each click, and following it
    would reopen the previous page."""
    if "route" not in st.session_state:
        qp = st.query_params if ui.HAS_QP else {}
        st.session_state["route"] = {k: str(qp.get(k)) for k in ROUTE_KEYS if qp.get(k)}
    return st.session_state["route"]


def qp_get(k):
    return route().get(k) or None


HIST_MAX = 30


def go_to(**params) -> None:
    """Open a page: go_to() = the network, go_to(cust=mdm), go_to(fam=master power id), go_to(sel=key), go_to(cpty=ent),
    go_to(osel=key). The address is updated to match, so the page can be bookmarked. The page left is kept in a
    history, so "Back" returns to it."""
    new = {k: str(v) for k, v in params.items()}
    cur = dict(route())
    if cur != new:
        h = st.session_state.setdefault("hist", [])
        h.append(cur)
        del h[:-HIST_MAX]
    _open(new)


def go_back() -> None:
    """Back to the page before (the network when there is none)."""
    h = st.session_state.setdefault("hist", [])
    _open(h.pop() if h else {})


def _open(new: dict) -> None:
    params = new
    st.session_state["nav"] += 1
    st.session_state["route"] = dict(new)
    if ui.HAS_QP:
        try:
            st.query_params.clear()
            for k, v in (params or {"view": "network"}).items():
                st.query_params[k] = str(v)
        except Exception:  # noqa: BLE001  (the address is only a mirror)
            pass
    st.rerun()


go_to.back = go_back                    # the detail pages call go_to.back() for their Back button


def get_calendar():
    try:
        with st.spinner("Checking the payment data…"):
            return ui.calendar()
    except Exception as e:  # noqa: BLE001
        ui.fail("the payment data", e)
        st.stop()


def period(cal, n) -> tuple:
    return dc.period(cal["last"], int(n))


# ---------------------------------------------------------------------------------------------- workbook
def load_workbook(name: str, data: bytes, cal) -> None:
    sig = hashlib.sha1(data).hexdigest()
    wb = st.session_state.get("wb")
    if wb and wb["sig"] == sig:
        return
    box = st.empty()
    try:
        with st.spinner("Reading the workbook…"):
            E = dc.read_workbook(data)
            P = dc.parties(E)
        with st.spinner("Matching the workbook to the payment data…"):
            M = dc.match_workbook(E, cal["last"], progress=lambda t: box.info(t))
    except ValueError as e:
        box.empty()
        st.error(str(e))
        return
    except Exception as e:  # noqa: BLE001
        box.empty()
        ui.fail("the workbook", e)
        return
    box.empty()
    P["status"] = P.id.map(M.status)
    st.session_state["wb"] = {"name": name, "sig": sig, "E": E, "P": P, "M": M}
    for k in ("f_tabs", "f_dc", "f_so"):
        st.session_state[k] = []
    st.session_state["applied"] = None
    st.session_state["nav"] += 1
    st.rerun()


def wb_groups(Es: pd.DataFrame, P: pd.DataFrame, col: str) -> dict:
    """Companies listed in a workbook column, one entry per name: group key -> workbook ids (a company can carry
    several ids across tabs)."""
    out = {}
    for i in dict.fromkeys(Es[col].dropna()):
        if i in P.index:
            out.setdefault(P.gkey[i], []).append(i)
    return out


def current_focus(wb, S: dict) -> list:
    """Selected workbook nodes plus anything added by search or by a click, in that order, for a state S."""
    fam = bool(S["o_family"])
    out = []
    if wb:
        E, P, M = wb["E"], wb["P"].set_index("id"), wb["M"]
        Es = E[E.tab.isin(S["f_tabs"])] if S["f_tabs"] else E
        parents = S["f_level"] == "Parents"
        g_dc = wb_groups(Es, P, "master_id" if parents else "dc_id")
        g_so = wb_groups(Es, P, "so_id")
        for k in S["f_dc"]:
            ids = list(g_dc.get(k, []))
            if not ids:
                continue
            nm = P.name[ids[0]]
            if parents:
                ids += [d for d in dict.fromkeys(Es.loc[Es.master_id.isin(ids), "dc_id"].dropna())]
            out += dc.focus_split(f"{'wbp' if parents else 'wbe'}|{k}", nm, ids, M, fam)
        for k in S["f_so"]:
            ids = g_so.get(k, [])
            if ids:
                out += dc.focus_split(f"wbs|{k}", P.name[ids[0]], ids, M, fam)
    out += [dc.Focus(*t) for t in S["extra"]]
    seen, res = set(), []
    for f in out:
        if f.key not in seen:
            seen.add(f.key)
            res.append(f)
    return res


def node_focus(key: str, label: str, cal, members=None):
    """A selection built from a node of the network (a customer, a family or an outside counterparty)."""
    kind, _, ident = key.partition("|")
    if kind == "ent":
        return dc.Focus(key, label, (), (ident,), side="out")
    if kind == "cust":
        return dc.Focus(key, label, (ident,), (), side="pnc")
    if kind == "fam":
        F = ui.load_family(ident, cal["tm_last"])
        mdm = tuple(F.mdm_id) if len(F) else tuple(members or ())
        return dc.Focus(key, label, mdm[:dc.MAX_FOCUS_IDS], (), (), len(mdm) > dc.MAX_FOCUS_IDS, "pnc")
    return None


def apply_pending() -> None:
    """Selection changes asked for by a button are applied here, before the widgets are drawn."""
    p = st.session_state.pop("pending", None)
    if not p:
        return
    if p.get("clear_q"):
        st.session_state.q = ""
    if p["do"] == "only":                                   # "Show its network" is itself a request to draw: applied at once
        st.session_state.f_dc, st.session_state.f_so = [], []
        st.session_state.extra = [p["focus"]]
        st.session_state.applied = snapshot()
    elif p["do"] == "add":
        if p["focus"][0] not in {t[0] for t in st.session_state.extra}:
            st.session_state.extra = st.session_state.extra + [p["focus"]]
    elif p["do"] == "drop":
        st.session_state.extra = [t for t in st.session_state.extra if t[0] != p["key"]]
    elif p["do"] == "clear":
        st.session_state.f_dc, st.session_state.f_so, st.session_state.extra = [], [], []
    elif p["do"] == "pin":                                  # keep neighbours in the picture whatever the filters
        have = {k for k, _ in st.session_state.pins}
        st.session_state.pins = st.session_state.pins + [[k, lab] for k, lab in p.get("pins", []) if k not in have]
    elif p["do"] == "unpin":
        st.session_state.pins = [t for t in st.session_state.pins if t[0] != p["key"]]
    elif p["do"] == "unpin_all":
        st.session_state.pins = []
    elif p["do"] == "add_wb":                               # a workbook company as a selected node
        lst = "f_dc" if p.get("as_dc") else "f_so"
        if p["key"] not in st.session_state[lst]:
            st.session_state[lst] = st.session_state[lst] + [p["key"]]
    elif p["do"] == "with_dcs":                             # a party with every data center the workbook links it to
        st.session_state.f_tabs, st.session_state.f_level, st.session_state.f_so = [], "Parents", []
        st.session_state.f_dc = list(p["dcs"])
        st.session_state.f_so = list(p.get("so") or [])
        st.session_state.extra = [p["focus"]] if p["focus"] and not p.get("so") else []
        st.session_state.o_scope = SCOPES[0]
        st.session_state.applied = snapshot()
    st.session_state["nav"] += 1


def ask(do: str, focus=None, key=None, clear_q: bool = False, dcs=None, so=None, pins=None, as_dc: bool = False) -> None:
    st.session_state["pending"] = {"do": do, "focus": ui._key([focus])[0] if focus is not None else None, "key": key, "clear_q": clear_q,
                                   "dcs": list(dcs or []), "so": list(so or []), "pins": list(pins or []), "as_dc": as_dc}
    st.rerun()


def wb_party_ids(wb, wb_ids, label: str) -> set:
    """Workbook ids of a party: the ids it carries, else the ids whose name key equals its name's."""
    ids = set(wb_ids or ())
    if not ids and label:
        P = wb["P"]
        k = dc.name_key(str(label).replace("(PNC)", "").replace("(outside)", ""))
        ids = set(P.loc[P.gkey == k, "id"]) if k else set()
    return ids


def wb_data_centers(wb, wb_ids, label: str) -> pd.DataFrame:
    """Data center parents the workbook links a party to (all tabs, all relationship types)."""
    E, P = wb["E"], wb["P"]
    ids = wb_party_ids(wb, wb_ids, label)
    if not ids:
        return pd.DataFrame()
    L = E[E.so_id.isin(ids) & E.master_id.notna() & ~E.master_id.isin(dc.DEFAULT_DC_IDS)]
    if L.empty:
        return pd.DataFrame()
    gk = P.set_index("id").gkey
    V = (L.groupby(["master_id", "master_name"], dropna=False)
          .agg(relationship=("type", lambda s_: ", ".join(sorted(set(s_)))), tabs=("tab", lambda s_: ", ".join(dict.fromkeys(s_))),
               rows=("tab", "size")).reset_index())
    V["gkey"] = V.master_id.map(gk)
    return V.sort_values("rows", ascending=False).reset_index(drop=True)


def dc_links_box(wb, wb_ids, label: str, f_node, nav, where: str) -> None:
    """The data centers the workbook links a party to, and a button to draw the party with all of them (the party as a
    second-order party of the workbook, so its PNC side and outside side both show)."""
    D = wb_data_centers(wb, wb_ids, label) if wb else pd.DataFrame()
    ids = wb_party_ids(wb, wb_ids, label) if wb else set()
    Pi = wb["P"].set_index("id") if wb else None
    so = list(dict.fromkeys(Pi.gkey[i] for i in ids if i in Pi.index and "Second-order party" in Pi.roles[i])) if wb else []
    if D.empty:
        st.caption("The workbook does not link it to a data center" + (" (looked up by name)." if not wb_ids else "."))
        return
    st.markdown(f"In the workbook it is linked to **{len(D):,} data center{'s' if len(D) > 1 else ''}**: "
                + ui.esc(", ".join(D.master_name.fillna(D.master_id).head(8))) + (" …" if len(D) > 8 else ""))
    with st.expander("Which data centers, and how"):
        ui.table(D[["master_name", "relationship", "tabs", "rows"]].rename(columns={"master_name": "data center parent",
                                                                               "rows": "workbook rows"}), height=260)
    keys = [g for g in D.gkey.dropna().unique()][:dc.MAX_DC_WITH]
    if st.button(f"Show it with these {len(keys):,} data centers", key=f"dcw_{where}_{nav}",
                 help="Draws the party and every data center the workbook links it to, so shared neighbours and payments "
                      "between them show up."):
        ask("with_dcs", f_node, dcs=keys, so=so)


# ---------------------------------------------------------------------------------------------- network page
def workbook_box(cal):
    wb = st.session_state.get("wb")
    with st.expander("Workbook" + (f": {wb['name']}" if wb else ""), expanded=wb is None):
        up = st.file_uploader("Upload the data center workbook (.xlsx)", type=["xlsx", "xlsm"], key=f"up_{st.session_state.up_n}",
                              help="Every tab with 'Master Power ID' and 'Second Order' columns is read. The file stays in this session.")
        if up is not None:
            load_workbook(up.name, up.getvalue(), cal)
            wb = st.session_state.get("wb")
        if wb:
            P = wb["P"]
            n_dc = int(P.roles.map(lambda r: "Data center parent" in r).sum())
            n_so = int(P.roles.map(lambda r: "Second-order party" in r).sum())
            found = P.status != "Not in the payment data"
            ui.chips([(f"{wb['E'].tab.nunique()} tabs · {len(wb['E']):,} rows", ""), (f"{n_dc:,} data center parents", ""),
                      (f"{n_so:,} second-order parties", ""), (f"{int(found.sum()):,} of {len(P):,} ids found in the payment data", "ok")])
            V = pd.DataFrame({"name": P.name, "workbook id": P.id, "id type": P.kind, "role": P.roles.map(", ".join),
                              "in the payment data as": P.status, "relationship types": P.types.map(", ".join),
                              "tabs": P.tabs.map(", ".join), "workbook rows": P.rows})
            st.markdown('<div class="dc-h">Everything listed in the workbook</div>', unsafe_allow_html=True)
            ui.table(V, height=300)
            st.download_button("Download this list (CSV)", V.to_csv(index=False).encode(), "workbook_ids_matched.csv", "text/csv")
    return wb


def selection_rows(wb, cal) -> None:
    """Tabs, level and search on one row; the two pickers on their own wide row so long names stay readable."""
    top = st.columns([1.4, 1.1, 1.5]) if wb else [None, None, st.columns([1.5, 2.5])[0]]
    if wb:
        E, P = wb["E"], wb["P"].set_index("id")
        tabs_all = list(dict.fromkeys(E.tab))
        st.session_state.f_tabs = [t for t in st.session_state.f_tabs if t in tabs_all]
        top[0].multiselect("Workbook tabs", tabs_all, key="f_tabs", placeholder="All tabs")
        Es = E[E.tab.isin(st.session_state.f_tabs)] if st.session_state.f_tabs else E
        top[1].radio("Data centers listed as", ["Parents", "Borrowing entities"], key="f_level", horizontal=True,
                     help="Parents: one node per data center parent with every borrowing entity under it. Borrowing entities: one node each.")
    search_row(cal, top[2])
    if not wb:
        return
    g_dc = wb_groups(Es, P, "master_id" if st.session_state.f_level == "Parents" else "dc_id")
    g_so = wb_groups(Es, P, "so_id")

    def label(g):
        return lambda k: str(P.name[g[k][0]]) if k in g else str(k)
    order = lambda g: sorted(g, key=lambda k: str(P.name[g[k][0]]).upper())  # noqa: E731
    st.session_state.f_dc = [k for k in st.session_state.f_dc if k in g_dc]
    st.session_state.f_so = [k for k in st.session_state.f_so if k in g_so]
    c = st.columns(2)
    c[0].multiselect(f"Data centers ({len(g_dc):,})", order(g_dc), key="f_dc", format_func=label(g_dc), placeholder="Choose one or more")
    c[1].multiselect(f"Second-order parties ({len(g_so):,})", order(g_so), key="f_so", format_func=label(g_so), placeholder="Choose one or more")


def search_row(cal, c1) -> None:
    q = c1.text_input("Find any PNC customer", key="q", placeholder="Exact mdm id or Power ID (customer or parent)",
                      help="Exact ids only; there is no name search. A parent Power ID lists the family's customers.")
    c2 = st.container()
    if not q.strip():
        return
    try:
        R = ui.search_customers(q.strip())
    except Exception as e:  # noqa: BLE001
        ui.fail("the customer search", e)
        return
    if R.empty:
        c2.info("No PNC customer has this mdm id or Power ID.")
        return
    opts = list(range(len(R)))
    lab = lambda i: f"{R.customer_name.iloc[i]}  ·  Power ID {R.customer_pwr_id.iloc[i] or '-'}  ·  {'person' if R.party_type.iloc[i] == 'P' else 'organisation'}"  # noqa: E731
    i = c2.selectbox(f"Matches ({len(R)} shown)", opts, format_func=lab, key=f"q_pick_{st.session_state.nav}")
    r = R.iloc[i]
    b1, b2, _ = c2.columns([1, 1, 3])
    if b1.button("Add to the selection", key=f"q_add_{st.session_state.nav}"):
        fam = r.master_pwr_id or r.customer_pwr_id
        if st.session_state.o_family and isinstance(fam, str):
            f = node_focus(f"fam|{fam}", r.customer_name, cal, [r.mdm_id])
        else:
            f = dc.Focus(f"cust|{r.mdm_id}", r.customer_name, (r.mdm_id,), (), side="pnc")
        ask("add", f, clear_q=True)
    if b2.button("Open its page", key=f"q_open_{st.session_state.nav}"):
        go_to(cust=r.mdm_id)


def extras_row() -> None:
    ex = st.session_state.extra
    if not ex:
        return
    st.markdown('<div class="dc-note">Added by search or from the network (press ✕ to take one out):</div>', unsafe_allow_html=True)
    cols = st.columns(min(len(ex), 5) + 1)
    for j, t in enumerate(ex[:5]):
        if cols[j].button(f"✕  {ui._short(t[1], 40)}", key=f"x_{t[0]}_{st.session_state.nav}", help="Remove from the selection"):
            ask("drop", key=t[0])
    if cols[-1].button("Clear the selection", key=f"x_all_{st.session_state.nav}"):
        ask("clear")


def pins_row() -> None:
    pins = st.session_state.pins
    if not pins:
        return
    st.markdown('<div class="dc-note">Kept in the picture whatever the filters (press ✕ to let one go):</div>', unsafe_allow_html=True)
    cols = st.columns(min(len(pins), 5) + 1)
    for j, (k, lab) in enumerate(pins[:5]):
        if cols[j].button(f"✕  {ui._short(lab, 40)}", key=f"pin_x_{k}_{st.session_state.nav}", help="Stop keeping it in the picture"):
            ask("unpin", key=k)
    if cols[-1].button("Let all go" if len(pins) <= 5 else f"Let all {len(pins)} go", key=f"pin_all_{st.session_state.nav}"):
        ask("unpin_all")


def options_rows(n_focus: int, wb=None) -> None:
    multi = n_focus > 1
    c = st.columns([1.5, 1.5, 1.05, 1.05, 1.05, 1.9] if multi else [1.5, 1.5, 1.05, 1.05, 1.05, 1.9])
    c[0].radio("Period (months to the latest)", dc.PERIOD_LENGTHS, key="o_len", horizontal=True)
    c[1].slider("Neighbours shown", 5, 100, key="o_top", step=5,
                help="The largest by dollars; the rest are summed in one 'others' node. Workbook lines are drawn only to the "
                     "neighbours shown (use 'Workbook parties only' in More filters to rank the workbook's parties).",
                disabled=multi and st.session_state.o_scope == SCOPES[2])
    c[2].toggle("Group by family", key="o_family", help="One node per corporate family (parent Power ID). Off: one node per customer.")
    c[3].toggle("Workbook links", key="o_overlay", help="Dotted lines, one per relationship type, for relationships the workbook lists "
                                                       "between nodes already in the picture. They come from your file; every other line is "
                                                       "PNC payment data. Parties with no payments: 'Listed parties with no payments' in More filters.")
    c[4].toggle("Neighbour links", key="o_between", help="Payments among the neighbours themselves, as thin grey lines.")
    if multi:
        c[5].radio("With several selected nodes, show", SCOPES, key="o_scope", horizontal=False,
                   help="All neighbours: every neighbour of any selected node (largest first). "
                        "Shared neighbours only: neighbours linked to two or more selected nodes. "
                        "Selected nodes only: no neighbours, only the payments (and workbook links) between the selected nodes.")
    ss = st.session_state
    changed = [n for n, k in (("direction", "o_dir"), ("regularity", "o_reg"), ("types", "o_kinds"), ("minimum $", "o_min"),
                              ("people shown", "o_people"), ("hubs shown", "o_hubs"), ("relationship types", "o_types"),
                              ("workbook parties only", "o_wbonly"),
                              ("listed parties with no payments", "o_wbnopay")) if ss[k] != DEFAULTS[k]]
    with st.expander("More filters" + (f" (changed: {', '.join(changed)})" if changed else "")):
        f = st.columns([1.2, 1.2, 1.7, 1.0, 0.9, 0.9])
        f[0].selectbox("Direction", ["Both ways", "The selection pays", "The selection is paid"], key="o_dir")
        f[1].selectbox("Regularity", ["All", "Regular only", "Not regular only"], key="o_reg")
        f[2].multiselect("Neighbour types", ["PNC customers", "Outside counterparties"], key="o_kinds")
        f[3].number_input("Minimum $", min_value=0, step=10_000, key="o_min", help="Neighbours with less money than this over the period are left out.")
        f[4].toggle("Hide people", key="o_people")
        f[5].toggle("Hide hubs", key="o_hubs", help="Outside counterparties that deal with a very large number of PNC customers (processors, utilities, tax). "
                                                    "Companies listed in the workbook are always kept.")
        if wb:
            types_all = [t for t in dc.WB_TYPES if t in set(wb["E"].type)] + sorted(set(wb["E"].type) - set(dc.WB_TYPES))
            st.session_state.o_types = [t for t in st.session_state.o_types if t in types_all]
            g = st.columns([2.6, 1.6, 3])
            g[0].multiselect("Workbook relationship types", types_all, key="o_types", placeholder="All types",
                             help="Which workbook relationships are drawn, counted in the tiles and listed in the workbook table.")
            g[1].toggle("Workbook parties only", key="o_wbonly",
                        help="Only neighbours the workbook lists for the selection (with the chosen relationship types).")
            g[2].toggle("Listed parties with no payments", key="o_wbnopay",
                        help="With Workbook links on: also draw, as hollow diamonds, the workbook's parties that had no payments with "
                             "the selection in the period (the largest by workbook figure, at most half of 'Neighbours shown').")


def graph_opts(S: dict, n_focus: int) -> dc.GraphOpts:
    kinds = tuple(k for k, lab in (("cust", "PNC customers"), ("ent", "Outside counterparties")) if lab in S["o_kinds"]) or ("cust", "ent")
    return dc.GraphOpts(top_n=int(S["o_top"]), family=bool(S["o_family"]),
                        direction={"Both ways": "both", "The selection pays": "out", "The selection is paid": "in"}[S["o_dir"]],
                        min_amt=float(S["o_min"] or 0), kinds=kinds, hide_people=bool(S["o_people"]), hide_hubs=bool(S["o_hubs"]),
                        regular={"All": "all", "Regular only": "regular", "Not regular only": "casual"}[S["o_reg"]],
                        shared_only=S.get("o_scope") == SCOPES[1] and n_focus > 1, overlay=bool(S["o_overlay"]),
                        wb_only=bool(S.get("o_wbonly")), selected_only=S.get("o_scope") == SCOPES[2] and n_focus > 1,
                        pins=tuple(k for k, _ in S.get("pins") or []), wb_nopay=bool(S.get("o_wbnopay")))


def neighbour_table(G: dc.Graph, n_focus: int, only=None) -> pd.DataFrame:
    """One row per neighbour. With several selected nodes the amounts are summed over all of them, unless `only` (the
    index of one selected node) is given: then only its neighbours, with its own amounts."""
    T = G.table
    if only is not None and G.per_focus is not None and len(T):
        P = G.per_focus[G.per_focus.f == only]
        amt = P.groupby(["node", "flow"]).amt.sum().unstack(fill_value=0.0)
        T = T[T.node.isin(set(P.node))].copy()
        T["amt_in"] = T.node.map(amt["in"]).fillna(0.0) if "in" in amt else 0.0
        T["amt_out"] = T.node.map(amt["out"]).fillna(0.0) if "out" in amt else 0.0
        T["n_txn"] = T.node.map(P.groupby("node").n_txn.sum())
        T["amt"] = T.amt_in + T.amt_out
        T = T.sort_values("amt", ascending=False)
    V = pd.DataFrame({
        "neighbour": T.label, "type": T.kind.map(ui.KIND_LABEL),
        "paid to the selection": T.amt_in, "received from the selection": T.amt_out, "payments": T.n_txn,
        "months active": T.months, "last month": T.last_month,
        "regular stream": T.reg_state.fillna("not regular") if len(T) else [], "cadence": T.reg_cadence, "median payment": T.reg_amt_med,
        "last paid": T.reg_last_dt, "next expected": T.reg_next_dt,
        "Power ID / id": T.pwr.where(T.pwr.notna(), T.id), "DHE": T.dhe, "PD": T.pd_pct, "PD grade": T.pd_grade,
        "in the workbook as": T.wb_types, "customers linked": T.members, "drawn": T.drawn})
    if "net_pr" in T and T.net_pr.notna().any():
        V.insert(V.columns.get_loc("in the workbook as"), "network rank (pct)", T.net_pr)
        V.insert(V.columns.get_loc("in the workbook as"), "trophic level", T.net_tl)
        V.insert(V.columns.get_loc("in the workbook as"), "bridge", T.net_bridge.map(lambda b: "yes" if b else ""))
    if n_focus > 1:
        V.insert(2, "selected nodes linked", T.n_focus)
    return V


def workbook_rows(focus, wb, ego, tabs, types=None) -> pd.DataFrame:
    """Workbook lines of the selected nodes, with whether payments were seen with the other side."""
    E, M, P = wb["E"], wb["M"], wb["P"].set_index("id")
    Es = E[E.tab.isin(tabs)] if tabs else E
    if types:
        Es = Es[Es.type.isin(types)]
    ids = {w for f in focus for w in f.wb_ids}
    if not ids:
        return pd.DataFrame()
    fm = {m for f in focus for m in f.mdm}
    fe = {e for f in focus for e in f.ent}
    R = ego.rows
    nb_m = set(R.loc[R.scope == "int", "other"]) | set(R.loc[~R.cust.isin(fm), "cust"]) | (set(R.cust) & fm)
    nb_e = set(R.loc[R.scope == "ext", "other"])
    L = Es[Es.dc_id.isin(ids) | Es.master_id.isin(ids) | Es.so_id.isin(ids)].copy()
    if L.empty:
        return L

    def seen(row):
        cp = row.dc_id if row.so_id in ids and row.dc_id not in ids else row.so_id
        if cp is None or cp != cp:
            return ""
        own = set(M.mdm_own.get(cp, ())) - fm
        return "yes" if (own & nb_m) or ((set(M.ent_of.get(cp, ())) - fe) & nb_e) else "no"
    L["seen"] = [seen(r) for r in L.itertuples()]
    L["cp"] = [r.dc_id if r.so_id in ids and r.dc_id not in ids else r.so_id for r in L.itertuples()]
    return pd.DataFrame({"_cp": L.cp, "tab": L.tab, "data center parent": L.master_name, "borrowing entity": L.dc_name, "second-order party": L.so_name,
                         "relationship": L.type, "workbook figure": L.amount,
                         "figure is": L.amount_kind.map(ui.KIND_TEXT).fillna("") if "amount_kind" in L else "",
                         "relationship %": L.pct if "pct" in L else np.nan,
                         "off-balance sheet": L.offbs if "offbs" in L else np.nan,
                         "party in the payment data as": L.so_id.map(P.status).fillna(""),
                         "payments seen in the period": L.seen, "excel row": L.excel_row})


TILE_NAME = {"Customer": "Customers", "Supplier": "Suppliers", "Financing": "Financing", "Equity": "Equity", "Data Center": "Data centers"}


def wb_tiles(G: dc.Graph, FN: pd.DataFrame, cal, types: list) -> None:
    """What the workbook lists for the selection, by relationship type, next to what the payments show. Tiles follow the
    relationship-type filter. Workbook figures of different kinds (payments, commitments, tenant revenue, MW) are never
    added together."""
    R = G.wb_rel if G.wb_rel is not None else pd.DataFrame()
    if len(R):
        R = R[R.role == "dc"]                   # what the parties are to the selected data centers
    show = [t for t in dc.WB_TYPES if not types or t in types][:4]
    if not len(R) and not FN.get("in_wb", pd.Series(dtype=bool)).any():
        return
    st.markdown('<div class="dc-h">What the workbook lists for the selected data centers</div>', unsafe_allow_html=True)
    k = st.columns(len(show) + 3)

    def fig_sum(T, kind):
        v = [d_.get(kind) for d_ in T.figs if isinstance(d_, dict) and d_.get(kind) is not None] if len(T) else []
        return float(sum(v)) if v else None
    for j, t in enumerate(show):
        T = R[R.type == t] if len(R) else R
        n = T.cp.nunique() if len(T) else 0
        pin, pout = (float(T.paid_to_selection.sum()), float(T.paid_by_selection.sum())) if len(T) else (0.0, 0.0)
        kinds = dict.fromkeys(k_ for d_ in T.figs if isinstance(d_, dict) for k_ in d_) if len(T) else {}
        figs = ", ".join(f"{ui.KIND_TEXT.get(kd, kd)} {ui.usd(fig_sum(T, kd)) if kd != 'MW' else ui.num(fig_sum(T, kd)) + ' MW'}"
                         for kd in kinds if fig_sum(T, kd) is not None)
        n_seen = int(((T.paid_to_selection + T.paid_by_selection) > 0).sum()) if len(T) else 0
        if t == "Financing" and len(T) and fig_sum(T, "commitment") is not None:
            val, what = ui.usd(fig_sum(T, "commitment")), "lender commitments listed in the workbook"
        elif t == "Equity":
            v = T.amount.sum() if len(T) and T.amount.notna().any() and T.amount_kind.isin(dc.WIDTH_KINDS).any() else None
            val, what = (ui.usd(v) if v is not None else f"{n:,}"), ("workbook figure" if v is not None else "parties listed")
        elif t == "Supplier":
            val, what = ui.usd(pout), "paid by the selection to the listed suppliers in the period"
        elif t == "Customer":
            val, what = ui.usd(pin), "paid to the selection by the listed customers in the period"
        else:
            val, what = ui.usd(pin + pout), "payments both ways with the listed parties in the period"
        k[j].metric(f"{TILE_NAME.get(t, t)} · {n:,} listed", val,
                    help=f"Value: {what}. Payments seen with {n_seen:,} of the {n:,} parties." + (f" Workbook figures: {figs}." if figs else ""))
    j = len(show)
    dhe = FN.dhe.sum(min_count=1) if "dhe" in FN else None
    k[j].metric("Direct exposure (DHE)", ui.usd(dhe) if dhe is not None and dhe == dhe else "-",
                help=f"PNC's direct hard exposure to the selected PNC customers, {cal['tm_last'] or 'latest month'}.")
    ob = R.offbs.sum() if len(R) and R.offbs.notna().any() else None
    k[j + 1].metric("Off-balance sheet (workbook)", ui.usd(ob) if ob is not None else "-",
                    help="Sum of the workbook's 'Second Order Off-Balance Sheet' column over the selection's relationships.")
    k[j + 2].metric("Indirect exposure", "-", help="Not read yet: the Renewables and Hyperscalers-indirect tabs have a different layout "
                                                   "from the relationship tabs (open question for the workbook owners).")


def open_focus(f) -> None:
    """The page of a selected node: a PNC side opens the customer page, an outside side the counterparty page."""
    if f.mdm and not f.ent:
        go_to(cust=f.mdm[0]) if len(f.mdm) == 1 and f.key.startswith("cust|") else go_to(sel=f.key)
    elif f.ent and not f.mdm:
        go_to(osel=f.key) if (len(f.ent) > 1 or f.key.endswith("|out")) else go_to(cpty=f.ent[0])
    else:
        go_to(sel=f.key)


def find_focus(key: str):
    """A selected node by its key, from the network as last drawn (or as currently set up)."""
    if not key:
        return None
    for S in (st.session_state.applied, snapshot()):
        if S:
            f = next((f for f in current_focus(st.session_state.get("wb"), S) if f.key == key), None)
            if f is not None:
                return f
    return None


def node_panel(key: str, G: dc.Graph, focus, cal) -> None:
    """What can be done with the node that was clicked (or ticked in the table)."""
    N = G.nodes.set_index("key") if len(G.nodes) else None
    T = G.table.set_index("node") if len(G.table) else None
    nav = st.session_state.nav
    with st.container(border=True):
        if key.startswith("focus|"):
            f = focus[int(key.split("|")[1])]
            what = {"pnc": "selected · PNC side", "out": "selected · outside side (accounts at other banks, matched by name)",
                    "none": "selected · not found in the payment data"}.get(f.side, "selected")
            st.markdown(f"**{ui.esc(f.label)}** · {what}")
            b = st.columns([1.3, 1.3, 4])
            if f.side != "none" and b[0].button("Open its page", key=f"np_open_{nav}"):
                open_focus(f)
            if len(focus) > 1 and b[1].button("Keep only this one", key=f"np_only_{nav}"):
                ask("only", f)
            wb = st.session_state.get("wb")
            if wb and f.wb_ids and not any(w in set(wb["E"].master_id.dropna()) for w in f.wb_ids):
                dc_links_box(wb, f.wb_ids, f.label, f, nav, "focus")
            return
        if key == "others":
            st.markdown("**Neighbours not drawn.** Raise *Neighbours shown*, or open *All neighbours and amounts* below and tick a row.")
            return
        if key.startswith("wb|"):
            r = N.loc[key]
            st.markdown(f"**{ui.esc(r.label)}** is listed in the workbook for the selection, with no payments between them in the period "
                        f"({ui.esc(getattr(r, 'wb_status', ''))}).")
            wb = st.session_state.get("wb")
            if wb:
                dc_links_box(wb, (r.id,), r.label, None, nav, "wbonly")
            return
        r = T.loc[key] if T is not None and key in T.index else None
        if r is None:
            return
        kind = "PNC customer family" if key.startswith("fam|") else ui.KIND_LABEL[r.kind]
        st.markdown(ui.md(f"**{ui.esc(r.label)}** · {kind} · paid the selection {ui.usd(r.amt_in)} · received {ui.usd(r.amt_out)}"))
        b = st.columns([1.2, 1.3, 1.2, 2.2, 1])
        mem = G.members.get(key, {}).get("mdm")
        if b[0].button("Show its network", key=f"np_ego_{nav}", help="Make it the only selected node"):
            ask("only", node_focus(key, r.label, cal, mem))
        if b[1].button("Add to the selection", key=f"np_add_{nav}"):
            ask("add", node_focus(key, r.label, cal, mem))
        if b[2].button("Open its page", key=f"np_page_{nav}"):
            kind_, _, ident = key.partition("|")
            go_to(**{"cpty" if kind_ == "ent" else kind_: ident})
        pinned = key in {k for k, _ in st.session_state.pins}
        if pinned:
            if b[3].button("Stop keeping it in the picture", key=f"np_unpin_{nav}"):
                ask("unpin", key=key)
        elif not bool(r.drawn) and b[3].button("Show it in the picture", key=f"np_pin_{nav}",
                                               help="Kept in the picture whatever the filters, until you let it go"):
            ask("pin", pins=[(key, str(r.label))])
        wb = st.session_state.get("wb")
        if wb:
            dc_links_box(wb, tuple(r.wb_ids) if isinstance(r.wb_ids, tuple) else (), r.label, node_focus(key, r.label, cal, mem), nav, "nb")


def wb_party_box(cp: str, G: dc.Graph, focus, wb, S: dict) -> None:
    """Actions for a workbook party ticked in the workbook table: draw it (keep it in the picture) or select it."""
    P = wb["P"].set_index("id")
    name = str(P.name.get(cp, cp))
    nav = st.session_state.nav
    with st.container(border=True):
        if any(cp in f.wb_ids for f in focus):
            st.markdown(f"**{ui.esc(name)}** is one of the selected nodes.")
            return
        nodes = (G.wb_nodes or {}).get(cp, [])
        drawn = set(G.nodes.key) if len(G.nodes) else set()
        T = G.table.set_index("node") if len(G.table) else None
        b = st.columns([1.6, 1.6, 4])
        if nodes:
            new = [k for k in nodes if k not in drawn]
            if new:
                st.markdown(f"**{ui.esc(name)}** had payments with the selection in the period but is not drawn (filters or top N).")
                labels = [(k, str(T.label[k]) if T is not None and k in T.index else name) for k in new]
                if b[0].button("Show it in the picture", key=f"wbp_pin_{nav}", type="primary",
                               help="Kept in the picture whatever the filters, until you let it go"):
                    ask("pin", pins=labels)
            else:
                st.markdown(f"**{ui.esc(name)}** is in the picture.")
        else:
            st.markdown(f"**{ui.esc(name)}** had no payments with the selection in the period "
                        f"({ui.esc(wb['M'].status(cp))}). Turn on 'Listed parties with no payments' in More filters to draw it.")
        E = wb["E"]
        parents = S["f_level"] == "Parents"
        as_dc = cp in set(E.master_id.dropna() if parents else E.dc_id.dropna())
        gk = P.gkey.get(cp)
        if gk is not None and b[1].button("Add it to the selection", key=f"wbp_add_{nav}"):
            ask("add_wb", key=gk, as_dc=as_dc)


def cached_graph(key: tuple, build):
    """The last few graphs built in this session, by everything they depend on: a click on a node or a ticked row
    reruns the page without rebuilding the graph. (Graphs are not cached on disk: they are quick to rebuild.)"""
    cache = st.session_state.setdefault("_graphs", {})
    if key in cache:
        cache[key] = cache.pop(key)          # most recent last
        return cache[key]
    G = build()
    cache[key] = G
    while len(cache) > 4:
        cache.pop(next(iter(cache)))
    return G


def render_network() -> None:
    apply_pending()
    if st.session_state.get("hist"):
        if st.button("← Back", key=f"net_back_{st.session_state.nav}", help="The page you came from"):
            go_back()
    st.markdown('<div class="dc-title">Data Center Network Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="dc-sub">Who pays and is paid by the data centers and the companies around them, which of those flows are '
                'regular, and where PNC has credit exposure.</div>', unsafe_allow_html=True)
    cal = get_calendar()
    wb = workbook_box(cal)
    selection_rows(wb, cal)
    extras_row()
    pins_row()
    draft = snapshot()
    n_draft = len(draft["f_dc"]) + len(draft["f_so"]) + len(draft["extra"])
    options_rows(n_draft, wb)
    A = snapshot()
    st.session_state.applied = A
    if n_draft == 0:
        st.markdown('<div class="dc-note">Upload the workbook and choose a data center or a second-order party, or find any PNC customer '
                    'by name. The network is drawn as soon as something is selected, and redrawn whenever an option changes.</div>',
                    unsafe_allow_html=True)
        return
    focus = current_focus(wb, A)
    if not focus:
        st.info("Nothing found for this selection. Choose something else.")
        return
    if len(focus) > MAX_FOCUS:
        st.warning(f"The first {MAX_FOCUS} selected nodes are shown.")
        focus = focus[:MAX_FOCUS]
    opts = graph_opts(A, len(focus))
    first, last = period(cal, A["o_len"])
    try:
        with st.spinner(f"Reading payments for {first} to {last}…"):
            ego = ui.load_ego(focus, first, last, cal["tm_last"])
            streams = ui.load_streams(focus, last, int(A["o_len"]))
    except Exception as e:  # noqa: BLE001
        ui.fail("the payments", e)
        return
    Es = None
    if wb:
        Es = wb["E"][wb["E"].tab.isin(A["f_tabs"])] if A["f_tabs"] else wb["E"]
        if A.get("o_types"):
            Es = Es[Es.type.isin(A["o_types"])]
    def _build():
        G_ = dc.build_graph(ego, streams, focus, opts, wb["M"] if wb else None, Es, wb["P"] if wb else None)
        if A["o_between"] and G_.members:
            try:
                mk = tuple((k, tuple(v["mdm"]), tuple(v["ent"])) for k, v in sorted(G_.members.items()))
                dc.add_between(G_, ui.load_between(mk, first, last))
            except Exception as e:  # noqa: BLE001
                ui.fail("the links between neighbours", e)
        return G_
    G = cached_graph((ui._key(focus), first, last, opts, bool(A["o_between"]), tuple(A["f_tabs"]), tuple(A.get("o_types") or []),
                      wb["sig"] if wb else None, ego.net_month, len(ego.rows), len(streams)), _build)

    FN = G.nodes[G.nodes.kind == "focus"]
    T = G.table
    k = st.columns(6)
    k[0].metric("Selected nodes", f"{len(focus):,}")
    k[1].metric("Neighbours", f"{len(T):,}", help="After the filters; the network draws the largest.")
    k[2].metric("Paid by the selection", ui.usd(T.amt_out.sum() if len(T) else 0))
    k[3].metric("Received by the selection", ui.usd(T.amt_in.sum() if len(T) else 0))
    k[4].metric("Neighbours with a regular stream", f"{int(T.regular.sum()) if len(T) else 0:,}")
    if wb:
        k[5].metric("Neighbours in the workbook", f"{int(T.in_wb.sum()) if len(T) else 0:,}",
                    help="Neighbours with payments that the workbook also lists (any tab, any relationship).")
    else:
        k[5].metric("DHE of the selection", ui.usd(FN.dhe.sum(min_count=1)) if "dhe" in FN else "-",
                    help=f"Direct hard exposure of the selected PNC customers, {cal['tm_last'] or 'latest month'}.")
    if wb:
        wb_tiles(G, FN, cal, A.get("o_types") or [])
    missing = [f.label for f in focus if f.side == "none" or (not f.mdm and not f.ent)]
    if missing:
        ui.chips([(f"Not in the payment data: {', '.join(missing[:6])}", "warn")])

    fig = ui.draw_graph(G, f"{first} to {last}", opts.family)
    fname = f"data_center_network_{first}_{last}"
    clicked = None
    if ui.SELECTABLE:
        ev = st.plotly_chart(fig, **ui.WIDE, key=f"net_{st.session_state.nav}", on_select="rerun", selection_mode="points",
                             config=ui.net_config(fname))
        clicked = ui.clicked_key(ev)
    else:
        st.plotly_chart(fig, **ui.WIDE, config=ui.net_config(fname))
    st.markdown('<div class="dc-note">Arrows point the way the money moved; thicker lines and larger nodes mean more dollars '
                f'({first} to {last}). Hover a line or a node for the figures; click a node to act on it. Drag to move, scroll to zoom.'
                + ("".join(" " + ui.esc(n) for n in G.notes)) + "</div>", unsafe_allow_html=True)
    x = st.columns([1.5, 5])
    title = f"{', '.join(f.label for f in focus[:4])}{' and others' if len(focus) > 4 else ''} · payments {first} to {last}"
    try:
        x[0].download_button("Download as HTML (interactive)", ui.export_html(fig, title), fname + ".html", "text/html", key="dl_html")
    except Exception as e:  # noqa: BLE001
        ui.fail("the HTML export", e)
    x[1].markdown('<div class="dc-note" style="padding-top:0.55rem">For a PNG, use the camera button at the top right of the picture '
                  '(it saves what is on screen, at twice the resolution).</div>', unsafe_allow_html=True)
    slot = st.container()

    picked = None
    st.markdown('<div class="dc-h">All neighbours and amounts</div>', unsafe_allow_html=True)
    t = st.columns([1.6, 2.4, 1.5, 3])
    show_tbl = t[0].toggle(f"Show the table ({len(T):,} neighbours)", key="o_tbl", value=False,
                           help="Off by default: the picture does not need it, and a long table is slow to show.")
    if show_tbl:
        only = None
        if len(focus) > 1:
            pick = t[1].selectbox("Neighbours of", ["All selected nodes"] + [f.label for f in focus], key="o_tbl_of",
                                  help="All: one row per neighbour, amounts summed over every selected node. "
                                       "Or pick one selected node to see only its neighbours and its own amounts.")
            only = None if pick == "All selected nodes" else [f.label for f in focus].index(pick)
        rows_opt = t[2].selectbox("Rows", ["Top 200", "Top 1,000", "All rows"], key="o_tbl_rows")
        V = neighbour_table(G, len(focus), only)
        cap = {"Top 200": 200, "Top 1,000": 1000}.get(rows_opt)
        who = ("the selected node " + focus[only].label) if only is not None else \
              (f"the {len(focus)} selected nodes together: amounts are summed over all of them, and 'selected nodes linked' "
               "says how many of them each neighbour deals with" if len(focus) > 1 else focus[0].label)
        st.caption(f"Every neighbour of {who}, after the filters, largest first ({first} to {last}); 'drawn' marks the ones in the "
                   "picture. Workbook relationships are in the workbook table below, not here.")
        money = ["paid to the selection", "received from the selection", "median payment", "DHE"]
        Vf = ui.filter_box(V, "nb_q")
        if cap and len(Vf) > cap:
            st.caption(f"Showing the largest {cap:,} of {len(Vf):,} rows; the download has them all.")
            Vf = Vf.head(cap)
        if ui.SELECTABLE and len(Vf):
            ev2 = ui.table(Vf, money=money, pct_cols=["PD", "network rank (pct)"], one_dec=["trophic level"], height=420, on_select="rerun",
                           selection_mode="single-row", key=f"nb_{st.session_state.nav}")
            rows = list(getattr(getattr(ev2, "selection", None), "rows", None) or [])
            picked = G.table.node.loc[Vf.index[rows[0]]] if rows and rows[0] < len(Vf) else None    # V keeps G.table's row index
            st.caption("Tick a row to act on that neighbour.")
        else:
            ui.table(Vf, money=money, pct_cols=["PD", "network rank (pct)"], one_dec=["trophic level"], height=420)
        st.download_button("Download (CSV)", V.to_csv(index=False).encode(), f"neighbours_{first}_{last}.csv", "text/csv", key="dl_nb")
    target = clicked or picked
    if target:
        with slot:
            node_panel(target, G, focus, cal)
    if wb:
        W = workbook_rows(focus, wb, ego, A["f_tabs"], A.get("o_types") or [])
        if len(W):
            n_yes = int((W["payments seen in the period"] == "yes").sum())
            with st.expander(f"What the workbook says about the selection ({len(W):,} rows, payments seen for {n_yes:,})"):
                Wf = ui.filter_box(W.drop(columns=["_cp"]), "wb_q")
                wsel = None
                if ui.SELECTABLE and len(Wf):
                    evw = ui.table(Wf, height=360, skip=["excel row"], pct_cols=["relationship %"], money=["off-balance sheet"],
                                   on_select="rerun", selection_mode="single-row", key=f"wbt_{st.session_state.nav}")
                    rows = list(getattr(getattr(evw, "selection", None), "rows", None) or [])
                    wsel = W["_cp"].loc[Wf.index[rows[0]]] if rows and rows[0] < len(Wf) else None
                    st.caption("Tick a row to show that party in the picture or add it to the selection.")
                else:
                    ui.table(Wf, height=360, skip=["excel row"], pct_cols=["relationship %"], money=["off-balance sheet"])
                if wsel:
                    wb_party_box(wsel, G, focus, wb, A)
                st.download_button("Download (CSV)", W.drop(columns=["_cp"]).to_csv(index=False).encode(), "workbook_rows_selection.csv",
                                   "text/csv", key="dl_wb")


# ---------------------------------------------------------------------------------------------- router
import dc_pages as pages  # noqa: E402  (after the helpers it uses)

if qp_get("cpty"):
    pages.render_cpty([qp_get("cpty")], None, go_to, get_calendar, find_focus)
elif qp_get("osel"):
    f = find_focus(qp_get("osel"))
    pages.render_cpty(list(f.ent) if f is not None else [], f, go_to, get_calendar, find_focus)
elif qp_get("cust") or qp_get("fam") or qp_get("sel"):
    kind = "cust" if qp_get("cust") else "fam" if qp_get("fam") else "sel"
    pages.render_customer(kind, qp_get(kind), find_focus(qp_get("sel")) if kind == "sel" else None, go_to, get_calendar, find_focus)
else:
    render_network()
ui.end_status(_status)
logging.getLogger("dc_network").info("page drawn in %.1fs", __import__("time").time() - _t_page)
