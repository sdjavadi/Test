"""
Detail pages of the Data Center Network Explorer: one PNC customer (or family), and one outside counterparty.
The counterparty page keeps the tabs of the Prospect Finder (network, PNC clients, accounts / banks / names, month by
month) and adds regular payments and the workbook rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import dc_core as dc
import dc_ui as ui

BLUES = ["#184f95", "#3987e5", "#86b6ef"]           # ordinal blue steps for balances
ALL_OPTS = dict(top_n=10_000, hide_people=False, hide_hubs=False)


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _flows(mdm: tuple) -> pd.DataFrame:
    return dc.customer_flows(list(mdm), ui.all_cols().get("cust_met"))


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _group_trend(ent: tuple) -> pd.DataFrame:
    return dc.group_trend(list(ent))


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _credit(pwr: tuple) -> pd.DataFrame:
    return dc.customer_credit(list(pwr), ui.all_cols().get("tm"))


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _deposits(pwr: tuple) -> pd.DataFrame:
    c = ui.all_cols().get("dep")
    return dc.customer_deposits(list(pwr), c) if c else pd.DataFrame(columns=["month"])


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _network(mdm: tuple):
    c = ui.all_cols()
    return dc.customer_network(list(mdm), c.get("net_cust"), c.get("net_local"))


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _cpty_network(eid: str) -> pd.DataFrame:
    return dc.cpty_network(eid, ui.all_cols().get("net_cpty"))


@st.cache_data(ttl=ui.TTL, show_spinner=False)
def _trend(eid: str) -> pd.DataFrame:
    return dc.cpty_trend(eid, ui.all_cols().get("cpty_met"))


@ui.disk_cache
def _clients(ents: tuple, first: str, last: str) -> pd.DataFrame:
    return dc.cpty_clients(list(ents), first, last, ui.all_cols().get("cdim"))


@ui.disk_cache
def _accounts(ents: tuple, first: str, last: str) -> pd.DataFrame:
    return dc.cpty_accounts(list(ents), first, last, ui.all_cols())


def _nav_row(go_to) -> None:
    """Back (to the page before, as in a browser) and a direct way to the network."""
    b = st.columns([1, 1.4, 6])
    hist = st.session_state.get("hist") or []
    if b[0].button("← Back", key=f"nav_back_{st.session_state.nav}", disabled=not hist, help="The page you came from"):
        getattr(go_to, "back", go_to)()
    if b[1].button("Network", key=f"nav_net_{st.session_state.nav}", help="The network page"):
        go_to()


def _period(cal) -> tuple:
    st.radio("Period (months to the latest)", dc.PERIOD_LENGTHS, key="o_len", horizontal=True)
    return dc.period(cal["last"], int(st.session_state.o_len))


STATE_LABEL = {"on schedule": "on schedule", "late or overdue": "late or overdue", "stopped": "stopped", "casual": "no longer regular"}
STATE_CLASS = {"on schedule": "ok", "late or overdue": "warn", "stopped": "bad", "casual": ""}
ROW_CLASS = {STATE_LABEL[s]: c for s, c in STATE_CLASS.items()}      # keyed by the label shown in the table


def _state_chips(S: pd.DataFrame) -> None:
    vc = S.state.value_counts() if len(S) else {}
    ui.chips([(f"{int(vc.get(s, 0)):,} {STATE_LABEL[s]}", STATE_CLASS[s]) for s in dc.STATES if vc.get(s, 0)])


def _stream_filters(S: pd.DataFrame, key: str, direction: pd.Series) -> pd.DataFrame:
    """State, Cadence and Direction dropdowns, filled from the values present in S. Returns the matching
    streams and shows their state chips and totals, so the numbers always describe the rows in the table."""
    states = [s for s in dc.STATES if s in set(S.state)] + sorted(set(S.state.dropna()) - set(dc.STATES))
    known = list(dc.CADENCE_GAP)
    cads = [c for c in known if c in set(S.cadence)] + sorted(set(S.cadence.dropna()) - set(known))
    dirs = sorted(set(direction.dropna()))
    f = st.columns([1, 1, 1, 1])
    s_pick = f[0].selectbox("State", ["All"] + states, key=f"{key}_state", format_func=lambda v: STATE_LABEL.get(v, v))
    c_pick = f[1].selectbox("Cadence", ["All"] + cads, key=f"{key}_cad")
    d_pick = f[2].selectbox("Direction", ["All"] + dirs, key=f"{key}_dir")
    keep = pd.Series(True, index=S.index)
    if s_pick != "All":
        keep &= S.state == s_pick
    if c_pick != "All":
        keep &= S.cadence == c_pick
    if d_pick != "All":
        keep &= direction == d_pick
    F = S[keep]
    _state_chips(F)
    tot = pd.to_numeric(F.s12, errors="coerce").sum() if len(F) else 0
    ui.chips([(f"{len(F):,} of {len(S):,} streams", ""), (f"{ui.usd(tot)} in the last 12 months", "")])
    return F


def _timeline(S: pd.DataFrame, labels: pd.Series, first: str, last: str) -> None:
    """Payment days of the largest streams in S (an event plot), one row each, largest 12-month dollars first."""
    if S.empty:
        return
    if not ui.all_cols().get("daily"):
        st.caption("The payment timeline needs the daily payment table, which cannot be read.")
        return
    top = S.assign(label=labels.reindex(S.index), s12_=pd.to_numeric(S.s12, errors="coerce")) \
           .sort_values("s12_", ascending=False, na_position="last").head(dc.TIMELINE_TOP)
    try:
        with st.spinner("Reading the payment days…"):
            D = ui.load_stream_days(top, first, last)
    except Exception as e:  # noqa: BLE001
        ui.fail("the payment days", e)
        return
    last_day = (pd.Timestamp(f"{last}-01") + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    n = len(top)
    ui.show(ui.payment_timeline(top, D, f"{first}-01", last_day,
                                title=f"Payment days of the {n} largest stream{'s' if n > 1 else ''} (12-month dollars), {first} to {last}"))
    st.caption(f"One tick per payment day; colour = the stream's state now. The rows are the largest of the streams listed below "
               f"(the filters above apply), at most {dc.TIMELINE_TOP}. Choose a longer period at the top to see more history. "
               "'-like' cadences have the rhythm but uneven timing, so they are never marked late.")


def _wb_tab(wb, ids: set) -> None:
    E, P = wb["E"], wb["P"].set_index("id")
    L = E[E.dc_id.isin(ids) | E.master_id.isin(ids) | E.so_id.isin(ids)]
    if L.empty:
        st.info("It is not listed in the workbook.")
        return
    V = pd.DataFrame({"tab": L.tab, "data center parent": L.master_name, "borrowing entity": L.dc_name, "second-order party": L.so_name,
                      "relationship": L.type, "workbook figure": L.amount, "listed here as": np.where(L.so_id.isin(ids), "second-order party", "data center"),
                      "party in the payment data as": L.so_id.map(P.status).fillna(""), "excel row": L.excel_row})
    ui.table(V, height=min(38 + 35 * len(V), 460), skip=["excel row"])
    st.download_button("Download (CSV)", V.to_csv(index=False).encode(), "workbook_rows.csv", "text/csv", key="dl_wbrows")


# ---------------------------------------------------------------------------------------------- customer page
def render_customer(kind: str, ident: str, sel, go_to, get_calendar, find) -> None:
    """One PNC customer, a family, or the PNC side of a workbook company. Never mixes in outside accounts."""
    nav = st.session_state.nav
    _nav_row(go_to)
    cal = get_calendar()
    try:
        with st.spinner("Loading the customer…"):
            if kind == "fam":
                C = ui.load_family(ident, cal["tm_last"])
            elif kind == "sel":
                C = ui.load_customers(tuple(sel.mdm), cal["tm_last"]) if sel is not None else pd.DataFrame()
            else:
                C = ui.load_customers((ident,), cal["tm_last"])
    except Exception as e:  # noqa: BLE001
        ui.fail("the customer", e)
        return
    if C is None or C.empty:
        st.warning("This customer could not be found (a selection opened from the workbook is lost when the session restarts).")
        return
    head = C[C.customer_pwr_id == ident] if kind == "fam" and (C.customer_pwr_id == ident).any() else C
    name = sel.label if sel is not None else head.customer_name.iloc[0]
    mdm = tuple(C.mdm_id)
    pwr = tuple(dict.fromkeys(C.customer_pwr_id.dropna()))
    many = len(C) > 1
    st.markdown(f'<div class="dc-title">{ui.esc(name)}</div>', unsafe_allow_html=True)
    r0 = head.iloc[0]
    bits = [("PNC customer family" if kind == "fam" else "PNC side of a workbook company" if kind == "sel" else "PNC customer", ""),
            (f"{len(C):,} customers" if many else f"mdm id {r0.mdm_id}", ""),
            (f"Power ID {pwr[0]}" if len(pwr) == 1 else f"{len(pwr):,} Power IDs" if pwr else "no Power ID", ""),
            (f"parent {r0.master_pwr_id}" if isinstance(r0.master_pwr_id, str) and r0.master_pwr_id != r0.customer_pwr_id and not many else "", ""),
            (r0.naics_desc if isinstance(r0.naics_desc, str) else "", ""),
            ("person" if r0.party_type == "P" and not many else "", "")]
    if (C.is_default.fillna(0) > 0).any():
        bits.append(("in default", "bad"))
    ui.chips(bits)
    wb = st.session_state.get("wb")
    wb_ids = set()
    if wb:
        wb_ids = set().union(*[wb["M"].wb_of_mdm.get(m, set()) for m in mdm]) | (set(sel.wb_ids) if sel is not None else set())
    c = st.columns([2.2, 1.2, 1.5, 2.6])
    with c[0]:
        first, last = _period(cal)
    if sel is not None:
        focus = [dc.Focus(sel.key, sel.label, tuple(sel.mdm), (), tuple(sel.wb_ids), sel.cut, "pnc")]
    else:
        focus = [dc.Focus(f"{kind}|{ident}", name, mdm[:dc.MAX_FOCUS_IDS], (), side="pnc")]
    if c[1].button("Show in the network", key=f"cu_net_{nav}"):
        st.session_state["pending"] = {"do": "only", "focus": ui._key(focus)[0], "key": None}
        go_to()
    if kind == "cust" and isinstance(r0.master_pwr_id, str) and c[2].button("Open its family", key=f"cu_fam_{nav}"):
        go_to(fam=r0.master_pwr_id)
    other = find(dc.companion_key(sel.key)) if sel is not None and dc.companion_key(sel.key) else None
    if other is not None and c[2].button("Open its outside side", key=f"cu_other_{nav}",
                                         help=f"Its accounts at other banks, matched by name ({len(other.ent):,} counterparty groups)"):
        go_to(osel=other.key)

    try:
        with st.spinner("Loading payments, credit and deposits…"):
            F = _flows(mdm)
            CR = _credit(pwr) if pwr else pd.DataFrame(columns=["month"])
            DP = _deposits(pwr) if pwr else pd.DataFrame(columns=["month"])
            ego = ui.load_ego(focus, first, last, cal["tm_last"])
            S = ui.load_streams(focus, last, int(st.session_state.o_len))
    except Exception as e:  # noqa: BLE001
        ui.fail("the customer's data", e)
        return
    try:
        NS, NL = _network(mdm)
    except Exception as e:  # noqa: BLE001
        ui.fail("the network metrics", e)
        NS, NL = pd.DataFrame(), pd.DataFrame()
    Fp = F[(F.month >= first) & (F.month <= last)] if len(F) else F
    CM = dc.credit_by_month(CR) if len(CR) else CR
    lastc = CM.iloc[-1] if len(CM) else None
    k = st.columns(6)
    k[0].metric("Money in", ui.usd(Fp.amt_all_in.sum()) if "amt_all_in" in Fp else "-", help=f"All payments received through its PNC accounts, {first} to {last}.")
    k[1].metric("Money out", ui.usd(Fp.amt_all_out.sum()) if "amt_all_out" in Fp else "-", help=f"All payments made from its PNC accounts, {first} to {last}.")
    k[2].metric("DHE", ui.usd(lastc.dhe) if lastc is not None and "dhe" in CM else "-",
                help=f"Direct hard exposure, {lastc.month if lastc is not None else 'no credit row'}.")
    k[3].metric("PD", ui.pct(lastc.pd_pct_now) if lastc is not None and "pd_pct_now" in CM else "-",
                help="Probability of default (the worst grade when there are several Power IDs).")
    k[4].metric("Past due, days", ui.num(lastc.past_due_days) if lastc is not None and "past_due_days" in CM else "-")
    k[5].metric("Deposits, month end", ui.usd(DP.dep_bal_eom.iloc[-1]) if len(DP) and "dep_bal_eom" in DP else "-",
                help=f"{DP.month.iloc[-1]}" if len(DP) else "Deposit balances are not available.")

    names = (["Payments", "Counterparties", "Regular payments", "Credit"] + (["Network"] if len(NS) or len(NL) else [])
             + (["Deposits"] if len(DP) else []) + (["In the workbook"] if wb else []))
    tabs = dict(zip(names, st.tabs(names)))

    with tabs["Payments"]:
        if F.empty:
            n = len(C)
            st.info(f"{'None of its' if n > 1 else 'Its'} {n:,} PNC customer record{'s' if n > 1 else ''} {'has' if n > 1 else 'has no'} "
                    f"{'any ' if n > 1 else ''}payments in the payment data, in any month."
                    + (" Its payments with PNC customers through accounts at other banks are on its outside side." if other is not None else ""))
        else:
            ui.show(ui.flow_bars(F, "month", "amt_all_in", "amt_all_out", title="All payments per month"))
            g = st.columns(2)
            if "amt_ext_in" in F or "amt_ext_out" in F:
                with g[0]:
                    ui.show(ui.flow_bars(F, "month", "amt_ext_in", "amt_ext_out", title="With outside counterparties", height=260))
            if "amt_int_in" in F or "amt_int_out" in F:
                with g[1]:
                    ui.show(ui.flow_bars(F, "month", "amt_int_in", "amt_int_out", title="With other PNC customers", height=260))
            with st.expander("The numbers"):
                ui.table(F.rename(columns={"amt_all_in": "money in", "amt_all_out": "money out", "amt_ext_in": "in, outside", "amt_ext_out": "out, outside",
                                           "amt_int_in": "in, PNC customers", "amt_int_out": "out, PNC customers", "ntxn_all_in": "payments in",
                                           "ntxn_all_out": "payments out", "ncpty_all_in": "payers", "ncpty_all_out": "payees"}),
                         money=["money in", "money out", "in, outside", "out, outside", "in, PNC customers", "out, PNC customers"])

    G = dc.build_graph(ego, S, focus, dc.GraphOpts(family=bool(st.session_state.o_family), **ALL_OPTS), wb["M"] if wb else None, None,
                       wb["P"] if wb else None)
    with tabs["Counterparties"]:
        T = G.table
        if T.empty:
            st.info(f"No payments with anyone in {first} to {last}.")
        else:
            V = pd.DataFrame({"counterparty": T.label, "type": T.kind.map(ui.KIND_LABEL), "paid to this customer": T.amt_in,
                              "received from this customer": T.amt_out, "payments": T.n_txn, "months active": T.months, "last month": T.last_month,
                              "regular stream": T.reg_state.fillna("not regular"), "cadence": T.reg_cadence, "median payment": T.reg_amt_med,
                              "DHE": T.dhe, "PD": T.pd_pct, "in the workbook as": T.wb_types})
            money = ["paid to this customer", "received from this customer", "median payment", "DHE"]
            st.caption(f"{len(V):,} counterparties in {first} to {last}, people and hubs included. Tick a row to open it.")
            Vf = ui.filter_box(V, "cu_cp_q")
            if ui.SELECTABLE:
                ev = ui.table(Vf, money=money, pct_cols=["PD"], height=520, on_select="rerun", selection_mode="single-row", key=f"cu_cp_{nav}")
                rows = list(getattr(getattr(ev, "selection", None), "rows", None) or [])
                if rows and rows[0] < len(Vf):
                    kind_, _, i = T.node.loc[Vf.index[rows[0]]].partition("|")
                    go_to(**{"cpty" if kind_ == "ent" else kind_: i})
            else:
                ui.table(Vf, money=money, pct_cols=["PD"], height=520)
            st.download_button("Download (CSV)", V.to_csv(index=False).encode(), "counterparties.csv", "text/csv", key="dl_cu_cp")

    with tabs["Regular payments"]:
        if S.empty:
            st.info("No regular payment streams on record for this customer in the months read.")
        else:
            inm_all = S.cust.isin(set(mdm))
            dir_all = pd.Series(np.where((S.dir == "out") == inm_all, "this customer pays", "this customer is paid"), index=S.index)
            SF = _stream_filters(S, f"cu_reg_{nav}", dir_all)
            if SF.empty:
                st.info("No streams match this state and cadence.")
            else:
                cn = ego.cust.set_index("mdm_id").customer_name if len(ego.cust) else pd.Series(dtype=object)
                en = ego.ent.set_index("ent_id").ent_name if len(ego.ent) else pd.Series(dtype=object)
                inm = SF.cust.isin(set(mdm))
                other_ = np.where(inm, SF.other, SF.cust)
                lab = pd.Series(other_, index=SF.index).map(lambda i: cn.get(i) or en.get(i) or i)
                V = pd.DataFrame({"counterparty": lab, "direction": np.where((SF.dir == "out") == inm, "this customer pays", "this customer is paid"),
                                  "cadence": SF.cadence, "state": SF.state.replace({"casual": "no longer regular"}), "median payment": SF.amt_med,
                                  "last paid": SF.last_dt, "next expected": SF.next_dt, "12-month dollars": SF.s12, "latest month on record": SF.month})
                V = V.sort_values("12-month dollars", ascending=False, na_position="last")
                pays = (SF.dir == "out") == inm
                _timeline(SF, pd.Series(np.where(pays, "pays → ", "paid by ← "), index=SF.index) + lab.astype(str), first, last)
                ui.table(ui.filter_box(V, "cu_reg_q"), money=["median payment", "12-month dollars"], height=480, row_class=("state", ROW_CLASS))
        st.caption("From the stored regular-payment streams (periodicity v1.4): a known cadence with 70% of payments on time "
                   "(scheduled), or a cadence-like rhythm that is uneven ('-like': no late or overdue events, and their stops are often "
                   "followed by a resumption). 'steady' = a steady monthly relationship with no schedule.")

    with tabs["Credit"]:
        if CM.empty:
            st.info("No credit row for this customer.")
        else:
            if "is_default" in CM and (CM.is_default.fillna(0) > 0).any():
                d = CM[CM.is_default.fillna(0) > 0].month
                ui.chips([(f"In default in {len(d)} month{'s' if len(d) > 1 else ''}: {d.iloc[0]} to {d.iloc[-1]}", "bad")])
            g = st.columns(2)
            panels = [("dhe", "Direct hard exposure (DHE)", "usd"), ("pd_pct_now", "Probability of default", "pct"),
                      ("past_due_days", "Days past due", "days"), ("watchlist_exposure", "Watchlist exposure", "usd")]
            for j, (col, title, unit) in enumerate([p for p in panels if p[0] in CM and CM[p[0]].notna().any()]):
                with g[j % 2]:
                    ui.show(ui.line_chart(CM, "month", [(col, title, ui.BLUE)], unit=unit, title=title, height=250))
            more = [c for c in ("wrre", "mre", "soft_exposure") if c in CM and CM[c].notna().any()]
            if more:
                lab = {"wrre": "WRRE", "mre": "MRE", "soft_exposure": "soft exposure"}
                ui.show(ui.line_chart(CM, "month", [(c, lab[c], col) for c, col in zip(more, [ui.BLUE, ui.ORANGE, "#1baf7a"])],
                                      title="Other exposures", height=250))
            with st.expander("The numbers"):
                ui.table(CM.rename(columns={"dhe": "DHE", "pd_pct_now": "PD", "pd_grade_now": "PD grade", "past_due_days": "days past due",
                                            "watchlist_exposure": "watchlist exposure", "wrre": "WRRE", "mre": "MRE", "soft_exposure": "soft exposure",
                                            "is_default": "in default"}),
                         money=["DHE", "watchlist exposure", "WRRE", "MRE", "soft exposure"], pct_cols=["PD"])
            if many:
                L = C.dropna(subset=["customer_pwr_id"]).drop_duplicates("customer_pwr_id")
                st.markdown('<div class="dc-h">Latest credit snapshot per Power ID</div>', unsafe_allow_html=True)
                ui.table(pd.DataFrame({"customer": L.customer_name, "Power ID": L.customer_pwr_id, "DHE": L.dhe, "PD": L.pd_pct_now,
                                       "PD grade": L.pd_grade_now, "days past due": L.past_due_days, "watchlist exposure": L.watchlist_exposure})
                         .sort_values("DHE", ascending=False, na_position="last"), money=["DHE", "watchlist exposure"], pct_cols=["PD"])

    if "Network" in tabs:
        with tabs["Network"]:
            _network_tab(NS, NL, C, nav)

    if "Deposits" in tabs:
        with tabs["Deposits"]:
            lines = [(c, lab, col) for c, lab, col in [("dep_bal_mean", "daily average", BLUES[0]), ("dep_bal_min", "lowest day", ui.ORANGE)]
                     if c in DP and (c != "dep_bal_min" or len(pwr) == 1)]
            ui.show(ui.deposit_chart(DP, "month", ("dep_bal_eom", "month end"), lines,
                                     title="Deposit balances" + (" (summed over the Power IDs)" if len(pwr) > 1 else "")))
            with st.expander("The numbers"):
                ui.table(DP.rename(columns={"dep_bal_eom": "month end", "dep_bal_mean": "daily average", "dep_bal_min": "lowest day",
                                            "dep_bal_max": "highest day"}), money=["month end", "daily average", "lowest day", "highest day"])

    if "In the workbook" in tabs:
        with tabs["In the workbook"]:
            _wb_tab(wb, wb_ids)


def _network_tab(NS: pd.DataFrame, NL: pd.DataFrame, C: pd.DataFrame, nav) -> None:
    """Network position (F3 snapshot, 3-month windows) and local network metrics (monthly) of one customer."""
    have = [m for m in C.mdm_id if (len(NS) and m in set(NS.mdm_id)) or (len(NL) and m in set(NL.mdm_id))]
    if not have:
        st.info("No network metrics for this customer (only TM customers and organisations are measured).")
        return
    m = have[0]
    if len(have) > 1:
        nm = C.set_index("mdm_id").customer_name
        last_pr = NS[NS.month == NS.month.max()].set_index("mdm_id").pr_obs_pct if len(NS) else pd.Series(dtype=float)
        have = sorted(have, key=lambda x: -(last_pr.get(x, 0) or 0))
        m = st.selectbox("Customer", have, key=f"net_pick_{nav}", format_func=lambda x: f"{nm.get(x, x)}  ·  mdm id {x}")
    S = NS[NS.mdm_id == m] if len(NS) else NS
    L = NL[NL.mdm_id == m] if len(NL) else NL
    if len(S):
        r = S.iloc[-1]
        cq = r.community_quality if isinstance(r.community_quality, str) else None
        ui.chips([(f"window to {r.month}", ""),
                  (f"payment-network rank: top {max(1, round(100 * (1 - r.pr_obs_pct)))}% of customers" if r.pr_obs_pct == r.pr_obs_pct else "", ""),
                  (f"trophic level {r.trophic_level:.2f}" if r.trophic_level == r.trophic_level else "", ""),
                  (f"community {r.community_uid} · {int(r.community_size):,} families · {cq}" if isinstance(r.community_uid, str) else "",
                   "warn" if cq and cq != "ok" else ""),
                  ("fewer than 3 months in this window" if r.window_months == r.window_months and r.window_months < 3 else "", "warn")])
        g = st.columns(2)
        with g[0]:
            ui.show(ui.line_chart(S, "month", [("pr_obs_pct", "all counterparties", ui.BLUE), ("pr_int_pct", "PNC customers only", ui.ORANGE)],
                                  unit="pct", title="Payment-network rank (PageRank percentile)", height=260))
            st.caption("Share of customers it ranks above. Higher = more money and more important payers flow to it.")
        with g[1]:
            ui.show(ui.line_chart(S, "month", [("trophic_level", "trophic level", ui.BLUE)], unit="num",
                                  title="Position in the flow of money (trophic level)", height=260))
            st.caption("0 = where money starts (pays out, little comes in); higher = further down the chain of payments.")
    if len(L):
        g = st.columns(2)
        with g[0]:
            ui.show(ui.line_chart(L, "month", [("stressed_in_share", "from stressed payers", "#d03b3b"),
                                              ("exposure2_in", "second-hop exposure", ui.ORANGE)],
                                  unit="pct", title="Inflow from payers under stress", height=260))
            st.caption("Share of its usual inflow from payers whose PNC-wide payments fell 30%+ below their 3-month median; "
                       "second-hop: from payers who themselves depend on stressed payers.")
        with g[1]:
            ui.show(ui.line_chart(L, "month", [("turnover_1m", "vs last month", ui.BLUE), ("turnover_3m", "vs 3 months ago", ui.ORANGE)],
                                  unit="pct", title="Counterparty turnover", height=260))
            st.caption("1 − dollar-weighted overlap of its counterparties with an earlier month: high = its network is changing.")
    st.caption("Network metrics F3. Communities are published as 'weak': they repeat run after run but are only slightly "
               "more structured than a random network with the same degrees, so read them as recurring trading groups.")


# ---------------------------------------------------------------------------------------------- counterparty page
def render_cpty(ents: list, sel, go_to, get_calendar, find) -> None:
    """One outside counterparty, or the outside side of a workbook company (a group of counterparties found by name).
    Never mixes in PNC customer records of the company itself."""
    nav = st.session_state.nav
    _nav_row(go_to)
    cal = get_calendar()
    ents = dc.safe_ids(ents)
    if not ents:
        st.warning("This selection could not be found (a selection opened from the workbook is lost when the session restarts).")
        return
    group = len(ents) > 1
    try:
        with st.spinner("Loading the counterparty…"):
            TR = _group_trend(tuple(ents)) if group else _trend(ents[0])
    except Exception as e:  # noqa: BLE001
        ui.fail("the counterparty", e)
        return
    ent_name = None if group else (next((v for v in TR.ent_name[::-1] if isinstance(v, str)), ents[0]) if "ent_name" in TR and len(TR) else ents[0])
    name = sel.label if sel is not None else ent_name or f"{len(ents):,} outside counterparties"
    st.markdown(f'<div class="dc-title">{ui.esc(name)}</div>', unsafe_allow_html=True)
    lastr = TR.iloc[-1] if len(TR) else None
    hub = not group and lastr is not None and "hub_tier" in TR and (TR.hub_tier.max() or 0) >= dc.HUB_TIER
    ui.chips([("Outside side of a workbook company" if sel is not None else "Outside counterparty", ""),
              (f"{len(ents):,} counterparty groups at other banks, matched by name" if group else
               f"matched by name: {ent_name}" if sel is not None else "", ""),
              (str(lastr.name_class) if not group and lastr is not None and "name_class" in TR and isinstance(lastr.name_class, str) else "", ""),
              ("hub: deals with a very large number of PNC customers" if hub else "", "warn"),
              (f"on record {TR.month.iloc[0]} to {TR.month.iloc[-1]}" if len(TR) else "no monthly record", "")])
    NW = pd.DataFrame()
    if not group:
        try:
            NW = _cpty_network(ents[0])
        except Exception as e:  # noqa: BLE001
            ui.fail("the network metrics", e)
    if len(NW):
        r = NW.iloc[-1]
        ui.chips([(f"payment-network rank: top {max(1, round(100 * (1 - r.pr_obs_pct)))}% of outside counterparties (window to {r.month})"
                   if r.pr_obs_pct == r.pr_obs_pct else "", ""),
                  (f"bridge: its PNC dollars spread over {int(r.n_communities)} communities" if r.bridge == r.bridge and r.bridge else "", ""),
                  ("paying PNC clients 30%+ less than usual this month" if r.stressed_payer == r.stressed_payer and r.stressed_payer else "", "bad"),
                  ("receiving 30%+ less than usual from PNC clients this month" if r.stressed_payee == r.stressed_payee and r.stressed_payee else "", "warn")])
    c = st.columns([2.2, 1.2, 1.5, 2.6])
    with c[0]:
        first, last = _period(cal)
    key = sel.key if sel is not None else f"ent|{ents[0]}"
    focus = [dc.Focus(key, name, (), tuple(ents), tuple(sel.wb_ids) if sel is not None else (), False, "out")]
    if c[1].button("Show in the network", key=f"cp_net_{nav}"):
        st.session_state["pending"] = {"do": "only", "focus": ui._key(focus)[0], "key": None}
        go_to()
    other = find(dc.companion_key(sel.key)) if sel is not None and dc.companion_key(sel.key) else None
    if other is not None and c[2].button("Open its PNC side", key=f"cp_other_{nav}",
                                         help=f"Its PNC customer records ({len(other.mdm):,}), with credit and deposits"):
        go_to(sel=other.key)
    try:
        with st.spinner(f"Reading payments for {first} to {last}…"):
            ego = ui.load_ego(focus, first, last, cal["tm_last"])
            S = ui.load_streams(focus, last, int(st.session_state.o_len))
    except Exception as e:  # noqa: BLE001
        ui.fail("the counterparty's payments", e)
        return
    wb = st.session_state.get("wb")
    G_all = dc.build_graph(ego, S, focus, dc.GraphOpts(family=False, **ALL_OPTS), wb["M"] if wb else None, None, wb["P"] if wb else None)
    T = G_all.table
    k = st.columns(5)
    k[0].metric("PNC customers", f"{len(T):,}", help=f"Customers that paid it or were paid by it, {first} to {last}.")
    k[1].metric("Received from PNC customers", ui.usd(T.amt_in.sum() if len(T) else 0))
    k[2].metric("Paid to PNC customers", ui.usd(T.amt_out.sum() if len(T) else 0))
    k[3].metric("Customers with a regular stream", f"{int(T.regular.sum()) if len(T) else 0:,}")
    k[4].metric("DHE of those customers", ui.usd(T.dhe.sum(min_count=1)) if len(T) else "-", help="Direct hard exposure of the PNC customers linked to it.")

    names = (["Counterparties in this group"] if group else []) + ["Network", "PNC clients", "Accounts, banks and names", "Month by month",
                                                                   "Regular payments"] + (["In the workbook"] if wb else [])
    tabs = dict(zip(names, st.tabs(names)))

    if group:
        with tabs["Counterparties in this group"]:
            R = ego.rows[ego.rows.scope == "ext"]
            g = R.groupby("other")
            en = ego.ent.set_index("ent_id") if len(ego.ent) else pd.DataFrame(columns=["ent_name", "name_class"])
            V = pd.DataFrame({"ent_id": ents})
            V["counterparty"] = V.ent_id.map(en.ent_name).fillna(V.ent_id) if len(en) else V.ent_id
            V["received from PNC customers"] = V.ent_id.map(R[R.dir == "out"].groupby("other").amt.sum()).fillna(0.0)
            V["paid to PNC customers"] = V.ent_id.map(R[R.dir == "in"].groupby("other").amt.sum()).fillna(0.0)
            V["PNC customers"] = V.ent_id.map(g.cust.nunique()).fillna(0).astype(int)
            if "name_class" in en:
                V["name class"] = V.ent_id.map(en.name_class)
            V = V.assign(_t=V["received from PNC customers"] + V["paid to PNC customers"]).sort_values("_t", ascending=False).drop(columns="_t").reset_index(drop=True)
            st.caption(f"The {len(V):,} counterparty groups found by name for this company, {first} to {last}. They are a name match: "
                       "check that each one is the company. Tick a row to open it on its own.")
            Vf = ui.filter_box(V, "cp_grp_q")
            if ui.SELECTABLE:
                ev = ui.table(Vf, money=["received from PNC customers", "paid to PNC customers"], skip=["ent_id"], height=480, on_select="rerun",
                              selection_mode="single-row", key=f"cp_grp_{nav}", column_config={"ent_id": None})
                rows = list(getattr(getattr(ev, "selection", None), "rows", None) or [])
                if rows and rows[0] < len(Vf):
                    go_to(cpty=V.ent_id.loc[Vf.index[rows[0]]])
            else:
                ui.table(Vf, money=["received from PNC customers", "paid to PNC customers"], skip=["ent_id"], height=480)
            st.download_button("Download (CSV)", V.to_csv(index=False).encode(), "outside_counterparties.csv", "text/csv", key="dl_cp_grp")

    with tabs["Network"]:
        n = st.slider("PNC customers shown", 5, 60, 25, step=5, key="cp_top")
        G = dc.build_graph(ego, S, focus, dc.GraphOpts(top_n=int(n), family=False, hide_people=False, hide_hubs=False), wb["M"] if wb else None, None,
                           wb["P"] if wb else None)
        fig = ui.draw_graph(G, f"{first} to {last}", family=False, height=640)
        if ui.SELECTABLE:
            ev = st.plotly_chart(fig, **ui.WIDE, key=f"cpnet_{nav}", on_select="rerun", selection_mode="points", config={"displayModeBar": False})
            key_ = ui.clicked_key(ev)
            if key_ and key_.startswith("cust|"):
                go_to(cust=key_.split("|", 1)[1])
            st.caption("Click a customer to open its page.")
        else:
            st.plotly_chart(fig, **ui.WIDE, config={"displayModeBar": False})

    with tabs["PNC clients"]:
        try:
            CL = _clients(tuple(ents), first, last)
        except Exception as e:  # noqa: BLE001
            ui.fail("its PNC clients", e)
            CL = pd.DataFrame()
        if CL.empty:
            st.info(f"No PNC customer paid it or was paid by it in {first} to {last}.")
        else:
            V = pd.DataFrame({"customer": CL.customer_name, "mdm id": CL.mdm_id, "Power ID": CL.customer_pwr_id})
            if "party_type" in CL:
                V["type"] = CL.party_type.map({"O": "organisation", "P": "person"})
            if "naics_desc" in CL:
                V["industry"] = CL.naics_desc
            V["paid to it"], V["received from it"] = CL.paid_to_it, CL.received_from_it
            V["payments"], V["months active"] = CL.n_paid + CL.n_received, CL.months
            reg = T.set_index("id").reg_state if len(T) else pd.Series(dtype=object)
            V["regular stream"] = CL.mdm_id.map(reg).fillna("not regular")
            st.caption(f"{len(V):,} PNC customers, largest first. Tick a row to open the customer.")
            Vf = ui.filter_box(V, "cp_cl_q")
            if ui.SELECTABLE:
                ev = ui.table(Vf, money=["paid to it", "received from it"], skip=["mdm id"], height=520, on_select="rerun",
                              selection_mode="single-row", key=f"cp_cl_{nav}")
                rows = list(getattr(getattr(ev, "selection", None), "rows", None) or [])
                if rows and rows[0] < len(Vf):
                    go_to(cust=CL.mdm_id.loc[Vf.index[rows[0]]])
            else:
                ui.table(Vf, money=["paid to it", "received from it"], skip=["mdm id"], height=520)
            st.download_button("Download (CSV)", V.to_csv(index=False).encode(), "pnc_clients.csv", "text/csv", key="dl_cp_cl")

    with tabs["Accounts, banks and names"]:
        try:
            AC = _accounts(tuple(ents), first, last)
        except Exception as e:  # noqa: BLE001
            ui.fail("its accounts", e)
            AC = pd.DataFrame()
        if AC.empty:
            st.info("Account detail is not available for this counterparty in the period.")
        else:
            B = AC.groupby("bank", as_index=False).agg(accounts=("account", "nunique"), dollars=("amt", "sum"), payments=("n_txn", "sum")).sort_values("dollars", ascending=False)
            g = st.columns([1, 1.8])
            with g[0]:
                st.markdown('<div class="dc-h">Banks</div>', unsafe_allow_html=True)
                ui.table(B, money=["dollars"])
            with g[1]:
                st.markdown('<div class="dc-h">Accounts and the names on the payments</div>', unsafe_allow_html=True)
                ui.table(pd.DataFrame({"account": AC.account, "names": AC.names, "bank": AC.bank, "dollars": AC.amt, "payments": AC.n_txn,
                                       "first month": AC.first_month, "last month": AC.last_month}), money=["dollars"], height=420)
            st.caption("Account numbers are masked. One counterparty can hold several accounts, at several banks, under several names.")

    with tabs["Month by month"]:
        if TR.empty:
            st.info("No monthly record for this counterparty.")
        elif group:
            ui.show(ui.flow_bars(TR, "month", "amt_in", "amt_out", title="Money with PNC customers", lab_in="received", lab_out="paid"))
            ui.show(ui.line_chart(TR, "month", [("n_cust_in", "paying it", ui.C_IN), ("n_cust_out", "it pays", ui.C_OUT)], unit="count",
                                  title="PNC customers", height=260))
            st.caption("Summed over the counterparty groups; a PNC customer dealing with several of them is counted once.")
        else:
            panels = [(t, u, [(c, l) for c, l in ser if c in TR and TR[c].notna().any()], why) for t, u, ser, why in dc.TREND_PANELS]
            panels = [p for p in panels if p[2]]
            g = st.columns(2)
            for j, (title, unit, ser, why) in enumerate(panels):
                with g[j % 2]:
                    if unit == "flow":
                        ui.show(ui.flow_bars(TR, "month", "amt_in", "amt_out", title=title, height=250, lab_in="received", lab_out="paid"))
                    else:
                        ui.show(ui.line_chart(TR, "month", [(c, l, col) for (c, l), col in zip(ser, [ui.C_IN, ui.C_OUT])], unit=unit, title=title, height=250))
                    st.caption(why)
            if len(NW):
                with g[len(panels) % 2]:
                    ui.show(ui.line_chart(NW, "month", [("pr_obs_pct", "rank among outside counterparties", ui.BLUE)], unit="pct",
                                          title="Payment-network rank (PNC slice)", height=250))
                    st.caption("PageRank percentile in the payment network seen through PNC customers (3-month windows).")

    with tabs["Regular payments"]:
        if S.empty:
            st.info("No regular payment streams with PNC customers on record in the months read.")
        else:
            _state_chips(S)
            cn = ego.cust.set_index("mdm_id").customer_name if len(ego.cust) else pd.Series(dtype=object)
            en = ego.ent.set_index("ent_id").ent_name if len(ego.ent) else pd.Series(dtype=object)
            V = pd.DataFrame({"customer": S.cust.map(lambda i: cn.get(i) or i), "direction": np.where(S.dir == "out", "the customer pays it", "it pays the customer"),
                              "cadence": S.cadence, "state": S.state.replace({"casual": "no longer regular"}), "median payment": S.amt_med,
                              "last paid": S.last_dt, "next expected": S.next_dt, "12-month dollars": S.s12, "latest month on record": S.month})
            if group:
                V.insert(1, "counterparty", S.other.map(lambda i: en.get(i) or i))
            cl = S.cust.map(lambda i: cn.get(i) or i).astype(str)
            ol = S.other.map(lambda i: en.get(i) or i).astype(str) if group else pd.Series(str(name), index=S.index)
            _timeline(S, pd.Series(np.where(S.dir == "out", cl + " → " + ol, ol + " → " + cl), index=S.index), first, last)
            ui.table(ui.filter_box(V.sort_values("12-month dollars", ascending=False, na_position="last"), "cp_reg_q"),
                     money=["median payment", "12-month dollars"], height=480, row_class=("state", ROW_CLASS))
    if "In the workbook" in tabs:
        with tabs["In the workbook"]:
            ids = set().union(*[wb["M"].wb_of_ent.get(e, set()) for e in ents]) | (set(sel.wb_ids) if sel is not None else set())
            _wb_tab(wb, ids)
