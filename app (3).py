"""PKG attrition app · model 6.  Run:  streamlit run app.py   (ATTR6_MODE=demo for the bundled test data)"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import attr6_core as core

st.set_page_config(page_title="PKG attrition · early warning", layout="wide", initial_sidebar_state="collapsed")

INK, MUTED, GRID = "#182430", "#5B6573", "#E6E9EE"
BLUE, GREY, GREEN, RED, AMBER = "#2F6BB3", "#9AA3AE", "#2E8B57", "#C0392B", "#C77C1E"
FONT = "IBM Plex Sans, Segoe UI, system-ui, sans-serif"
PAGES = ["Alerts", "Portfolio", "How reliable", "Signals", "Client"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select { font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1560px; }
.a6-title { font-size: 1.8rem; font-weight: 600; color: #182430; letter-spacing: -0.015em; margin-bottom: 0; }
.a6-sub { color: #5B6573; margin: 0.1rem 0 0.6rem 0; font-size: 0.92rem; }
.a6-h { font-size: 1.05rem; font-weight: 600; color: #182430; margin: 0.8rem 0 0.2rem 0; }
.a6-note { color: #5B6573; font-size: 0.85rem; }
.a6-chip { display: inline-block; font-size: 0.8rem; color: #182430; background: #F1F3F6; border: 1px solid #E2E6EC;
           border-radius: 999px; padding: 2px 10px; margin: 0 6px 6px 0; }
.a6-chip.warn { color: #8A4814; background: #FFF4EA; border-color: #F5D3B5; }
.a6-chip.bad { color: #8f1d1d; background: #fdeaea; border-color: #f3c2c2; }
.a6-chip.ok { color: #14653a; background: #e5f5eb; border-color: #bfe3cc; }
[data-testid="stMetricValue"] { font-size: 1.4rem; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------- cached reads
@st.cache_data(ttl=3600, show_spinner=False)
def META():
    return core.meta()


@st.cache_data(ttl=3600, show_spinner=False)
def SMALL(name):
    return core.small(name)


@st.cache_data(ttl=3600, show_spinner=False)
def MONTHS():
    return core.scored_months()


@st.cache_data(ttl=3600, show_spinner=False)
def PVALUES(col, allowed):
    return core.portfolio_values(col, list(allowed))


@st.cache_data(ttl=900, show_spinner="Reading alerts…")
def ALERTS(ym, thr, mn, port, allowed, mode, k):
    return core.alerts(ym, thr, mn, dict(port), list(allowed), mode, k)


@st.cache_data(ttl=900, show_spinner="Counting alerts by month…")
def VOLUME(thr, mn, port, allowed, mode, k):
    return core.volume(thr, mn, dict(port), list(allowed), 12, mode, k)


@st.cache_data(ttl=900, show_spinner="Summing the portfolio…")
def PORTFOLIO(ym, thr, mn, col, allowed, mode, k):
    return core.portfolio_table(ym, thr, mn, col, list(allowed), mode, k)


@st.cache_data(ttl=900, show_spinner="Reading the client…")
def CLIENT(c):
    return core.client(c)


def fig_base(h=300):
    f = go.Figure()
    f.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), font=dict(family=FONT, color=INK, size=12),
                    plot_bgcolor="white", paper_bgcolor="white", legend=dict(orientation="h", y=1.12, x=0),
                    hoverlabel=dict(font_family=FONT), bargap=0.25)
    f.update_xaxes(showgrid=False, linecolor=GRID)
    f.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=GRID)
    return f


def chips(items):
    st.markdown("".join(f"<span class='a6-chip {k}'>{t}</span>" for t, k in items), unsafe_allow_html=True)


def selectable(df, key, height=520, column_config=None):
    """A table whose row opens the client page (falls back to a picker on older Streamlit)."""
    try:
        ev = st.dataframe(df, hide_index=True, use_container_width=True, height=height, key=key, on_select="rerun",
                          selection_mode="single-row", column_config=column_config)
        rows = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
        return rows[0] if rows else None
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, height=height, column_config=column_config)
        return None


def open_client(cust):
    st.session_state["client"] = str(cust)
    st.session_state["client_q"] = str(cust)
    st.session_state["sel_n"] = st.session_state.get("sel_n", 0) + 1      # new table key: the old row selection is dropped
    st.session_state["nav_to"] = "Client"
    st.rerun()


# ---------------------------------------------------------------------------------------------- start
try:
    M = META()
    months = MONTHS()
    LAB = core.Labels(SMALL("labels"))
except Exception as e:  # noqa: BLE001
    st.error(f"The app tables could not be read ({type(e).__name__}: {e}). Run pkg_attrition_v13_m6_app_export.ipynb, then "
             f"INVALIDATE METADATA on the {core.PFX}* tables in Impala.")
    st.stop()

PORT_COLS = tuple(M.get("portfolio_cols", []))
THRS = M.get("thresholds") or [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
MINS = M.get("min_normals") or [0, 250_000, 1_000_000, 10_000_000]
if "nav_to" in st.session_state:
    st.session_state["page"] = st.session_state.pop("nav_to")

h1, h2 = st.columns([3, 2])
h1.markdown("<div class='a6-title'>Deposit attrition · early warning</div>", unsafe_allow_html=True)
h1.markdown(f"<div class='a6-sub'>Clients whose money is still here but likely to leave within 6 months · scored through "
            f"{M.get('scored_through', '')} · {'test data' if core.MODE == 'demo' else 'Impala'}</div>", unsafe_allow_html=True)
with h2:
    page = st.radio("Page", PAGES, horizontal=True, key="page", label_visibility="collapsed")

# shared settings
with st.container(border=True):
    c1, c2, c3, c4, c5, c6 = st.columns([1.1, 1.3, 1.6, 1.2, 1.4, 2.2])
    ym = c1.selectbox("Month", months[::-1], index=0, key="ym")
    mode_lbl = c2.radio("Alert by", ["probability", "ranked list"], key="mode")
    mode = "threshold" if mode_lbl == "probability" else "ranked"
    if mode == "threshold":
        d_thr = M.get("default_threshold", THRS[len(THRS) // 2])
        thr = c3.select_slider("Alert at probability ≥", options=THRS,
                               value=d_thr if d_thr in THRS else THRS[len(THRS) // 2],
                               format_func=lambda v: f"{v:.0%}", key="thr")
        k = 1000
    else:
        k = c3.select_slider("Top of the list (p × normal^½)", options=[100, 250, 500, 1000, 2000], value=1000, key="k")
        thr = M.get("default_threshold", 0.2)
    d_mn = M.get("default_min_normal", 250_000)
    mn = c4.selectbox("Normal balance ≥", MINS, index=MINS.index(d_mn) if d_mn in MINS else 0, format_func=core.usd, key="mn")
    pcol = c5.selectbox("Portfolio", ["(all clients)"] + list(PORT_COLS), key="pcol",
                        format_func=lambda c: c.replace("_", " "))
    pvals = []
    if pcol != "(all clients)":
        pvals = c6.multiselect(f"{pcol.replace('_', ' ')} is", PVALUES(pcol, PORT_COLS), key="pvals")
    else:
        c6.markdown("<div class='a6-note' style='margin-top:1.9rem'>Pick a portfolio column (LOB, segment, RM, TMO …) "
                    "to narrow every page to one book.</div>", unsafe_allow_html=True)
    port = ((pcol, tuple(pvals)),) if pvals else ()

BT = SMALL("backtest")
bt_row = BT[(np.isclose(BT.threshold, thr)) & (BT.min_normal == mn)] if mode == "threshold" else BT.iloc[:0]


# ---------------------------------------------------------------------------------------------- pages
def page_alerts():
    A = ALERTS(ym, thr, mn, port, PORT_COLS, mode, k)
    if not len(A):
        st.info("No client is on alert with these settings.")
        return
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Clients on alert", f"{len(A):,}")
    m2.metric("New this month", f"{int(A.new_alert.sum()):,}")
    m3.metric("Early warnings", f"{int((A.stage == 'early warning').sum()):,}",
              help="Balance still ≥ 90% of normal. Below that the money is already leaving.")
    m4.metric("Money at stake (normal balance)", core.usd(A.bal_norm.sum()))
    if len(bt_row):
        r = bt_row.iloc[0]
        m5.metric("Right in the test months", core.pct(r.precision),
                  help=f"Share of alerts at this setting that left within 6 months, mean of the test months "
                       f"({M.get('test_months', '')}); range {core.pct(r.precision_min)}–{core.pct(r.precision_max)}.")
    stage = st.radio("Show", ["all", "early warnings", "money already leaving"], horizontal=True, key="stage_f")
    new_only = st.checkbox("New alerts only", key="new_only")
    D = A.copy()
    if stage != "all":
        D = D[D.stage == ("early warning" if stage == "early warnings" else "money already leaving")]
    if new_only:
        D = D[D.new_alert == 1]
    T = pd.DataFrame({
        "client": D.client_name.fillna("").where(D.client_name.notna(), D.cust_pwr_id),
        "power id": D.cust_pwr_id,
        "probability": D.p_alert,
        "normal balance": D.bal_norm,
        "balance vs normal": D.ratio,
        "stage": D.stage,
        "months on alert": D.months_on_alert,
        "why": [LAB.reasons(r) for r in D[["r1", "r2", "r3"]].to_dict("records")],
        "likely destination": D.likely_destination.fillna(""),
        **{c.replace("_", " "): D[c] for c in PORT_COLS if c in D},
    })
    st.markdown(f"<div class='a6-h'>{len(T):,} clients · click a row to open the client</div>", unsafe_allow_html=True)
    sty = T.style.format({"probability": "{:.0%}", "normal balance": "${:,.0f}", "balance vs normal": "{:.0%}",
                          "months on alert": "{:,.0f}"}, na_rep="—")
    i = selectable(sty, f"alerts_tbl_{st.session_state.get('sel_n', 0)}")
    if i is not None:
        open_client(D.iloc[i].cust_pwr_id)
    st.download_button("Download this list (CSV)", T.to_csv(index=False).encode(), f"attrition_alerts_{ym}.csv", "text/csv")
    st.markdown("<div class='a6-note'>Probability = chance the money leaves within 6 months (full exit, or balance below 5% of "
                "normal for 3 months). Likely destination is shown only where the client's own payments point to a bank.</div>",
                unsafe_allow_html=True)


def page_portfolio():
    V = VOLUME(thr, mn, port, PORT_COLS, mode, k)
    st.markdown("<div class='a6-h'>Alerts per month" + (f" · {pcol.replace('_', ' ')}: {', '.join(pvals)}" if pvals else "")
                + "</div>", unsafe_allow_html=True)
    if len(V):
        f = fig_base(320)
        f.add_bar(x=V.ym, y=V.new, name="new alerts", marker_color=BLUE,
                  hovertemplate="%{x}<br>new: %{y:,}<extra></extra>")
        f.add_bar(x=V.ym, y=V.continuing, name="still on alert from last month", marker_color=GREY,
                  hovertemplate="%{x}<br>continuing: %{y:,}<extra></extra>")
        f.update_layout(barmode="stack", yaxis_title="clients")
        st.plotly_chart(f, use_container_width=True)
        W = V[["ym", "alerts", "new", "continuing", "early warning", "money already leaving", "money_at_stake"]].rename(
            columns={"ym": "month", "money_at_stake": "money at stake"})
        W["money at stake"] = W["money at stake"].map(core.usd)
        st.dataframe(W.iloc[::-1], hide_index=True, use_container_width=True)
    if not PORT_COLS:
        st.info("No portfolio columns were found in the coverage table, so books cannot be compared.")
        return
    gcol = st.selectbox("Compare books by", list(PORT_COLS), key="gcol", format_func=lambda c: c.replace("_", " "))
    P = PORTFOLIO(ym, thr, mn, gcol, PORT_COLS, mode, k)
    P2 = P.rename(columns={"grp": gcol.replace("_", " "), "scored": "clients scored", "scored_above_min": "above the balance floor",
                           "early_warning": "early warnings", "alert_rate": "share on alert", "money_at_stake": "money at stake",
                           "book": "book (normal balance)"})
    P2["money at stake"] = P2["money at stake"].map(core.usd)
    P2["book (normal balance)"] = P2["book (normal balance)"].map(core.usd)
    P2["share on alert"] = P2["share on alert"].map(lambda v: core.pct(v, 1))
    st.markdown(f"<div class='a6-h'>{ym} by {gcol.replace('_', ' ')}</div>", unsafe_allow_html=True)
    st.dataframe(P2, hide_index=True, use_container_width=True, height=min(600, 38 + 35 * len(P2)))


def page_reliable():
    st.markdown(f"<div class='a6-sub'>Measured on the 10 test months the model never trained on ({M.get('test_months', '')}). "
                f"An exit counts as caught when the client was on alert in any of the 6 months before the money left.</div>",
                unsafe_allow_html=True)
    b = BT[BT.min_normal == mn].sort_values("threshold")
    if not len(b):
        st.info("No backtest for this balance floor.")
        return
    f = fig_base(330)
    f.add_scatter(x=b.threshold, y=b.precision, name="alerts that were right (precision)", mode="lines+markers",
                  line=dict(color=BLUE, width=2), marker=dict(size=8), hovertemplate="≥ %{x:.0%}: %{y:.1%}<extra></extra>")
    f.add_scatter(x=b.threshold, y=b.caught_dollar_share, name="departing dollars caught", mode="lines+markers",
                  line=dict(color=AMBER, width=2), marker=dict(size=8), hovertemplate="≥ %{x:.0%}: %{y:.1%}<extra></extra>")
    f.add_scatter(x=b.threshold, y=b.caught_share, name="departing clients caught", mode="lines+markers",
                  line=dict(color=GREY, width=2), marker=dict(size=8), hovertemplate="≥ %{x:.0%}: %{y:.1%}<extra></extra>")
    if mode == "threshold":
        f.add_vline(x=thr, line=dict(color=INK, dash="dot", width=1))
    f.update_xaxes(title="alert when probability ≥", tickformat=".0%")
    f.update_yaxes(tickformat=".0%", range=[0, 1.02])
    st.plotly_chart(f, use_container_width=True)
    T = b[["threshold", "alerts_per_month", "new_per_month", "precision", "caught_share", "caught_dollar_share", "median_lead",
           "caught_3plus_share", "balance_left_at_first_alert", "early_stage_share"]].copy()
    T.columns = ["probability ≥", "alerts a month", "new a month", "right (precision)", "clients caught", "dollars caught",
                 "median months ahead", "caught 3+ months ahead", "balance left at first alert", "first alert was an early warning"]
    for c in ["probability ≥", "right (precision)", "clients caught", "dollars caught", "caught 3+ months ahead",
              "balance left at first alert", "first alert was an early warning"]:
        T[c] = T[c].map(lambda v: core.pct(v, 0 if c == "probability ≥" else 1))
    for c in ["alerts a month", "new a month"]:
        T[c] = T[c].map(lambda v: f"{v:,.0f}")
    st.dataframe(T, hide_index=True, use_container_width=True)
    if mode != "threshold":
        return
    L = SMALL("leadbands")
    L = L[(np.isclose(L.threshold, thr)) & (L.min_normal == mn)]
    S = SMALL("stages")
    S = S[(np.isclose(S.threshold, thr)) & (S.min_normal == mn)]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"<div class='a6-h'>Caught exits by lead time · probability ≥ {thr:.0%}</div>", unsafe_allow_html=True)
        if len(L):
            order = ["1 month", "2 months", "3 months", "4–6 months"]
            L = L.set_index("lead_band").reindex([o for o in order if o in set(L.lead_band)]).reset_index()
            L2 = pd.DataFrame({"first alert": L.lead_band + " before", "exits": L.exits.map(lambda v: f"{v:,.0f}"),
                               "share of caught": L.share_of_caught.map(lambda v: core.pct(v, 1)),
                               "dollars": L.dollars.map(core.usd),
                               "balance left (median)": L.balance_left_median.map(lambda v: core.pct(v, 0)),
                               "early warning": L.early_stage_share.map(lambda v: core.pct(v, 0))})
            st.dataframe(L2, hide_index=True, use_container_width=True)
    with c2:
        st.markdown("<div class='a6-h'>Early warnings vs money already leaving</div>", unsafe_allow_html=True)
        if len(S):
            S2 = pd.DataFrame({"stage": S.stage, "alerts a month": S.alerts_per_month.map(lambda v: f"{v:,.0f}"),
                               "right (precision)": S.precision.map(lambda v: core.pct(v, 1)),
                               "departing dollars a month": S.dollars_per_month.map(core.usd)})
            st.dataframe(S2, hide_index=True, use_container_width=True)
    st.markdown(f"<div class='a6-note'>The alert probability is model 6's score recalibrated once on the test months "
                f"({M.get('calibration', '')}); it keeps the model's ranking. Treat these figures as calibrated rather than a "
                f"fresh out-of-time test.</div>", unsafe_allow_html=True)


def page_signals():
    G = SMALL("signals")
    if len(G):
        G = G.copy()
        G["group"] = G.feature.map(LAB.group)
        G["kind"] = [LAB.kind.get(f, k_) for f, k_ in zip(G.feature, G.kind)]
        on = G[G.onset_month.notna()].copy() if "onset_month" in G else G.iloc[:0]
        st.markdown("<div class='a6-h'>Which signals move first (leavers vs stayers of the same size, months before the money left)"
                    "</div>", unsafe_allow_html=True)
        if len(on):
            on = on.sort_values("onset_month")
            f = fig_base(40 + 26 * len(on))
            late = [str(kd).startswith("late") or LAB.kind.get(ft) == "money already moving" for kd, ft in zip(on.kind, on.feature)]
            f.add_bar(y=on.label, x=-on.onset_month, orientation="h", marker_color=[RED if x else BLUE for x in late],
                      hovertemplate="%{y}<br>fires %{x} months before<extra></extra>")
            f.update_yaxes(autorange="reversed", tickfont=dict(size=11))
            f.update_xaxes(title="months before the money left when the signal first separates leavers from stayers")
            st.plotly_chart(f, use_container_width=True)
            st.markdown("<div class='a6-note'>Blue = early signal · red = the money is already moving (balance falling, "
                        "deposit FTP value falling, intra-month drawdown).</div>", unsafe_allow_html=True)
            gs = (on.assign(n=1).groupby("group").agg(first=("onset_month", "min"), signals=("n", "sum"))
                  .reset_index().sort_values("first"))
            gs["first signal"] = (-gs["first"]).map(lambda v: f"{v:.0f} month{'' if v == 1 else 's'} before")
            st.markdown("<div class='a6-h'>By signal group</div>", unsafe_allow_html=True)
            st.dataframe(gs[["group", "first signal", "signals"]], hide_index=True, use_container_width=True)
        T = G[["label", "group", "kind", "leavers", "onset_month", "lift_6m", "lift_3m", "lift_1m", "coverage"]].copy()
        T.columns = ["signal", "group", "kind", "leavers' value", "first month it separates", "lift 6 months before",
                     "lift 3 months before", "lift 1 month before", "coverage"]
        fm = {c: "{:.2f}" for c in T.columns if c.startswith("lift")}
        fm.update({"coverage": "{:.0%}", "first month it separates": "{:.0f}"})
        st.dataframe(T.style.format(fm, na_rep="—"), hide_index=True, use_container_width=True)
    MV = SMALL("modelview")
    if len(MV):
        st.markdown("<div class='a6-h'>What drives the score as the exit nears (leavers' contribution minus stayers')</div>",
                    unsafe_allow_html=True)
        top = MV.groupby("feature").contribution.apply(lambda s: s.abs().max()).sort_values(ascending=False).head(6).index
        f = fig_base(340)
        pal = [BLUE, AMBER, GREEN, RED, "#6C5B7B", GREY]
        for i, ft in enumerate(top):
            d = MV[MV.feature == ft].sort_values("month_before")
            f.add_scatter(x=d.month_before, y=d.contribution, mode="lines", name=ft[:60], line=dict(color=pal[i % 6], width=2))
        f.update_xaxes(title="months before the money left")
        f.update_yaxes(title="log-odds gap")
        st.plotly_chart(f, use_container_width=True)
    E = SMALL("examples")
    if len(E):
        st.markdown("<div class='a6-h'>Examples from the model report</div>", unsafe_allow_html=True)
        for r in E.itertuples():
            if st.button(f"{r.example}. {r.kind} · {r.cust_pwr_id}", key=f"ex{r.example}"):
                open_client(r.cust_pwr_id)


def page_client():
    c1, c2 = st.columns([2, 3])
    txt = c1.text_input("Power id or name", key="client_q")
    if not txt:
        st.info("Type a power id or part of a client name, or open a client from the Alerts page.")
        return
    found = core.find_clients(txt)
    if not len(found):
        st.warning("No client found.")
        return
    if len(found) > 1:
        cid = c2.selectbox("Client", found.cust_pwr_id, format_func=lambda c: f"{found.set_index('cust_pwr_id').client_name.get(c) or ''} · {c}")
    else:
        cid = found.cust_pwr_id.iloc[0]
    info, s, h = CLIENT(cid)
    h = h[h.ym <= str(M.get("scored_through", "9999-99"))]          # drop a partial month after the last scored one
    name = info.get("client_name") or cid
    st.markdown(f"<div class='a6-title' style='font-size:1.4rem'>{name}</div>", unsafe_allow_html=True)
    last = s[s.ym == ym]
    lastrow = last.iloc[0] if len(last) else (s.iloc[-1] if len(s) else None)
    ch = [(f"power id {cid}", "")] + [(f"{c.replace('_', ' ')}: {info.get(c)}", "") for c in PORT_COLS if info.get(c)]
    if lastrow is not None:
        on = lastrow.p_alert >= thr if mode == "threshold" else lastrow.queue_rank <= k
        ch += [(f"{lastrow.ym}: probability {lastrow.p_alert:.0%}", "bad" if on else "ok"),
               (lastrow.stage, "warn" if lastrow.stage != "early warning" else "")]
        if isinstance(lastrow.exit_ym, str) and lastrow.exit_ym:
            ch.append((f"money left {lastrow.exit_ym} ({lastrow.exit_type})", "bad"))
    if info.get("likely_destination"):
        ch.append((f"likely destination: {info['likely_destination']}", "warn"))
    if info.get("own_name_accounts_at"):
        ch.append((f"own-name accounts at: {info['own_name_accounts_at']}", ""))
    chips(ch)
    if lastrow is not None:
        st.markdown(f"<div class='a6-h'>Why ({lastrow.ym})</div>", unsafe_allow_html=True)
        rs = [lastrow.get(f"r{i}") for i in (1, 2, 3)]
        st.dataframe(pd.DataFrame({"reason": [LAB(r) for r in rs if isinstance(r, str)],
                                   "group": [LAB.group(r) for r in rs if isinstance(r, str)],
                                   "kind": [LAB.kind.get(r, "") for r in rs if isinstance(r, str)]}),
                     hide_index=True, use_container_width=True)
    a, b = st.columns(2)
    with a:
        st.markdown("<div class='a6-h'>Deposit balance and its normal level</div>", unsafe_allow_html=True)
        f = fig_base(300)
        if len(h):
            f.add_bar(x=h.ym, y=h.balance, name="average balance", marker_color=BLUE,
                      hovertemplate="%{x}<br>$%{y:,.0f}<extra></extra>")
        if len(s):
            f.add_scatter(x=s.ym, y=s.bal_norm, name="normal balance", mode="lines", line=dict(color=INK, width=2, dash="dot"),
                          hovertemplate="%{x}<br>normal $%{y:,.0f}<extra></extra>")
        f.update_yaxes(tickprefix="$", tickformat="~s")
        st.plotly_chart(f, use_container_width=True)
    with b:
        st.markdown("<div class='a6-h'>Probability of leaving within 6 months</div>", unsafe_allow_html=True)
        f = fig_base(300)
        if len(s):
            f.add_scatter(x=s.ym, y=s.p_alert, mode="lines+markers", name="probability", line=dict(color=RED, width=2),
                          marker=dict(size=8), hovertemplate="%{x}<br>%{y:.1%}<extra></extra>")
            if mode == "threshold":
                f.add_hline(y=thr, line=dict(color=MUTED, dash="dot", width=1), annotation_text=f"alert ≥ {thr:.0%}",
                            annotation_font_color=MUTED)
        f.update_yaxes(tickformat=".0%", rangemode="tozero")
        st.plotly_chart(f, use_container_width=True)
    a, b = st.columns(2)
    with a:
        if len(h) and {"pay_in", "pay_out"} <= set(h.columns):
            st.markdown("<div class='a6-h'>Payments in and out</div>", unsafe_allow_html=True)
            f = fig_base(280)
            f.add_bar(x=h.ym, y=h.pay_in, name="in", marker_color=GREEN, hovertemplate="%{x}<br>in $%{y:,.0f}<extra></extra>")
            f.add_bar(x=h.ym, y=-h.pay_out, name="out", marker_color=RED,
                      customdata=h.pay_out, hovertemplate="%{x}<br>out $%{customdata:,.0f}<extra></extra>")
            f.update_layout(barmode="relative")
            f.update_yaxes(tickprefix="$", tickformat="~s")
            st.plotly_chart(f, use_container_width=True)
    with b:
        tm = [c for c in ("tm_pxv", "tm_analyzed") if c in h.columns]
        if len(h) and tm:
            st.markdown("<div class='a6-h'>Treasury Management revenue and charges</div>", unsafe_allow_html=True)
            f = fig_base(280)
            nm = {"tm_pxv": "TM product revenue (price × volume)", "tm_analyzed": "analyzed charges"}
            for i, c in enumerate(tm):
                f.add_scatter(x=h.ym, y=h[c], mode="lines", name=nm[c], line=dict(color=[BLUE, AMBER][i], width=2),
                              hovertemplate="%{x}<br>$%{y:,.0f}<extra></extra>")
            f.update_yaxes(tickprefix="$", tickformat="~s", rangemode="tozero")
            st.plotly_chart(f, use_container_width=True)
    if len(h):
        with st.expander("Month by month"):
            H = h.drop(columns=["cust_pwr_id"]).merge(
                s[["ym", "p_alert", "bal_norm", "stage", "r1"]].assign(r1=lambda d: d.r1.map(LAB)), on="ym", how="left")
            st.dataframe(H.iloc[::-1], hide_index=True, use_container_width=True)
    with st.expander("Record what happened"):
        with st.form("fb"):
            out = st.selectbox("Outcome", ["called — staying", "called — leaving", "called — moving part of the money",
                                           "not called", "already known", "data looks wrong"])
            note = st.text_area("Note")
            if st.form_submit_button("Save"):
                core.log_feedback({"user": os.getenv("USER", ""), "cust_pwr_id": cid, "month": ym, "outcome": out, "note": note})
                st.success("Saved.")


{"Alerts": page_alerts, "Portfolio": page_portfolio, "How reliable": page_reliable, "Signals": page_signals,
 "Client": page_client}[page]()
