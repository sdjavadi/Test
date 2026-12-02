"""PKG suspicious activity: payment patterns worth a review (pass-through, funnel, split payments, sudden spike, round-trip),
the payment network around any client, and one page per client.

    streamlit run app.py              (FRAUD_MODE=demo runs on the bundled synthetic tables)

Restricted to Compliance / AML and leadership (tipping-off risk): set FRAUD_ACCESS. All data logic is in fraud_core.py."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fraud_core as C
from fraud_core import display_name, first_txt, is_txt, md2html, money

st.set_page_config(page_title="PKG suspicious activity", page_icon="🛡️", layout="wide")

# ======================================================================================= look and feel
NAVY, BLUE, TEAL, ORANGE, RED, GREY, VIOLET, LIGHT = ("#0b2545", "#1d4e89", "#12a39a", "#f28c28", "#d1495b", "#8d99ae",
                                                     "#6a4c93", "#f3f6fa")
TIER_COLOR = {"High": "red", "Elevated": "orange", "Watch": "gray"}
TYPE_COLOR = {"PNC client": BLUE, "other bank": "#9aa5b4", "own account": ORANGE, "own entity": ORANGE}
ROLE_COLOR = {"pays in": TEAL, "receives": ORANGE, "both ways": VIOLET}
FONT = "'IBM Plex Sans', 'Source Sans Pro', -apple-system, 'Segoe UI', sans-serif"
st.html(f"""<style>
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1500px; }}
h1 {{ font-weight: 700; color: {NAVY}; letter-spacing: -.01em; }}
.pg-sub {{ color: #5b6876; font-size: .95rem; margin: -.4rem 0 .6rem 0; }}
.card-name {{ font-size: 1.05rem; font-weight: 700; color: {NAVY}; line-height: 1.2; }}
.card-sub {{ color: #6b7785; font-size: .8rem; margin-bottom: .25rem; }}
.why li {{ margin: .1rem 0; font-size: .88rem; }}
.alt {{ color: #5b6876; font-size: .8rem; border-top: 1px dashed #d5dbe3; padding-top: .35rem; margin-top: .35rem; }}
.comp {{ background: #fff6e8; border-left: 4px solid {ORANGE}; border-radius: 6px; padding: .5rem .8rem; margin: .2rem 0 .7rem 0;
         font-size: .86rem; color: #5a4220; }}
.ev {{ font-size: .88rem; margin: .1rem 0 .1rem 0; }}
.muted {{ color: #6b7785; font-size: .82rem; }}
div[data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
</style>""")


def base_fig(fig, h=320, title=None):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=40, r=20, t=40 if title else 10, b=30), title=title,
                      legend=dict(orientation="h", y=-0.2), font=dict(size=12, family=FONT))
    return fig


def spark_in_out(h, key):
    """Tiny chart of money in (teal) and out (orange) per month."""
    fig = go.Figure()
    fig.add_bar(x=h.month, y=h.amt_all_in / 1e6, marker_color="rgba(18,163,154,.75)", hovertemplate="%{x} in: $%{y:,.2f}m<extra></extra>")
    fig.add_bar(x=h.month, y=-h.amt_all_out / 1e6, marker_color="rgba(242,140,40,.75)", customdata=h.amt_all_out / 1e6,
                hovertemplate="%{x} out: $%{customdata:,.2f}m<extra></extra>")
    fig.update_layout(height=90, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False), yaxis=dict(visible=False),
                      showlegend=False, template="plotly_white", barmode="relative", bargap=.15)
    st.plotly_chart(fig, config={"displayModeBar": False}, key=key)


def compliance_note(short=False):
    txt = ("Patterns worth a review — <b>not evidence of wrongdoing</b>. Do not discuss with the client; route concerns to "
           "Compliance / AML.") if short else (
        "<b>For internal review only.</b> These are payment patterns that resemble known money-laundering typologies; most have an "
        "ordinary business explanation. A pattern is <b>not evidence of wrongdoing</b> and is not a suspicious-activity "
        "determination. <b>Do not discuss it with the client.</b> Concerns go to Compliance / AML through the usual referral route.")
    st.markdown(f"<div class='comp'>⚠️ {txt}</div>", unsafe_allow_html=True)


def page_header(title, sub, icon):
    c1, c2 = st.columns([5, 1.25], vertical_alignment="bottom")
    c1.title(f"{icon} {title}")
    c1.markdown(f"<div class='pg-sub'>{sub}</div>", unsafe_allow_html=True)
    u = current_user()
    c2.caption((f"Signed in as **{u['user']}**" if u["user"] else "Local run (not through Posit Connect)")
               + f"  \nData: {'synthetic demo' if C.MODE == 'demo' else 'Impala · ' + C.DB}")


# ======================================================================================= who is looking
def current_user():
    """Posit Connect passes the signed-in user and groups in the RStudio-Connect-Credentials header."""
    try:
        raw = st.context.headers.get("Rstudio-Connect-Credentials") or st.context.headers.get("RStudio-Connect-Credentials")
        if raw:
            d = json.loads(raw)
            return dict(user=d.get("user") or "", groups=list(d.get("groups") or []))
    except Exception:
        pass
    return dict(user="", groups=[])


def allowed():
    u = current_user()
    return not C.ACCESS or bool({u["user"], *u["groups"]} & set(C.ACCESS))


# ======================================================================================= cached reads
@st.cache_data(ttl=6 * 3600, show_spinner="Reading suspicious-activity signals…")
def signals():
    return C.signals()


def status():
    try:
        signals(); return True, None
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def latest(any_month=False):
    S, months = signals()
    return C.latest(S, months, any_month)


def flag_map():
    try:
        return C.flag_map(*signals())
    except Exception:
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def history(mdm_ids):
    return C.history(list(mdm_ids))


@st.cache_data(ttl=3600, show_spinner=False)
def evidence(mdm_ids):
    return C.evidence(list(mdm_ids))


@st.cache_data(ttl=3600, show_spinner=False)
def metrics_history(mdm_ids, start):
    return C.metrics_history(list(mdm_ids), start)


@st.cache_data(ttl=3600, show_spinner=False)
def latest_month():
    return C.latest_month()


@st.cache_data(ttl=3600, show_spinner="Reading payments…")
def counterparties(mdm_ids, end_month, n_months):
    inn, out = C.counterparty_flows(list(mdm_ids), end_month, n_months)
    return C.counterparties(inn, out, mdm_ids)


@st.cache_data(ttl=3600, show_spinner=False)
def internal_ties(mdm_ids, end_month, n_months):
    return C.internal_ties(list(mdm_ids), end_month, n_months)


@st.cache_data(ttl=3600, show_spinner=False)
def lookup(key):
    return C.lookup(key)


def flags():
    """Customer key → short marks ("High · Pass-through") for the network views."""
    f = {}
    for k, (tier, _, prim) in flag_map().items(): f.setdefault(k, []).append(f"{tier} · {C.tname(prim)}")
    return f


# ======================================================================================= navigation between pages
PAGES = {}


def open_customer(key, entity=None):
    """Go to the client page for `key`."""
    st.session_state["nav_cust"] = key
    st.session_state["nav_entity"] = entity
    st.switch_page(PAGES["customer"], query_params={"c": key})


def resolve(key):
    """Name, ids and industry for one customer key, from the signals when it is flagged, else from the customer table."""
    cache = st.session_state.setdefault("_resolved", {})
    if key in cache: return cache[key]
    info = dict(key=key, name=None, pwr=None, mdm_ids=[], naics_desc=None, rltn_pwr_id=None)
    try:
        S, _ = signals(); r = S[S.key == key]
    except Exception:
        r = pd.DataFrame(columns=["mdm_id", "customer_name", "customer_pwr_id", "naics_desc"])
    if len(r):
        info["name"] = next((x for x in r.customer_name if is_txt(x)), None)
        info["mdm_ids"] += list(r.mdm_id.unique())
        info["pwr"] = next((C.norm_pwr(x) for x in r.get("customer_pwr_id", []) if C.norm_pwr(x)), None)
        info["naics_desc"] = next((x for x in r.naics_desc if is_txt(x)), None)
    if not info["mdm_ids"] or not info["name"]:
        try:
            lk = lookup(key)
        except Exception:
            lk = None
        if lk:
            info["name"] = info["name"] or lk.get("name")
            info["mdm_ids"] += lk.get("mdm_ids") or []
            info["pwr"] = info["pwr"] or C.norm_pwr(lk.get("pwr"))
            info["naics_desc"] = info["naics_desc"] or lk.get("naics_desc")
            info["rltn_pwr_id"] = lk.get("master_pwr_id")
    if key.startswith("M:") and key[2:] not in info["mdm_ids"]: info["mdm_ids"].append(key[2:])
    info["mdm_ids"] = sorted(set(info["mdm_ids"]))
    cache[key] = info
    return info


def search(text):
    """Search any client (name contains / exact id) → list of (key, label)."""
    try:
        d = C.search_customers(text)
    except Exception as e:
        st.warning(f"Search is unavailable ({type(e).__name__})."); return []
    out = {}
    for r in d.itertuples():
        k = C.cust_key(getattr(r, "customer_pwr_id", None), r.mdm_id)
        if k and k not in out:
            out[k] = f"{r.customer_name or 'Unnamed'} · {getattr(r, 'naics_desc', '') or ''} · ref {k}"
    return list(out.items())


def flagged_options():
    """Flagged clients, best first, as picker options."""
    try:
        return {r.key: f"{first_txt(r.customer_name, default='Entity ' + r.mdm_id)} · {r.tier} · {C.tname(r.primary)}"
                for r in latest().drop_duplicates("key").head(60).itertuples()}
    except Exception:
        return {}


def client_picker(pfx, base_opts, incoming=None, default=None):
    """Client dropdown plus a search box. An incoming key (from a card or the network) or a new search moves the selection;
    otherwise the last chosen client stays. Returns the chosen key, or None when there is nothing to pick."""
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    q = c2.text_input("Find any client (name or id)", key=f"{pfx}_q", placeholder="e.g. Summit, 100045")
    found = dict(search(q)[:20]) if q else {}
    if q and not found: c2.caption("No client found.")
    extra = st.session_state.setdefault(f"{pfx}_extra", {})
    extra.update(found)
    cur = st.session_state.get(f"{pfx}_cur") or default
    moved = False
    if incoming:
        cur, moved = incoming, True
    elif q and found and q != st.session_state.get(f"{pfx}_qlast"):
        cur, moved = next(iter(found)), True                     # a new search: show its best match
    st.session_state[f"{pfx}_qlast"] = q
    opts = {**found, **{k: v for k, v in extra.items() if k not in found}, **{k: v for k, v in base_opts.items() if k not in found and k not in extra}}
    if cur and cur not in opts:
        opts = {cur: f"{display_name(resolve(cur).get('name'), cur)} · ref {cur}", **opts}
    if not opts: return None
    if cur not in opts: cur = next(iter(opts))
    if moved: st.session_state[f"{pfx}_n"] = st.session_state.get(f"{pfx}_n", 0) + 1
    sel = c1.selectbox("Client", list(opts), index=list(opts).index(cur), format_func=lambda k: opts.get(k, k),
                       key=f"{pfx}_sel_{st.session_state.get(f'{pfx}_n', 0)}")
    st.session_state[f"{pfx}_cur"] = sel
    return sel


# ======================================================================================= page 1: signal cards
SORTS = {"Score": "score", "$ involved": "usd_involved", "Months flagged": "months_flagged"}


def typ_badges(r):
    ks = sorted(C.listed(r), key=lambda k: -float(getattr(r, f"score_{k}", 0) or 0))
    with st.container(horizontal=True, gap="small"):
        st.badge(f"{r.tier}", color=TIER_COLOR.get(r.tier, "gray"), icon=":material/flag:")
        for k in ks[:2]:
            st.badge(f"{C.ticon(k)} {C.tname(k)}", color=C.TYPES[k]["color"])
        if len(ks) > 2: st.badge(f"+{len(ks) - 2} more", color="gray")
        st.badge("New" if r.new else f"{r.months_flagged} of 3 months", color="blue")


def cards_page():
    page_header("Suspicious activity review", "Payment patterns that resemble known money-laundering typologies, found in the "
                "monthly payment metrics — for Compliance / AML review.", "🛡️")
    compliance_note()
    good, err = status()
    if not good:
        st.info(f"No suspicious-activity data yet ({err}). Run the fraud signals notebook, then `INVALIDATE METADATA` on its "
                "three tables.", icon="🛠️")
        return
    S, months = signals(); LATEST = months[-1]
    with st.container(border=True):
        f1, f3 = st.columns([5.2, 1.6], vertical_alignment="bottom")
        when = f3.segmented_control("Flagged", ["This month", "Any of last 3"], default="This month", key="fr_when", required=True,
                                    persist_state="session")
        L = latest(any_month=(when == "Any of last 3"))
        cnt = {k: int(L.typologies.str.contains(k).sum()) for k in C.ORDER}
        typ = f1.pills("Pattern", C.ORDER, selection_mode="multi", format_func=lambda k: f"{C.ticon(k)} {C.tname(k)} · {cnt[k]}",
                       key="fr_typ", persist_state="session")
        f2, g1, g2, g3, g4 = st.columns([2.2, 1.1, 1.6, 2.4, 1.4], vertical_alignment="bottom")
        tier = f2.segmented_control("Tier", C.TIERS, selection_mode="multi", default=["High", "Elevated"], key="fr_tier",
                                    persist_state="session")
        only_new = g1.toggle("New only", key="fr_new", persist_state="session")
        min_usd = g2.selectbox("Minimum $ involved", [0, 1e5, 1e6, 1e7], format_func=lambda v: money(v, 0) if v else "any", key="fr_min",
                               persist_state="session")
        q = g3.text_input("Search name or id", key="fr_q", persist_state="session")
        sort = g4.selectbox("Sort by", list(SORTS), key="fr_sort", persist_state="session")
    view = L
    if typ: view = view[view.typologies.map(lambda s: any(k in s.split(",") for k in typ))]
    if tier: view = view[view.tier.isin(tier)]
    if only_new: view = view[view.new]
    if min_usd: view = view[view.usd_involved >= min_usd]
    if q: view = view[view.customer_name.fillna("").str.contains(q, case=False, regex=False) | view.key.fillna("").str.contains(q, regex=False)
                      | view.mdm_id.str.contains(q, regex=False)]
    view = view.sort_values([SORTS[sort], "score"], ascending=False)

    k = st.columns(5)
    k[0].metric("Entities flagged", f"{len(L):,}", help="Payment entities matching at least one pattern "
                f"({'in ' + LATEST if when == 'This month' else 'in any of the last 3 months'})")
    k[1].metric("High tier", f"{int((L.tier == 'High').sum()):,}", help="Top 50 per pattern each month, scoring ≥ 70")
    k[2].metric("Money involved", money(L.usd_involved.sum()), help="Dollars in the matched pattern over 3 months (largest pattern per entity)")
    k[3].metric("New this month", f"{int(L.new.sum()):,}", help="Flagged for the first time in the latest month")
    k[4].metric("More than one pattern", f"{int((L.n_typ > 1).sum()):,}")
    with st.expander("How the patterns are found and scored", expanded=False):
        st.markdown(
            "Each pattern has a **rule** (all conditions must hold over a 3-month window) and a **score** of 0–100 that ranks how "
            "extreme the client is against **similar clients** (same industry where large enough, and the same size band). "
            "Ordinary explanations are built in: processor-like clients and industries where pass-through is normal (payroll, "
            "escrow, title, brokers) are discounted; transfers to the client's own accounts elsewhere are left out. "
            "Tiers follow review capacity: within each pattern and month, **High** = the top 50 scoring ≥ 70, **Elevated** = the next 150 "
            "scoring ≥ 50, **Watch** = the rest. A client matching several patterns takes its best tier and gets +5 per extra pattern. "
            "Left out of screening: individuals, PNC's own entities, banks, payment processors, payroll companies, GSEs and government.")
        st.dataframe(pd.DataFrame([dict(pattern=f"{C.ticon(k)} {C.tname(k)}", what=v["what"], why=v["why"],
                                         **{"could also be": "; ".join(v["innocent"])}) for k, v in C.TYPES.items()]),
                     hide_index=True, width="stretch")
        fig = go.Figure()
        for t_, col in (("High", RED), ("Elevated", ORANGE), ("Watch", GREY)):
            fig.add_bar(y=[C.tname(k) for k in C.ORDER], x=[int((L.typologies.str.contains(k) & (L.tier == t_)).sum()) for k in C.ORDER],
                        name=t_, orientation="h", marker_color=col)
        fig.update_layout(barmode="stack"); fig.update_yaxes(autorange="reversed")
        st.plotly_chart(base_fig(fig, 240, "Flagged entities by pattern and tier"), key="fr_overview")
    per = 12; pages = max(1, int(np.ceil(len(view) / per)))
    p1, p2 = st.columns([6, 1], vertical_alignment="center")
    p1.caption(f"Signals for {months[0]} – {LATEST} · {len(view):,} cards match the filters" + (f" · {per} per page" if pages > 1 else ""))
    page = p2.number_input("Page", 1, pages, 1, key="fr_page", label_visibility="collapsed") if pages > 1 else 1
    chunk = view.iloc[(page - 1) * per: page * per]
    H = history(tuple(chunk.mdm_id)) if len(chunk) else pd.DataFrame()
    cols = st.columns(3)
    for i, r in enumerate(chunk.itertuples()):
        prim = r.primary if r.primary in C.TYPES else (C.listed(r) or [None])[0]
        with cols[i % 3].container(border=True):
            st.markdown(f"<div class='card-name'>{display_name(r.customer_name, r.key)}</div>"
                        f"<div class='card-sub'>{first_txt(r.naics_desc, default='industry unknown')} · ref {r.key}"
                        f"{' · entity ' + r.mdm_id if str(r.key).removeprefix('M:') != r.mdm_id else ''}</div>", unsafe_allow_html=True)
            typ_badges(r)
            c1, c2, c3 = st.columns(3)
            c1.metric("Score", f"{r.score:.0f}")
            c2.metric("$ involved", money(r.usd_involved, 1), help="Over the 3-month window")
            lbl, val = C.key_stat(prim, r); c3.metric(lbl, val)
            h = H[H.mdm_id == r.mdm_id].tail(12) if len(H) else H
            if len(h): spark_in_out(h, f"fr_sp_{r.mdm_id}")
            ev = C.evidence_lines(prim, r)[:2]
            for k2 in [k for k in C.listed(r) if k != prim][:1]: ev += C.evidence_lines(k2, r)[:1]
            st.markdown("<ul class='why'>" + "".join(f"<li>{md2html(x)}</li>" for x in ev) + "</ul>", unsafe_allow_html=True)
            g = C.guards(r)
            alt = ("<b>Already considered:</b> " + g[0]) if g else ("<b>Could also be:</b> " + "; ".join(C.TYPES[prim]["innocent"][:2]) if prim else "")
            st.markdown(f"<div class='alt'>{alt}</div>", unsafe_allow_html=True)
            if st.button("Review the case →", key=f"fr_go_{r.mdm_id}", type="primary", width="stretch"):
                open_customer(r.key, entity=r.mdm_id)
    if not len(view):
        st.info("No entity matches these filters.")


# ======================================================================================= payment network (page 2 and a client tab)
def sankey(a, center, top, fl):
    P = a[a.amt_in > 0].nlargest(top, "amt_in"); Q = a[a.amt_out > 0].nlargest(top, "amt_out")
    rest_in, rest_out = a.amt_in.sum() - P.amt_in.sum(), a.amt_out.sum() - Q.amt_out.sum()
    labels, colors, src, dst, val, lcol = [], [], [], [], [], []

    def node(lbl, col):
        labels.append(lbl); colors.append(col); return len(labels) - 1
    c = node(center, NAVY)
    for r in P.itertuples():
        i = node(r.label[:34], RED if r.key in fl else TYPE_COLOR[r.type]); src.append(i); dst.append(c); val.append(r.amt_in)
        lcol.append("rgba(18,163,154,.35)")
    if rest_in > 0:
        i = node(f"{int((a.amt_in > 0).sum()) - len(P):,} other payers", "#c4ccd6"); src.append(i); dst.append(c); val.append(rest_in)
        lcol.append("rgba(18,163,154,.2)")
    for r in Q.itertuples():
        i = node(r.label[:34], RED if r.key in fl else TYPE_COLOR[r.type]); src.append(c); dst.append(i); val.append(r.amt_out)
        lcol.append("rgba(242,140,40,.4)" if r.type != "own account" else "rgba(242,140,40,.75)")
    if rest_out > 0:
        i = node(f"{int((a.amt_out > 0).sum()) - len(Q):,} other payees", "#c4ccd6"); src.append(c); dst.append(i); val.append(rest_out)
        lcol.append("rgba(242,140,40,.2)")
    fig = go.Figure(go.Sankey(arrangement="snap", node=dict(label=labels, color=colors, pad=10, thickness=14, line=dict(width=0)),
                              link=dict(source=src, target=dst, value=val, color=lcol,
                                        hovertemplate="%{source.label} → %{target.label}: $%{value:,.0f}<extra></extra>")))
    return base_fig(fig, max(380, 24 * max(len(P), len(Q)) + 120))


def netmap(a, center, top, fl, ties):
    """Payers on the left, payees on the right, two-way counterparties above and below; PNC clients clickable."""
    A = a.head(top).copy()
    pos = {}
    for role, side in (("pays in", -1), ("receives", 1)):
        g = list(A[A.role == role].index)
        ys = np.linspace(.95, -.95, len(g)) if len(g) > 1 else np.zeros(len(g))
        for idx, y in zip(g, ys): pos[idx] = (side * (1.25 + .4 * (1 - y * y)), float(y))
    g = list(A[A.role == "both ways"].index)
    rows = [g[::2], g[1::2]] if len(g) > 4 else [g, []]
    for part, y in zip(rows, (1.12, -1.12)):
        xs = np.linspace(-.75, .75, len(part)) if len(part) > 1 else np.zeros(len(part))
        for idx, x in zip(part, xs): pos[idx] = (float(x), y)
    mx = max(float(A.total.max()), 1.0)
    fig = go.Figure()
    for idx, r in A.iterrows():
        x, y = pos[idx]
        fig.add_scatter(x=[0, x], y=[0, y], mode="lines", hoverinfo="skip", showlegend=False,
                        line=dict(color=ROLE_COLOR[r.role], width=1 + 9 * np.sqrt(r.total / mx)), opacity=.55)
    if ties is not None and len(ties):                                   # PNC counterparties that also pay each other
        by_id = {r.cpty_id: pos[i] for i, r in A.iterrows() if r.type == "PNC client"}
        for t in ties.itertuples():
            if t.src_id in by_id and t.dst_id in by_id:
                (x0, y0), (x1, y1) = by_id[t.src_id], by_id[t.dst_id]
                fig.add_scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=GREY, width=1.5, dash="dot"),
                                hovertemplate=f"between PNC clients: {money(t.amount)}<extra></extra>", showlegend=False)
    for typ, col in TYPE_COLOR.items():
        g = A[A.type == typ]
        if not len(g): continue
        xs = [pos[i][0] for i in g.index]; ys = [pos[i][1] for i in g.index]
        fig.add_scatter(x=xs, y=ys, mode="markers+text", name=typ, text=[s[:26] for s in g.label],
                        textposition=["middle left" if x < -.05 else "middle right" if x > .05 else ("top center" if y > 0 else "bottom center")
                                      for x, y in zip(xs, ys)],
                        textfont=dict(size=11), customdata=np.c_[g.key.fillna("").to_numpy(), g.label.to_numpy()],
                        marker=dict(size=12 + 30 * np.sqrt(g.total / mx), color=col, line=dict(color="white", width=1)),
                        hovertext=[f"<b>{r.label}</b><br>{r.type}{' · ' + r.bank if is_txt(r.bank) else ''}<br>in {money(r.amt_in)} · out {money(r.amt_out)}"
                                   + "".join(f"<br>⚑ {x}" for x in fl.get(r.key, [])) + ("<br><i>click, then open below</i>" if r.key else "")
                                   for r in g.itertuples()], hoverinfo="text")
    fg = A[A.key.isin(list(fl))]
    if len(fg):
        fig.add_scatter(x=[pos[i][0] for i in fg.index], y=[pos[i][1] for i in fg.index], mode="markers", name="flagged",
                        marker=dict(size=20 + 30 * np.sqrt(fg.total / mx), color="rgba(0,0,0,0)", line=dict(color=RED, width=3)),
                        hoverinfo="skip")
    fig.add_scatter(x=[0], y=[0], mode="markers+text", text=[center[:30]], textposition="bottom center", name="this client",
                    marker=dict(size=46, color=NAVY), textfont=dict(size=13, color=NAVY), hoverinfo="skip")
    fig.update_xaxes(visible=False, range=[-2.9, 2.9]); fig.update_yaxes(visible=False, range=[-1.3, 1.3])
    fig.add_annotation(x=-1.45, y=1.24, text="◀ pays this client", showarrow=False, font=dict(color=TEAL))
    fig.add_annotation(x=1.45, y=1.24, text="receives from it ▶", showarrow=False, font=dict(color=ORANGE))
    fig.update_layout(dragmode="pan", clickmode="event+select")
    return base_fig(fig, 600)


def ego(info, key, default_months=6):
    """The one-hop network block: KPIs, network map or flow diagram, follow-the-money picker, full table."""
    mdm = info.get("mdm_ids") or []
    if not mdm:
        st.info("No payment entity is linked to this client, so there is no payment network to draw."); return
    end_month = latest_month()
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.6, 2.5], vertical_alignment="bottom")
    n_m = c1.segmented_control("Months", [3, 6, 12], default=default_months, key=f"{key}_m", required=True)
    top = c2.segmented_control("Show top", [10, 20, 40], default=20, key=f"{key}_n", required=True)
    view = c3.segmented_control("View", ["Network map", "Flow diagram"], default="Network map", key=f"{key}_v", required=True)
    c4.caption(f"Payments over the {n_m} months to {end_month}. Blue = PNC client (click to open) · grey = client of another bank · "
               f"orange = its own accounts · red ring = flagged.")
    a = counterparties(tuple(sorted(mdm)), end_month, int(n_m))
    if not len(a):
        st.info("No payments recorded in this window."); return
    fl = flags(); fl.pop(info.get("key"), None)
    center = first_txt(info.get("name"), default=f"Client {info.get('key')}")
    k = st.columns(5)
    k[0].metric("Money in", money(a.amt_in.sum())); k[1].metric("Money out", money(a.amt_out.sum()))
    k[2].metric("Payers", f"{int((a.amt_in > 0).sum()):,}"); k[3].metric("Payees", f"{int((a.amt_out > 0).sum()):,}")
    k[4].metric("PNC clients among them", f"{int((a.type == 'PNC client').sum()):,}",
                help="Counterparties that are themselves PNC clients — the part of the network we can follow further.")
    pnc_ids = list(a.loc[a.type == "PNC client", "cpty_id"].head(int(top)))
    ties = internal_ties(tuple(sorted(pnc_ids)), end_month, int(n_m)) if len(pnc_ids) > 1 else None
    picked = []
    if view == "Flow diagram":
        st.plotly_chart(sankey(a, center, int(top), fl), key=f"{key}_sk", config={"displayModeBar": False})
    else:
        ev = st.plotly_chart(netmap(a, center, int(top), fl, ties), key=f"{key}_map", on_select="rerun", selection_mode="points",
                             config={"displayModeBar": False, "scrollZoom": True})
        try:
            picked = [p for p in (ev.selection.points if ev else []) if p.get("customdata") and p["customdata"][0]]
        except Exception:
            picked = []
    pnc = a[a.type == "PNC client"]
    if len(pnc):
        opts = {r.key: f"{r.label} · in {money(r.amt_in)} · out {money(r.amt_out)}" + (" · ⚑ " + ", ".join(fl[r.key]) if r.key in fl else "")
                for r in pnc.itertuples() if r.key}
        pre = picked[0]["customdata"][0] if picked else None
        o1, o2 = st.columns([4, 1.2], vertical_alignment="bottom")
        sel = o1.selectbox("Follow the money to a PNC counterparty", list(opts), format_func=opts.get,
                           index=list(opts).index(pre) if pre in opts else 0, key=f"{key}_follow")
        if o2.button("Open its page →", key=f"{key}_go", type="primary", width="stretch"):
            open_customer(sel)
    with st.expander(f"All {len(a):,} counterparties", expanded=False):
        t = a.assign(flags=[", ".join(fl.get(k, [])) if k else "" for k in a.key])[
            ["label", "type", "bank", "role", "amt_in", "amt_out", "n_amt_in", "n_amt_out", "flags"]]
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={"label": "counterparty", "amt_in": st.column_config.NumberColumn("money in", format="dollar"),
                                    "amt_out": st.column_config.NumberColumn("money out", format="dollar"),
                                    "n_amt_in": st.column_config.NumberColumn("payments in", format="%d"),
                                    "n_amt_out": st.column_config.NumberColumn("payments out", format="%d")})
    st.caption("One hop around the client. The full ego-network explorer (several hops, time slider, communities) will replace this view.")


def network_page():
    page_header("Payment network", "Who pays whom: follow money between our clients and their counterparties, one hop at a time.", "🕸️")
    key = client_picker("net", flagged_options())
    if not key:
        st.info("Search for a client to draw its payment network."); return
    info = resolve(key)
    h1, h2 = st.columns([4, 1.3], vertical_alignment="center")
    h1.markdown(f"### {first_txt(info.get('name'), default='Client ' + key)}")
    n = len(info.get("mdm_ids") or [])
    h1.caption(" · ".join(x for x in [first_txt(info.get("naics_desc")), f"ref {key}", f"{n} payment entit" + ("y" if n == 1 else "ies")] if x))
    if h2.button("Open the client's page →", key="net_open", width="stretch"):
        open_customer(key)
    ego(info, key="netx")


# ======================================================================================= page 3: one client
def flows_chart(h, key):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=h.month, y=h.amt_all_in / 1e6, name="money in", marker_color="rgba(18,163,154,.8)")
    fig.add_bar(x=h.month, y=h.out_adj / 1e6, name="money out (excl. own accounts)", marker_color="rgba(242,140,40,.8)")
    if "bal_avg" in h and h.bal_avg.notna().any():
        fig.add_scatter(x=h.month, y=h.bal_avg / 1e6, name="average balance", mode="lines+markers", line=dict(color=NAVY, width=2))
    fig.update_yaxes(title_text="$m")
    st.plotly_chart(base_fig(fig, 300, "Money in, money out and the balance left behind ($m)"), key=key)


def typ_chart(k, r, h, e, key):
    if k == "passthrough":
        flows_chart(h, key); return
    if k == "funnel":
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=h.month, y=h.ncpty_all_in, name="payers", marker_color="rgba(18,163,154,.8)")
        fig.add_bar(x=h.month, y=h.ncpty_all_out, name="payees", marker_color="rgba(242,140,40,.8)")
        fig.add_scatter(x=h.month, y=h.top1_share_out * 100, name="% to the largest recipient", mode="lines+markers",
                        line=dict(color=VIOLET, width=2), secondary_y=True)
        fig.update_yaxes(title_text="count", secondary_y=False); fig.update_yaxes(title_text="%", range=[0, 100], secondary_y=True)
        st.plotly_chart(base_fig(fig, 300, "Many payers in, few payees out"), key=key); return
    if k == "split":
        d = e[e.typology == "split"].copy() if len(e) else e
        if not len(d):
            st.caption("Payment-level evidence is not stored for this window."); return
        d["per"] = d.amount / d.n_txn.clip(lower=1); thr = float(d.threshold.dropna().iloc[0]) if d.threshold.notna().any() else 1e4
        fig = go.Figure()
        for flag, col, nm in ((True, RED, "split day (several payments, one counterparty, total over the threshold)"),
                              (False, ORANGE, "single payment just under")):
            g = d[d.split_day == flag]
            if len(g):
                fig.add_scatter(x=g.txn_date, y=g.per, mode="markers", name=nm, marker=dict(color=col, size=6 + 3 * g.n_txn.clip(upper=5)),
                                customdata=np.c_[g.n_txn, g.amount, g.cpty_name.fillna("")],
                                hovertemplate="%{x}: %{customdata[0]:.0f} payment(s) averaging $%{y:,.0f}, total $%{customdata[1]:,.0f} to %{customdata[2]}<extra></extra>")
        fig.add_hline(y=thr, line=dict(color=NAVY, dash="dash"), annotation_text=f"threshold {money(thr)}")
        fig.update_yaxes(title_text="payment size ($)", range=[thr * .85, thr * 1.08])
        st.plotly_chart(base_fig(fig, 300, "Payments just under the threshold, by day"), key=key); return
    if k == "spike":
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=h.month, y=h.flow_m / 1e6, name="money in + out", marker_color="rgba(29,78,137,.8)")
        if C.ok(getattr(r, "base", None)):
            fig.add_hline(y=float(r.base) / 1e6, line=dict(color=GREY, dash="dot"), annotation_text="its normal month")
        if "new_amt_share_in" in h:
            fig.add_scatter(x=h.month, y=h.new_amt_share_in * 100, name="% from new payers", mode="lines+markers", line=dict(color=RED),
                            secondary_y=True)
        fig.update_yaxes(title_text="$m", secondary_y=False); fig.update_yaxes(title_text="%", range=[0, 100], secondary_y=True)
        st.plotly_chart(base_fig(fig, 300, "Activity against its own normal"), key=key); return
    if k == "roundtrip":
        d = e[e.typology == "roundtrip"] if len(e) else e
        if not len(d):
            st.caption("Pair-level evidence is not stored for this window."); return
        d = d.assign(cp=d.cpty_name.where(d.cpty_name.notna() & (d.cpty_name.astype(str) != ""), d.cpty_id).astype(str))
        g = d.groupby("cp", as_index=False).agg(sent=("amount", "sum"), back=("amount_back", "sum")).sort_values("sent", ascending=False).head(8)
        fig = go.Figure()
        fig.add_bar(y=g.cp, x=g.sent / 1e6, name="sent to it", orientation="h", marker_color=ORANGE)
        fig.add_bar(y=g.cp, x=g.back / 1e6, name="came back from it", orientation="h", marker_color=TEAL)
        fig.update_layout(barmode="group"); fig.update_xaxes(title_text="$m"); fig.update_yaxes(autorange="reversed")
        st.plotly_chart(base_fig(fig, 300, "Money that went out and came back, by counterparty (3 months)"), key=key)


def unflagged(info):
    st.success("Not flagged by any of the five patterns in the last three months.", icon="✅")
    mdm = info.get("mdm_ids") or []
    if not mdm: return
    try:
        h = metrics_history(tuple(mdm), C.ym_add(latest_month(), -11))
    except Exception as e:
        st.caption(f"Payment history unavailable ({type(e).__name__})."); return
    if not len(h): return
    g = h.groupby("month", as_index=False)[["amt_all_in", "amt_all_out"]].sum()
    fig = go.Figure()
    fig.add_bar(x=g.month, y=g.amt_all_in / 1e6, name="money in", marker_color="rgba(18,163,154,.8)")
    fig.add_bar(x=g.month, y=g.amt_all_out / 1e6, name="money out", marker_color="rgba(242,140,40,.8)")
    st.plotly_chart(base_fig(fig, 280, "Money in and out, last 12 months ($m)"), key="fr_unflagged")


def fraud_tab(info):
    compliance_note(short=True)
    good, err = status()
    if not good:
        st.info(f"Suspicious-activity data is unavailable ({err})."); return
    S, months = signals()
    rows = S[(S.key == info["key"]) | S.mdm_id.isin(info.get("mdm_ids") or [])]
    flagged = rows[rows.score > 0]
    if not len(flagged):
        unflagged(info); return
    ents = list(flagged.sort_values("score", ascending=False).mdm_id.unique())
    ent = ents[0]
    if len(ents) > 1:
        want = st.session_state.get("nav_entity")
        ent = st.segmented_control("Payment entity", ents, default=want if want in ents else ents[0], key=f"fr_ent_{info['key']}", required=True)
    R = rows[rows.mdm_id == ent].sort_values("month")
    F = R[R.score > 0]
    r = (F[F.month == months[-1]] if (F.month == months[-1]).any() else F.sort_values("score", ascending=False)).iloc[0]
    rr = next(R[R.index == r.name].itertuples())
    h = history((ent,)); e = evidence((ent,))

    k = st.columns(5)
    k[0].metric("Tier", r.tier, help="Within each pattern and month: High = top 50 scoring ≥ 70 · Elevated = next 150 scoring ≥ 50 · Watch = the rest")
    k[1].metric("Score", f"{r.score:.0f}", delta=(f"{r.score - R.score.iloc[-2]:+.0f} vs last month" if len(R) > 1 and r.month == months[-1] else None),
                delta_color="inverse")
    k[2].metric("$ involved (3 mo)", money(r.usd_involved))
    k[3].metric("Months flagged", f"{int(r.months_flagged)} of 3", help=f"First flagged {r.first_flagged}")
    k[4].metric("Patterns", f"{int(r.n_typ)}", help=", ".join(C.tname(x) for x in C.listed(rr)))
    st.caption(f"Scored {r.month} · compared with {r.peer_group}, size band {int(r.size_band) if C.ok(r.size_band) else '—'} of 5"
               f" ({int(r.peer_n) if C.ok(r.peer_n) else '—'} clients) · payment entity {ent}")

    st.markdown("#### What we see")
    for t_ in sorted(C.listed(rr), key=lambda x: -float(getattr(rr, f"score_{x}", 0) or 0)):
        t = C.TYPES[t_]
        with st.container(border=True):
            st.markdown(f"**{t['icon']} {t['name']}** · score **{float(getattr(rr, f'score_{t_}', 0) or 0):.0f}** — {t['what']}")
            a, b = st.columns([1.35, 1])
            with a:
                typ_chart(t_, rr, h, e, key=f"fr_ch_{t_}_{ent}")
            with b:
                st.markdown("".join(f"<div class='ev'>• {md2html(x)}</div>" for x in C.evidence_lines(t_, rr)), unsafe_allow_html=True)
                st.dataframe(pd.DataFrame([dict(check=c1, **{"this client": c2}, rule=c3, met="✅" if c4 else "—")
                                           for c1, c2, c3, c4 in C.rules(t_, rr)]), hide_index=True, width="stretch")
                st.markdown(f"<div class='muted'><b>Why it matters:</b> {t['why']}<br><b>Could also be:</b> {'; '.join(t['innocent'])}</div>",
                            unsafe_allow_html=True)

    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("#### Compared with similar clients")
        prs = list(dict.fromkeys(p for x in C.listed(rr) for p in C.PEER_FOR[x] + ["pr_flow_3m"]))
        prs = [p for p in prs if p in R.columns and C.ok(getattr(rr, p, None))]
        if prs:
            v = [float(getattr(rr, p)) * 100 for p in prs]
            fig = go.Figure(go.Bar(x=v, y=[C.PEER_LABEL[p] for p in prs], orientation="h",
                                   marker_color=[RED if x >= 90 else ORANGE if x >= 75 else GREY for x in v],
                                   text=[("highest among them" if x >= 99 else f"higher than {x:.0f}%") for x in v], textposition="auto"))
            fig.add_vline(x=50, line=dict(color=NAVY, dash="dot"), annotation_text="typical")
            fig.update_xaxes(range=[0, 100], title_text="percentile among similar clients"); fig.update_yaxes(autorange="reversed")
            st.plotly_chart(base_fig(fig, 60 + 46 * len(prs)), key=f"fr_peer_{ent}")
        else:
            st.caption("No peer comparison for this pattern (it is measured against a fixed threshold).")
    with c2:
        st.markdown("#### Score over the last three months")
        Z = np.array([[float(x or 0) for x in R[f"score_{t_}"]] for t_ in C.ORDER])
        fig = go.Figure(go.Heatmap(z=Z, x=list(R.month), y=[C.tname(t_) for t_ in C.ORDER], colorscale=[[0, LIGHT], [.5, "#f6c58f"], [1, RED]],
                                   zmin=0, zmax=100, text=np.where(Z > 0, np.round(Z).astype(int).astype(str), ""), texttemplate="%{text}",
                                   showscale=False, hovertemplate="%{y} · %{x}: %{z:.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed"); fig.update_xaxes(type="category")
        st.plotly_chart(base_fig(fig, 260), key=f"fr_heat_{ent}")

    st.markdown("#### Ordinary explanations already considered")
    g = C.guards(rr)
    if g:
        for x in g: st.markdown(f"- {x}")
    else:
        st.markdown("None of the built-in explanations applies: not processor-like, not an industry where pass-through is normal, "
                    "and transfers to its own accounts are already left out.")

    st.markdown("#### Payment profile, last 12 months")
    p1, p2 = st.columns(2)
    with p1:
        fig = go.Figure()
        for c, nm, col in (("share_WIRE_out", "% of outgoing money by wire", BLUE), ("top1_share_out", "% to the largest recipient", VIOLET),
                           ("new_amt_share_in", "% of incoming money from new payers", RED)):
            if c in h: fig.add_scatter(x=h.month, y=h[c] * 100, name=nm, mode="lines+markers", line=dict(width=2, color=col))
        fig.update_yaxes(range=[0, 100], title_text="%")
        st.plotly_chart(base_fig(fig, 300, "How the money moves"), key=f"fr_prof_{ent}")
    with p2:
        fig = go.Figure()
        for c, nm, col in (("ncpty_all_in", "payers", TEAL), ("ncpty_all_out", "payees", ORANGE), ("n_fi_out", "banks paid", RED)):
            if c in h: fig.add_scatter(x=h.month, y=h[c], name=nm, mode="lines+markers", line=dict(color=col, width=2))
        fig.update_yaxes(type="log" if h.get("ncpty_all_out", pd.Series([0])).max() > 500 else "linear")
        st.plotly_chart(base_fig(fig, 300, "Payers, payees and banks"), key=f"fr_cnt_{ent}")

    st.markdown("#### Largest counterparties (3 months)")
    if st.toggle("Load counterparties", key=f"fr_cp_{ent}", help="Reads payment detail. The Payment network tab shows the same as a map."):
        a = counterparties((ent,), months[-1], 3)
        if len(a):
            fl = flags()
            t = a.assign(flags=[", ".join(fl.get(x, [])) if x else "" for x in a.key]).head(25)[["label", "type", "bank", "amt_in", "amt_out", "flags"]]
            st.dataframe(t, hide_index=True, width="stretch",
                         column_config={"label": "counterparty", "amt_in": st.column_config.NumberColumn("money in", format="dollar"),
                                        "amt_out": st.column_config.NumberColumn("money out", format="dollar")})
        else:
            st.caption("No payments recorded in this window.")

    st.markdown("#### Case summary and review")
    case = C.case_summary(display_name(info.get("name"), info.get("key")), info.get("key"), ent, r, rr)
    b1, b2 = st.columns([2, 1])
    with b1:
        with st.expander("Preview the case summary"):
            st.markdown(case)
    b2.download_button("Download case summary", case, file_name=f"pattern_review_{ent}_{r.month}.md", icon="📄", width="stretch")
    with st.form(f"fr_fb_{ent}", border=True):
        st.markdown("**Reviewer's note** — kept for tuning the patterns; it is not a referral and nothing is sent to the client")
        disp = st.selectbox("Disposition", C.DISPOSITIONS)
        note = st.text_area("Notes", height=80)
        if st.form_submit_button("Save", icon="💾"):
            C.log_review(current_user()["user"], ent, r.month, r.score, disp, note); st.toast("Saved", icon="✅")


TABS = ["🛡️ Suspicious activity", "🕸️ Payment network"]


def customer_page():
    incoming = st.session_state.pop("nav_cust", None)                # arrived from a card or the network
    if incoming: st.session_state["cust_tab"] = TABS[0]
    recent = st.session_state.setdefault("cust_recent", {})
    sel = client_picker("cust", {**recent, **flagged_options()}, incoming=incoming, default=st.query_params.get("c"))
    if not sel:
        st.info("Open a client from a signal card, or search for one."); return
    if st.query_params.get("c") != sel: st.query_params["c"] = sel
    info = resolve(sel)
    name = display_name(info.get("name"), sel)
    recent.pop(sel, None); st.session_state["cust_recent"] = {sel: f"{name} · ref {sel}", **dict(list(recent.items())[:9])}

    st.markdown(f"## {name}")
    st.caption(" · ".join(x for x in [first_txt(info.get("naics_desc")), f"client ref {sel}",
                                      f"relationship {info['rltn_pwr_id']}" if is_txt(info.get("rltn_pwr_id")) else "",
                                      f"payment entities: {', '.join(info.get('mdm_ids') or []) or 'none'}"] if x))
    f = flag_map().get(sel)
    if f: st.badge(f"Suspicious activity · {f[0]} · {C.tname(f[2])}", color=TIER_COLOR.get(f[0], "gray"), icon=":material/flag:")
    else: st.badge("No suspicious-activity pattern", color="green", icon=":material/check:")
    if st.session_state.get("cust_tab") not in TABS: st.session_state["cust_tab"] = TABS[0]
    tabs = st.tabs(TABS, key="cust_tab", on_change="rerun")
    for t, fn in zip(tabs, (fraud_tab, lambda i: ego(i, key=f"netl_{i['key']}"))):
        if t.open:
            with t:
                try:
                    fn(info)
                except Exception as e:                       # one tab failing must not take the page down
                    st.error(f"This view could not be drawn ({type(e).__name__}: {e}).")


# ======================================================================================= run
if not allowed():
    st.error("This app is restricted to Compliance / AML and leadership. Ask the app owner for access.", icon="🔒")
    st.stop()
spec = [("fraud", cards_page, "Suspicious activity", "🛡️", "suspicious-activity"),
        ("network", network_page, "Payment network", "🕸️", "network"),
        ("customer", customer_page, "Client", "👤", "customer")]
start = C.START if C.START in [s[0] for s in spec] else "fraud"
PAGES.update({k: st.Page(fn, title=t, icon=i, url_path=u, default=(k == start)) for k, fn, t, i, u in spec})
st.navigation(list(PAGES.values()), position="top").run()
