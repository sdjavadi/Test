"""
Shared pieces of the Data Center Network Explorer pages: style, number formats, cached Impala reads, the network
drawing and small chart helpers. All data logic lives in dc_core.py.
"""
from __future__ import annotations

import functools
import hashlib
import html
import logging
import math
import os
import pickle
import threading
import time
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import dc_core as dc

log = logging.getLogger("dc_network")

TTL = 6 * 3600
FONT = "IBM Plex Sans, Segoe UI, system-ui, sans-serif"
_V = tuple(int(x) for x in st.__version__.split(".")[:2])
WIDE = {"width": "stretch"} if _V >= (1, 50) else {"use_container_width": True}
SELECTABLE = _V >= (1, 35)          # row / point selection in st.dataframe and st.plotly_chart
HAS_QP = hasattr(st, "query_params")

# ---- colours. Nodes also differ by shape, edge states by line pattern and a marker, so colour never works alone.
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NAVY, BLUE, SLATE, VIOLET = "#0d366b", "#2a78d6", "#5b6573", "#6250d6"
ORANGE = "#eb6834"
C_IN, C_OUT = BLUE, ORANGE                  # paired series on line charts
FLOW_IN, FLOW_OUT = "#0ca30c", "#d03b3b"    # money in (bars above zero) / money out (bars below zero)
STATE_COLOR = {"on schedule": "#0ca30c", "late or overdue": ORANGE, "stopped": "#d03b3b", "casual": "#8f8e86",
               "others": "#8f8e86", "between": "#c2c1b9", "workbook": VIOLET}
STATE_DASH = {"on schedule": "solid", "late or overdue": "solid", "stopped": "solid", "casual": "dash", "others": "solid",
              "between": "solid", "workbook": "dot"}
STATE_LABEL = {"on schedule": "Regular, on schedule", "late or overdue": "Regular, late or overdue", "stopped": "Regular, stopped",
               "casual": "Not regular", "others": "To / from the neighbours not drawn", "between": "Between neighbours",
               "workbook": "Relationship in the workbook"}
STATE_GLYPH = {"late or overdue": "triangle-up", "stopped": "x"}
# workbook relationship types: one dotted line each, colour and dash pattern both differ (validated: CVD needs the dashes)
WB_TYPE_STYLE = {"Customer": ("#6250d6", "dot"), "Supplier": ("#0a9396", "dash"), "Financing": ("#b07d00", "longdash"),
                 "Equity": ("#c2448a", "dashdot"), "Data Center": ("#1c5cab", "longdashdot")}
WB_OTHER_STYLE = ("#8f8e86", "dot")
KIND_TEXT = {"payments": "payments (TDH)", "commitment": "lender commitment", "tenant revenue": "tenant revenue", "MW": "MW of power",
             "exposure": "exposure", "other": "workbook figure"}


def wb_style(t) -> tuple:
    return WB_TYPE_STYLE.get(t, WB_OTHER_STYLE)
KIND_LABEL = {"cust": "PNC customer", "ent": "Outside counterparty"}

REQUIRED = {"cdim": {"mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name"},
            "pair": {"cust", "dir", "scope", "other", "amount", "n_txn", "month"}}


def inject_css() -> None:
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1560px; }
.dc-title { font-size: 1.9rem !important; font-weight: 600; letter-spacing: -0.015em; color: #182430; line-height: 1.2; }
.dc-sub { color: #5B6573; margin: 0.2rem 0 0.6rem 0; }
.dc-chip { display: inline-block; font-size: 0.8rem; color: #182430; background: #F1F3F6; border: 1px solid #E2E6EC;
           border-radius: 999px; padding: 2px 10px; margin: 0 6px 6px 0; }
.dc-chip.warn { color: #8A4814; background: #FFF4EA; border-color: #F5D3B5; }
.dc-chip.bad { color: #8f1d1d; background: #fdeaea; border-color: #f3c2c2; }
.dc-chip.ok { color: #14653a; background: #e5f5eb; border-color: #bfe3cc; }
.dc-note { color: #5B6573; font-size: 0.86rem; }
.dc-h { font-size: 1.05rem; font-weight: 600; color: #182430; margin: 0.4rem 0 0.2rem 0; }
[data-testid="stMetricValue"] { font-size: 1.45rem; }
/* multiselects grow with what is chosen and show each name in full (two generations of Streamlit markup) */
[data-testid="stMultiSelect"] div[role="group"] { max-height: none !important; height: auto !important; min-height: 40px; }
[data-testid="stMultiSelectTagsContainer"] { flex-wrap: wrap !important; overflow: visible !important; height: auto !important;
  row-gap: 4px; padding-top: 5px; padding-bottom: 5px; }
[data-testid="stMultiSelectTagsContainer"] > span[role="group"] > span { max-width: 100% !important; }
[data-testid="stMultiSelect"] [data-baseweb="select"] > div { max-height: none !important; height: auto !important; overflow: visible !important; }
[data-testid="stMultiSelect"] [data-baseweb="select"] > div > div { max-height: none !important; overflow: visible !important; flex-wrap: wrap !important; }
[data-testid="stMultiSelect"] [data-baseweb="tag"] { max-width: 100% !important; }
[data-testid="stMultiSelect"] [data-baseweb="tag"] span[title] { max-width: none !important; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------------- formats
def usd(x) -> str:
    """Dollars with thousands separators and no cents."""
    try:
        if x is None or pd.isna(x):
            return "-"
    except (TypeError, ValueError):
        return "-"
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def num(x, dec: int = 0) -> str:
    try:
        if x is None or pd.isna(x):
            return "-"
    except (TypeError, ValueError):
        return "-"
    return f"{x:,.{dec}f}"


def pct(x, dec: int = 2) -> str:
    """A fraction shown as a percentage."""
    try:
        if x is None or pd.isna(x):
            return "-"
    except (TypeError, ValueError):
        return "-"
    return f"{100 * x:,.{dec}f}%"


def yes(v) -> bool:
    """True for a real True (numpy or Python), False for anything else including missing values."""
    return isinstance(v, (bool, np.bool_)) and bool(v)


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def md(s: str) -> str:
    """Text for st.markdown: dollar signs written as an entity so two of them never start a formula."""
    return str(s).replace("$", "&#36;")


def chips(items) -> None:
    """items: [(text, class)] where class is '', 'ok', 'warn' or 'bad'."""
    st.markdown("".join(f'<span class="dc-chip {c}">{md(esc(t))}</span>' for t, c in items if t), unsafe_allow_html=True)


ROW_COLORS = {"ok": "#e5f5eb", "warn": "#FFF4EA", "bad": "#fdeaea", "": ""}


def table(df: pd.DataFrame, where=None, money=(), one_dec=(), pct_cols=(), skip=(), row_class=None, **kw):
    """st.dataframe with thousands separators ($ and no cents on money columns). Formatting is display only:
    column sorting still uses the numbers. row_class: optional (column, {value: 'ok'|'warn'|'bad'|''}) that
    tints each row with the same colors as the chips."""
    df = df.reset_index(drop=True)
    fmt = {}
    for c in df.columns:
        if c in skip or not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        fmt[c] = "${:,.0f}" if c in money else "{:.2%}" if c in pct_cols else "{:,.1f}" if c in one_dec else "{:,.0f}"
    for c in df.columns:                                  # empty text cells would show as "None"
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype(object).map(lambda v: "" if v is None or (isinstance(v, float) and v != v) else v)
    if "height" in kw:
        kw["height"] = int(min(kw["height"], 38 + 35 * max(len(df), 1) + 4))
    if df.size > pd.get_option("styler.render.max_elements"):     # large tables: let the styler render them all
        pd.set_option("styler.render.max_elements", int(df.size) + 1)
    sty = df.style.format(fmt, na_rep="-")
    if row_class and row_class[0] in df.columns:
        col, cmap = row_class
        bg = df[col].map(lambda v: ROW_COLORS.get(cmap.get(v, ""), ""))
        sty = sty.apply(lambda r: [f"background-color: {bg[r.name]}" if bg[r.name] else ""] * len(r), axis=1)
    return (where or st).dataframe(sty, hide_index=True, **WIDE, **kw)


def filter_box(df: pd.DataFrame, key: str, label: str = "Filter the rows", cols=None) -> pd.DataFrame:
    """A search box above a table: keeps the rows where every typed word appears in one of the text columns
    (case does not matter). The row index is kept, so a ticked row can be traced back to the full table."""
    if df is None or not len(df):
        return df
    q = st.text_input(label, key=key, placeholder="Type to filter: name, type, state, tab …", label_visibility="collapsed")
    words = [w for w in str(q or "").lower().split() if w]
    if not words:
        return df
    use = [c for c in (cols or df.columns) if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])]
    hay = df[use].astype(str).agg(" ".join, axis=1).str.lower() if use else pd.Series("", index=df.index)
    keep = pd.Series(True, index=df.index)
    for w in words:
        keep &= hay.str.contains(w, regex=False)
    st.caption(f"{int(keep.sum()):,} of {len(df):,} rows match.")
    return df[keep]


def fail(what: str, e: Exception) -> None:
    log.exception("loading %s failed", what)
    st.error(f"Could not load {what}. Please try again; if it keeps failing, send the time to the app owner.")


# ---------------------------------------------------------------------------------------------- reading status
_STATUS_CSS = """<style>
.dc-reading { position: fixed; top: 3.4rem; right: 1.2rem; z-index: 1000; background: #ffffff; border: 1px solid #E2E6EC;
  border-radius: 10px; padding: 8px 14px; box-shadow: 0 2px 10px rgba(24,36,48,0.12); font-size: 0.86rem; color: #182430; }
.dc-reading .spin { display: inline-block; width: 12px; height: 12px; margin-right: 8px; border: 2px solid #c9dcf5;
  border-top-color: #2a78d6; border-radius: 50%; animation: dcspin 0.8s linear infinite; vertical-align: -1px; }
.dc-reading .tbl { color: #5B6573; font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 0.8rem; }
@keyframes dcspin { to { transform: rotate(360deg); } }
</style>"""


def _inside_cached_function() -> bool:
    """True while a st.cache_data / st.cache_resource function runs: Streamlit records elements drawn there for replay,
    and drawing the status box from inside one breaks the replay. When this cannot be told, say True (no box)."""
    try:
        from streamlit.runtime.caching import cache_data_api, cache_resource_api
        ctxs = [getattr(cache_data_api, "CACHE_DATA_MESSAGE_REPLAY_CTX", None),
                getattr(cache_resource_api, "CACHE_RESOURCE_MESSAGE_REPLAY_CTX", None)]
        if any(c is None or not hasattr(c, "_seen_dg_stack") for c in ctxs):
            return True
        return any(bool(c._seen_dg_stack) for c in ctxs)
    except Exception:  # noqa: BLE001
        return True


def start_status():
    """A small box at the top right that says which table is being read while a query runs (cleared by end_status)."""
    st.markdown(_STATUS_CSS, unsafe_allow_html=True)
    slot = st.empty()
    t0 = time.time()

    def hook(what, table):
        if _inside_cached_function():
            return
        slot.markdown(f'<div class="dc-reading"><span class="spin"></span>Reading {esc(what or "data")}'
                      + (f' · <span class="tbl">{esc(table)}</span>' if table else "")
                      + f' <span class="tbl">({time.time() - t0:,.0f} s so far)</span></div>', unsafe_allow_html=True)
    dc.SQL_HOOK = hook
    return slot


def end_status(slot) -> None:
    dc.SQL_HOOK = None
    slot.empty()


# ---------------------------------------------------------------------------------------------- disk cache
# Reads that can bring many rows are kept on disk (pickles under cache/reads/, same folder rules as the name-match cache:
# it holds client data and stays out of git). Only the last DISK_MEM results per function stay in memory, so a busy app
# does not fill the server's RAM. Files older than TTL are ignored and removed.
DISK_DIR = os.path.join(dc.CACHE_DIR, "reads")
DISK_MEM = 8                     # results kept in memory per function (reads are per selected node, so a few in use)
DISK_MAX_FILES = 300             # files kept per function (oldest removed first)
_mem_lock = threading.Lock()
_key_locks: dict = {}


def _prune(folder: str) -> None:
    try:
        files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".pkl")]
        now = time.time()
        live = []
        for f in files:
            if now - os.path.getmtime(f) > TTL:
                os.remove(f)
            else:
                live.append(f)
        for f in sorted(live, key=os.path.getmtime)[:-DISK_MAX_FILES]:
            os.remove(f)
    except OSError as e:
        log.warning("disk cache clean-up: %s", e)


def disk_cache(fn):
    """Like st.cache_data, but the results live on disk. The key covers the arguments and the tables in use."""
    folder = os.path.join(DISK_DIR, fn.__name__)
    mem: dict = {}

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        key = hashlib.sha1(pickle.dumps((args, sorted(kw.items()), sorted(table_names().items())), protocol=4)).hexdigest()
        with _mem_lock:
            hit = mem.get(key)
        if hit is not None and time.time() - hit[0] < TTL:
            return hit[1]
        path = os.path.join(folder, key + ".pkl")
        with _mem_lock:
            klock = _key_locks.setdefault(key, threading.Lock())
        with klock:                       # a rerun that asks for the same read waits for the first one instead of repeating it
            return _load_or_run(path, key, args, kw)

    def _load_or_run(path, key, args, kw):
        with _mem_lock:
            hit = mem.get(key)
        if hit is not None and time.time() - hit[0] < TTL:
            return hit[1]
        val = None
        try:
            if os.path.exists(path) and time.time() - os.path.getmtime(path) < TTL:
                with open(path, "rb") as fh:
                    val = pickle.load(fh)
        except Exception as e:  # noqa: BLE001  (a broken file is read again from the database)
            log.warning("disk cache read %s: %s", path, e)
            val = None
        if val is None:
            val = fn(*args, **kw)
            try:
                os.makedirs(folder, exist_ok=True)
                tmp = f"{path}.{uuid.uuid4().hex}.tmp"     # unique per write: two reruns can write at once
                with open(tmp, "wb") as fh:
                    pickle.dump(val, fh, protocol=4)
                os.replace(tmp, path)
                _prune(folder)
            except OSError as e:
                log.warning("disk cache write %s: %s", path, e)
        with _mem_lock:
            mem[key] = (time.time(), val)
            while len(mem) > DISK_MEM:
                mem.pop(next(iter(mem)))
        return val

    wrapper.clear = lambda: mem.clear()
    return wrapper


# ---------------------------------------------------------------------------------------------- cached reads
@st.cache_data(ttl=TTL, show_spinner=False)
def _resolved():
    """Which table each key reads (the _v5 table when it can be read, else the older one) and its columns."""
    return dc.resolve_tables()


def all_cols() -> dict:
    names, cols = _resolved()
    dc.use_tables(names)               # the T_* names of this process follow the cached choice
    return cols


def table_names() -> dict:
    return _resolved()[0]


@st.cache_data(ttl=TTL, show_spinner=False)
def months_of(table_name: str) -> list:
    return dc.table_months(table_name)


def _key(focus) -> tuple:
    return tuple((f.key, f.label, f.mdm, f.ent, f.wb_ids, f.cut, f.side) for f in focus)


@disk_cache
def _ego(fkey: tuple, first: str, last: str, tm_month, net_month):
    focus = [dc.Focus(*t) for t in fkey]
    return dc.load_ego(focus, first, last, all_cols(), tm_month, net_month)


def net_month_for(last: str):
    """Window end of the network snapshot to show for a period ending at `last` (latest one not after it)."""
    c = all_cols()
    if not c.get("net_cust") or "month" not in c["net_cust"]:
        return None
    ms = [m for m in months_of(dc.T_NET_CUST) if m <= last]
    return ms[-1] if ms else None


@disk_cache
def _streams(fkey: tuple, last: str, n: int):
    focus = [dc.Focus(*t) for t in fkey]
    c = all_cols()
    return dc.load_streams(focus, last, n, c.get("reg"), months_of(dc.T_REG) if c.get("reg") else [])


def load_ego(focus, first, last, tm_month):
    """Read node by node (each cached on disk), then merged: adding a node to the selection reads only that node."""
    nm = net_month_for(last)
    return dc.merge_ego([_ego(_key([f]), first, last, tm_month, nm) for f in focus])


def load_streams(focus, last, n):
    parts = [_streams(_key([f]), last, n) for f in focus]
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        return _streams(_key(focus[:1]), last, n) if focus else pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates(["cust", "dir", "other"]).reset_index(drop=True) if len(parts) > 1 else parts[0]


@disk_cache
def load_between(mem_key: tuple, first: str, last: str) -> pd.DataFrame:
    members = {k: {"mdm": list(m), "ent": list(e)} for k, m, e in mem_key}
    return dc.between_edges(members, first, last)


@disk_cache
def _stream_days(skey: tuple, first: str, last: str) -> pd.DataFrame:
    S = pd.DataFrame(list(skey), columns=["cust", "dir", "side", "other"])
    return dc.stream_days(S, first, last, all_cols().get("daily"))


def load_stream_days(S: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    """Payment days of the streams in S (cust, dir, side, other), months first..last."""
    key = tuple(sorted(map(tuple, S[["cust", "dir", "side", "other"]].astype(str).drop_duplicates().values.tolist())))
    return _stream_days(key, first, last)


@st.cache_data(ttl=TTL, show_spinner=False)
def load_family(master_pwr_id: str, tm_month) -> pd.DataFrame:
    c = all_cols()
    return dc.family_members(master_pwr_id, c.get("cdim"), c.get("tm"), tm_month)


@st.cache_data(ttl=TTL, show_spinner=False)
def load_customers(mdm_ids: tuple, tm_month) -> pd.DataFrame:
    c = all_cols()
    return dc.cust_attrs(list(mdm_ids), c.get("cdim"), c.get("tm"), tm_month)


@st.cache_data(ttl=TTL, show_spinner=False)
def search_customers(q: str) -> pd.DataFrame:
    return dc.search_customers(q, all_cols().get("cdim"))


def calendar() -> dict:
    """Months available: payments (the period ends at the last one), credit, stored streams."""
    c = all_cols()
    miss = [k for k, need in REQUIRED.items() if not c.get(k) or not need <= c[k]]
    if miss:
        raise RuntimeError(f"required tables unavailable: {miss}")
    pay = months_of(dc.T_PAIR)
    tm = months_of(dc.T_TM) if c.get("tm") and {"customer_pwr_id", "month"} <= c["tm"] else []
    return {"pay": pay, "last": pay[-1], "tm": tm, "tm_last": tm[-1] if tm else None}


# ---------------------------------------------------------------------------------------------- network drawing
def _curve(x0, y0, x1, y1, bend: float, n: int = 20):
    """Points of a gently bent line from (x0, y0) to (x1, y1). Opposite directions bend to opposite sides."""
    cx, cy = (x0 + x1) / 2 - (y1 - y0) * bend, (y0 + y1) / 2 + (x1 - x0) * bend
    t = np.linspace(0, 1, n)
    return (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1


def _short(s, n: int = 28) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def edge_hover(e, name: dict, period_txt: str) -> str:
    a, b = esc(_short(name.get(e.src, e.src), 40)), esc(_short(name.get(e.dst, e.dst), 40))
    st_ = e.style
    if st_ == "workbook":
        amt = getattr(e, "amt", np.nan)
        kind = getattr(e, "wb_kind", None)
        pc, ob = getattr(e, "wb_pct", np.nan), getattr(e, "wb_offbs", np.nan)
        figs = getattr(e, "wb_figs", None) or ({kind: amt} if amt is not None and amt == amt else {})
        fig_ = "".join(f"<br>{esc(KIND_TEXT.get(k_, 'workbook figure'))}: " + (f"{v_:,.0f} MW" if k_ == "MW" else usd(v_))
                       for k_, v_ in (figs.items() if isinstance(figs, dict) else []))
        return (f"<b>{esc(getattr(e, 'wb_type', None) or getattr(e, 'wb_types', ''))}</b> in the workbook: {a} and {esc(getattr(e, 'wb_name', ''))}"
                f"<br>tab {esc(getattr(e, 'wb_tabs', ''))}" + fig_
                + (f"<br>Relationship {pct(pc, 1)}" if pc is not None and pc == pc else "<br>Relationship % not given")
                + (f"<br>Off-balance sheet {usd(ob)}" if ob is not None and ob == ob else "")
                + ("<br>Payments seen between them" if yes(getattr(e, "wb_paid", False)) else "<br>No payments seen between them"))
    if st_ == "others":
        return f"{a} → {b}<br><b>{usd(e.amt)}</b> · {num(getattr(e, 'n_streams', np.nan))} neighbours"
    if st_ in ("casual", "between"):
        return f"{a} → {b}<br><b>{usd(e.amt)}</b><br>Not regular" if st_ == "casual" else f"{a} → {b}<br><b>{usd(e.amt)}</b>"
    lines = [f"{a} → {b}", f"Total <b>{usd(e.amt)}</b> in {num(e.n_txn)} payments · {period_txt}"]
    med = getattr(e, "amt_med", np.nan)
    cad = getattr(e, "cadence", None)
    lines.append(f"Median payment <b>{usd(med)}</b>" + (f" · {cad}" if isinstance(cad, str) else ""))
    tail = STATE_LABEL[st_]
    if isinstance(getattr(e, "last_dt", None), str):
        tail += f" · last paid {e.last_dt}"
    if isinstance(getattr(e, "next_dt", None), str):
        tail += f" · next expected {e.next_dt}"
    lines.append(tail)
    ns, nr = getattr(e, "n_streams", 1), getattr(e, "n_reg", 1)
    if ns == ns and ns > 1:
        lines.append(f"{int(nr)} of {int(ns)} payment streams on this line are regular (figures above: the largest)")
    return "<br>".join(lines)


def node_hover(r, family: bool) -> str:
    L = [f"<b>{esc(r.label)}</b>"]
    g = lambda c, d=None: getattr(r, c, d)  # noqa: E731
    if r.kind == "focus":
        side = g("side", "")
        if side == "pnc":
            m = int(g("n_mdm", 0) or 0)
            L.append(f"Selected · PNC side: {m:,} PNC customer{'s' if m != 1 else ''}" + (" (with their corporate family)" if family else ""))
        elif side == "out":
            e = int(g("n_ent", 0) or 0)
            L.append(f"Selected · outside side: {e:,} counterparty group{'s' if e != 1 else ''} at other banks, matched by name")
        elif side == "none":
            L.append("Selected · not found in the payment data (workbook relationships only)")
        else:
            L.append("Selected")
        if side != "none":
            L.append(f"Paid to its neighbours: {usd(r.amt_out)}<br>Received from them: {usd(r.amt_in)}")
    elif r.kind == "others":
        L.append(f"Neighbours not drawn. Raise 'Neighbours shown' to see more.<br>They paid the selection {usd(r.amt_in)} and received {usd(r.amt_out)}")
        return "<br>".join(L)
    elif r.kind == "wb_only":
        L.append(f"In the workbook, no payments with the selection in the period<br>{esc(g('wb_status', ''))} · workbook id {esc(r.id)}")
        return "<br>".join(L)
    else:
        if r.kind == "cust":
            m = int(g("members", 1) or 1)
            L.append(("PNC customer family" + (f" · {m:,} customers linked" if m > 1 else "")) if family else "PNC customer")
            if isinstance(g("pwr"), str):
                L.append(f"Power ID {esc(r.pwr)}" + (f" · {esc(r.naics)}" if isinstance(g("naics"), str) else ""))
        else:
            cls = g("name_class")
            L.append("Outside counterparty" + (f" · {esc(cls)}" if isinstance(cls, str) else "")
                     + (f" · hub (deals with {num(g('n_cust_all'))} PNC customers)" if (g("hub_tier") or 0) >= dc.HUB_TIER else ""))
            if isinstance(g("bank"), str):
                L.append(f"Main bank on these payments: {esc(r.bank)}")
        L.append(f"Paid the selection {usd(r.amt_in)} · received {usd(r.amt_out)}")
    if r.kind == "cust" or (r.kind == "focus" and g("side", "") == "pnc"):
        dhe, pdp = g("dhe", np.nan), g("pd_pct", np.nan)
        if dhe == dhe or pdp == pdp:
            L.append(f"DHE {usd(dhe)} · PD {pct(pdp)}" + (f" (grade {esc(r.pd_grade)})" if isinstance(g("pd_grade"), str) else "")
                     + (" · <b>in default</b>" if yes(g("is_default", False)) else ""))
    pr, tl = g("net_pr", np.nan), g("net_tl", np.nan)
    if (pr is not None and pr == pr) or (tl is not None and tl == tl):
        bits = []
        if pr is not None and pr == pr:
            bits.append(f"payment-network rank: top {max(1, round(100 * (1 - pr)))}%")
        if tl is not None and tl == tl:
            bits.append(f"trophic level {tl:.1f}")
        if yes(g("net_bridge", False)):
            bits.append(f"bridge across {num(g('net_ncomm'))} communities")
        if yes(g("net_stress", False)):
            bits.append("<b>paying PNC clients 30%+ less than usual</b>")
        L.append(" · ".join(bits))
    wt = g("wb_types")
    if yes(g("in_wb", False)) and r.kind != "focus":
        L.append("In the workbook" + (f": {esc(wt)}" if isinstance(wt, str) and wt else ""))
    return "<br>".join(L)


def draw_graph(G: dc.Graph, period_txt: str, family: bool = True, height: int = 720, label_n: int = 45) -> go.Figure:
    """Directed network. Arrows point the way the money moved; line width and node size grow with the square root
    of the dollars. Solid coloured = regular stream (colour and marker give its state), dashed grey = not regular,
    dotted violet = relationship listed in the workbook."""
    nodes, edges = G.nodes, G.edges
    fig = go.Figure()
    P = nodes.set_index("key")
    name = P.label.to_dict()
    wbt = G.table.set_index("node").wb_types.to_dict() if len(G.table) else {}
    nodes = nodes.assign(wb_types=nodes.key.map(wbt))

    # ---- edges: one trace per (style, width step); arrow heads as annotations; a hover point in the middle of each
    hov = {}
    if len(edges):
        order = {"between": 0, "others": 1, "casual": 2, "workbook": 3, "stopped": 4, "late or overdue": 5, "on schedule": 6}
        E = edges.assign(_o=edges["style"].map(order).fillna(2), wstep=(edges.width * 2).round() / 2).sort_values(["_o", "amt"])
        if "wb_type" not in E:
            E["wb_type"] = None
        if "wb_rank" not in E:
            E["wb_rank"] = 0
        E["wb_type"] = E.wb_type.where(E["style"] == "workbook", None)
        wb_types_drawn = []
        for (style, wtype, w), grp in E.groupby(["style", "wb_type", "wstep"], sort=False, dropna=False):
            xs, ys = [], []
            wtype = wtype if isinstance(wtype, str) else None
            col = wb_style(wtype)[0] if style == "workbook" else STATE_COLOR[style]
            dash = wb_style(wtype)[1] if style == "workbook" else STATE_DASH[style]
            if style == "workbook" and wtype not in wb_types_drawn:
                wb_types_drawn.append(wtype)
            for e in grp.itertuples():
                if e.src not in P.index or e.dst not in P.index:
                    continue
                x0, y0, x1, y1 = P.at[e.src, "x"], P.at[e.src, "y"], P.at[e.dst, "x"], P.at[e.dst, "y"]
                rk = e.wb_rank if e.wb_rank == e.wb_rank else 0
                bend = (-0.20 - 0.07 * rk) if style == "workbook" else 0.07 if style == "between" else 0.10
                cx, cy = _curve(x0, y0, x1, y1, bend)
                cut = len(cx) if style == "workbook" else len(cx) - 4          # the arrow annotation draws the last stretch
                xs += list(cx[:cut]) + [None]
                ys += list(cy[:cut]) + [None]
                if style != "workbook":
                    fig.add_annotation(x=cx[-1], y=cy[-1], ax=cx[-5], ay=cy[-5], xref="x", yref="y", axref="x", ayref="y", text="",
                                       showarrow=True, arrowhead=2, arrowsize=max(0.5, min(1.6, 1.9 / math.sqrt(max(w, 0.5)))),
                                       arrowwidth=max(w, 0.8), arrowcolor=col, standoff=P.at[e.dst, "size"] / 2 + 1)
                mid = len(cx) // 2
                hov.setdefault(style, []).append((cx[mid], cy[mid], edge_hover(e, name, period_txt)))
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                     line={"width": max(w, 0.8), "color": col, "dash": dash},
                                     opacity=0.55 if style in ("between", "others") else 0.9))
        for style, pts in hov.items():
            glyph = STATE_GLYPH.get(style)
            fig.add_trace(go.Scatter(
                x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers", hovertext=[p[2] for p in pts], hoverinfo="text",
                showlegend=False, hoverlabel={"align": "left"}, unselected={"marker": {"opacity": 1}},
                marker={"size": 9 if glyph else 13, "symbol": glyph or "circle", "color": STATE_COLOR[style] if glyph else "rgba(0,0,0,0)",
                        "line": {"width": 1.2 if glyph else 0, "color": "#ffffff"}}))
        for style in [s for s in ("on schedule", "late or overdue", "stopped", "casual", "others", "between") if s in hov]:
            glyph = STATE_GLYPH.get(style)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines+markers" if glyph else "lines", name=STATE_LABEL[style],
                                     line={"width": 3, "color": STATE_COLOR[style], "dash": STATE_DASH[style]},
                                     marker={"symbol": glyph or "circle", "size": 8, "color": STATE_COLOR[style]}, legendrank=20 + len(fig.data)))
        order_t = list(WB_TYPE_STYLE) + sorted(t for t in wb_types_drawn if t not in WB_TYPE_STYLE and t) + [None]
        for t in [t for t in order_t if t in wb_types_drawn]:
            c_, d_ = wb_style(t)
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Workbook: {t or 'other'}",
                                     line={"width": 3, "color": c_, "dash": d_}, legendrank=40 + len(fig.data)))

    # ---- nodes
    nb = nodes[nodes.kind.isin(["cust", "ent"])]
    labelled = set(nb.sort_values("amt", ascending=False).head(label_n).key) | set(nodes[~nodes.kind.isin(["cust", "ent"])].key)
    # selected nodes: navy, larger, bold label; the shape says which side they are (diamond = PNC, square = outside)
    style = {"wb_only": ("#ffffff", "diamond", VIOLET, 1.6, "In the workbook, no payments seen", 7),
             "others": ("#ffffff", "circle", "#8f8e86", 1.6, "Neighbours not drawn", 6),
             "cust": (BLUE, "circle", "#ffffff", 1.2, "PNC customer family" if family else "PNC customer", 4),
             "ent": (SLATE, "square", "#ffffff", 1.2, "Outside counterparty", 5),
             "focus_pnc": (NAVY, "diamond", "#ffffff", 2.0, "Selected, PNC side", 1),
             "focus_out": (NAVY, "square", "#ffffff", 2.0, "Selected, outside side", 2),
             "focus_none": ("#ffffff", "diamond", NAVY, 2.2, "Selected, not in the payment data", 3)}
    side = nodes.side.fillna("") if "side" in nodes else pd.Series("", index=nodes.index)
    kind_of = np.where(nodes.kind == "focus", "focus_" + side.replace({"": "pnc", "mixed": "pnc"}), nodes.kind)
    for kind, (fill, sym, line, lw, lab, rank) in style.items():
        d = nodes[kind_of == kind]
        if d.empty:
            continue
        pos = ["middle left" if x < 0 else "middle right" for x in d.x]
        if kind.startswith("focus"):
            pos = ["top center" if y >= 0 else "bottom center" for y in d.y]
        foc = kind.startswith("focus")
        txt = [("<b>" + esc(_short(t, 40)) + "</b>") if foc else (esc(_short(t)) if k in labelled else "") for t, k in zip(d.label, d.key)]
        fig.add_trace(go.Scatter(
            x=d.x, y=d.y, mode="markers+text", name=lab, text=txt, textposition=pos, customdata=d.key,
            hovertext=[node_hover(r, family) for r in d.itertuples()], hoverinfo="text", hoverlabel={"align": "left"},
            textfont={"size": 13 if foc else 11, "color": INK if foc else MUTED},
            marker={"size": d["size"] * (0.85 if kind == "focus_out" else 1), "color": fill, "symbol": sym, "opacity": 1, "line": {"width": lw, "color": line}},
            unselected={"marker": {"opacity": 1}, "textfont": {"color": INK if foc else MUTED}},
            selected={"marker": {"opacity": 1}}, legendrank=rank))
    fig.update_layout(
        height=height, template="plotly_white", font={"family": FONT, "size": 12, "color": INK}, hovermode="closest", dragmode="pan", meta="dc-net",
        margin={"l": 8, "r": 8, "t": 8, "b": 8}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "v", "y": 1.0, "x": 0, "xanchor": "left", "yanchor": "top", "font": {"size": 12}, "itemclick": False,
                "itemdoubleclick": False, "itemsizing": "constant", "bgcolor": "rgba(255,255,255,0.85)"},
        xaxis={"visible": False, "range": [-1.95, 1.95], "domain": [0.15, 1.0]}, yaxis={"visible": False, "range": [-1.22, 1.22]},
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": GRID, "font": {"family": FONT, "size": 12, "color": INK}})
    return fig


_POINTER_JS = """
<script>
(function () {
  const w = window.parent;
  if (w.__dcPointer) return;                     // install once per browser tab
  w.__dcPointer = true;
  function hook(gd) {
    if (gd.__dcPtr || typeof gd.on !== "function") return;
    gd.__dcPtr = true;
    const layer = () => gd.querySelector(".nsewdrag");
    gd.on("plotly_hover", (ev) => {
      if ((gd.layout || {}).meta !== "dc-net") return;
      const node = (ev.points || []).some((p) => p.customdata !== undefined && p.customdata !== null);
      const l = layer();
      if (l) l.style.setProperty("cursor", node ? "pointer" : "", node ? "important" : "");
    });
    gd.on("plotly_unhover", () => { const l = layer(); if (l) l.style.removeProperty("cursor"); });
  }
  setInterval(() => w.document.querySelectorAll(".js-plotly-plot").forEach(hook), 700);
})();
</script>
"""


def inject_pointer() -> None:
    """Pointing-hand cursor when the mouse is over a clickable node of a network graph (draw_graph sets
    layout.meta = 'dc-net'; only node traces carry customdata). If a Streamlit upgrade breaks it, clicks still work."""
    components.html(_POINTER_JS, height=0)


def clicked_key(ev):
    """The node key behind a click on the network, or None."""
    pts = list(getattr(getattr(ev, "selection", None), "points", None) or [])
    for p in pts:
        cd = p.get("customdata") if isinstance(p, dict) else None
        if cd:
            return cd[0] if isinstance(cd, (list, tuple)) else cd
    return None


# ---------------------------------------------------------------------------------------------- small charts
def line_chart(df: pd.DataFrame, x: str, series, unit: str = "usd", height: int = 280, title: str = "") -> go.Figure:
    """series: [(column, label, colour)]. One y axis; 2 px lines; a hover line across the series."""
    fig = go.Figure()
    fmt = {"usd": "$%{y:,.0f}", "count": "%{y:,.0f}", "pct": "%{y:.2%}", "days": "%{y:,.0f} days", "num": "%{y:,.2f}"}[unit]
    top = 0.0
    for col, lab, colr in series:
        if col not in df:
            continue
        top = max(top, float(pd.to_numeric(df[col], errors="coerce").max() or 0))
        fig.add_trace(go.Scatter(x=df[x], y=df[col], mode="lines+markers", name=lab, line={"width": 2, "color": colr},
                                 marker={"size": 5, "color": colr}, hovertemplate=fmt + "<extra>" + esc(lab) + "</extra>"))
    fig.update_layout(height=height, template="plotly_white", font={"family": FONT, "size": 12, "color": INK}, hovermode="x unified",
                      margin={"l": 8, "r": 8, "t": 34 if title else 12, "b": 8},
                      title={"text": title, "font": {"size": 13}, "x": 0, "xanchor": "left"} if title else None,
                      showlegend=len(fig.data) > 1, legend={"orientation": "h", "y": 1.16, "x": 1, "xanchor": "right"},
                      xaxis={"type": "category", "showgrid": False, "tickangle": -45, "nticks": 12},
                      yaxis={"gridcolor": GRID, "rangemode": "tozero", "zeroline": False,
                             "tickformat": {"usd": "$,.0f", "count": ",.0f", "pct": ".1%", "days": ",.0f", "num": ",.1f"}[unit]})
    if unit in ("count", "days") and top <= 6:
        fig.update_yaxes(dtick=1, range=[0, max(top, 1) + 0.4])
    return fig


def flow_bars(df: pd.DataFrame, x: str, col_in: str, col_out: str, title: str = "", height: int = 300, lab_in: str = "money in",
              lab_out: str = "money out") -> go.Figure:
    """Money in and out over time: green bars above zero for money in, red bars below zero for money out."""
    fig = go.Figure()
    for col, lab, colr, sign in ((col_in, lab_in, FLOW_IN, 1), (col_out, lab_out, FLOW_OUT, -1)):
        if col not in df:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        fig.add_trace(go.Bar(x=df[x], y=sign * v, name=lab, marker={"color": colr, "line": {"width": 0}}, customdata=v,
                             hovertemplate="$%{customdata:,.0f}<extra>" + esc(lab) + "</extra>"))
    fig.update_layout(height=height, template="plotly_white", font={"family": FONT, "size": 12, "color": INK}, hovermode="x unified",
                      barmode="relative", bargap=0.25, margin={"l": 8, "r": 8, "t": 34 if title else 12, "b": 8},
                      title={"text": title, "font": {"size": 13}, "x": 0, "xanchor": "left"} if title else None,
                      showlegend=True, legend={"orientation": "h", "y": 1.16, "x": 1, "xanchor": "right"},
                      xaxis={"type": "category", "showgrid": False, "tickangle": -45, "nticks": 12},
                      yaxis={"gridcolor": GRID, "zeroline": True, "zerolinecolor": MUTED, "zerolinewidth": 1, "tickformat": "$,.0f"})
    return fig


TL_STATE_LABEL = {"on schedule": "on schedule", "late or overdue": "late or overdue", "stopped": "stopped", "casual": "no longer regular"}


def payment_timeline(rows: pd.DataFrame, days: pd.DataFrame, first_day: str, last_day: str, title: str = "") -> go.Figure:
    """An event plot of payment days: one row per stream, one tick per payment day, coloured by the stream's current
    state; the cadence and state are written at the right end of each row.
    rows: one row per stream in display order (top first) with cust, dir, other, label, cadence, state, s12.
    days: day, cust, dir, other, amt, n_txn."""
    fig = go.Figure()
    n = len(rows)
    R = rows.reset_index(drop=True).copy()
    R["y"] = np.arange(n)[::-1]
    D = days.merge(R[["cust", "dir", "other", "y", "state", "label"]], on=["cust", "dir", "other"]) if len(days) else \
        pd.DataFrame(columns=["day", "amt", "n_txn", "y", "state", "label"])
    for stt in ["on schedule", "late or overdue", "stopped", "casual"]:
        d = D[D.state == stt]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d.day, y=d.y, mode="markers", name=TL_STATE_LABEL[stt],
            marker={"symbol": "line-ns", "size": 15, "line": {"width": 2, "color": STATE_COLOR[stt]}, "color": STATE_COLOR[stt]},
            customdata=np.stack([d.label.map(esc), d.amt, d.n_txn], axis=1),
            hovertemplate="%{customdata[0]}<br>%{x|%Y-%m-%d}: $%{customdata[1]:,.0f} in %{customdata[2]:,.0f} payment(s)<extra></extra>"))
    end = pd.Timestamp(last_day)
    for r in R.itertuples():
        fig.add_annotation(x=end, y=r.y, xref="x", yref="y", xanchor="left", xshift=8, showarrow=False,
                           text=esc(f"{r.cadence or '-'} · {TL_STATE_LABEL.get(r.state, r.state)}"), font={"size": 11, "color": MUTED})
    fig.add_vline(x=end, line={"color": MUTED, "width": 1})
    fig.add_annotation(x=end, y=n - 0.4, xref="x", yref="y", yanchor="bottom", xanchor="right", showarrow=False, text="data ends",
                       font={"size": 10, "color": MUTED})
    fig.update_layout(height=70 + 28 * max(n, 1) + 40, template="plotly_white", font={"family": FONT, "size": 12, "color": INK},
                      margin={"l": 8, "r": 160, "t": 34 if title else 12, "b": 8},
                      title={"text": title, "font": {"size": 13}, "x": 0, "xanchor": "left"} if title else None,
                      showlegend=True, legend={"orientation": "h", "y": -0.08, "x": 0, "yanchor": "top"},
                      xaxis={"type": "date", "range": [pd.Timestamp(first_day) - pd.Timedelta(days=3), end + pd.Timedelta(days=3)],
                             "showgrid": True, "gridcolor": GRID, "tickformat": "%Y-%m"},
                      yaxis={"tickvals": list(R.y), "ticktext": [esc(_short(t, 48)) for t in R.label], "range": [-0.7, n - 0.3],
                             "showgrid": True, "gridcolor": "#f1f0ec", "zeroline": False, "fixedrange": True})
    return fig


def deposit_chart(df: pd.DataFrame, x: str, bar, lines, title: str = "", height: int = 320) -> go.Figure:
    """Deposits: bars for the monthly (month-end) balance, lines for the other balance measures.
    bar: (column, label); lines: [(column, label, colour)]."""
    fig = go.Figure()
    if bar[0] in df:
        fig.add_trace(go.Bar(x=df[x], y=df[bar[0]], name=bar[1], marker={"color": "#86b6ef", "line": {"width": 0}},
                             hovertemplate="$%{y:,.0f}<extra>" + esc(bar[1]) + "</extra>"))
    for col, lab, colr in lines:
        if col in df:
            fig.add_trace(go.Scatter(x=df[x], y=df[col], mode="lines+markers", name=lab, line={"width": 2, "color": colr},
                                     marker={"size": 5, "color": colr}, hovertemplate="$%{y:,.0f}<extra>" + esc(lab) + "</extra>"))
    fig.update_layout(height=height, template="plotly_white", font={"family": FONT, "size": 12, "color": INK}, hovermode="x unified",
                      bargap=0.25, margin={"l": 8, "r": 8, "t": 34 if title else 12, "b": 8},
                      title={"text": title, "font": {"size": 13}, "x": 0, "xanchor": "left"} if title else None,
                      showlegend=len(fig.data) > 1, legend={"orientation": "h", "y": 1.16, "x": 1, "xanchor": "right"},
                      xaxis={"type": "category", "showgrid": False, "tickangle": -45, "nticks": 12},
                      yaxis={"gridcolor": GRID, "rangemode": "tozero", "zeroline": False, "tickformat": "$,.0f"})
    return fig


def export_html(fig: go.Figure, title: str) -> bytes:
    """The network as one self-contained interactive HTML file (hover and zoom keep working; no internet needed)."""
    f = go.Figure(fig)
    f.update_layout(title={"text": esc(title), "font": {"size": 15}, "x": 0.01, "xanchor": "left"}, margin={"l": 8, "r": 8, "t": 48, "b": 8},
                    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=None, autosize=True)
    return f.to_html(include_plotlyjs=True, full_html=True, default_height="92vh",
                     config={"displaylogo": False, "scrollZoom": True, "toImageButtonOptions": {"format": "png", "scale": 2}}).encode("utf-8")


def net_config(filename: str) -> dict:
    """Chart toolbar of the network: a camera button that saves a PNG (twice the screen resolution) and a reset-view button."""
    return {"displayModeBar": True, "displaylogo": False, "scrollZoom": True, "modeBarButtons": [["toImage", "resetScale2d"]],
            "toImageButtonOptions": {"format": "png", "filename": filename, "scale": 2}}


def show(fig, **kw):
    return st.plotly_chart(fig, **WIDE, config={"displayModeBar": False}, **kw)
