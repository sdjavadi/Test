"""
Data Center Network Explorer: workbook reader, matching to the payment data, queries and graph building.
No Streamlit inside, so the dev team can wrap it in FastAPI as is.

    read_workbook       the relationship tabs of the data center workbook -> one row per workbook line
    match_workbook      workbook Power IDs -> PNC customers; workbook names -> outside counterparties (name key)
    load_ego            payments around a selection: who pays it, who it pays (pair table), names, credit snapshot
    load_streams        regular payment streams of the same pairs (stored periodicity)
    build_graph         nodes, edges and the full neighbour table for the network picture
    customer_* / cpty_* queries behind the customer page and the counterparty page

A selection ("focus") is a set of PNC customers (mdm_id) and / or outside counterparties (ent_id). The payment data
sees a company three ways: through its PNC account (ids), as an outside account matched by name, or both.

Column names that are reserved words in Impala (month, dir, scope) are always written in backticks. No free text
from the UI reaches SQL: ids are checked against a fixed pattern and search words are reduced to letters and digits.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import logging
import math
import os
import pickle
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger("dc_network")

# =============================================================================== configuration (check on the first run)
DB = "bdahd01p_dlcdi1_cdi_tm"
# Rebuild pass (2026-11): the app reads the _v5 tables. Each name is a list: the first one that can be read is used,
# so the app keeps working against the older tables until they are dropped. use_tables() sets the T_* names below.
TABLE_CHOICES = {
    "cdim":       ["pkg_cust_dim_v5", "pkg_cust_dim"],                          # mdm_id, power ids, name, party type, NAICS
    "pair":       ["pkg_cust_pair_month_v5", "pkg_cust_pair_month_v4"],         # customer x dir x scope x other; dir is the CUSTOMER's view
    "cust_met":   ["pkg_cust_metrics_monthly_v5", "pkg_cust_metrics_monthly_v4"],   # customer x month payment profile
    "cpty_met":   ["pkg_cpty_metrics_monthly_v5", "pkg_cpty_metrics_monthly"],  # counterparty entity x month; _in = it receives from PNC customers
    "map":        ["pkg_cpty_entity_map_v5", "pkg_cpty_entity_map_v2"],         # account id (cpty_id) -> ent_l2
    "ent_dim":    ["pkg_cpty_entity_dim_v5", "pkg_cpty_entity_dim"],            # entity: name, name_class, name_group (optional)
    "cpty_month": ["pkg_cpty_month"],                                           # account id x month: cpty_name, fi, amount, n_txn
    "fi_routing": ["pkg_fi_routing_v5", "pkg_fi_routing"],                      # routing number -> fi_canonical
    "fi_names":   ["pkg_fi_name_map_v5", "pkg_fi_name_map"],                    # fi_raw -> fi_canonical
    "tm":         ["pkg_tm_cust_month"],                                        # power id x month: DHE, PD, past due, watchlist ...
    "dep":        ["pkg_dep_cust_month"],                                       # power id x month: deposit balances (optional)
    "reg":        ["pkg_cust_reg_stream_v5", "pkg_cust_reg_stream"],            # regular payment streams: customer x dir x side x other x month
    # network metrics F3 (optional; each part of the app hides when missing)
    "net_cust":   ["pkg_cust_net_snapshot"],                                    # customer x window: PageRank, trophic level, community ...
    "net_cpty":   ["pkg_cpty_net_snapshot"],                                    # outside entity x window: PNC-slice position, bridge, stress
    "net_local":  ["pkg_cust_net_monthly"],                                     # customer x month: stress, exposure, turnover, tie age
    "daily":      ["pkg_edge_daily"],                                           # payment days (txn_date, src_id, dst_id, amount): payment timelines
}
T_CDIM, T_PAIR, T_CUST_MET, T_CPTY_MET, T_MAP, T_ENT_DIM = (f"{DB}.{TABLE_CHOICES[k][0]}" for k in ("cdim", "pair", "cust_met", "cpty_met", "map", "ent_dim"))
T_CPTY_MONTH, T_FI_ROUTING, T_FI_NAMES, T_TM, T_DEP, T_REG = (f"{DB}.{TABLE_CHOICES[k][0]}" for k in ("cpty_month", "fi_routing", "fi_names", "tm", "dep", "reg"))
T_NET_CUST, T_NET_CPTY, T_NET_LOCAL, T_DAILY = (f"{DB}.{TABLE_CHOICES[k][0]}" for k in ("net_cust", "net_cpty", "net_local", "daily"))
_TVAR = {"cdim": "T_CDIM", "pair": "T_PAIR", "cust_met": "T_CUST_MET", "cpty_met": "T_CPTY_MET", "map": "T_MAP", "ent_dim": "T_ENT_DIM",
         "cpty_month": "T_CPTY_MONTH", "fi_routing": "T_FI_ROUTING", "fi_names": "T_FI_NAMES", "tm": "T_TM", "dep": "T_DEP",
         "reg": "T_REG", "net_cust": "T_NET_CUST", "net_cpty": "T_NET_CPTY", "net_local": "T_NET_LOCAL", "daily": "T_DAILY"}
IMPALA = {"dsn": "DSN=bdpimp04-impala;", "pool": "root.CIB-AMG_Impala", "conn_options": {"SocketTimeout": 0}}

PERIOD_LENGTHS = [3, 6, 12, 24]
DEFAULT_LEN = 12
NAME_MONTHS = 12          # counterparty names are searched in the last N months of counterparty metrics
REG_LOOKBACK = 12         # months of stored streams read back from the end of the period (lower it if this read is slow)
MAX_IDS = 4000            # ids per IN list; longer lists are split into several queries
MAX_FOCUS_IDS = 4000      # customers / counterparties behind one selection (larger selections are cut, with a note)
MAX_EGO_ROWS = 250_000    # safety cap on pairs pulled for one selection (largest by dollars kept)
NAME_CAP = 12_000         # neighbours looked up by name (largest by dollars); the rest show their id
HUB_TIER = 2              # counterparties at this hub tier or above count as hubs (P99.9 of reach or dollars)
MAX_DC_WITH = 12          # data centers drawn with a party by "Show it with these data centers"
PIN_CAP = 60              # workbook parties always shown, beyond the top-N neighbours
WB_ONLY_CAP = 25          # workbook parties with no payments drawn as hollow nodes
NAME_CUST_MAX_FAMILIES = 3  # a workbook name matched to PNC customers of more families than this is left unmatched
CACHE_DIR = os.environ.get("DC_APP_CACHE", "cache")   # name-match results per workbook and cached reads (hold client names)
TIMELINE_TOP = 20         # streams drawn on a payment timeline (largest 12-month dollars first)

DEFAULT_DC_IDS = {"DCM9999999", "DCC9999999"}        # the workbook's "Default DC" bucket
REAL = "Power ID"
LEGAL = ["INC", "INCORPORATED", "LLC", "LP", "LLP", "LTD", "LIMITED", "CORP", "CORPORATION", "CO", "COMPANY", "PLC",
         "NA", "SA", "GMBH"]

STATES = ["on schedule", "late or overdue", "stopped", "casual"]
CADENCE_GAP = {"daily": 1, "weekly": 7, "biweekly": 14, "monthly": 30, "quarterly": 91}

_SAFE_ID = re.compile(r"^[^'\"\\;\x00-\x1f]{1,200}$")
_MONTH = re.compile(r"^\d{4}-\d{2}$")


# =============================================================================== Impala access
SQL_HOOK = None           # set by the app: called with (what, table) before each query, to show what is being read
_FROM_RX = re.compile(r"\bFROM\s+([A-Za-z0-9_]+\.([A-Za-z0-9_]+))", re.I)


def run_sql(sql: str, tag: str = "") -> pd.DataFrame:
    """One read-only Impala query through dbi; column names come back lower case."""
    import dbi
    t0 = time.time()
    if SQL_HOOK is not None:
        m = _FROM_RX.search(sql)
        try:
            SQL_HOOK(tag, m.group(2) if m else "")
        except Exception:  # noqa: BLE001  (the status line must never break a read)
            pass
    df = dbi.db_get_query(sql, **IMPALA)
    df.columns = [str(c).lower().split(".")[-1] for c in df.columns]
    log.info("sql %-22s %6.1fs %8d rows", tag, time.time() - t0, len(df))
    return df


def table_columns(table: str):
    """Column names of a table, or None when it cannot be read."""
    try:
        d = run_sql(f"DESCRIBE {table}", "describe")
    except Exception as e:  # noqa: BLE001
        log.warning("describe %s failed: %s", table, e)
        return None
    names = [str(v).strip().lower() for v in d.iloc[:, 0].tolist()]
    return {n for n in names if n and not n.startswith("#")}


def table_months(table: str) -> list:
    """Months present in a table partitioned by month (row counts come from file footers, so this is quick)."""
    d = run_sql(f"SELECT `month` AS m, COUNT(*) AS n FROM {table} GROUP BY `month`", "months")
    return sorted(str(m) for m in d.m.dropna().tolist() if _MONTH.match(str(m)))


def resolve_tables() -> tuple:
    """For every table key: the first candidate whose columns can be read, and those columns. Sets the T_* names.
    Returns ({key: full table name}, {key: set of columns or None})."""
    names, cols = {}, {}
    for k, cands in TABLE_CHOICES.items():
        names[k], cols[k] = f"{DB}.{cands[0]}", None
        for t in cands:
            c = table_columns(f"{DB}.{t}")
            if c:
                names[k], cols[k] = f"{DB}.{t}", c
                break
    use_tables(names)
    return names, cols


def use_tables(names: dict) -> None:
    g = globals()
    for k, v in names.items():
        if k in _TVAR:
            g[_TVAR[k]] = v


def safe_ids(values) -> list:
    """Distinct ids that are safe to place in a SQL string literal (others are dropped and logged)."""
    out, bad = [], 0
    for v in dict.fromkeys(str(x) for x in values if x is not None and x == x):
        if _SAFE_ID.match(v):
            out.append(v)
        else:
            bad += 1
    if bad:
        log.warning("%d ids left out of a query (unexpected characters)", bad)
    return out


def _in(values) -> str:
    return ", ".join("'" + v + "'" for v in values)


def _chunks(values, n=MAX_IDS):
    values = list(values)
    return [values[i:i + n] for i in range(0, len(values), n)]


def _m(month: str) -> str:
    if not _MONTH.match(str(month)):
        raise ValueError(f"bad month {month!r}")
    return str(month)


def _num(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _str(df: pd.DataFrame, cols) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(lambda v: None if v is None or v != v else str(v)).astype(object)
    return df


def _pick(cols, wanted) -> list:
    """The wanted columns that exist."""
    return [c for c in wanted if cols and c in cols]


# =============================================================================== months
def add_months(month: str, k: int) -> str:
    y, m = int(month[:4]), int(month[5:7])
    i = y * 12 + (m - 1) + k
    return f"{i // 12}-{i % 12 + 1:02d}"


def month_range(first: str, last: str) -> list:
    out, m = [], first
    while m <= last:
        out.append(m)
        m = add_months(m, 1)
    return out


def period(end: str, n: int) -> tuple:
    """(first month, last month) of an n-month period ending at `end`."""
    return add_months(end, -(n - 1)), end


# =============================================================================== workbook
def _txt(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if np.isnan(v):
            return None
        return str(int(v)) if v.is_integer() else repr(v)
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()[:10]
    s = str(v).strip()
    return s if s else None


def _norm(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else re.sub(r"\s+", " ", str(v)).strip().lower()


def clean_id(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().upper()
    if not s:
        return None
    return s.zfill(10) if (s.isdigit() and len(s) < 10) else s


def id_kind(s) -> str:
    if not isinstance(s, str):
        return "blank"
    if s in DEFAULT_DC_IDS:
        return "Default DC"
    if re.fullmatch(r"\d{10}", s):
        return REAL
    for p in ("DCM", "DCC", "XX"):
        if s.startswith(p):
            return p
    return "other"


def parse_amt(v) -> float:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = re.sub(r"[$,\s]", "", str(v))
    if s in ("", "-"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


_LEGAL_RX = " (?:" + "|".join(LEGAL) + ")(?= )"


# Words written two ways (applied before legal words go; single spaces). Draft 7: "PNC Bank, National Association"
# (workbook) = "PNC BANK NATIONAL ASSN" (payments); "The Toronto-Dominion Bank" = "TORONTO DOMINION BANK".
KEY_SYNONYMS = [(" NATIONAL ASSOCIATION ", " NA "), (" NATIONAL ASSN ", " NA "), (" NATL ASSN ", " NA "), (" ASSN ", " ASSOCIATION "),
                (" NATL ", " NATIONAL "), (" INTL ", " INTERNATIONAL "), (" SVCS ", " SERVICES "), (" MFG ", " MANUFACTURING ")]
KEY_VERSION = 2           # part of the name-match cache key: a change of the key rule rebuilds the match


def name_key(v):
    """Company-name key: upper case, brackets / punctuation / a leading THE / legal words removed, common abbreviations
    written out, no spaces."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = re.sub(r"\(.*?\)", " ", str(v).upper())
    s = s.replace(".", "").replace("&", " AND ")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = " " + re.sub(r" +", " ", s).strip() + " "
    s = re.sub(r"^ THE ", " ", s)
    for a, b in KEY_SYNONYMS:
        s = s.replace(a, b)
    s = re.sub(_LEGAL_RX, "", s).replace(" ", "")
    return s if s else None


def sql_name_key(col: str) -> str:
    """The same key as name_key, as an Impala expression (no look-ahead: spaces are doubled before legal words go)."""
    s = f"upper({col})"
    s = f"regexp_replace({s}, '[(][^)]*[)]', ' ')"
    s = f"regexp_replace({s}, '[.]', '')"
    s = f"regexp_replace({s}, '&', ' AND ')"
    s = f"regexp_replace({s}, '[^A-Z0-9 ]', ' ')"
    s = f"concat(' ', trim(regexp_replace({s}, ' +', ' ')), ' ')"
    s = f"regexp_replace({s}, '^ THE ', ' ')"
    for a, b in KEY_SYNONYMS:
        s = f"replace({s}, '{a}', '{b}')"
    s = f"regexp_replace({s}, ' ', '  ')"
    s = f"regexp_replace({s}, ' ({'|'.join(LEGAL)}) ', '')"
    return f"regexp_replace({s}, ' ', '')"


_FIELD_RULES = [("master_id", lambda h: "master power" in h),
                ("master_name", lambda h: "master name" in h),
                ("dc_id", lambda h: h.startswith("datacenter customer power")),
                ("dc_name", lambda h: h.startswith("datacenter customer name")),
                ("so_id", lambda h: h.startswith("second order power")),
                ("so_name", lambda h: h.startswith("second order customer name")),
                ("so_type", lambda h: h.startswith("second order relationship type")),
                ("so_amount", lambda h: h.startswith("second order loan amount")),
                # v6: relationship %, its assignment and off-balance sheet (empty when the tab has no such column)
                ("so_pct_raw", lambda h: h.startswith("second order relationship %")),
                ("so_assign", lambda h: h.startswith("second order relationship assignment")),
                ("so_loan_type", lambda h: h.startswith("second order loan type")),
                ("so_offbs_raw", lambda h: h.startswith("second order off")),
                ("pnc_flag", lambda h: "pnc flag" in h)]


def _find_header(df: pd.DataFrame, keys, max_rows: int = 15):
    for i in range(min(max_rows, len(df))):
        cells = [_norm(v) for v in df.iloc[i].tolist()]
        if all(any(k in c for c in cells) for k in keys):
            return i
    return None


def parse_pct(v) -> float:
    """Relationship %: '19%', '0.19', '19' -> 0.19; UKN, blank and text -> NaN. Values above 100% are kept (the
    workbook has a few) and flagged by the caller."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip().replace(",", "")
    has_pct = s.endswith("%")
    s = s.rstrip("%").strip()
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return x / 100 if (has_pct or x > 1) else x


def read_workbook(src) -> pd.DataFrame:
    """Every relationship tab of the workbook (a path or the file's bytes), one row per workbook line.
    Columns are found by header text, so their order may differ per tab."""
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, data_only=True)
    frames = []
    for ws in wb.worksheets:
        used = [(r, c) for (r, c), cell in getattr(ws, "_cells", {}).items() if cell.value is not None]
        if not used:
            continue
        nr, nc = max(r for r, _ in used), max(c for _, c in used)
        df = pd.DataFrame([[_txt(v) for v in r] for r in ws.iter_rows(min_row=1, max_row=nr, max_col=nc, values_only=True)])
        hdr = _find_header(df, ["master power", "second order"])
        if hdr is None:
            continue
        heads = [_norm(v) for v in df.iloc[hdr].tolist()]
        body = df.iloc[hdr + 1:].dropna(how="all")
        out = pd.DataFrame({"tab": ws.title, "excel_row": (body.index + 1).astype(int)}, index=body.index)
        for f, test in _FIELD_RULES:
            j = next((j for j, h in enumerate(heads) if test(h)), None)
            out[f] = body.iloc[:, j].astype(object) if j is not None else None
        frames.append(out)
    if not frames:
        raise ValueError("No relationship tab found (looked for 'Master Power ID' and 'Second Order' headers).")
    E = pd.concat(frames, ignore_index=True)
    for c in ("master_id", "dc_id", "so_id"):
        E[c] = E[c].map(clean_id).astype(object)
    for c in ("master_name", "dc_name", "so_name"):
        E[c] = E[c].map(lambda v: v if isinstance(v, str) and v.strip() else None).astype(object)
    E["amount"] = E.so_amount.map(parse_amt)
    E["type"] = E.so_type.map(lambda v: str(v).strip().title() if isinstance(v, str) and v.strip() else "(blank)")
    E["pct"] = E.so_pct_raw.map(parse_pct)
    E["offbs"] = E.so_offbs_raw.map(parse_amt)
    E["amount_kind"] = [amount_kind(t, lt, tab) for t, lt, tab in zip(E.type, E.so_loan_type, E.tab)]
    return E.drop(columns=["so_type", "so_amount", "so_pct_raw", "so_offbs_raw"])


def amount_kind(rel_type: str, loan_type, tab: str) -> str:
    """What the workbook figure on a line measures. It differs by tab and type (payments in TDH, commitments for
    lenders, a tenant's revenue, MW of power), so figures of different kinds are never added together."""
    lt = str(loan_type or "").strip().lower()
    t = str(tab or "").strip().upper()
    if "mw" in lt:
        return "MW"
    if t.startswith("TDH"):
        return "payments"
    if rel_type == "Financing":
        return "commitment"
    if rel_type == "Customer" and t.startswith("OFFERING"):
        return "tenant revenue"
    if t.startswith("SCORECARD") or t.startswith("SURVEY"):
        return "exposure"
    return "other"


WB_TYPES = ["Customer", "Supplier", "Financing", "Equity", "Data Center"]     # display order of relationship types
ROLES = [("Data center parent", "master_id", "master_name"), ("Data center entity", "dc_id", "dc_name"),
         ("Second-order party", "so_id", "so_name")]


def parties(E: pd.DataFrame) -> pd.DataFrame:
    """One row per workbook id (the 'Default DC' bucket left out): name, id kind, roles, tabs, relationship types."""
    parts = []
    for role, ic, nc in ROLES:
        d = E[[ic, nc, "tab", "type"]].rename(columns={ic: "id", nc: "name"}).dropna(subset=["id"])
        d = d.assign(role=role, type=d.type if role == "Second-order party" else None)
        parts.append(d)
    N = pd.concat(parts, ignore_index=True)
    N["kind"] = N.id.map(id_kind)
    N = N[N.kind != "Default DC"]
    if N.empty:
        return pd.DataFrame(columns=["id", "name", "kind", "roles", "tabs", "types", "rows", "gkey"])
    g = N.groupby("id", sort=False)
    P = pd.DataFrame({
        "name": g.name.agg(lambda s: next((v for v in s if isinstance(v, str)), None)),
        "kind": g.kind.first(),
        "roles": g.role.agg(lambda s: tuple(r for r, _, _ in ROLES if r in set(s))),
        "tabs": g.tab.agg(lambda s: tuple(dict.fromkeys(s))),
        "types": g.type.agg(lambda s: tuple(sorted({v for v in s if isinstance(v, str)}))),
        "rows": g.size()}).reset_index()
    P["name"] = P.name.where(P.name.notna(), P.id)
    # the same company can carry several ids across tabs (a Power ID in one, a made-up id in another): gkey groups them
    P["gkey"] = [name_key(n) or i for n, i in zip(P.name, P.id)]
    return P


# =============================================================================== matching the workbook to the payment data
@dataclass
class Match:
    """Workbook ids resolved against the payment data."""
    idmap: pd.DataFrame       # pid, level (customer | master | family), mdm_id, customer_pwr_id, master_pwr_id, customer_name
    ent: pd.DataFrame         # name_key, ent_id, ent_name, amt, n_cust, hub_tier, name_class
    keys: pd.DataFrame        # id, key, src (workbook name | PKG name)
    name_months: tuple        # months of counterparty metrics searched for names

    def __post_init__(self):
        im = self.idmap
        tup = lambda s: tuple(dict.fromkeys(s))  # noqa: E731
        # customer: the Power ID itself; own: plus customers that name it as their parent; family: plus its siblings
        self.mdm_cust = im[im.level == "customer"].groupby("pid").mdm_id.agg(tup).to_dict()
        self.mdm_own = im[im.level != "family"].groupby("pid").mdm_id.agg(tup).to_dict()
        self.mdm_family = im.groupby("pid").mdm_id.agg(tup).to_dict()
        k2e = self.ent.groupby("name_key").ent_id.agg(lambda s: tuple(dict.fromkeys(s))).to_dict()
        self.ent_of = {}
        for i, k in zip(self.keys.id, self.keys.key):
            if k in k2e:
                self.ent_of.setdefault(i, {}).update(dict.fromkeys(k2e[k]))
        self.ent_of = {i: tuple(v) for i, v in self.ent_of.items()}
        self.wb_of_mdm, self.wb_of_ent = {}, {}
        for pid, ms in self.mdm_own.items():
            for m in ms:
                self.wb_of_mdm.setdefault(m, set()).add(pid)
        for i, es in self.ent_of.items():
            for e in es:
                self.wb_of_ent.setdefault(e, set()).add(i)

    def status(self, wb_id: str) -> str:
        a, b = wb_id in self.mdm_own, wb_id in self.ent_of
        if a and b:
            return "PNC customer + outside account"
        if a:
            lv = set(self.idmap.loc[self.idmap.pid == wb_id, "level"])
            return "PNC customer (name match)" if lv == {"name"} else "PNC customer"
        if b:
            return "Outside account (name match)"
        return "Not in the payment data"


def power_id_sql(pids, cols) -> str:
    extra = "".join(f", {c}" for c in _pick(cols, ["party_type", "naics_desc", "is_tm"]))
    return f"""
SELECT CAST(mdm_id AS STRING) AS mdm_id, CAST(customer_pwr_id AS STRING) AS customer_pwr_id,
       CAST(master_pwr_id AS STRING) AS master_pwr_id, customer_name{extra}
FROM {T_CDIM}
WHERE customer_pwr_id IN ({_in(pids)}) OR master_pwr_id IN ({_in(pids)})"""


def name_match_sql(keys, first: str, last: str, cols) -> str:
    opt = _pick(cols, ["n_cust_all", "hub_tier", "name_class"])
    amt = " + ".join(f"COALESCE(CAST({c} AS DOUBLE), 0)" for c in _pick(cols, ["amt_in", "amt_out"])) or "0"
    inner = "".join(f", {c}" for c in opt)
    outer = "".join(f", MAX({c}) AS {c}" for c in opt)
    return f"""
SELECT ent_id, ent_name, k AS name_key, SUM(amt) AS amt{outer}
FROM (SELECT CAST(ent_id AS STRING) AS ent_id, ent_name, {sql_name_key('ent_name')} AS k, {amt} AS amt{inner}
      FROM {T_CPTY_MET} WHERE `month` BETWEEN '{_m(first)}' AND '{_m(last)}') t
WHERE k IN ({_in(keys)})
GROUP BY ent_id, ent_name, k"""


def cust_name_sql(keys, cols) -> str:
    """PNC customers (organisations when party_type is known) whose name key is one of `keys`."""
    org = "WHERE party_type = 'O'" if cols and "party_type" in cols else ""
    return f"""
SELECT mdm_id, customer_pwr_id, master_pwr_id, customer_name, k AS name_key
FROM (SELECT CAST(mdm_id AS STRING) AS mdm_id, CAST(customer_pwr_id AS STRING) AS customer_pwr_id,
             CAST(master_pwr_id AS STRING) AS master_pwr_id, customer_name, {sql_name_key('customer_name')} AS k
      FROM {T_CDIM} {org}) t
WHERE k IN ({_in(keys)})"""


def _workbook_keys(E: pd.DataFrame, idmap: pd.DataFrame) -> pd.DataFrame:
    """Name keys for every workbook id: the name typed in the workbook, plus the PKG customer names of the same
    Power ID (whole family for data centers, the customer itself for second-order parties). A company with a
    Power ID may still be paid through an account at another bank, and then the payment data knows it by name."""
    rows = []
    for _, ic, nc in ROLES:
        d = E[[ic, nc]].dropna(subset=[ic]).drop_duplicates()
        rows.append(pd.DataFrame({"id": d[ic].values, "key": d[nc].map(name_key).values, "src": "workbook name"}))
    dc_ids = set(E.dc_id.dropna()) | set(E.master_id.dropna())
    so_ids = set(E.so_id.dropna())
    if len(idmap):
        a = idmap[idmap.pid.isin(dc_ids) & (idmap.level != "family")]
        b = idmap[idmap.pid.isin(so_ids) & (idmap.level == "customer")]
        for d in (a, b):
            rows.append(pd.DataFrame({"id": d.pid.values, "key": d.customer_name.map(name_key).values, "src": "PKG name"}))
    K = pd.concat(rows, ignore_index=True)
    K = K[~K.id.isin(DEFAULT_DC_IDS) & K.key.map(lambda k: isinstance(k, str) and len(k) >= 3)]
    return K.sort_values("src", ascending=False).drop_duplicates(["id", "key"]).reset_index(drop=True)


def match_workbook(E: pd.DataFrame, last_month: str, progress=None, use_cache: bool = True) -> Match:
    """Resolve every workbook id. The name search reads NAME_MONTHS months of counterparty metrics, which is the
    slow step, so its result is kept on disk per workbook content and month."""
    say = progress or (lambda *_: None)
    ids = sorted(set(E.master_id.dropna()) | set(E.dc_id.dropna()) | set(E.so_id.dropna()))
    pids = safe_ids(i for i in ids if id_kind(i) == REAL)
    first = add_months(last_month, -(NAME_MONTHS - 1))
    sig = hashlib.sha1(repr((sorted(zip(E.master_id.astype(str), E.master_name.astype(str), E.dc_id.astype(str),
                                        E.dc_name.astype(str), E.so_id.astype(str), E.so_name.astype(str))),
                             first, last_month, LEGAL, KEY_VERSION, T_CDIM, T_CPTY_MET)).encode()).hexdigest()[:16]
    path = os.path.join(CACHE_DIR, f"match_{sig}.pkl")
    if use_cache and os.path.exists(path):
        try:
            with open(path, "rb") as f:
                d = pickle.load(f)
            return Match(d["idmap"], d["ent"], d["keys"], (first, last_month))
        except Exception as e:  # noqa: BLE001
            log.warning("match cache unreadable (%s): rebuilding", e)

    say(f"Looking up {len(pids):,} Power IDs")
    cdim_cols = table_columns(T_CDIM) or set()
    parts = [run_sql(power_id_sql(ch, cdim_cols), "power ids") for ch in _chunks(pids)]
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name"])
    raw = _str(raw, ["mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name"]).drop_duplicates("mdm_id")
    pset = set(pids)
    # families: customers under the same parent as a workbook customer (the parent itself may not be in the workbook)
    masters = safe_ids(set(raw.loc[raw.customer_pwr_id.isin(pset), "master_pwr_id"].dropna()) - pset)
    if masters:
        say(f"Reading the corporate families of {len(masters):,} parents")
        more = pd.concat([run_sql(power_id_sql(ch, cdim_cols), "families") for ch in _chunks(masters)], ignore_index=True)
        raw = pd.concat([raw, _str(more, ["mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name"])], ignore_index=True).drop_duplicates("mdm_id")
    a = raw[raw.customer_pwr_id.isin(pset)].assign(pid=lambda d: d.customer_pwr_id, level="customer")
    b = raw[raw.master_pwr_id.isin(pset) & (raw.master_pwr_id != raw.customer_pwr_id)].assign(pid=lambda d: d.master_pwr_id, level="master")
    sib = a[["pid", "master_pwr_id"]].dropna().drop_duplicates().merge(raw, on="master_pwr_id").assign(level="family")
    idmap = pd.concat([a, b, sib], ignore_index=True).drop_duplicates(["pid", "mdm_id"]).reset_index(drop=True)

    K = _workbook_keys(E, idmap)
    keys = safe_ids(sorted(K.key.unique()))
    # PNC customers by name, for workbook ids with no Power ID match (XX / DCM placeholders, or a Power ID not found):
    # "PNC Bank, National Association" is a PNC customer although the workbook gives it a placeholder id
    found = set(idmap.pid)
    nk = safe_ids(sorted(K.loc[~K.id.isin(found), "key"].unique()))
    if nk:
        say(f"Searching {len(nk):,} company names among PNC customers")
        cm = pd.concat([run_sql(cust_name_sql(ch, cdim_cols), "customer names") for ch in _chunks(nk, 6000)], ignore_index=True)
        cm = _str(cm, ["mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name", "name_key"])
        fam_ = cm.master_pwr_id.where(cm.master_pwr_id.notna(), cm.customer_pwr_id).fillna(cm.mdm_id)
        nfam = fam_.groupby(cm.name_key).nunique()
        cm = cm[cm.name_key.map(nfam).fillna(0) <= NAME_CUST_MAX_FAMILIES]       # a name shared by many families is too vague
        add = K.loc[~K.id.isin(found), ["id", "key"]].merge(cm, left_on="key", right_on="name_key")
        if len(add):
            add = add.assign(pid=add.id, level="name")[["pid", "mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name", "level"]]
            idmap = pd.concat([idmap, add], ignore_index=True).drop_duplicates(["pid", "mdm_id"]).reset_index(drop=True)
    say(f"Searching {len(keys):,} company names among outside counterparties ({first} to {last_month}). "
        "The first time for a workbook this can take a few minutes; it is remembered afterwards")
    met_cols = table_columns(T_CPTY_MET) or set()
    parts = [run_sql(name_match_sql(ch, first, last_month, met_cols), "name match") for ch in _chunks(keys, 6000)]
    ent = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ent_id", "ent_name", "name_key", "amt"])
    ent = _num(_str(ent, ["ent_id", "ent_name", "name_key", "name_class"]), ["amt", "n_cust_all", "hub_tier"])
    for c in ("n_cust_all", "hub_tier", "name_class"):
        if c not in ent:
            ent[c] = np.nan if c != "name_class" else None
    ent = ent.rename(columns={"n_cust_all": "n_cust"}).sort_values("amt", ascending=False).reset_index(drop=True)
    if use_cache:
        try:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump({"idmap": idmap, "ent": ent, "keys": K}, f)
        except Exception as e:  # noqa: BLE001
            log.warning("match cache not written: %s", e)
    return Match(idmap, ent, K, (first, last_month))


# =============================================================================== a selection
@dataclass(frozen=True)
class Focus:
    key: str                  # stable id of the selection ("wbp|<master id>", "cust|<mdm>", "fam|<master pwr>", "ent|<id>")
    label: str
    mdm: tuple = ()           # PNC customers behind it
    ent: tuple = ()           # outside counterparties behind it
    wb_ids: tuple = ()        # workbook ids it stands for
    cut: bool = False         # True when the id lists were cut at MAX_FOCUS_IDS
    side: str = ""            # pnc = PNC customers only; out = outside accounts only; none = not in the payment data

    @property
    def is_pnc(self) -> bool:
        return bool(self.mdm) and not self.ent


def _cap(values):
    v = tuple(dict.fromkeys(values))
    return v[:MAX_FOCUS_IDS], len(v) > MAX_FOCUS_IDS


SIDE_LABEL = {"pnc": "PNC", "out": "outside"}


def focus_split(key: str, label: str, ids, M: Match, family: bool = True) -> list:
    """A workbook company as selected nodes. PNC customers and outside accounts are never mixed: the company becomes
    a PNC node (its customers, grouped by family when asked) and / or an outside node (its accounts at other banks,
    matched by name). A company found neither way is one placeholder node, so its workbook relationships still show.
    Keys: <key>|pnc, <key>|out, <key>|none."""
    ids = [i for i in dict.fromkeys(ids) if i not in DEFAULT_DC_IDS]
    src = M.mdm_family if family else M.mdm_cust
    mdm, c1 = _cap(m for i in ids for m in src.get(i, ()))
    ent, c2 = _cap(e for i in ids for e in M.ent_of.get(i, ()))
    out = []
    if mdm:
        out.append(Focus(f"{key}|pnc", f"{label} ({SIDE_LABEL['pnc']})", mdm, (), tuple(ids), c1, "pnc"))
    if ent:
        out.append(Focus(f"{key}|out", f"{label} ({SIDE_LABEL['out']})", (), ent, tuple(ids), c2, "out"))
    if not out:
        out.append(Focus(f"{key}|none", label, (), (), tuple(ids), False, "none"))
    return out


def companion_key(key: str):
    """The other side of a workbook company: <key>|pnc <-> <key>|out."""
    base, _, side = key.rpartition("|")
    return f"{base}|out" if side == "pnc" else f"{base}|pnc" if side == "out" else None


def focus_parent_ids(master_id: str, E: pd.DataFrame) -> list:
    """A data center parent with every borrowing entity listed under it in the workbook."""
    return [master_id] + [i for i in dict.fromkeys(E.loc[E.master_id == master_id, "dc_id"].dropna()) if i not in DEFAULT_DC_IDS]


# =============================================================================== customers: lookups and search
def cust_attr_sql(where: str, cdim_cols, tm_cols, tm_month) -> str:
    d_opt = _pick(cdim_cols, ["party_type", "naics_desc", "is_tm"])
    t_opt = _pick(tm_cols, ["dhe", "pd_grade_now", "pd_pct_now", "is_default", "past_due_days", "watchlist_exposure"]) if tm_month else []
    sel = "".join(f", d.{c}" for c in d_opt) + "".join(f", t.{c}" for c in t_opt)
    join = (f"LEFT JOIN (SELECT CAST(customer_pwr_id AS STRING) AS pwr{''.join(', ' + c for c in t_opt)} FROM {T_TM} "
            f"WHERE `month` = '{_m(tm_month)}') t ON t.pwr = CAST(d.customer_pwr_id AS STRING)") if t_opt else ""
    return f"""
SELECT CAST(d.mdm_id AS STRING) AS mdm_id, d.customer_name, CAST(d.customer_pwr_id AS STRING) AS customer_pwr_id,
       CAST(d.master_pwr_id AS STRING) AS master_pwr_id{sel}
FROM {T_CDIM} d {join}
WHERE {where}"""


_CUST_COLS = ["mdm_id", "customer_name", "customer_pwr_id", "master_pwr_id", "party_type", "naics_desc", "is_tm", "dhe",
              "pd_grade_now", "pd_pct_now", "is_default", "past_due_days", "watchlist_exposure"]


def _prep_cust(df: pd.DataFrame) -> pd.DataFrame:
    for c in _CUST_COLS:
        if c not in df:
            df[c] = None if c in ("party_type", "naics_desc", "pd_grade_now") else np.nan
    df = _str(df, ["mdm_id", "customer_name", "customer_pwr_id", "master_pwr_id", "party_type", "naics_desc", "pd_grade_now"])
    df = _num(df, ["dhe", "pd_pct_now", "past_due_days", "watchlist_exposure", "is_default", "is_tm"])
    return df.drop_duplicates("mdm_id").reset_index(drop=True)


def cust_attrs(mdm_ids, cdim_cols, tm_cols, tm_month) -> pd.DataFrame:
    """Name, power ids, party type and the latest credit snapshot for a list of customers."""
    parts = [run_sql(cust_attr_sql(f"d.mdm_id IN ({_in(ch)})", cdim_cols, tm_cols, tm_month), "customers")
             for ch in _chunks(safe_ids(mdm_ids))]
    return _prep_cust(pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["mdm_id"]))


def family_members(master_pwr_id: str, cdim_cols, tm_cols, tm_month, limit: int = MAX_FOCUS_IDS) -> pd.DataFrame:
    (pid,) = safe_ids([master_pwr_id]) or [None]
    if pid is None:
        return _prep_cust(pd.DataFrame(columns=["mdm_id"]))
    sql = cust_attr_sql(f"d.master_pwr_id = '{pid}' OR d.customer_pwr_id = '{pid}'", cdim_cols, tm_cols, tm_month)
    return _prep_cust(run_sql(sql + f"\nLIMIT {int(limit)}", "family"))


def pwr_names(pwr_ids) -> dict:
    """customer_pwr_id -> customer name (used to name a family by its parent)."""
    out = {}
    for ch in _chunks(safe_ids(pwr_ids)):
        d = run_sql(f"SELECT CAST(customer_pwr_id AS STRING) AS pwr, MAX(customer_name) AS name FROM {T_CDIM} "
                    f"WHERE customer_pwr_id IN ({_in(ch)}) GROUP BY CAST(customer_pwr_id AS STRING)", "family names")
        out.update(dict(zip(d.pwr.astype(str), d.name)))
    return out


def search_customers(q: str, cdim_cols, limit: int = 60) -> pd.DataFrame:
    """PNC customers by exact mdm id or Power ID (customer or parent). No name search: a LIKE over every customer name
    was too slow on the cluster (draft 7 review)."""
    w = re.sub(r"\s+", "", str(q or ""))
    if not w or not _SAFE_ID.match(w) or not re.fullmatch(r"[0-9A-Za-z_-]+", w):
        return _prep_cust(pd.DataFrame(columns=["mdm_id"]))
    conds = [f"CAST(d.mdm_id AS STRING) = '{w}'"]
    if w.isdigit() and len(w) <= 10:
        conds += [f"d.customer_pwr_id = '{w.zfill(10)}'", f"d.master_pwr_id = '{w.zfill(10)}'"]
    sql = cust_attr_sql(" OR ".join(conds), cdim_cols, None, None) + f"\nORDER BY d.customer_name\nLIMIT {int(limit)}"
    return _prep_cust(run_sql(sql, "customer search"))


# =============================================================================== payments around a selection
def ego_sql(mdm, ent, first: str, last: str, pair_cols, limit: int = MAX_EGO_ROWS) -> str:
    opt = "".join(f", MAX(p.{c}) AS {c}" for c in _pick(pair_cols, ["o_class", "o_fi"]))
    conds = []
    if mdm:
        conds.append(f"p.cust IN ({_in(mdm)})")
    if ent:
        conds.append(f"(p.`scope` = 'ext' AND p.other IN ({_in(ent)}))")
    return f"""
SELECT CAST(p.cust AS STRING) AS cust, p.`dir` AS dir, p.`scope` AS scope, CAST(p.other AS STRING) AS other,
       SUM(CAST(p.amount AS DOUBLE)) AS amt, SUM(CAST(p.n_txn AS DOUBLE)) AS n_txn,
       COUNT(DISTINCT p.`month`) AS months, MIN(p.`month`) AS first_month, MAX(p.`month`) AS last_month{opt}
FROM {T_PAIR} p
WHERE p.`month` BETWEEN '{_m(first)}' AND '{_m(last)}' AND p.`scope` IN ('int', 'ext') AND ({' OR '.join(conds)})
GROUP BY CAST(p.cust AS STRING), p.`dir`, p.`scope`, CAST(p.other AS STRING)
ORDER BY SUM(CAST(p.amount AS DOUBLE)) DESC
LIMIT {int(limit)}"""


_EGO_COLS = ["cust", "dir", "scope", "other", "amt", "n_txn", "months", "first_month", "last_month", "o_class", "o_fi"]


def ego_rows(focus, first: str, last: str, pair_cols) -> pd.DataFrame:
    """Pairs touching the selection, summed over the period (one row per customer x direction x other side)."""
    mdm = safe_ids(m for f in focus for m in f.mdm)
    ent = safe_ids(e for f in focus for e in f.ent)
    parts = []
    for ch in _chunks(mdm):
        parts.append(run_sql(ego_sql(ch, None, first, last, pair_cols), "pairs by customer"))
    for ch in _chunks(ent):
        parts.append(run_sql(ego_sql(None, ch, first, last, pair_cols), "pairs by counterparty"))
    R = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_EGO_COLS)
    for c in _EGO_COLS:
        if c not in R:
            R[c] = None
    R = _num(_str(R, ["cust", "dir", "scope", "other", "first_month", "last_month", "o_class", "o_fi"]), ["amt", "n_txn", "months"])
    return R[_EGO_COLS].drop_duplicates(["cust", "dir", "scope", "other"]).reset_index(drop=True)


def ent_attrs(ent_ids, first: str, last: str, met_cols) -> pd.DataFrame:
    """Name, class, hub tier and reach of outside counterparties, from their metrics in the period."""
    opt = _pick(met_cols, ["name_class", "hub_tier", "n_cust_all"])
    sel = "".join(f", MAX({c}) AS {c}" for c in opt)
    parts = []
    for ch in _chunks(safe_ids(ent_ids)):
        parts.append(run_sql(f"""
SELECT CAST(ent_id AS STRING) AS ent_id, MAX(ent_name) AS ent_name{sel}
FROM {T_CPTY_MET}
WHERE `month` BETWEEN '{_m(first)}' AND '{_m(last)}' AND ent_id IN ({_in(ch)})
GROUP BY CAST(ent_id AS STRING)""", "counterparty names"))
    A = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ent_id", "ent_name"])
    for c in ("name_class", "hub_tier", "n_cust_all"):
        if c not in A:
            A[c] = None if c == "name_class" else np.nan
    return _num(_str(A, ["ent_id", "ent_name", "name_class"]), ["hub_tier", "n_cust_all"]).drop_duplicates("ent_id")


NET_CUST_COLS = ["pr_obs_pct", "pr_int_pct", "trophic_level", "circulation_hops", "core_number", "community_uid", "community_size",
                 "community_stability", "community_quality", "is_hub", "window_months"]
NET_CPTY_COLS = ["pr_obs_pct", "trophic_level", "n_communities", "main_community_share", "bridge", "stressed_payer", "stressed_payee",
                 "n_scope_customers"]


def net_attrs(kind: str, ids, month, cols) -> pd.DataFrame:
    """Network snapshot (F3) of customers (kind 'cust', by mdm_id) or outside entities ('cpty', by ent_id) for the
    window ending `month`. Empty when the table is not there."""
    key, table, want = ("mdm_id", T_NET_CUST, NET_CUST_COLS) if kind == "cust" else ("ent_id", T_NET_CPTY, NET_CPTY_COLS)
    opt = _pick(cols, want)
    if not cols or key not in cols or not opt or not month:
        return pd.DataFrame(columns=[key] + want).set_index(key)
    sel = "".join(f", {c}" for c in opt)
    parts = [run_sql(f"SELECT CAST({key} AS STRING) AS {key}{sel} FROM {table} WHERE `month` = '{_m(month)}' AND {key} IN ({_in(ch)})",
                     f"network {kind}") for ch in _chunks(safe_ids(ids))]
    D = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[key] + opt)
    for c in want:
        if c not in D:
            D[c] = np.nan
    D = _str(D, [key, "community_uid", "community_quality"])
    D = _num(D, [c for c in want if c not in ("community_uid", "community_quality")])
    return D.drop_duplicates(key).set_index(key)


@dataclass
class Ego:
    rows: pd.DataFrame        # pairs (see ego_rows)
    cust: pd.DataFrame        # attributes of every customer seen (focus members and neighbours)
    ent: pd.DataFrame         # attributes of outside counterparties seen
    fam_names: dict           # master power id -> name
    capped: bool              # True when the pair pull hit MAX_EGO_ROWS
    net_c: pd.DataFrame = None    # network snapshot per mdm_id (F3), may be empty
    net_e: pd.DataFrame = None    # network snapshot per ent_id (F3), may be empty
    net_month: str = None         # window end of the snapshot used


def load_ego(focus, first: str, last: str, cols: dict, tm_month, net_month=None) -> Ego:
    """Everything the graph needs about the payments around a selection."""
    R = ego_rows(focus, first, last, cols.get("pair"))
    fm = {m for f in focus for m in f.mdm}
    nb_c = R.loc[(R.scope == "int"), ["other", "amt"]].rename(columns={"other": "id"})
    nb_c = pd.concat([nb_c, R.loc[~R.cust.isin(fm), ["cust", "amt"]].rename(columns={"cust": "id"})])
    top_c = nb_c.groupby("id").amt.sum().sort_values(ascending=False).head(NAME_CAP).index.tolist() if len(nb_c) else []
    C = cust_attrs(list(fm) + top_c, cols.get("cdim"), cols.get("tm"), tm_month)
    ents = R.loc[R.scope == "ext"].groupby("other").amt.sum().sort_values(ascending=False).head(NAME_CAP).index.tolist() if len(R) else []
    A = ent_attrs(ents, first, last, cols.get("cpty_met")) if cols.get("cpty_met") else ent_attrs([], first, last, None)
    masters = sorted({m for m in C.master_pwr_id.dropna()} - set(C.customer_pwr_id.dropna()))
    names = dict(zip(C.customer_pwr_id, C.customer_name))
    names.update(pwr_names(masters[:MAX_IDS]) if masters else {})
    NC = net_attrs("cust", list(C.mdm_id), net_month, cols.get("net_cust"))
    NE = net_attrs("cpty", list(A.ent_id) + [e for f in focus for e in f.ent], net_month, cols.get("net_cpty"))
    return Ego(R, C, A, names, len(R) >= MAX_EGO_ROWS, NC, NE, net_month)


def merge_ego(parts) -> Ego:
    """One Ego from the Ego of each selected node (each read and cached on its own, so adding a node reads only that node)."""
    parts = [p for p in parts if p is not None]
    if len(parts) == 1:
        return parts[0]
    cat = lambda xs, cols=None: pd.concat([x for x in xs if x is not None and len(x)], ignore_index=False) if any(  # noqa: E731
        x is not None and len(x) for x in xs) else (xs[0] if xs else pd.DataFrame(columns=cols or []))
    R = cat([p.rows for p in parts], _EGO_COLS).drop_duplicates(["cust", "dir", "scope", "other"]).reset_index(drop=True)
    C = cat([p.cust for p in parts]).drop_duplicates("mdm_id").reset_index(drop=True)
    A = cat([p.ent for p in parts]).drop_duplicates("ent_id").reset_index(drop=True)
    names = {}
    for p in parts:
        names.update(p.fam_names or {})
    NC = cat([p.net_c for p in parts])
    NE = cat([p.net_e for p in parts])
    NC = NC[~NC.index.duplicated()] if NC is not None and len(NC) else NC
    NE = NE[~NE.index.duplicated()] if NE is not None and len(NE) else NE
    return Ego(R, C, A, names, any(p.capped for p in parts), NC, NE, next((p.net_month for p in parts if p.net_month), None))


# =============================================================================== regular payment streams
def reg_sql(mdm, ent, first: str, last: str, reg_cols) -> str:
    """Latest stored row of each stream in first..last, computed in Impala (one row per stream instead of one per stream
    and month). Streams never regular in the look-back (status 'not regular' / 'not scheduled' in every row) are left
    out unless steady: they would show as casual anyway, which is what a missing stream shows. A large family once
    brought 2M rows (147 s); this keeps only the rows the app uses."""
    opt = _pick(reg_cols, ["status", "late", "overdue", "stopped", "last_dt", "next_dt", "med_gap", "amt_med", "s12", "rail",
                           "cadence_class", "steady"])
    sel = "".join(f", {c}" for c in opt)
    conds = []
    if mdm:
        conds.append(f"cust IN ({_in(mdm)})")
    if ent:
        conds.append(f"(side = 'ext' AND other IN ({_in(ent)}))")
    part = "PARTITION BY cust, `dir`, other"
    keep = []
    if "status" in opt:
        keep.append("t.ever_reg = 1")
    if "steady" in opt:
        keep.append("COALESCE(CAST(t.steady AS INT), 0) > 0")
    ever = (f", MAX(CASE WHEN lower(COALESCE(status, '')) IN ('not regular', 'not scheduled') THEN 0 ELSE 1 END) OVER ({part}) AS ever_reg"
            if "status" in opt else "")
    cols_out = ", ".join(["t.cust", "t.dir", "t.side", "t.other", "t.month", "t.cadence"] + [f"t.{c}" for c in opt])
    return f"""
SELECT {cols_out}
FROM (
  SELECT CAST(cust AS STRING) AS cust, `dir` AS dir, side, CAST(other AS STRING) AS other, `month` AS month, cadence{sel},
         ROW_NUMBER() OVER ({part} ORDER BY `month` DESC) AS rn{ever}
  FROM {T_REG}
  WHERE `month` BETWEEN '{_m(first)}' AND '{_m(last)}' AND ({' OR '.join(conds)})
) t
WHERE t.rn = 1{(" AND (" + " OR ".join(keep) + ")") if keep else ""}"""


_STREAM_COLS = ["cust", "dir", "other", "side", "month", "cadence", "state", "amt_med", "last_dt", "next_dt", "s12", "rail",
                "cadence_class"]


def stream_states(R: pd.DataFrame, last_month: str) -> pd.DataFrame:
    """Latest stored row of each stream, turned into one of: on schedule, late or overdue, stopped, casual.
    A stream the table marks 'not regular' / 'not scheduled', or that dropped out of the table before the last month
    without a stop, counts as casual (it is no longer regular).
    Periodicity v1.4 (pkg_cust_reg_stream_v5): status is live / overdue / stopped / resumed / paid / not scheduled;
    rhythm-like streams (cadence_class) have no late or overdue events and their cadence is shown as e.g. 'biweekly-like';
    a steady relationship with no schedule ('not scheduled', steady) stays casual on the network, with cadence 'steady'."""
    if R is None or R.empty:
        return pd.DataFrame(columns=_STREAM_COLS)
    R = R.copy()
    for c in ("status", "late", "overdue", "stopped", "last_dt", "next_dt", "med_gap", "amt_med", "s12", "rail", "cadence_class", "steady"):
        if c not in R:
            R[c] = None if c in ("status", "last_dt", "next_dt", "rail", "cadence_class") else np.nan
    R = _num(_str(R, ["cust", "dir", "side", "other", "month", "cadence", "status", "rail", "cadence_class"]),
             ["late", "overdue", "stopped", "amt_med", "s12", "med_gap", "steady"])
    L = R.sort_values("month").drop_duplicates(["cust", "dir", "other"], keep="last").reset_index(drop=True)
    st = L.status.fillna("").str.strip().str.lower()
    flag = lambda c: L[c].fillna(0).astype(float) > 0  # noqa: E731
    rhythm = L.cadence_class.fillna("").str.lower() == "rhythm-like"
    L["state"] = np.select(
        [st.isin(["not regular", "not scheduled"]), st == "stopped", st == "overdue", flag("stopped"), L.month < last_month,
         (flag("overdue") | flag("late")) & ~rhythm],
        ["casual", "stopped", "late or overdue", "stopped", "casual", "late or overdue"], default="on schedule")
    steady_only = st.eq("not scheduled") & flag("steady")
    L.loc[L.cadence.isna() | (L.cadence.astype(str).str.lower() == "irregular"), "state"] = "casual"
    L["cadence"] = np.where(rhythm & L.cadence.notna(), L.cadence.astype(str) + "-like", L.cadence)
    L.loc[steady_only, "cadence"] = "steady"
    for c in ("last_dt", "next_dt"):
        L[c] = pd.to_datetime(L[c], errors="coerce").dt.strftime("%Y-%m-%d")
    return L[_STREAM_COLS]


def load_streams(focus, last: str, n_months: int, reg_cols, reg_months) -> pd.DataFrame:
    """Stream states for the pairs of a selection, read from the last REG_LOOKBACK months that exist up to `last`."""
    if not reg_cols or not {"cust", "dir", "side", "other", "month", "cadence"} <= set(reg_cols) or not reg_months:
        return pd.DataFrame(columns=_STREAM_COLS)
    have = [m for m in reg_months if m <= last]
    if not have:
        return pd.DataFrame(columns=_STREAM_COLS)
    end = have[-1]
    first = max(add_months(end, -(min(REG_LOOKBACK, max(n_months, 1)) - 1)), have[0])
    mdm = safe_ids(m for f in focus for m in f.mdm)
    ent = safe_ids(e for f in focus for e in f.ent)
    parts = [run_sql(reg_sql(ch, None, first, end, reg_cols), "streams by customer") for ch in _chunks(mdm)]
    parts += [run_sql(reg_sql(None, ch, first, end, reg_cols), "streams by counterparty") for ch in _chunks(ent)]
    return stream_states(pd.concat(parts, ignore_index=True) if parts else None, end)


def stream_days_sql(part: str, custs, ents, ints, first: str, last: str, self_col: bool) -> str:
    """Payment days of a customer's streams, one side at a time: part 'out' (the customer pays) or 'in' (it is paid).
    Outside accounts are folded into their entity (one entity per account: its lowest ent_l2, as the metrics do)."""
    me, other = ("src_id", "dst_id") if part == "out" else ("dst_id", "src_id")
    acct = (f"acct AS (SELECT cpty_id, MIN(ent_l2) AS ent FROM {T_MAP} WHERE cpty_id IN "
            f"(SELECT cpty_id FROM {T_MAP} WHERE ent_l2 IN ({_in(ents)})) GROUP BY cpty_id HAVING MIN(ent_l2) IN ({_in(ents)}))") if ents else \
        f"acct AS (SELECT cpty_id, ent_l2 AS ent FROM {T_MAP} WHERE 1 = 0)"
    keep = " OR ".join(([f"a.ent IS NOT NULL"] if ents else []) + ([f"e.{other} IN ({_in(ints)})"] if ints else [])) or "1 = 0"
    no_self = " AND NOT COALESCE(e.is_self, FALSE)" if self_col else ""
    return f"""
WITH {acct}
SELECT CAST(e.txn_date AS STRING) AS day, CAST(e.{me} AS STRING) AS cust, '{part}' AS dir,
       CAST(COALESCE(a.ent, e.{other}) AS STRING) AS other, SUM(CAST(e.amount AS DOUBLE)) AS amt, SUM(CAST(e.n_txn AS DOUBLE)) AS n_txn
FROM {T_DAILY} e LEFT JOIN acct a ON a.cpty_id = e.{other}
WHERE e.`month` BETWEEN '{_m(first)}' AND '{_m(last)}' AND e.{me} IN ({_in(custs)}){no_self} AND ({keep})
GROUP BY CAST(e.txn_date AS STRING), CAST(e.{me} AS STRING), CAST(COALESCE(a.ent, e.{other}) AS STRING)"""


def stream_days(streams: pd.DataFrame, first: str, last: str, daily_cols) -> pd.DataFrame:
    """Payment days (day, cust, dir, other, amt, n_txn) of the given streams (rows with cust, dir, side, other), read
    from the daily edges in the months first..last. Empty when the daily table cannot be read."""
    need = {"txn_date", "src_id", "dst_id", "amount", "n_txn", "month"}
    out_cols = ["day", "cust", "dir", "other", "amt", "n_txn"]
    if streams is None or streams.empty or not daily_cols or not need <= set(daily_cols):
        return pd.DataFrame(columns=out_cols)
    parts = []
    for part in ("out", "in"):
        S = streams[streams.dir == part]
        if S.empty:
            continue
        custs = safe_ids(S.cust)
        ents = safe_ids(S.loc[S.side != "int", "other"])
        ints = safe_ids(S.loc[S.side == "int", "other"])
        if custs and (ents or ints):
            parts.append(run_sql(stream_days_sql(part, custs, ents, ints, first, last, "is_self" in daily_cols), f"payment days {part}"))
    D = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=out_cols)
    for c in out_cols:
        if c not in D:
            D[c] = None
    D = _num(_str(D, ["day", "cust", "dir", "other"]), ["amt", "n_txn"])
    D["day"] = D.day.str[:10]
    keys = streams[["cust", "dir", "other"]].drop_duplicates()
    return D.merge(keys, on=["cust", "dir", "other"])[out_cols].sort_values("day").reset_index(drop=True)


# =============================================================================== the graph
@dataclass(frozen=True)
class GraphOpts:
    top_n: int = 25
    family: bool = True               # PNC customers grouped by corporate family (master power id)
    direction: str = "both"           # both | out (the selection pays) | in (the selection is paid)
    min_amt: float = 0.0
    kinds: tuple = ("cust", "ent")    # PNC customers / outside counterparties
    hide_people: bool = True
    hide_hubs: bool = True
    regular: str = "all"              # all | regular | casual
    shared_only: bool = False         # only neighbours linked to 2+ selected nodes
    overlay: bool = False             # workbook relationships drawn over the payments
    wb_only: bool = False             # only neighbours listed in the workbook for the selection (with the chosen types)
    selected_only: bool = False       # only the selected nodes and the payments between them (no neighbours)
    pins: tuple = ()                  # neighbour node keys always drawn, whatever the filters and the top N
    wb_nopay: bool = False            # also draw listed workbook parties with no payments in the period (hollow nodes)


@dataclass
class Graph:
    nodes: pd.DataFrame       # key, kind, label, x, y, size, amt_in, amt_out, ... one row per drawn node
    edges: pd.DataFrame       # src, dst, amt, style, width, hover fields ... one row per drawn edge
    table: pd.DataFrame       # every neighbour after the filters (not only the drawn ones)
    notes: list               # plain sentences about what was left out
    members: dict             # node key -> {"mdm": [...], "ent": [...]} for drawn nodes
    wb_rel: pd.DataFrame = None   # workbook relationships of the selection, one row per (selected node, party, type)
    per_focus: pd.DataFrame = None  # neighbour x selected node x flow: amt, n_txn (for the table of one selected node)
    wb_nodes: dict = None         # workbook id -> neighbour node keys with payments in the period, before any filter


def _first(s):
    return next((v for v in s if isinstance(v, str) and v), None)


def _net_summary(NC: pd.DataFrame, ids) -> dict:
    """Network position of a customer node (one customer or a family): the highest PageRank percentile among its
    members, the trophic level of that member, and its community when the member's family is stable."""
    R = NC.reindex([i for i in ids if i in NC.index]) if len(NC) else NC
    if R is None or not len(R) or R.pr_obs_pct.notna().sum() == 0:
        return {"net_pr": np.nan, "net_tl": R.trophic_level.median() if R is not None and len(R) else np.nan,
                "net_comm": None, "net_cq": None}
    top = R.sort_values("pr_obs_pct", ascending=False).iloc[0]
    return {"net_pr": float(top.pr_obs_pct), "net_tl": float(top.trophic_level) if top.trophic_level == top.trophic_level else np.nan,
            "net_comm": top.community_uid if isinstance(top.community_uid, str) else None,
            "net_cq": top.community_quality if isinstance(top.community_quality, str) else None}


_NODE_DEFAULTS = (("label", None), ("id", None), ("members", 1), ("pwr", None), ("master", None), ("party_type", None),
                  ("naics", None), ("dhe", np.nan), ("pd_pct", np.nan), ("pd_grade", None), ("is_default", False),
                  ("past_due", np.nan), ("n_cust_all", np.nan), ("net_pr", np.nan), ("net_tl", np.nan), ("net_comm", None),
                  ("net_cq", None), ("net_ncomm", np.nan), ("net_bridge", False), ("net_stress", False))


def _describe_nodes(N, X, C, A, NC, NE, wb_m, wb_e, fam_names) -> pd.DataFrame:
    """Name, credit, network position and workbook ids of every neighbour node, in whole-table operations (draft 7:
    a per-node loop took 12 s for 9,000 neighbours and ran on every click)."""
    N = N.copy()
    for c, d in _NODE_DEFAULTS:
        N[c] = d
    N["wb_ids"] = [()] * len(N)
    if N.empty:
        return N
    NB = X[["node", "nb_id", "nb_kind"]].drop_duplicates(["node", "nb_id"])
    out = pd.DataFrame(index=N.node)
    # ---- outside counterparties: one entity per node
    e = NB[NB.nb_kind == "ent"].drop_duplicates("node").set_index("node").nb_id
    if len(e):
        ent = pd.DataFrame({"id": e})
        ent["label"] = e.map(A.ent_name).where(lambda v: v.notna(), e) if len(A) else e
        ent["members"] = 1
        ent["n_cust_all"] = e.map(A.n_cust_all) if len(A) else np.nan
        if len(NE):
            ne = NE.reindex(e.values)
            ent["net_pr"] = ne.pr_obs_pct.values
            ent["net_tl"] = ne.trophic_level.values
            ent["net_ncomm"] = ne.n_communities.values
            ent["net_bridge"] = (ne.bridge.fillna(0).astype(float) > 0).values
            ent["net_stress"] = (ne.stressed_payer.fillna(0).astype(float) > 0).values
        ent["wb"] = e.map(lambda i: tuple(sorted(wb_e.get(i, ()))))
        out = out.join(ent, how="left")
    # ---- PNC customers and families: members' attributes summed / picked per node
    cm = NB[NB.nb_kind == "cust"][["node", "nb_id"]]
    if len(cm):
        cc = C.reset_index().rename(columns={"index": "mdm_id"}) if "mdm_id" not in C.columns else C
        cm = cm.merge(cc, left_on="nb_id", right_on="mdm_id", how="left")
        g = cm.groupby("node", sort=False)
        cu = pd.DataFrame({"members": g.nb_id.nunique(), "first_id": g.nb_id.first(), "first_name": g.customer_name.first(),
                           "pwr": g.customer_pwr_id.first(), "master": g.master_pwr_id.first(), "party_type": g.party_type.first(),
                           "naics": g.naics_desc.first()})
        pw = cm.dropna(subset=["customer_pwr_id"]).drop_duplicates(["node", "customer_pwr_id"])
        if len(pw):
            gp = pw.groupby("node", sort=False)
            cu["dhe"] = gp.dhe.sum(min_count=1)
            cu["pd_pct"] = gp.pd_pct_now.max()
            top_pd = pw.dropna(subset=["pd_pct_now"]).sort_values("pd_pct_now", ascending=False).drop_duplicates("node").set_index("node")
            cu["pd_grade"] = top_pd.pd_grade_now
            cu["is_default"] = gp.is_default.apply(lambda v: bool((v.fillna(0) > 0).any())) if "is_default" in pw else False
            cu["past_due"] = gp.past_due_days.max()
        if len(NC):
            nc = cm[["node", "nb_id"]].join(NC[["pr_obs_pct", "trophic_level", "community_uid", "community_quality"]], on="nb_id")
            best = nc.dropna(subset=["pr_obs_pct"]).sort_values("pr_obs_pct", ascending=False).drop_duplicates("node").set_index("node")
            cu["net_pr"] = best.pr_obs_pct
            cu["net_tl"] = best.trophic_level
            cu["net_comm"] = best.community_uid.where(best.community_uid.map(lambda v: isinstance(v, str)))
            cu["net_cq"] = best.community_quality.where(best.community_quality.map(lambda v: isinstance(v, str)))
            tl_med = nc.groupby("node").trophic_level.median()          # members with no rank: their median level
            cu["net_tl"] = cu.net_tl.where(cu.net_pr.notna(), tl_med.reindex(cu.index))
        fam = cu.index.str.startswith("fam|")
        fid = pd.Series(cu.index.str[4:], index=cu.index)
        fam_lab = fid.map(lambda k: fam_names.get(k) if fam_names else None)
        cu["label"] = np.where(fam, fam_lab.where(fam_lab.notna(), cu.first_name.where(cu.first_name.notna(), fid)),
                               cu.first_name.where(cu.first_name.notna(), cu.first_id))
        cu["id"] = np.where(fam, fid, cu.first_id)
        wbm = cm[["node", "nb_id"]].assign(w=cm.nb_id.map(lambda i: tuple(wb_m.get(i, ()))))
        cu["wb"] = wbm.groupby("node").w.agg(lambda s: tuple(sorted(set().union(*map(set, s)))))
        out = out.combine_first(cu.drop(columns=["first_id", "first_name"]))
    out = out.reindex(N.node)
    for c, d in _NODE_DEFAULTS:
        if c in out:
            v = out[c].values
            N[c] = [d if (x is None or (isinstance(x, float) and x != x)) else x for x in v] if isinstance(d, (str, bool, int)) or d is None else v
    N["wb_ids"] = [w if isinstance(w, tuple) else () for w in (out["wb"].values if "wb" in out else [()] * len(N))]
    for c in ("is_default", "net_bridge", "net_stress"):
        N[c] = N[c].astype(bool)
    return N


def classify(rows: pd.DataFrame, focus) -> tuple:
    """Split pairs into edges selection <-> neighbour and edges between selected nodes.
    Flow is seen from the selection: 'out' = the selection pays the neighbour, 'in' = the neighbour pays it."""
    m2f, e2f = {}, {}
    for i, f in enumerate(focus):
        for m in f.mdm:
            m2f.setdefault(m, i)
        for e in f.ent:
            e2f.setdefault(e, i)
    R = rows.copy()
    a = R.cust.map(m2f)
    ext = R.scope == "ext"
    b = R.other.map(e2f).where(ext, R.other.map(m2f))
    R["a"], R["b"] = a, b
    A = R[a.notna() & b.isna()].assign(f=lambda d: d.a.astype(int), nb_kind=lambda d: np.where(d.scope == "ext", "ent", "cust"),
                                       nb_id=lambda d: d.other, flow=lambda d: d.dir)
    B = R[a.isna() & b.notna()].assign(f=lambda d: d.b.astype(int), nb_kind="cust", nb_id=lambda d: d.cust,
                                       flow=lambda d: np.where(d.dir == "out", "in", "out"))
    I = R[a.notna() & b.notna() & (a != b)]
    I = I[(I.scope == "ext") | (I.dir == "out")]
    I = I.assign(src=lambda d: np.where(d.dir == "out", d.a, d.b).astype(int), dst=lambda d: np.where(d.dir == "out", d.b, d.a).astype(int))
    inside = float(R.loc[a.notna() & b.notna() & (a == b) & ((R.scope == "ext") | (R.dir == "out")), "amt"].sum())
    keep = ["f", "nb_kind", "nb_id", "flow", "amt", "n_txn", "months", "first_month", "last_month", "cust", "dir", "other", "o_class", "o_fi"]
    return pd.concat([A[keep], B[keep]], ignore_index=True), I, inside


def _mnum(s: pd.Series) -> pd.Series:
    """'YYYY-MM' as a number (YYYYMM) so group max runs in C, not in Python (strings fall back to a Python loop)."""
    return pd.to_numeric(s.astype(str).str.replace("-", "", regex=False).str[:6], errors="coerce")


def _mstr(s: pd.Series) -> pd.Series:
    return s.map(lambda v: f"{int(v) // 100:04d}-{int(v) % 100:02d}" if v == v and v is not None else None)


def _edge_agg(X: pd.DataFrame, by) -> pd.DataFrame:
    """Sum pair rows into drawn edges; the largest regular stream on an edge gives its state and schedule."""
    if X.empty:
        return pd.DataFrame(columns=list(by) + ["amt", "n_txn", "n_streams", "months", "last_month", "n_reg", "reg_amt",
                                                "state", "cadence", "amt_med", "last_dt", "next_dt"])
    g = X.assign(_lm=_mnum(X.last_month)).groupby(list(by), sort=False)
    E = g.agg(amt=("amt", "sum"), n_txn=("n_txn", "sum"), n_streams=("amt", "size"), months=("months", "max"),
              last_month=("_lm", "max")).reset_index()
    E["last_month"] = _mstr(E.last_month)
    reg = X[X.state.isin(STATES[:3])].sort_values("amt", ascending=False)
    top = reg.drop_duplicates(list(by))[list(by) + ["state", "cadence", "amt_med", "last_dt", "next_dt"]]
    cnt = reg.groupby(list(by), sort=False).agg(n_reg=("amt", "size"), reg_amt=("amt", "sum")).reset_index()
    E = E.merge(cnt, on=list(by), how="left").merge(top, on=list(by), how="left")
    E["n_reg"] = E.n_reg.fillna(0).astype(int)
    E["reg_amt"] = E.reg_amt.fillna(0.0)
    E["state"] = E.state.where(E.state.notna(), "casual")
    return E


def build_graph(ego: Ego, streams: pd.DataFrame, focus, opts: GraphOpts, match: Match = None, wb_links: pd.DataFrame = None,
                wb_parties: pd.DataFrame = None) -> Graph:
    """Nodes and edges for the picture, plus the full neighbour table.
    wb_links: workbook rows (tab, master_id, dc_id, so_id, type, amount) of the selected tabs, for the overlay."""
    notes = []
    X, inner, inside = classify(ego.rows, focus)
    C = ego.cust.set_index("mdm_id") if len(ego.cust) else pd.DataFrame(columns=_CUST_COLS[1:])
    A = ego.ent.set_index("ent_id") if len(ego.ent) else pd.DataFrame(columns=["ent_name", "name_class", "hub_tier", "n_cust_all"])
    NC = ego.net_c if ego.net_c is not None else pd.DataFrame(columns=NET_CUST_COLS)
    NE = ego.net_e if ego.net_e is not None else pd.DataFrame(columns=NET_CPTY_COLS)

    # ---- stream state per pair row
    if streams is not None and len(streams):
        s = streams[["cust", "dir", "other", "state", "cadence", "amt_med", "last_dt", "next_dt"]]
        X = X.merge(s, on=["cust", "dir", "other"], how="left")
        inner = inner.merge(s, on=["cust", "dir", "other"], how="left")
    else:
        for d in (X, inner):
            for c in ("state", "cadence", "amt_med", "last_dt", "next_dt"):
                d[c] = None
    for d in (X, inner):
        d["state"] = d.state.where(d.state.notna(), "casual")

    # ---- neighbour node of each pair row
    is_c = X.nb_kind == "cust"
    pwr = X.nb_id.map(C.customer_pwr_id) if len(C) else pd.Series(None, index=X.index, dtype=object)
    mas = X.nb_id.map(C.master_pwr_id) if len(C) else pd.Series(None, index=X.index, dtype=object)
    fam = mas.where(mas.notna(), pwr)
    if opts.family:
        ckey = ("fam|" + fam.astype(str)).where(fam.notna(), "cust|" + X.nb_id.astype(str))
    else:
        ckey = "cust|" + X.nb_id.astype(str)
    X["node"] = np.where(is_c, ckey, "ent|" + X.nb_id.astype(str))
    X["party_type"] = X.nb_id.map(C.party_type) if len(C) else None
    X["name_class"] = X.nb_id.map(A.name_class) if len(A) else None
    X["name_class"] = X.name_class.where(X.name_class.notna(), X.o_class)
    X["hub_tier"] = X.nb_id.map(A.hub_tier) if len(A) else np.nan
    wb_m = match.wb_of_mdm if match else {}
    wb_e = match.wb_of_ent if match else {}
    X["in_wb"] = np.where(is_c, X.nb_id.isin(wb_m), X.nb_id.isin(wb_e))

    wb_nodes = {}
    for nd, nb, kd in X.loc[X.in_wb, ["node", "nb_id", "nb_kind"]].drop_duplicates().itertuples(index=False):
        for w in (wb_m if kd == "cust" else wb_e).get(nb, ()):
            wb_nodes.setdefault(w, [])
            if nd not in wb_nodes[w]:
                wb_nodes[w].append(nd)
    pins = set(opts.pins or ())
    pinned = X.node.isin(pins)

    # ---- row filters (workbook parties are never filtered out as people or hubs; pinned nodes never at all)
    n0 = X.node.nunique()
    keep = X.nb_kind.isin(opts.kinds)
    if opts.direction in ("in", "out"):
        keep &= X.flow == opts.direction
    if opts.hide_people:
        person = np.where(is_c, X.party_type.astype(str).str.upper() == "P", X.name_class.astype(str).str.lower() == "person")
        keep &= ~person | X.in_wb
    if opts.hide_hubs:
        keep &= ~(X.hub_tier.fillna(0) >= HUB_TIER) | X.in_wb | is_c
    X = X[keep | pinned]

    # ---- node table (every neighbour after the filters)
    if len(X):
        g = X.assign(_lm=_mnum(X.last_month), in_wb=X.in_wb.astype(bool)).groupby("node", sort=False)
        N = g.agg(kind=("nb_kind", "first"), amt=("amt", "sum"), n_txn=("n_txn", "sum"), months=("months", "max"),
                  last_month=("_lm", "max"), n_focus=("f", "nunique"), in_wb=("in_wb", "max"),
                  hub_tier=("hub_tier", "max"), name_class=("name_class", "first"), bank=("o_fi", "first")).reset_index()
        N["last_month"] = _mstr(N.last_month)
        N = N.merge(X[X.flow == "out"].groupby("node").amt.sum().rename("amt_out"), on="node", how="left")
        N = N.merge(X[X.flow == "in"].groupby("node").amt.sum().rename("amt_in"), on="node", how="left")
        N[["amt_out", "amt_in"]] = N[["amt_out", "amt_in"]].fillna(0.0)
    else:
        N = pd.DataFrame(columns=["node", "kind", "amt", "n_txn", "months", "last_month", "n_focus", "in_wb", "hub_tier",
                                  "name_class", "bank", "amt_out", "amt_in"])
    mem = X.drop_duplicates(["node", "nb_id"]).groupby("node").nb_id.agg(list).to_dict() if len(X) else {}

    N = _describe_nodes(N, X, C, A, NC, NE, wb_m, wb_e, ego.fam_names)

    # ---- workbook relationships of the selection: one row per (selected node, party on the other side, type)
    PT = wb_parties.set_index("id") if wb_parties is not None and len(wb_parties) else None
    wb_cp = []                # dicts: f, cp, type, tabs, amount, amount_kind, pct, offbs
    if wb_links is not None and len(wb_links):
        L = wb_links
        for c in ("amount_kind", "pct", "offbs"):
            if c not in L:
                L = L.assign(**{c: "other" if c == "amount_kind" else np.nan})
        cols_ = ["type", "tab", "amount", "amount_kind", "pct", "offbs"]
        claimed = set()
        for i, f in enumerate(focus):
            own = set(f.wb_ids)
            ids = own - claimed
            claimed |= own
            if not ids:
                continue
            # role 'dc': the selected node is the data center and the type says what the party is to it (a customer, a
            # lender ...); role 'party': the selected node is the second-order party and the type says what it is to the
            # data center on the other side
            d1 = L[L.dc_id.isin(ids) | L.master_id.isin(ids)][["so_id"] + cols_].rename(columns={"so_id": "cp"}).assign(role="dc")
            d2 = L[L.so_id.isin(ids)][["dc_id"] + cols_].rename(columns={"dc_id": "cp"}).assign(role="party")
            d = pd.concat([d1, d2]).dropna(subset=["cp"])
            d = d[~d.cp.isin(own) & ~d.cp.isin(DEFAULT_DC_IDS)]
            for (cp, typ, role), gg in d.groupby(["cp", "type", "role"], sort=False):
                ka = gg.dropna(subset=["amount"])
                figs = {k_: float(v_) for k_, v_ in ka.groupby("amount_kind").amount.sum().items()}
                kind = next((k_ for k_ in FIG_PRIORITY if k_ in figs), gg.amount_kind.iloc[0] if len(gg) else "other")
                amt = figs.get(kind, np.nan)
                wb_cp.append({"f": i, "cp": cp, "type": typ, "role": role, "tabs": tuple(dict.fromkeys(gg.tab)), "amount": amt,
                              "amount_kind": kind, "figs": figs,
                              "pct": float(gg.pct.max()) if gg.pct.notna().any() else np.nan,
                              "offbs": float(gg.offbs.sum()) if gg.offbs.notna().any() else np.nan})
    cp_ids = {r["cp"] for r in wb_cp}

    # ---- edges selection <-> neighbour, and node-level filters
    EG = _edge_agg(X, ["f", "node", "flow"])
    reg_nodes = set(EG.loc[EG.state != "casual", "node"])
    N["regular"] = N.node.isin(reg_nodes)
    keepn = N.amt >= float(opts.min_amt or 0)
    if opts.regular == "regular":
        keepn &= N.regular
    elif opts.regular == "casual":
        keepn &= ~N.regular
    if opts.shared_only and len(focus) > 1:
        keepn &= N.n_focus >= 2
    if opts.wb_only:
        keepn &= N.wb_ids.map(lambda w: bool(set(w) & cp_ids)) if len(N) else keepn
    keepn |= N.node.isin(pins)
    N = N[keepn].sort_values("amt", ascending=False).reset_index(drop=True)
    if n0 - len(N) > 0:
        notes.append(f"{n0 - len(N):,} neighbours are hidden by the filters.")
    if inside > 0:
        notes.append(f"${inside:,.0f} moved between accounts inside a selected node and is not drawn.")
    if ego.capped:
        notes.append(f"Only the {MAX_EGO_ROWS:,} largest pairs were read for this selection.")
    if any(f.cut for f in focus):
        notes.append(f"A selected node has more than {MAX_FOCUS_IDS:,} customers or accounts behind it; the list was cut.")

    node_of_wb = {}
    for k, ids in zip(N.node, N.wb_ids):
        for w in ids:
            node_of_wb.setdefault(w, []).append(k)
    focus_of_wb = {}
    for i, f in enumerate(focus):
        for w in f.wb_ids:
            focus_of_wb.setdefault(w, i)

    # ---- which neighbours are drawn
    sel_only = bool(opts.selected_only) and len(focus) > 1
    top = [] if sel_only else list(N.node.head(int(opts.top_n)))
    # The picture holds exactly the top N neighbours, Workbook links on or off: workbook lines are drawn only to nodes
    # already in the picture (plus a few hollow nodes for parties with no payments). Pinning every listed party made the
    # picture unreadable for data centers with 100+ parties (draft 7 review). "Workbook parties only" ranks them instead.
    extra_pins = [k for k in N.node if k in pins and k not in top]
    shown = top + extra_pins
    hidden = N.iloc[0:0] if sel_only else N[~N.node.isin(shown)]
    if sel_only:
        notes.append(f"Only the selected nodes and the payments between them are drawn; {len(N):,} neighbours are left out of the picture "
                     "(they stay in the table).")
    V = N[N.node.isin(shown)].copy()

    fl = []
    for i, f in enumerate(focus):
        fx = X[X.f == i] if len(X) else X
        rows = C.reindex([m for m in f.mdm if m in C.index]).drop_duplicates("customer_pwr_id") if len(C) else C
        side = f.side or ("pnc" if f.mdm and not f.ent else "out" if f.ent and not f.mdm else "none" if not f.mdm and not f.ent else "mixed")
        fl.append({"node": f"focus|{i}", "kind": "focus", "side": side, "label": f.label, "id": f.key,
                   "amt": float(fx.amt.sum()) if len(fx) else 0.0,
                   "amt_out": float(fx.loc[fx.flow == "out", "amt"].sum()) if len(fx) else 0.0,
                   "amt_in": float(fx.loc[fx.flow == "in", "amt"].sum()) if len(fx) else 0.0,
                   "members": len(f.mdm) + len(f.ent), "n_mdm": len(f.mdm), "n_ent": len(f.ent),
                   "dhe": float(rows.dhe.sum()) if len(rows) and rows.dhe.notna().any() else np.nan,
                   "pd_pct": float(rows.pd_pct_now.max()) if len(rows) and rows.pd_pct_now.notna().any() else np.nan,
                   "pd_grade": rows.sort_values("pd_pct_now", ascending=False).pd_grade_now.iloc[0] if len(rows) and rows.pd_pct_now.notna().any() else None,
                   "is_default": bool((rows.is_default.fillna(0) > 0).any()) if len(rows) else False,
                   "wb_ids": tuple(f.wb_ids), "in_wb": bool(f.wb_ids)})
    FN = pd.DataFrame(fl)

    edges = []
    Es = EG[EG.node.isin(shown)]
    for r in Es.itertuples():
        src, dst = (f"focus|{r.f}", r.node) if r.flow == "out" else (r.node, f"focus|{r.f}")
        edges.append({"src": src, "dst": dst, "amt": r.amt, "n_txn": r.n_txn, "style": r.state, "cadence": r.cadence,
                      "amt_med": r.amt_med, "last_dt": r.last_dt, "next_dt": r.next_dt, "n_streams": r.n_streams,
                      "n_reg": r.n_reg, "months": r.months, "layer": "pay"})
    if len(hidden):
        Eo = EG[EG.node.isin(set(hidden.node))].groupby(["f", "flow"]).agg(amt=("amt", "sum"), n_txn=("n_txn", "sum"), n_streams=("node", "nunique")).reset_index()
        for r in Eo.itertuples():
            src, dst = (f"focus|{r.f}", "others") if r.flow == "out" else ("others", f"focus|{r.f}")
            edges.append({"src": src, "dst": dst, "amt": r.amt, "n_txn": r.n_txn, "style": "others", "n_streams": r.n_streams, "layer": "pay"})
    if len(inner):
        Ei = _edge_agg(inner.assign(f=inner.src, node=inner.dst.astype(str), flow="out"), ["f", "node", "flow"])
        for r in Ei.itertuples():
            edges.append({"src": f"focus|{r.f}", "dst": f"focus|{r.node}", "amt": r.amt, "n_txn": r.n_txn, "style": r.state,
                          "cadence": r.cadence, "amt_med": r.amt_med, "last_dt": r.last_dt, "next_dt": r.next_dt,
                          "n_streams": r.n_streams, "n_reg": r.n_reg, "months": r.months, "layer": "pay"})

    extra = []
    if len(hidden):
        extra.append({"node": "others", "kind": "others", "label": f"{len(hidden):,} others", "id": "others",
                      "amt": float(hidden.amt.sum()), "amt_in": float(hidden.amt_in.sum()), "amt_out": float(hidden.amt_out.sum()),
                      "members": len(hidden)})

    # ---- workbook relationships: the table behind the tiles, and the overlay (one dotted line per relationship type,
    #      coloured by type), with hollow nodes for parties with no payments
    rel = []
    pay = EG.groupby(["f", "node", "flow"]).amt.sum() if len(EG) else pd.Series(dtype=float)
    ipay = inner.groupby(["src", "dst"]).amt.sum() if len(inner) else pd.Series(dtype=float)     # payer focus -> payee focus
    for r in wb_cp:
        nodes_ = node_of_wb.get(r["cp"], [])
        i = r["f"]
        j = focus_of_wb.get(r["cp"])
        if r["role"] == "party" and j is not None and j != i:
            continue                            # the same relationship is kept once, from the data center's side
        if j is not None and j != i:            # the party is itself a selected node: payments between the two selected nodes
            p_in, p_out, node_ = float(ipay.get((j, i), 0.0)), float(ipay.get((i, j), 0.0)), f"focus|{j}"
        else:
            p_in = float(sum(pay.get((i, k, "in"), 0.0) for k in nodes_))
            p_out = float(sum(pay.get((i, k, "out"), 0.0) for k in nodes_))
            node_ = nodes_[0] if nodes_ else None
        rel.append({**r, "name": PT.name.get(r["cp"], r["cp"]) if PT is not None else r["cp"],
                    "status": match.status(r["cp"]) if match else "", "node": node_,
                    "paid_to_selection": p_in, "paid_by_selection": p_out})
    REL = pd.DataFrame(rel, columns=["f", "cp", "name", "type", "role", "tabs", "amount", "amount_kind", "figs", "pct", "offbs", "status",
                                     "node", "paid_to_selection", "paid_by_selection"])
    wb_missing = 0
    if wb_cp and opts.overlay:
        drawn = set(V.node)
        paid_any = {(e["src"], e["dst"]) for e in edges} | {(e["dst"], e["src"]) for e in edges}
        rank = {}
        only = []
        for r in rel:
            i, cp = r["f"], r["cp"]
            tgt = [k for k in node_of_wb.get(cp, []) if k in drawn]
            if cp in focus_of_wb and focus_of_wb[cp] != i:
                tgt = [f"focus|{focus_of_wb[cp]}"]
            if not tgt:
                # not in the picture: a party with payments in the period (wb_nodes, before any filter) is simply not
                # drawn; one with none becomes a hollow node only when asked for (wb_nopay)
                if opts.wb_nopay and not sel_only and not wb_nodes.get(cp):
                    only.append(r)
                continue
            for k in tgt:
                j = rank.setdefault((i, k), [0])
                edges.append(_wb_edge(r, f"focus|{i}", k, (f"focus|{i}", k) in paid_any, j[0]))
                j[0] += 1
        big = {}
        for r in only:
            big[r["cp"]] = max(big.get(r["cp"], 0.0), r["amount"] if r["amount"] == r["amount"] else 0.0)
        cap_ = min(WB_ONLY_CAP, max(3, int(opts.top_n) // 2))
        keep_cp = set(sorted(big, key=lambda c: -big[c])[:cap_])
        wb_missing = max(0, len(big) - cap_)
        seen = set()
        for r in only:
            cp = r["cp"]
            if cp not in keep_cp:
                continue
            if cp not in seen:
                seen.add(cp)
                extra.append({"node": f"wb|{cp}", "kind": "wb_only", "label": r["name"], "id": cp, "amt": 0.0, "amt_in": 0.0, "amt_out": 0.0,
                              "members": 1, "wb_ids": (cp,), "in_wb": True, "wb_status": r["status"]})
            j = rank.setdefault((r["f"], f"wb|{cp}"), [0])
            edges.append(_wb_edge(r, f"focus|{r['f']}", f"wb|{cp}", False, j[0]))
            j[0] += 1
        if wb_missing:
            notes.append(f"{wb_missing:,} more workbook parties with no payments are not drawn (the largest {cap_} are).")
        not_drawn = {cp for cp in cp_ids if wb_nodes.get(cp) and not any(k in drawn for k in wb_nodes[cp]) and cp not in focus_of_wb}
        if not_drawn:
            k_ = len(not_drawn)
            notes.append(f"{k_:,} workbook part{'y' if k_ == 1 else 'ies'} with payments {'is' if k_ == 1 else 'are'} outside the top "
                         f"{int(opts.top_n)} and not drawn: tick one in the workbook table below and choose 'Show it in the picture', "
                         "or raise 'Neighbours shown'" + ("." if opts.wb_only else ", or turn on 'Workbook parties only' (More filters)."))

    nodes = pd.concat([FN, V, pd.DataFrame(extra)], ignore_index=True) if len(FN) else pd.DataFrame()
    nodes = nodes.rename(columns={"node": "key"})
    Ed = pd.DataFrame(edges) if edges else pd.DataFrame(columns=["src", "dst", "amt", "style", "layer"])
    if len(nodes):
        _layout(nodes, Ed, len(focus))
        _sizes(nodes, Ed)
    members = {}
    for k in V.node:
        ids = mem.get(k, [])
        members[k] = {"mdm": ids if not k.startswith("ent|") else [], "ent": ids if k.startswith("ent|") else []}

    T = N.copy()
    regc = EG.sort_values("amt", ascending=False).drop_duplicates("node").set_index("node") if len(EG) else None
    T["state"] = T.node.map(regc.state) if regc is not None else None
    reg_only = EG[EG.state != "casual"].sort_values("amt", ascending=False).drop_duplicates("node").set_index("node") if len(EG) else None
    for c in ("state", "cadence", "amt_med", "last_dt", "next_dt"):
        T["reg_" + c] = T.node.map(reg_only[c]) if reg_only is not None and len(reg_only) else None
    T["drawn"] = T.node.isin(shown)
    if PT is not None and len(T):
        T["wb_types"] = [", ".join(sorted({t for w in ids if w in PT.index for t in PT.types[w]})) for ids in T.wb_ids]
    else:
        T["wb_types"] = ""
    if sel_only and not any(e.get("layer") == "pay" for e in edges):
        notes.append("No payments between the selected nodes in this period.")
    PF = EG[["f", "node", "flow", "amt", "n_txn"]].copy() if len(EG) else pd.DataFrame(columns=["f", "node", "flow", "amt", "n_txn"])
    return Graph(nodes, Ed, T, notes, members, REL, PF, wb_nodes)


def _wb_edge(r: dict, src: str, dst: str, paid: bool, rank: int) -> dict:
    """A dotted workbook line for one relationship type between a selected node and a party."""
    return {"src": src, "dst": dst, "amt": r["amount"], "style": "workbook", "layer": "wb", "wb_type": r["type"],
            "wb_types": r["type"], "wb_tabs": ", ".join(r["tabs"]), "wb_name": r["name"], "wb_paid": paid, "wb_rank": rank,
            "wb_kind": r["amount_kind"], "wb_pct": r["pct"], "wb_offbs": r["offbs"], "wb_figs": r.get("figs") or {}}


def _layout(nodes: pd.DataFrame, edges: pd.DataFrame, k: int) -> None:
    """Positions: selected nodes in the middle, each with its own neighbours on the arc of the ring facing it (the
    arc grows with the number of neighbours). Neighbours shared by several selected nodes sit on an inner ring.
    Largest first, clockwise; crowded stretches are staggered over two or three radii so labels do not collide."""
    link = {}
    for e in edges.itertuples():
        for a, b in ((e.src, e.dst), (e.dst, e.src)):
            if a.startswith("focus|") and not b.startswith("focus|"):
                link.setdefault(b, set()).add(int(a.split("|")[1]))
    nb = nodes[~nodes.key.str.startswith("focus|")]
    order = {"cust": 0, "ent": 1, "others": 2, "wb_only": 3}
    nb = nb.assign(_o=nb.kind.map(order).fillna(4)).sort_values(["_o", "amt"], ascending=[True, False])
    shared = [n for n in nb.key if len(link.get(n, ())) >= 2] if k > 1 else []
    sset = set(shared)
    groups = {i: [] for i in range(k)}
    for n in nb.key:
        if n not in sset:
            groups[min(link.get(n, {0})) if k > 1 else 0].append(n)
    x, y = {}, {}
    w = {i: max(len(groups[i]), 6) for i in range(k)}
    tot = float(sum(w.values()))
    start = math.pi / 2 + (math.pi * w[0] / tot if k > 1 else 0.0)      # the first selected node's arc is centred at the top
    for i in range(k):
        span = 2 * math.pi * w[i] / tot
        mid = start - span / 2
        r0 = 0.0 if k == 1 else min(0.5, 0.18 + 0.05 * k)                # more selected nodes: a wider inner ring so their labels fit
        x[f"focus|{i}"], y[f"focus|{i}"] = r0 * math.cos(mid), r0 * math.sin(mid)
        items = groups[i]
        m = len(items)
        pad = 0.0 if k == 1 else span * 0.07
        per_rad = m / max(span - 2 * pad, 1e-6)
        for j, n in enumerate(items):
            t = j / m if k == 1 else (j + 0.5) / m
            ang = start - pad - t * (span - 2 * pad)
            flat = abs(math.cos(ang)) < 0.62                                 # top and bottom of the ring: labels run into each other
            levels = (3 if per_rad > 4.5 else 2 if per_rad > 2.2 else 1) if flat else 1
            r = 1.0 - 0.15 * (j % levels)
            x[n], y[n] = r * math.cos(ang), r * math.sin(ang)
        start -= span
    # a neighbour shared by several selected nodes sits between them, off the line that joins them: the nodes linked to
    # the same selected nodes are spread over an arc centred on the direction of those selected nodes (when they sit on
    # opposite sides, the arc is split over both sides of the line that joins them), on two alternating radii
    fa = {i: math.atan2(y[f"focus|{i}"], x[f"focus|{i}"]) if (x[f"focus|{i}"] or y[f"focus|{i}"]) else math.pi / 2 for i in range(k)}
    by_set = {}
    for n in shared:
        by_set.setdefault(tuple(sorted(link.get(n, ()))), []).append(n)
    r_in = min(0.5, 0.18 + 0.05 * k) if k > 1 else 0.0
    for ls, items in by_set.items():
        cx_, cy_ = sum(math.cos(fa[i]) for i in ls), sum(math.sin(fa[i]) for i in ls)
        if abs(cx_) + abs(cy_) > 0.35 * len(ls):
            centres = [math.atan2(cy_, cx_)]
        else:                                   # opposite selected nodes: both sides of the line that joins them
            perp = (fa[ls[0]] + fa[ls[-1]]) / 2
            centres = [perp, perp + math.pi]
        parts = [items[c::len(centres)] for c in range(len(centres))]
        for centre, part in zip(centres, parts):
            m = len(part)
            span = min(0.16 * m, 1.9)
            for j, n in enumerate(part):
                ang = centre + (span * ((j + 0.5) / m - 0.5) if m > 1 else 0.0)
                r = r_in + 0.32 + 0.12 * (j % 2)
                x[n], y[n] = r * math.cos(ang), r * math.sin(ang)
    nodes["x"] = nodes.key.map(x).fillna(0.0) * 1.45
    nodes["y"] = nodes.key.map(y).fillna(0.0)


WIDTH_KINDS = ("payments", "commitment", "tenant revenue", "exposure")
# when one relationship carries several workbook figures, the line width follows the first of these that it has
FIG_PRIORITY = ("commitment", "tenant revenue", "exposure", "payments", "MW", "other")


def _sizes(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    """Marker size and line width grow with the square root of the dollars (floor and cap keep small ones visible)."""
    nb = nodes[nodes.kind.isin(["cust", "ent"])]
    mx = float(nb.amt.max()) if len(nb) and nb.amt.max() > 0 else 1.0
    fmx = float(nodes.loc[nodes.kind == "focus", "amt"].max() or 0) or 1.0
    size = []
    for r in nodes.itertuples():
        if r.kind == "focus":
            size.append(34 + 18 * math.sqrt(max(r.amt, 0) / fmx))
        elif r.kind == "others":
            size.append(26.0)
        elif r.kind == "wb_only":
            size.append(13.0)
        else:
            size.append(9 + 33 * math.sqrt(max(r.amt, 0) / mx))
    nodes["size"] = size
    if len(edges):
        pay = edges[(edges.layer == "pay") & (edges["style"] != "between")]
        emx = float(pay.amt.max()) if len(pay) and pay.amt.max() > 0 else 1.0
        btw = edges[edges["style"] == "between"]
        bmx = float(btw.amt.max()) if len(btw) and btw.amt.max() > 0 else 1.0
        # workbook lines: width by the workbook figure, compared only with figures of the same kind (payments, commitments,
        # tenant revenue, exposure); MW and other figures keep a fixed width
        wbk = edges[edges.layer == "wb"]
        kmx = {}
        if len(wbk) and "wb_kind" in wbk:
            for k_, g_ in wbk.groupby("wb_kind"):
                v_ = pd.to_numeric(g_.amt, errors="coerce")
                if k_ in WIDTH_KINDS and v_.max() == v_.max() and v_.max() > 0:
                    kmx[k_] = float(v_.max())

        def wbw(e):
            a_ = getattr(e, "amt", np.nan)
            k_ = getattr(e, "wb_kind", None)
            if k_ in kmx and a_ == a_ and a_ is not None and a_ > 0:
                return 1.2 + 4.3 * math.sqrt(a_ / kmx[k_])
            return 1.6
        edges["width"] = [wbw(e) if e.layer == "wb" else (0.7 + 1.1 * math.sqrt(max(e.amt, 0) / bmx) if e.style == "between"
                          else 1.0 + 8.0 * math.sqrt(max(e.amt or 0, 0) / emx)) for e in edges.itertuples()]


def between_sql(mdm, ent, first: str, last: str) -> str:
    conds = [f"(p.`scope` = 'int' AND p.`dir` = 'out' AND p.other IN ({_in(mdm)}))"] if mdm else []
    if ent:
        conds.append(f"(p.`scope` = 'ext' AND p.other IN ({_in(ent)}))")
    return f"""
SELECT CAST(p.cust AS STRING) AS cust, p.`dir` AS dir, p.`scope` AS scope, CAST(p.other AS STRING) AS other,
       SUM(CAST(p.amount AS DOUBLE)) AS amt, SUM(CAST(p.n_txn AS DOUBLE)) AS n_txn
FROM {T_PAIR} p
WHERE p.`month` BETWEEN '{_m(first)}' AND '{_m(last)}' AND p.cust IN ({_in(mdm)}) AND ({' OR '.join(conds)})
GROUP BY CAST(p.cust AS STRING), p.`dir`, p.`scope`, CAST(p.other AS STRING)"""


def between_edges(members: dict, first: str, last: str) -> pd.DataFrame:
    """Payments among the drawn neighbours themselves (not through the selection): src, dst, amt, n_txn."""
    n_of_m = {m: k for k, v in members.items() for m in v["mdm"]}
    n_of_e = {e: k for k, v in members.items() for e in v["ent"]}
    mdm, ent = safe_ids(n_of_m)[:MAX_IDS], safe_ids(n_of_e)[:MAX_IDS]
    if not mdm or (len(mdm) < 2 and not ent):
        return pd.DataFrame(columns=["src", "dst", "amt", "n_txn"])
    R = _num(_str(run_sql(between_sql(mdm, ent, first, last), "between neighbours"), ["cust", "dir", "scope", "other"]), ["amt", "n_txn"])
    if R.empty:
        return pd.DataFrame(columns=["src", "dst", "amt", "n_txn"])
    a = R.cust.map(n_of_m)
    b = R.other.map(n_of_e).where(R.scope == "ext", R.other.map(n_of_m))
    out = R.dir == "out"
    R = R.assign(src=a.where(out, b), dst=b.where(out, a)).dropna(subset=["src", "dst"])
    R = R[R.src != R.dst]
    return R.groupby(["src", "dst"], sort=False).agg(amt=("amt", "sum"), n_txn=("n_txn", "sum")).reset_index()


def add_between(G: Graph, B: pd.DataFrame) -> None:
    """Put neighbour-to-neighbour payments on the graph as thin muted lines on their own width scale."""
    if B is None or B.empty:
        return
    B = B.assign(style="between", layer="pay")
    G.edges = pd.concat([G.edges.drop(columns=["width"], errors="ignore"), B], ignore_index=True)
    _sizes(G.nodes, G.edges)


# =============================================================================== customer page
def customer_flows(mdm_ids, met_cols) -> pd.DataFrame:
    """Money in and out per month for a set of customers (all months held)."""
    cols = _pick(met_cols, ["amt_all_in", "amt_all_out", "amt_ext_in", "amt_ext_out", "amt_int_in", "amt_int_out",
                            "ntxn_all_in", "ntxn_all_out", "ncpty_all_in", "ncpty_all_out"])
    if not cols:
        return pd.DataFrame(columns=["month"])
    sel = ", ".join(f"SUM(CAST({c} AS DOUBLE)) AS {c}" for c in cols)
    parts = [run_sql(f"SELECT `month` AS month, {sel} FROM {T_CUST_MET} WHERE mdm_id IN ({_in(ch)}) GROUP BY `month`", "customer flows")
             for ch in _chunks(safe_ids(mdm_ids))]
    if not parts:
        return pd.DataFrame(columns=["month"] + cols)
    D = _num(pd.concat(parts, ignore_index=True), cols)
    return D.groupby("month", as_index=False)[cols].sum().sort_values("month")


def customer_credit(pwr_ids, tm_cols) -> pd.DataFrame:
    """Credit rows per power id per month: DHE, PD, default, past due, watchlist and other exposures."""
    cols = _pick(tm_cols, ["dhe", "pd_pct_now", "pd_grade_now", "is_default", "past_due_days", "watchlist_exposure", "wrre", "mre",
                           "soft_exposure"])
    if not cols or not pwr_ids:
        return pd.DataFrame(columns=["month", "customer_pwr_id"])
    sel = ", ".join(cols)
    parts = [run_sql(f"SELECT `month` AS month, CAST(customer_pwr_id AS STRING) AS customer_pwr_id, {sel} FROM {T_TM} "
                     f"WHERE customer_pwr_id IN ({_in(ch)})", "customer credit") for ch in _chunks(safe_ids(pwr_ids))]
    D = pd.concat(parts, ignore_index=True)
    return _num(_str(D, ["month", "customer_pwr_id", "pd_grade_now"]), [c for c in cols if c != "pd_grade_now"]).sort_values("month")


def credit_by_month(D: pd.DataFrame) -> pd.DataFrame:
    """One row per month over the power ids: exposures summed, PD and past-due as the worst value."""
    if D.empty:
        return D
    agg = {}
    for c in ("dhe", "watchlist_exposure", "wrre", "mre", "soft_exposure"):
        if c in D:
            agg[c] = (c, lambda s: s.sum(min_count=1))
    for c in ("pd_pct_now", "past_due_days", "is_default"):
        if c in D:
            agg[c] = (c, "max")
    out = D.groupby("month").agg(**agg).reset_index()
    if "pd_grade_now" in D and "pd_pct_now" in D:
        w = D.sort_values("pd_pct_now", ascending=False).drop_duplicates("month").set_index("month").pd_grade_now
        out["pd_grade_now"] = out.month.map(w)
    return out.sort_values("month")


def customer_deposits(pwr_ids, dep_cols) -> pd.DataFrame:
    """Deposit balances per month (summed over the power ids); empty when the table is not there."""
    cols = _pick(dep_cols, ["dep_bal_eom", "dep_bal_mean", "dep_bal_min", "dep_bal_max"])
    if not cols or not dep_cols or not {"customer_pwr_id", "month"} <= set(dep_cols) or not pwr_ids:
        return pd.DataFrame(columns=["month"])
    sel = ", ".join(f"SUM(CAST({c} AS DOUBLE)) AS {c}" for c in cols)
    parts = [run_sql(f"SELECT `month` AS month, {sel} FROM {T_DEP} WHERE customer_pwr_id IN ({_in(ch)}) GROUP BY `month`", "deposits")
             for ch in _chunks(safe_ids(pwr_ids))]
    D = _num(pd.concat(parts, ignore_index=True), cols)
    return D.groupby("month", as_index=False)[cols].sum().sort_values("month")


# =============================================================================== counterparty page (as in the Prospect Finder)
RAILS = [("ach", "ACH"), ("wire", "Wire"), ("rtp_prt", "RTP"), ("rtp_p2p", "RTP P2P"), ("check", "Check"), ("pcard", "Card")]
# Month-by-month charts: (title, unit, [(column, series label)], what it means). A chart shows the columns that exist.
TREND_PANELS = [
    ("PNC clients", "count", [("n_cust_in", "paying it"), ("n_cust_out", "it pays")], "Distinct PNC clients in the month."),
    ("Money with PNC clients", "flow", [("amt_in", "received"), ("amt_out", "paid")], "Money it received from and paid to PNC clients."),
    ("TM clients", "count", [("n_cust_tm_in", "paying it"), ("n_cust_tm_out", "it pays")], "Distinct TM clients in the month."),
    ("Average payment", "usd", [("avg_ticket_in", "received"), ("avg_ticket_out", "paid")], "Money divided by the number of payments."),
    ("Days with payments", "count", [("active_days_in", "received"), ("active_days_out", "paid")],
     "Days in the month with at least one payment."),
    ("Share of its largest PNC client", "pct", [("top1_share_in", "received"), ("top1_share_out", "paid")],
     "How much of its money with PNC clients comes from (goes to) a single client."),
    ("Clients gained and lost", "count", [("new_cust_in", "new payers"), ("lost_cust_in", "lost payers")],
     "PNC clients paying it for the first time in 12 months, and those that stopped."),
    ("Clients that depend on it", "count", [("n_cust_dep50_in", "pay it 50%+ of their outflow"), ("n_cust_dep50_out", "get 50%+ of their inflow from it")],
     "PNC clients for whom it is at least half of their money out (or in)."),
    ("Banks it uses", "count", [("n_fi", "banks")], "Banks its accounts sit at, as seen on payments with PNC clients."),
]


def cpty_trend(ent_id: str, met_cols) -> pd.DataFrame:
    """One counterparty month by month, with every trend column that exists."""
    (eid,) = safe_ids([ent_id]) or [None]
    want = ["ent_name", "name_class", "hub_tier", "n_cust_all"] + [c for _, _, ser, _ in TREND_PANELS for c, _ in ser]
    cols = _pick(met_cols, list(dict.fromkeys(want)))
    if eid is None or not met_cols:
        return pd.DataFrame(columns=["month"])
    sel = "".join(f", {c}" for c in cols)
    D = run_sql(f"SELECT `month` AS month{sel} FROM {T_CPTY_MET} WHERE ent_id = '{eid}'", "counterparty trend")
    return _num(D, [c for c in cols if c not in ("ent_name", "name_class")]).sort_values("month").reset_index(drop=True)


def cpty_clients_sql(ent_ids, first: str, last: str, cdim_cols, limit: int = 5000) -> str:
    opt = _pick(cdim_cols, ["is_tm", "party_type", "naics_desc"])
    sel = "".join(f", c.{c}" for c in opt)
    amt, ntx = "CAST(p.amount AS DOUBLE)", "CAST(p.n_txn AS DOUBLE)"
    return f"""
SELECT CAST(p.cust AS STRING) AS mdm_id, c.customer_name, CAST(c.customer_pwr_id AS STRING) AS customer_pwr_id{sel},
       SUM(CASE WHEN p.`dir` = 'out' THEN {amt} ELSE 0 END) AS paid_to_it,
       SUM(CASE WHEN p.`dir` = 'in' THEN {amt} ELSE 0 END) AS received_from_it,
       SUM(CASE WHEN p.`dir` = 'out' THEN {ntx} ELSE 0 END) AS n_paid,
       SUM(CASE WHEN p.`dir` = 'in' THEN {ntx} ELSE 0 END) AS n_received,
       COUNT(DISTINCT p.`month`) AS months
FROM {T_PAIR} p JOIN {T_CDIM} c ON p.cust = c.mdm_id
WHERE p.`month` BETWEEN '{_m(first)}' AND '{_m(last)}' AND p.`scope` = 'ext' AND p.other IN ({_in(ent_ids)})
GROUP BY CAST(p.cust AS STRING), c.customer_name, CAST(c.customer_pwr_id AS STRING){sel}
ORDER BY SUM({amt}) DESC
LIMIT {int(limit)}"""


def cpty_clients(ent_ids, first: str, last: str, cdim_cols) -> pd.DataFrame:
    """PNC customers dealing with one counterparty or a group of them (summed over the group)."""
    ids = safe_ids([ent_ids] if isinstance(ent_ids, str) else ent_ids)[:MAX_IDS]
    if not ids:
        return pd.DataFrame()
    D = run_sql(cpty_clients_sql(ids, first, last, cdim_cols), "counterparty clients")
    return _num(_str(D, ["mdm_id", "customer_name", "customer_pwr_id", "party_type", "naics_desc"]),
                ["paid_to_it", "received_from_it", "n_paid", "n_received", "months", "is_tm"])


def cpty_accounts_sql(ent_ids, first: str, last: str, routing_col, have_names: bool, limit: int = 5000) -> str:
    """Accounts merged into the counterparty, with name and bank as they appear on the payments in the period."""
    joins, bank = [], ["m.fi"]
    if routing_col:
        joins.append(f"LEFT JOIN (SELECT CAST({routing_col} AS STRING) AS rt, MAX(fi_canonical) AS fi_c "
                     f"FROM {T_FI_ROUTING} GROUP BY CAST({routing_col} AS STRING)) r "
                     f"ON r.rt = regexp_extract(m.cpty_id, '^([0-9]{{9}})-', 1)")
        bank.insert(0, "r.fi_c")
    if have_names:
        joins.append(f"LEFT JOIN (SELECT fi_raw, MAX(fi_canonical) AS fi_c FROM {T_FI_NAMES} GROUP BY fi_raw) nm "
                     f"ON nm.fi_raw = m.fi")
        bank.insert(1 if routing_col else 0, "nm.fi_c")
    nl = "\n"
    return f"""
WITH acct_ids AS (SELECT DISTINCT cpty_id, ent_l2 FROM {T_MAP} WHERE ent_l2 IN ({_in(ent_ids)})),
m AS (
  SELECT t.cpty_id, acct_ids.ent_l2 AS ent_id, t.cpty_name, t.fi, SUM(CAST(t.amount AS DOUBLE)) AS amt, SUM(CAST(t.n_txn AS DOUBLE)) AS n_txn,
         MIN(t.`month`) AS first_month, MAX(t.`month`) AS last_month
  FROM {T_CPTY_MONTH} t JOIN acct_ids ON t.cpty_id = acct_ids.cpty_id
  WHERE t.`month` BETWEEN '{_m(first)}' AND '{_m(last)}'
  GROUP BY t.cpty_id, acct_ids.ent_l2, t.cpty_name, t.fi
)
SELECT m.cpty_id, m.ent_id, m.cpty_name, m.fi, COALESCE({', '.join(bank)}) AS bank, m.amt, m.n_txn, m.first_month, m.last_month
FROM m
{nl.join(joins)}
ORDER BY m.amt DESC
LIMIT {int(limit)}"""


def mask_account(cpty_id) -> str:
    """Account ids are never shown in full: bank routing part kept, the rest reduced to its last 4 characters."""
    s = str(cpty_id or "")
    m = re.match(r"^(\d{9})-(.*)$", s)
    tail = m.group(2) if m else s
    return (m.group(1) + "-" if m else "") + "•••" + tail[-4:]


def cpty_accounts(ent_ids, first: str, last: str, cols: dict) -> pd.DataFrame:
    """Accounts of a counterparty (or a group): masked id, names seen, bank, dollars and payments. Empty when tables are missing."""
    ids = safe_ids([ent_ids] if isinstance(ent_ids, str) else ent_ids)[:MAX_IDS]
    eid = ids or None
    need = cols.get("map") and {"cpty_id", "ent_l2"} <= set(cols["map"]) and cols.get("cpty_month") and \
        {"cpty_id", "cpty_name", "fi", "amount", "n_txn", "month"} <= set(cols["cpty_month"])
    if eid is None or not need:
        return pd.DataFrame()
    rc = cols.get("fi_routing") or set()
    rcol = next((c for c in sorted(rc) if "rout" in c and "fi" not in c), None) if "fi_canonical" in rc else None
    names = {"fi_raw", "fi_canonical"} <= (cols.get("fi_names") or set())
    D = run_sql(cpty_accounts_sql(eid, first, last, rcol, names), "counterparty accounts")
    D = _num(_str(D, ["cpty_id", "ent_id", "cpty_name", "fi", "bank", "first_month", "last_month"]), ["amt", "n_txn"])
    if D.empty:
        return D
    D["bank"] = D.bank.where(D.bank.notna(), "(not known)")
    g = D.groupby("cpty_id", sort=False)
    A = g.agg(amt=("amt", "sum"), n_txn=("n_txn", "sum"), first_month=("first_month", "min"), last_month=("last_month", "max"),
              bank=("bank", "first"), ent_id=("ent_id", "first"), names=("cpty_name", lambda s: " / ".join(dict.fromkeys(v for v in s if isinstance(v, str)))),
              n_names=("cpty_name", "nunique")).reset_index()
    A["account"] = A.cpty_id.map(mask_account)
    return A.sort_values("amt", ascending=False).reset_index(drop=True)


def group_trend(ent_ids) -> pd.DataFrame:
    """A group of outside counterparties month by month, from the pair table (so PNC clients are counted once even
    when they deal with several accounts of the group). Seen from the group: amt_in = it received from PNC customers."""
    ids = safe_ids(ent_ids)[:MAX_IDS]
    if not ids:
        return pd.DataFrame(columns=["month"])
    D = run_sql(f"""
SELECT p.`month` AS month, p.`dir` AS dir, SUM(CAST(p.amount AS DOUBLE)) AS amt, SUM(CAST(p.n_txn AS DOUBLE)) AS n_txn,
       COUNT(DISTINCT p.cust) AS n_cust
FROM {T_PAIR} p
WHERE p.`scope` = 'ext' AND p.other IN ({_in(ids)})
GROUP BY p.`month`, p.`dir`""", "group trend")
    D = _num(_str(D, ["month", "dir"]), ["amt", "n_txn", "n_cust"])
    if D.empty:
        return pd.DataFrame(columns=["month"])
    W = D.pivot_table(index="month", columns="dir", values=["amt", "n_txn", "n_cust"], aggfunc="sum").fillna(0)
    out = pd.DataFrame({"month": W.index})
    for v in ("amt", "n_txn", "n_cust"):          # the customer paid ('out') = the group received ('in')
        out[f"{v}_in"] = W[(v, "out")].values if (v, "out") in W.columns else 0.0
        out[f"{v}_out"] = W[(v, "in")].values if (v, "in") in W.columns else 0.0
    return out.sort_values("month").reset_index(drop=True)


# =============================================================================== network metrics (F3) for the detail pages
NET_SNAP_SERIES = ["pr_obs_pct", "pr_int_pct", "trophic_level", "circulation_hops", "core_number", "backbone_amt_share",
                   "community_uid", "community_size", "community_stability", "community_quality", "window_months"]
NET_LOCAL_SERIES = ["stressed_in_share", "stressed_out_share", "n_stressed_payers", "exposure2_in", "turnover_1m", "turnover_3m",
                    "tie_age_mean", "amt_share_ties_12m", "recip_share", "shared_cpty_amt_share_in", "intra_family_amt_share", "reach2_int"]


def customer_network(mdm_ids, snap_cols, local_cols) -> tuple:
    """Network position by month (pkg_cust_net_snapshot) and local network metrics by month (pkg_cust_net_monthly)
    for a set of customers, one row per customer and month. Either can be empty when its table is not there."""
    ids = safe_ids(mdm_ids)[:MAX_IDS]
    out = []
    for table, cols, want in ((T_NET_CUST, snap_cols, NET_SNAP_SERIES), (T_NET_LOCAL, local_cols, NET_LOCAL_SERIES)):
        opt = _pick(cols, want)
        if not ids or not cols or "mdm_id" not in cols or not opt:
            out.append(pd.DataFrame(columns=["mdm_id", "month"] + want))
            continue
        sel = "".join(f", {c}" for c in opt)
        D = pd.concat([run_sql(f"SELECT CAST(mdm_id AS STRING) AS mdm_id, `month` AS month{sel} FROM {table} WHERE mdm_id IN ({_in(ch)})",
                               "customer network") for ch in _chunks(ids)], ignore_index=True)
        for c in want:
            if c not in D:
                D[c] = np.nan
        D = _str(D, ["mdm_id", "month", "community_uid", "community_quality"])
        out.append(_num(D, [c for c in want if c not in ("community_uid", "community_quality")]).sort_values(["mdm_id", "month"]))
    return tuple(out)


def cpty_network(ent_id: str, cols) -> pd.DataFrame:
    """One outside entity's network snapshot by window (pkg_cpty_net_snapshot); empty when the table is not there."""
    (eid,) = safe_ids([ent_id]) or [None]
    opt = _pick(cols, NET_CPTY_COLS)
    if eid is None or not cols or "ent_id" not in cols or not opt:
        return pd.DataFrame(columns=["month"] + NET_CPTY_COLS)
    D = run_sql(f"SELECT `month` AS month, {', '.join(opt)} FROM {T_NET_CPTY} WHERE ent_id = '{eid}'", "counterparty network")
    for c in NET_CPTY_COLS:
        if c not in D:
            D[c] = np.nan
    return _num(_str(D, ["month"]), NET_CPTY_COLS).sort_values("month").reset_index(drop=True)
