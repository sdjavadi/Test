"""
Data Center Workbook Map: reads the data center workbook and turns it into one network of companies.
No Streamlit and no database here (the app is app.py).

    read_workbook   the 2nd and 3rd order lists -> one row per workbook line (from dc_core.py, draft 8)
    read_credit     DHE and Borrower PD by Power ID, when the workbook has them as columns
    parties         one row per workbook id                                   (from dc_core.py, draft 8)
    build_links     each workbook line as a link between two companies; one company = one node (ids grouped by name key)
    network         the nodes and lines for one view (tabs, relationship types, data centers, hops, bubble size)
"""
from __future__ import annotations

import datetime as dt
import io
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ copied from dc_core.py (draft 7), unchanged
DEFAULT_DC_IDS = {"DCM9999999", "DCC9999999"}        # the workbook's "Default DC" bucket
REAL = "Power ID"
LEGAL = ["INC", "INCORPORATED", "LLC", "LP", "LLP", "LTD", "LIMITED", "CORP", "CORPORATION", "CO", "COMPANY", "PLC",
         "NA", "SA", "GMBH"]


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
                ("pnc_flag", lambda h: "pnc flag" in h),
                # draft 8: the combined "2nd Order Final List" says where each row comes from (S&P, TDH ...)
                ("source", lambda h: h in ("source", "data source"))]
# Draft 8: the "3rd Order Final List" tab: a second-order party (left) and the parties it deals with (right). Read into
# the same columns, the second-order party on the data-center side (dc_*) and the third-order party on the party side.
_FIELD_RULES_3 = [("dc_id", lambda h: h.startswith("second order power")),
                  ("dc_name", lambda h: h.startswith("second order customer name")),
                  ("so_id", lambda h: h.startswith("third order cust") and "power" in h),
                  ("so_name", lambda h: h.startswith("third order customer name")),
                  ("so_type", lambda h: h.startswith("third order relationship type") or h.startswith("third order relationship typ")),
                  ("so_amount", lambda h: h.startswith("third order loan amount")),
                  ("so_pct_raw", lambda h: h.startswith("third order relationship %")),
                  ("so_assign", lambda h: h.startswith("third order relationship assignment")),
                  ("so_loan_type", lambda h: h.startswith("third order loan typ")),
                  ("so_offbs_raw", lambda h: h.startswith("third order off")),
                  ("source", lambda h: h in ("source", "data source"))]
SKIP_TABS = ("glossary", "library", "id master")
NOT_OFFBS = ("", "not off b/s", "not off bs", "not off balance sheet", "no", "n", "none", "nan", "ukn", "unknown", "n/a", "na", "-")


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
    Columns are found by header text, so their order may differ per tab.
    Draft 8: a tab with second-order and third-order columns (the "3rd Order Final List") is read too: its rows have
    order 3, the second-order party in dc_id / dc_name and the third-order party in so_id / so_name. Rows of the
    data-center tabs have order 2. `source` is the row's Source column (S&P, TDH, Transaction Data ...), else the tab."""
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, data_only=True)
    frames = []
    for ws in wb.worksheets:
        if any(w in ws.title.lower() for w in SKIP_TABS):      # glossary, id library: reference tabs, not relationships
            continue
        used = [(r, c) for (r, c), cell in getattr(ws, "_cells", {}).items() if cell.value is not None]
        if not used:
            continue
        nr, nc = max(r for r, _ in used), max(c for _, c in used)
        df = pd.DataFrame([[_txt(v) for v in r] for r in ws.iter_rows(min_row=1, max_row=nr, max_col=nc, values_only=True)])
        hdr, rules, order = _find_header(df, ["master power", "second order"]), _FIELD_RULES, 2
        if hdr is None:
            hdr, rules, order = _find_header(df, ["second order", "third order"]), _FIELD_RULES_3, 3
        if hdr is None:
            continue
        heads = [_norm(v) for v in df.iloc[hdr].tolist()]
        body = df.iloc[hdr + 1:].dropna(how="all")
        out = pd.DataFrame({"tab": ws.title, "excel_row": (body.index + 1).astype(int), "order": order}, index=body.index)
        for f, _ in _FIELD_RULES:
            out[f] = None
        for f, test in rules:
            j = next((j for j, h in enumerate(heads) if test(h)), None)
            out[f] = body.iloc[:, j].astype(object) if j is not None else None
        frames.append(out)
    if not frames:
        raise ValueError("No relationship tab found (looked for 'Master Power ID' and 'Second Order' headers, or 'Second Order' "
                         "and 'Third Order' headers).")
    E = pd.concat(frames, ignore_index=True)
    if not (E.order == 2).any():
        raise ValueError("Only a third-order tab was found: the workbook needs a tab with 'Master Power ID' and 'Second Order' columns.")
    for c in ("master_id", "dc_id", "so_id"):
        E[c] = E[c].map(clean_id).astype(object)
    for c in ("master_name", "dc_name", "so_name"):
        E[c] = E[c].map(lambda v: v if isinstance(v, str) and v.strip() else None).astype(object)
    E = E[(E.order == 2) | E.so_id.notna() | E.so_name.notna()].reset_index(drop=True)
    E["amount"] = E.so_amount.map(parse_amt)
    E["type"] = E.so_type.map(lambda v: str(v).strip().title() if isinstance(v, str) and v.strip() else "(blank)")
    E["pct"] = E.so_pct_raw.map(parse_pct)
    E["source"] = [str(v).strip() if isinstance(v, str) and v.strip() else t for v, t in zip(E.source, E.tab)]
    E["so_assign"] = E.so_assign.map(lambda v: str(v).strip() if isinstance(v, str) and v.strip() else None)
    # Off-balance sheet: a dollar figure in older workbooks; in the final lists a label ("Not off B/S", "Leases not yet
    # commenced", "Purchase Commitments" ...). A row labelled as off-balance sheet counts with its loan amount.
    lab = E.so_offbs_raw.map(lambda v: str(v).strip() if isinstance(v, str) and parse_amt(v) != parse_amt(v) else None)
    E["offbs_label"] = lab.where(lab.map(lambda v: isinstance(v, str) and _norm(v) not in NOT_OFFBS), None)
    num = E.so_offbs_raw.map(parse_amt)
    E["offbs"] = num.where(num.notna(), E.amount.where(E.offbs_label.notna()))
    E["amount_kind"] = [amount_kind(t, lt, src) for t, lt, src in zip(E.type, E.so_loan_type, E.source)]
    return E.drop(columns=["so_type", "so_amount", "so_pct_raw", "so_offbs_raw"])


def amount_kind(rel_type: str, loan_type, tab: str) -> str:
    """What the workbook figure on a line measures. It differs by source and type (payments in TDH and the transaction
    data, commitments for lenders, a tenant's revenue, MW of power), so figures of different kinds are never added
    together. `tab` is the row's source (the tab name when there is no Source column)."""
    lt = str(loan_type or "").strip().lower()
    t = str(tab or "").strip().upper()
    if "mw" in lt:
        return "MW"
    if t.startswith("TDH") or "TRANSACTION" in t or "tdh" in lt or "transaction" in lt:
        return "payments"
    if rel_type == "Financing":
        return "commitment"
    if rel_type == "Customer" and t.startswith("OFFERING"):
        return "tenant revenue"
    if t.startswith("SCORECARD") or t.startswith("SURVEY"):
        return "exposure"
    return "other"


WB_TYPES = ["Customer", "Supplier", "Financing", "Equity", "Offtaker", "Data Center"]     # display order of relationship types
ROLES = [("Data center parent", "master_id", "master_name"), ("Data center entity", "dc_id", "dc_name"),
         ("Second-order party", "so_id", "so_name")]
ROLE_NAMES = ["Data center parent", "Data center entity", "Second-order party", "Third-order party"]


def _role_rows(E: pd.DataFrame):
    """(role, id column, name column, rows) for every role a workbook id can play. Third-order rows (order 3) hold a
    second-order party on the data-center side and a third-order party on the party side."""
    o2 = E.order != 3 if "order" in E else pd.Series(True, index=E.index)
    yield "Data center parent", "master_id", "master_name", E[o2]
    yield "Data center entity", "dc_id", "dc_name", E[o2]
    yield "Second-order party", "so_id", "so_name", E[o2]
    yield "Second-order party", "dc_id", "dc_name", E[~o2]
    yield "Third-order party", "so_id", "so_name", E[~o2]


def parties(E: pd.DataFrame) -> pd.DataFrame:
    """One row per workbook id (the 'Default DC' bucket left out): name, id kind, roles, tabs, relationship types."""
    parts = []
    for role, ic, nc, R in _role_rows(E):
        d = R[[ic, nc, "tab", "type"]].rename(columns={ic: "id", nc: "name"}).dropna(subset=["id"])
        d = d.assign(role=role, type=d.type if (role == "Second-order party" and ic == "so_id") or role == "Third-order party" else None)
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
        "roles": g.role.agg(lambda s: tuple(r for r in ROLE_NAMES if r in set(s))),
        "tabs": g.tab.agg(lambda s: tuple(dict.fromkeys(s))),
        "types": g.type.agg(lambda s: tuple(sorted({v for v in s if isinstance(v, str)}))),
        "rows": g.size()}).reset_index()
    P["name"] = P.name.where(P.name.notna(), P.id)
    # the same company can carry several ids across tabs (a Power ID in one, a made-up id in another): gkey groups them
    P["gkey"] = [name_key(n) or i for n, i in zip(P.name, P.id)]
    return P


# =============================================================================== credit columns (DHE, Borrower PD)
def _credit_cols(heads):
    """(DHE column, PD column) indexes in a header row, or None."""
    dhe = next((j for j, h in enumerate(heads) if re.search(r"\bdhe\b", h) or "direct hard exposure" in h), None)
    pd_ = next((j for j, h in enumerate(heads) if re.search(r"\bpd\b", h) or "probability of default" in h), None)
    return dhe, pd_


def read_credit(src) -> pd.DataFrame:
    """DHE and Borrower PD by Power ID, from any tab that has them as columns (the glossary skipped). The id column of a
    figure is the nearest 'Power ID' column to its left. One row per id: the largest DHE and the highest PD listed.
    Empty when the workbook has no such columns."""
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, data_only=True, read_only=True)
    rows = []
    for ws in wb.worksheets:
        if "glossary" in ws.title.lower():
            continue
        top = [[_txt(v) for v in r] for r in ws.iter_rows(max_row=15, values_only=True)]
        if not any(_credit_cols([_norm(v) for v in r]) != (None, None) for r in top):
            continue                       # v2.1: no DHE / PD header in the first rows: the tab's body is not read
        data = [[_txt(v) for v in r] for r in ws.iter_rows(values_only=True)]
        df = pd.DataFrame(data)
        for i in range(min(15, len(df))):
            heads = [_norm(v) for v in df.iloc[i].tolist()]
            dhe, pdc = _credit_cols(heads)
            if dhe is None and pdc is None:
                continue
            ids = [j for j, h in enumerate(heads) if "power id" in h]
            for col, what in ((dhe, "dhe"), (pdc, "pd")):
                if col is None:
                    continue
                left = [j for j in ids if j < col]
                if not left:
                    continue
                body = df.iloc[i + 1:]
                rows.append(pd.DataFrame({"id": body.iloc[:, left[-1]].map(clean_id), "what": what,
                                          "v": body.iloc[:, col].map(parse_amt if what == "dhe" else parse_pct)}))
            break
    if not rows:
        return pd.DataFrame(columns=["id", "dhe", "pd"])
    R = pd.concat(rows, ignore_index=True).dropna()
    return R.pivot_table(index="id", columns="what", values="v", aggfunc="max").reindex(columns=["dhe", "pd"]).reset_index()


# =============================================================================== the network (new in this app)
FIG_PRIORITY = ("commitment", "tenant revenue", "exposure", "payments", "MW", "other")   # which figure a line shows first
MONEY_KINDS = ("payments", "commitment", "tenant revenue", "exposure", "other")
# colour per relationship type (validated for a dark page: lightness band, colour-blind separation, contrast) and the
# way the arrow points: "to_dc" = from the party to the listing company (it pays or lends to it), "from_dc" = the listing
# company pays the party, None = no arrow (the workbook does not say which way). v2: Offtaker lime, with a dash-dot line.
TYPE_STYLE = {"Customer": ("#8b7cf6", "to_dc", "pays the listing company (a tenant or client)"),
              "Supplier": ("#0d9a8a", "from_dc", "is paid by the listing company"),
              "Financing": ("#b87a08", "to_dc", "lends to the listing company"),
              "Equity": ("#e64593", None, "holds an equity stake in the listing company"),
              "Offtaker": ("#84cc16", "to_dc", "buys the output (power, capacity) of the listing company"),
              "Data Center": ("#3b82f6", None, "is another data center the listing company works with")}
TYPE_DASH = {"Offtaker": [10, 4, 2, 4]}
OTHER_STYLE = ("#9aa3b2", None, "other relationship")
PARENT = "Parent"
PARENT_STYLE = ("#6b7280", "to_dc", "owns the data center entity")
SIZE_LINKS = "Number of companies linked"
TILE_TYPES = ["Supplier", "Customer", "Equity", "Financing", "Offtaker"]     # summary tiles, first row
LEVEL = {2: "2nd order", 3: "3rd order"}


def type_style(t: str):
    return PARENT_STYLE if t == PARENT else TYPE_STYLE.get(t, OTHER_STYLE)


def fmt_amount(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if kind == "MW":
        return f"{v:,.1f} MW"
    return f"${v:,.0f}"


@dataclass
class Book:
    """The workbook as companies and links."""
    E: pd.DataFrame           # read_workbook rows
    P: pd.DataFrame           # parties(): one row per workbook id
    C: pd.DataFrame           # one row per company (key = gkey): name, ids, pnc, is_dc, tabs, types, dhe, pd
    L: pd.DataFrame           # one row per workbook line as a link: a (listing side), b (party), type, figures
    dropped: int              # lines that name no listing company or no party
    tabs: list = field(default_factory=list)
    types: list = field(default_factory=list)
    credit: str = ""          # where DHE / PD come from: "columns", "loan type" or "" (not in the workbook)


def build_links(E: pd.DataFrame, K: pd.DataFrame = None) -> Book:
    """Each workbook line links its listing company to the party it lists. 2nd order list: the data center (the entity,
    or its parent when the entity is blank or the Default DC bucket) -> the second-order party; 3rd order list: the
    second-order party -> the third-order party. A parent and its entity are linked by a 'Parent' line. Every id is
    replaced by its company key (gkey), so a company listed under several ids or tabs is one node.
    K: read_credit() (DHE and PD by Power ID), optional."""
    if "order" not in E:
        E = E.assign(order=2)
    for c in ("source", "offbs_label"):
        if c not in E:
            E = E.assign(**{c: E.tab if c == "source" else None})
    P = parties(E)
    key = dict(zip(P.id, P.gkey))
    ok = lambda i: isinstance(i, str) and i not in DEFAULT_DC_IDS and i in key   # noqa: E731
    dc_side = [d if ok(d) else (m if ok(m) else None) for d, m in zip(E.dc_id, E.master_id)]
    L = pd.DataFrame({"a": [key.get(i) for i in dc_side], "b": [key.get(i) if ok(i) else None for i in E.so_id],
                      "type": E.type, "tab": E.tab, "excel_row": E.excel_row, "amount": E.amount, "amount_kind": E.amount_kind,
                      "pct": E.pct, "offbs": E.offbs, "offbs_label": E.offbs_label, "loan_type": E.so_loan_type,
                      "assign": E.so_assign, "order": E.order, "source": E.source})
    bad = L.a.isna() | L.b.isna()
    dropped = int(bad.sum())
    L = L[~bad]
    # parent -> entity lines (no figures), once per pair and tab; 2nd order rows only (the 3rd order list has no parent)
    E2 = E[E.order != 3]
    PL = pd.DataFrame({"a": [key.get(m) if ok(m) else None for m in E2.master_id],
                       "b": [key.get(d) if ok(d) else None for d in E2.dc_id], "tab": E2.tab}).dropna().drop_duplicates()
    PL = PL.assign(type=PARENT, excel_row=np.nan, amount=np.nan, amount_kind="other", pct=np.nan, offbs=np.nan, offbs_label=None,
                   loan_type=None, assign=None, order=2, source=None)
    L = pd.concat([L, PL[L.columns]], ignore_index=True)
    L = L[L.a != L.b].reset_index(drop=True)          # a company linked to itself (two ids of one company) is not a line

    # companies
    dc_ids = set(P.id[P.roles.map(lambda r: "Data center parent" in r or "Data center entity" in r)])
    g = P.assign(is_dc=P.id.isin(dc_ids), pnc=P.kind.eq(REAL)).groupby("gkey", sort=False)
    C = pd.DataFrame({
        "name": g.name.agg(lambda s: s.value_counts().index[0]),
        "ids": g.id.agg(lambda s: sorted(set(s))),
        "pnc": g.pnc.any(), "is_dc": g.is_dc.any(),
        "tabs": g.tabs.agg(lambda s: sorted({t for tt in s for t in tt})),
        "types": g.types.agg(lambda s: sorted({t for tt in s for t in tt}))}).reset_index().rename(columns={"gkey": "key"})
    # DHE and Borrower PD: from credit columns when the workbook has them, by Power ID (a company's ids added up / the
    # highest PD); else DHE from lines whose loan type says DHE (on the listing company); else not in the workbook
    C["dhe"], C["pd"], credit = np.nan, np.nan, ""
    if K is not None and len(K):
        kd = K.set_index("id")
        C["dhe"] = [kd.dhe.reindex(ids).sum(min_count=1) for ids in C.ids]
        C["pd"] = [kd.pd.reindex(ids).max() for ids in C.ids]
        credit = "columns"
    if not np.isfinite(C.dhe.astype(float)).any():
        d = L[L.loan_type.map(lambda v: bool(re.search(r"\bdhe\b", str(v or "").lower()))) & L.amount.notna()]
        if len(d):
            C["dhe"] = C.key.map(d.groupby("a").amount.sum())
            credit = credit or "loan type"
    types = [t for t in WB_TYPES if t in set(L.type)] + sorted(set(L.type) - set(WB_TYPES) - {PARENT})
    return Book(E=E, P=P, C=C, L=L, dropped=dropped, tabs=list(dict.fromkeys(E.tab)), types=types, credit=credit)


@dataclass
class View:
    tabs: list = None             # None = all
    types: list = None            # relationship types; None = all
    centers: list = None          # company keys to start from; None = whole workbook
    hops: int = 1                 # 1 = their direct links; 2 = also the other relationships of their parties
    min_links: int = 1            # companies with fewer links in the view are left out (selected ones always kept)
    parents: bool = True          # draw parent -> data center entity lines (only when entities are shown)
    entities: bool = False        # False = a data center entity is folded into its parent company (one node per company)
    size_by: str = SIZE_LINKS     # or an amount kind ('commitment', 'payments', ...)


def parent_of(book: Book) -> dict:
    """Data center entity key -> its parent company key (first parent listed)."""
    L = book.L
    return L[L.type == PARENT].drop_duplicates("b").set_index("b").a.to_dict()


def center_choices(book: Book, entities: bool = False) -> pd.DataFrame:
    """Data centers to start from: companies listed as a data center parent or entity (entities folded into their
    parent unless shown separately), with their number of workbook lines."""
    C = book.C[book.C.is_dc]
    if not entities:
        C = C[~C.key.isin(set(parent_of(book)))]
    par = {} if entities else parent_of(book)
    L = book.L[book.L.type != PARENT]
    n = pd.concat([L.a.map(lambda k: par.get(k, k)), L.b.map(lambda k: par.get(k, k))]).value_counts()
    return C.assign(lines=C.key.map(n).fillna(0).astype(int)).sort_values("name")[["key", "name", "lines"]].reset_index(drop=True)


def size_choices(book: Book) -> list:
    kinds = [k for k in FIG_PRIORITY if book.L.loc[book.L.amount.notna(), "amount_kind"].eq(k).any()]
    return [SIZE_LINKS] + [f"Amount listed: {k}" for k in kinds]


def _uniq(s):
    return sorted({str(x) for x in s.dropna() if str(x).strip()})


def _tiles(L: pd.DataFrame, C: pd.DataFrame) -> dict:
    """Summary per listing company (lines where it is the 'a' side, parent lines left out): per tile type the dollar
    figures added up (MW left out), parties listed and parties with a figure; indirect (assignment says 'indirect'),
    off-balance sheet; DHE and PD from the company table."""
    out = {}
    L = L[L.type != PARENT]
    money = L.amount.notna() & L.amount_kind.ne("MW")
    L = L.assign(m=L.amount.where(money), ind=L.amount.where(money & L["assign"].map(lambda v: "indirect" in str(v or "").lower())))
    for a, g in L.groupby("a", sort=False):
        t = {}
        for ty in TILE_TYPES:
            h = g[g.type == ty]
            t[ty] = {"sum": float(h.m.sum()), "n": int(h.b.nunique()), "nfig": int(h[h.m.notna()].b.nunique()),
                     "kinds": _uniq(h.amount_kind[h.m.notna()])}
        t["indirect"] = float(g.ind.sum()) if g.ind.notna().any() else None
        t["n_indirect"] = int(g.ind.notna().sum())
        t["offbs"] = float(g.offbs.sum()) if g.offbs.notna().any() else None
        t["offbs_labels"] = _uniq(g.offbs_label)
        out[a] = t
    cd = C.set_index("key")
    for k in set(out) | set(cd.index[cd.dhe.notna() | cd.pd.notna()]):
        t = out.setdefault(k, {ty: {"sum": 0.0, "n": 0, "nfig": 0, "kinds": []} for ty in TILE_TYPES} |
                           {"indirect": None, "n_indirect": 0, "offbs": None, "offbs_labels": []})
        if k in cd.index:
            t["dhe"] = float(cd.at[k, "dhe"]) if pd.notna(cd.at[k, "dhe"]) else None
            t["pd"] = float(cd.at[k, "pd"]) if pd.notna(cd.at[k, "pd"]) else None
    return out


def network(book: Book, v: View) -> dict:
    """Nodes and lines ready for the picture (plain dicts).
    v2: every line of the workbook under the chosen tabs and types is sent (the 'universe'); `in` marks the ones of this
    view (picked data centers, hops, minimum links). The picture draws those first and brings in a clicked company's
    other lines on request. Each node carries its summary tiles."""
    L = book.L
    par = {}
    if not v.entities:            # entity -> its parent, then the parent lines are gone
        par = parent_of(book)
        L = L[L.type != PARENT].assign(a=lambda d: d.a.map(lambda k: par.get(k, k)), b=lambda d: d.b.map(lambda k: par.get(k, k)))
        L = L[L.a != L.b]
    if v.tabs:
        L = L[L.tab.isin(v.tabs)]
    keep_t = (L.type.isin(v.types) if v.types else pd.Series(True, index=L.index)) | ((L.type == PARENT) & v.parents)
    if not v.parents:
        keep_t &= L.type != PARENT
    U = L[keep_t]                 # the universe
    sel = [k for k in (v.centers or []) if k in set(book.C.key)]
    V = U
    if sel:
        S = set(sel)
        near = U[U.a.isin(S) | U.b.isin(S)]
        if v.hops >= 2:
            S2 = S | set(near.a) | set(near.b)
            near = U[U.a.isin(S2) | U.b.isin(S2)]
        V = near
    # companies with too few links (distinct companies on the other end) are left out, selected ones kept
    if v.min_links > 1 and len(V):
        deg = pd.concat([V[["a", "b"]], V[["b", "a"]].set_axis(["a", "b"], axis=1)]).drop_duplicates().groupby("a").size()
        keep = set(deg[deg >= v.min_links].index) | set(sel)
        V = V[V.a.isin(keep) & V.b.isin(keep)]
    if V.empty and not sel:
        return {"nodes": [], "edges": [], "n_lines": 0}
    in_view = set(zip(V.a, V.b, V.type))
    # v2.1: send only what a click can bring in: the lines of the companies drawn and of their neighbours (two steps),
    # not the whole workbook. Tiles still use every line of the company (`tiles_from`).
    if sel:
        S1 = set(V.a) | set(V.b) | set(sel)
        L1 = U[U.a.isin(S1) | U.b.isin(S1)]
        S2 = S1 | set(L1.a) | set(L1.b)
        Uall, U = U, U[U.a.isin(S2) | U.b.isin(S2)]
        tiles_from = Uall[Uall.a.isin(set(U.a) | set(U.b))]
    else:
        tiles_from = U

    # lines: one per (listing side, party, type); figures summed within their kind
    edges = []
    for (a, b, t), g in U.groupby(["a", "b", "type"], sort=False):
        figs = {k: float(x) for k, x in g.dropna(subset=["amount"]).groupby("amount_kind").amount.sum().items()}
        kind = next((k for k in FIG_PRIORITY if k in figs), None)
        col, way, meaning = type_style(t)
        src, dst = (b, a) if way == "to_dc" and t != PARENT else (a, b)
        edges.append({"a": a, "b": b, "from": src, "to": dst, "type": t, "color": col, "arrow": way is not None,
                      "dash": TYPE_DASH.get(t), "kind": kind, "amount": figs.get(kind) if kind else None, "figs": figs,
                      "pct": float(g.pct.max()) if g.pct.notna().any() else None,
                      "offbs": float(g.offbs.sum()) if g.offbs.notna().any() else None,
                      "offbs_label": ", ".join(_uniq(g.offbs_label)) or None,
                      "loan": ", ".join(_uniq(g.loan_type)) or None, "assign": ", ".join(_uniq(g["assign"])) or None,
                      "levels": [LEVEL.get(int(o), str(o)) for o in sorted(set(g.order.dropna()))] if t != PARENT else [],
                      "sources": _uniq(g.source), "tabs": list(dict.fromkeys(g.tab)), "rows": int(len(g)),
                      "in": (a, b, t) in in_view})
    # line width: square root of the figure, compared only with figures of the same kind
    mx = {}
    for e in edges:
        if e["amount"] is not None and e["amount"] > 0:
            mx[e["kind"]] = max(mx.get(e["kind"], 0.0), e["amount"])
    for e in edges:
        x = e["amount"]
        e["width"] = 1.0 if e["type"] == PARENT else (1.4 + 6.6 * math.sqrt(x / mx[e["kind"]]) if x and x > 0 and mx.get(e["kind"]) else 1.4)

    # nodes (all of the universe; `in` = drawn at first)
    C = book.C.set_index("key")
    shown = set(sel) | {k for e in edges if e["in"] for k in (e["a"], e["b"])}
    used = list(dict.fromkeys([e["a"] for e in edges] + [e["b"] for e in edges] + sel))
    nb = {k: set() for k in used}
    amt = {k: {} for k in used}
    for e in edges:
        if e["type"] != PARENT:
            nb[e["a"]].add(e["b"]); nb[e["b"]].add(e["a"])
        for k_, x in e["figs"].items():
            for side in (e["a"], e["b"]):
                amt[side][k_] = amt[side].get(k_, 0.0) + x
    kind = v.size_by.replace("Amount listed: ", "") if v.size_by != SIZE_LINKS else None
    raw = {k: (amt[k].get(kind, 0.0) if kind else float(len(nb[k]))) for k in used}
    top = max([raw[k] for k in shown if k in raw] or [1.0])
    tiles = _tiles(tiles_from, book.C)
    kids = {}
    for e_, p_ in par.items():
        if e_ in C.index:
            kids.setdefault(p_, []).append(C.at[e_, "name"])
    nodes = []
    for k in used:
        c = C.loc[k] if k in C.index else None
        r = min(raw[k] / top, 1.6) if top > 0 else 0.0
        nodes.append({"id": k, "label": (c["name"] if c is not None else k), "dc": bool(c["is_dc"]) if c is not None else False,
                      "pnc": bool(c["pnc"]) if c is not None else False, "ids": list(c["ids"]) if c is not None else [k],
                      "tabs": list(c["tabs"]) if c is not None else [], "links": len(nb[k]), "sel": k in sel, "in": k in shown,
                      "size": round(10 + 38 * math.sqrt(r), 1), "parts": sorted(kids.get(k, [])),
                      "amounts": {k_: fmt_amount(x, k_) for k_, x in amt[k].items()}, "tiles": tiles.get(k)})
    return {"nodes": nodes, "edges": edges, "n_lines": int(len(V)), "size_by": v.size_by, "credit": book.credit,
            "tile_types": TILE_TYPES}


REL_COLS = ["listed for", "party", "relationship", "amount", "amount kind", "relationship %", "source", "level", "assignment",
            "loan type", "off-balance sheet", "off-B/S amount", "tabs", "workbook lines", "in the picture"]


def relationships(G: dict, only_in: bool = True) -> pd.DataFrame:
    """The lines of a network() result as a table (numbers kept numeric for sorting)."""
    nm = {n["id"]: n["label"] for n in G["nodes"]}
    rows = []
    for e in G["edges"]:
        if e["type"] == PARENT or (only_in and not e["in"]):
            continue
        rows.append({"listed for": nm[e["a"]], "party": nm[e["b"]], "relationship": e["type"],
                     "amount": e["amount"], "amount kind": e["kind"] or "", "relationship %": e["pct"],
                     "source": ", ".join(e["sources"]), "level": ", ".join(e["levels"]), "assignment": e["assign"] or "",
                     "loan type": e["loan"] or "", "off-balance sheet": e["offbs_label"] or "", "off-B/S amount": e["offbs"],
                     "tabs": ", ".join(e["tabs"]), "workbook lines": e["rows"], "in the picture": "yes" if e["in"] else "no"})
    return pd.DataFrame(rows, columns=REL_COLS)
