"""
PKG suspicious activity app: settings, data access and calculations. No Streamlit inside, so it can be wrapped in FastAPI later.

Reads the tables written by pkg_fraud_signals_v2.ipynb (pkg_fraud_signals / _history / _evidence) and the shared PKG tables
(edges, counterparty and customer dims, customer metrics) through Impala with the in-house dbi module. Demo mode
(FRAUD_MODE=demo) runs the same SQL with DuckDB over parquet copies in ./demo_data.

No free text from the UI reaches SQL unchecked: ids must match ID_RE, months must look like YYYY-MM, search text is reduced
to letters / digits / a few punctuation marks, and numbers are formatted by Python.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import pathlib
import re
import time

import numpy as np
import pandas as pd

log = logging.getLogger("fraud")

# ======================================================================================= settings (environment variables)
DB = os.getenv("FRAUD_DB", "bdahd01p_dlcdi1_cdi_tm")
MODE = os.getenv("FRAUD_MODE", "impala")                     # impala | demo
START = os.getenv("FRAUD_START", "fraud")                    # landing page: fraud | network | customer
# Who may open the app: Posit Connect user names or groups, comma-separated. Empty = everyone (prototype).
ACCESS = [x.strip() for x in os.getenv("FRAUD_ACCESS", "").split(",") if x.strip()]
IMPALA = dict(dsn="DSN=bdpimp04-impala;", pool="root.CIB-AMG_Impala", conn_options={"SocketTimeout": 0})
HERE = pathlib.Path(__file__).parent
DEMO_DIR = pathlib.Path(os.getenv("FRAUD_DEMO_DIR", HERE / "demo_data"))
FEEDBACK = pathlib.Path(os.getenv("FRAUD_FEEDBACK", HERE / "fraud_review_log.csv"))
TABLES = dict(signals="pkg_fraud_signals", history="pkg_fraud_history", evidence="pkg_fraud_evidence",
              edges="pkg_edge_monthly", cpty="pkg_cpty_dim", cust="pkg_cust_dim", metrics="pkg_cust_metrics_monthly")
CPTY_NAME_COL, CPTY_FI_COL = "cpty_name", "fi"

ID_RE = re.compile(r"^[A-Za-z0-9_\-:]+$")
YM_RE = re.compile(r"^\d{4}-\d{2}$")
_DUCK = None


def T(key: str) -> str:
    return f"{DB}.{TABLES[key]}"


def MO() -> str:
    """The month column, quoted: Impala uses backticks, DuckDB double quotes."""
    return '"month"' if MODE == "demo" else "`month`"


def _duck():
    global _DUCK
    if _DUCK is None:
        import duckdb
        con = duckdb.connect()
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {DB}")
        for t in TABLES.values():
            p = DEMO_DIR / f"{t}.parquet"
            if p.exists():
                con.execute(f"CREATE VIEW {DB}.{t} AS SELECT * FROM read_parquet('{p.as_posix()}')")
        _DUCK = con
    return _DUCK


def run_sql(sql: str, tag: str = "") -> pd.DataFrame:
    t0 = time.time()
    if MODE == "demo":
        df = _duck().execute(sql).df()
    else:
        import dbi
        df = pd.DataFrame(dbi.db_get_query(sql, **IMPALA))
    df.columns = [str(c).split(".")[-1] for c in df.columns]          # "table.col" → "col"
    log.info("sql %s %.1fs %d rows", tag, time.time() - t0, len(df))
    return df


# ======================================================================================= small helpers
def ids_sql(values) -> str:
    """Quoted id list for SQL; only validated ids ever reach a query."""
    vals = [str(v) for v in values if v is not None and str(v) not in ("nan", "None", "")]
    bad = [v for v in vals if not ID_RE.match(v)]
    if bad: raise ValueError(f"unexpected id format: {bad[:3]}")
    return ", ".join(f"'{v}'" for v in dict.fromkeys(vals)) or "''"


def ym(v) -> str:
    if not YM_RE.match(str(v)): raise ValueError(f"bad month {v}")
    return str(v)


def ym_add(m: str, k: int) -> str:
    y, mo = map(int, m.split("-")); i = y * 12 + mo - 1 + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def numeric(df: pd.DataFrame, keep=()) -> pd.DataFrame:
    """Turn text columns that are really numbers into numbers (Impala strings, decimals)."""
    for c in df.columns:
        if c not in keep and df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if df[c].notna().any() and conv.notna().sum() >= df[c].notna().sum() * 0.99:
                df[c] = conv
    return df


def to_bool(v) -> bool:
    if isinstance(v, (bool, np.bool_)): return bool(v)
    return str(v).strip().lower() in ("true", "1", "t", "yes")


def ok(v) -> bool:
    return v is not None and not pd.isna(v)


def is_txt(v) -> bool:
    return isinstance(v, str) and v.strip() != "" and v.lower() not in ("nan", "none")


def first_txt(*vals, default=""):
    return next((v for v in vals if is_txt(v)), default)


def money(v, d=1) -> str:
    if not ok(v): return "—"
    s = "−" if v < 0 else ""; v = abs(float(v))
    return (f"{s}${v / 1e9:,.{d}f}bn" if v >= 1e9 else f"{s}${v / 1e6:,.{d}f}m" if v >= 1e6
            else f"{s}${v / 1e3:,.0f}k" if v >= 1e3 else f"{s}${v:,.0f}")


def pct(v, d=0) -> str:
    return f"{v:.{d}%}" if ok(v) else "—"


def num(v, d=0) -> str:
    return f"{v:,.{d}f}" if ok(v) else "—"


def md2html(t: str) -> str:
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)


def norm_pwr(x):
    """Comparable power id: string, trimmed, leading zeros removed."""
    if not ok(x): return None
    s = str(x).strip()
    if not s or s.lower() in ("nan", "none"): return None
    return s.lstrip("0") or "0"


def cust_key(pwr=None, mdm_id=None):
    """One key per customer: the power id when there is one, else M:<payment entity id>."""
    p = norm_pwr(pwr)
    return p if p else (f"M:{mdm_id}" if mdm_id else None)


def display_name(name, key) -> str:
    if is_txt(name): return name.strip()
    k = str(key or "")
    return f"Entity {k[2:]}" if k.startswith("M:") else f"Client {k}"


# ======================================================================================= reads
SIG_BOOL = ["processor_like", "industry_pt", "treasury_sweep", "existed_before"]
SIG_TEXT = ["mdm_id", "customer_pwr_id", "pwr", "master_pwr_id", "customer_name", "naics_cd", "naics_desc", "party_type", "month",
            "typologies", "primary", "tier", "peer_group", "rt_top_other", "rt_top_name"]
CUST_TEXT = ("mdm_id", "customer_pwr_id", "master_pwr_id", "customer_name", "naics_cd", "naics_desc", "month", "cust_pwr_id",
             "rltn_pwr_id", "segment_desc")


def signals():
    """All signal rows, cleaned, plus months_flagged / first_flagged / key. Returns (S, months)."""
    S = run_sql(f"SELECT * FROM {T('signals')}", "signals")
    if not len(S): raise ValueError("the signals table is empty")
    for c in S.columns:
        if c in SIG_BOOL: S[c] = S[c].map(to_bool)
        elif c not in SIG_TEXT: S[c] = pd.to_numeric(S[c], errors="coerce")
    for c in SIG_TEXT:
        if c in S: S[c] = S[c].astype(object).where(S[c].notna(), None)
    S["month"] = S.month.astype(str); S["typologies"] = S.typologies.fillna("").astype(str)
    S["score"] = S.score.fillna(0.0)
    pw = S["customer_pwr_id"] if "customer_pwr_id" in S else S.get("pwr", pd.Series([None] * len(S)))
    S["key"] = [cust_key(p, m) for p, m in zip(pw, S.mdm_id)]
    on = S[S.score > 0]
    S["months_flagged"] = S.mdm_id.map(on.groupby("mdm_id").month.nunique()).fillna(0).astype(int)
    S["first_flagged"] = S.mdm_id.map(on.groupby("mdm_id").month.min())
    return S, sorted(S.month.unique())


def history(mdm_ids) -> pd.DataFrame:
    h = run_sql(f"SELECT * FROM {T('history')} WHERE mdm_id IN ({ids_sql(mdm_ids)})", "history")
    for c in h.columns:
        if c not in ("mdm_id", "month"): h[c] = pd.to_numeric(h[c], errors="coerce")
    return h.assign(month=h.month.astype(str)).sort_values(["mdm_id", "month"]) if len(h) else h


def evidence(mdm_ids) -> pd.DataFrame:
    e = numeric(run_sql(f"SELECT * FROM {T('evidence')} WHERE mdm_id IN ({ids_sql(mdm_ids)})", "evidence"),
                keep=("mdm_id", "month", "txn_date", "cpty_id", "cpty_name", "bank", "direction", "typology"))
    for c in ("amount", "amount_back", "n_txn", "threshold"):
        if c in e: e[c] = pd.to_numeric(e[c], errors="coerce")
    if "split_day" in e: e["split_day"] = e.split_day.map(to_bool)
    return e


def metrics_history(mdm_ids, start_month) -> pd.DataFrame:
    """Monthly payment metrics for any entity (the history of clients the signals table does not cover)."""
    h = run_sql(f"SELECT * FROM {T('metrics')} WHERE mdm_id IN ({ids_sql(mdm_ids)}) AND {MO()} >= '{ym(start_month)}'", "metrics")
    for c in h.columns:
        if c not in CUST_TEXT: h[c] = pd.to_numeric(h[c], errors="coerce")
    return h.assign(month=h.month.astype(str)).sort_values(["mdm_id", "month"]) if len(h) else h


def latest_month() -> str:
    return str(run_sql(f"SELECT MAX({MO()}) AS m FROM {T('metrics')}", "latest").m.iloc[0])


def search_customers(text, limit=50) -> pd.DataFrame:
    """Any client by name (contains) or by power id / payment entity id (exact)."""
    t = re.sub(r"[^A-Za-z0-9 &.,\-]", "", str(text)).strip().lower()[:60]
    if len(t) < 2: return pd.DataFrame(columns=["mdm_id", "customer_pwr_id", "customer_name", "naics_desc"])
    idq = (f" OR regexp_replace(CAST(customer_pwr_id AS STRING), '^0+', '') = '{t.lstrip('0')}' OR lower(mdm_id) = '{t}'"
           if ID_RE.match(t) else "")
    return run_sql(f"SELECT mdm_id, customer_pwr_id, customer_name, naics_desc FROM {T('cust')} "
                   f"WHERE lower(customer_name) LIKE '%{t}%'{idq} LIMIT {int(limit)}", "search")


def lookup(key):
    """Name, power id and payment entities for one customer key (normalized power id, or M:<mdm_id>)."""
    key = str(key)
    if key.startswith("M:"):
        where = f"mdm_id = {ids_sql([key[2:]])}"
    else:
        if not ID_RE.match(key): return None
        where = f"regexp_replace(CAST(customer_pwr_id AS STRING), '^0+', '') = '{key}'"
    r = run_sql(f"SELECT mdm_id, customer_pwr_id, master_pwr_id, customer_name, naics_desc FROM {T('cust')} WHERE {where}", "lookup")
    if not len(r): return None
    f = lambda c: r[c].dropna().iloc[0] if r[c].notna().any() else None
    return dict(key=key, name=f("customer_name"), pwr=str(f("customer_pwr_id")) if f("customer_pwr_id") is not None else None,
                mdm_ids=sorted(set(r.mdm_id.astype(str))), naics_desc=f("naics_desc"), master_pwr_id=f("master_pwr_id"))


def _names(ids) -> pd.DataFrame:
    ids = [c for c in dict.fromkeys(ids) if ID_RE.match(str(c))][:5000]
    if not ids: return pd.DataFrame(columns=["cpty_id", "name", "bank", "customer_pwr_id"])
    ext = run_sql(f"SELECT cpty_id, {CPTY_NAME_COL} AS name, {CPTY_FI_COL} AS bank FROM {T('cpty')} WHERE cpty_id IN ({ids_sql(ids)})", "cpty names")
    cust = run_sql(f"SELECT mdm_id AS cpty_id, customer_name AS name, customer_pwr_id, 'PNC' AS bank FROM {T('cust')} "
                   f"WHERE mdm_id IN ({ids_sql(ids)})", "cust names")
    return pd.concat([cust, ext], ignore_index=True).drop_duplicates("cpty_id")


def counterparty_flows(mdm_ids, end_month, n_months=6):
    """Payers (money in) and payees (money out) by month, with names, banks and, for PNC clients, their power id."""
    ids = ids_sql(mdm_ids); m0 = ym_add(ym(end_month), -(n_months - 1)); e = T("edges"); M = MO()
    inn = run_sql(f"SELECT {M} AS month, src_id AS cpty_id, src_kind AS kind, SUM(amount) AS amount, SUM(n_txn) AS n_txn FROM {e} "
                  f"WHERE {M} BETWEEN '{m0}' AND '{end_month}' AND dst_id IN ({ids}) AND NOT is_self "
                  f"GROUP BY {M}, src_id, src_kind", "cp in")
    out = run_sql(f"SELECT {M} AS month, dst_id AS cpty_id, dst_kind AS kind, is_self, SUM(amount) AS amount, SUM(n_txn) AS n_txn FROM {e} "
                  f"WHERE {M} BETWEEN '{m0}' AND '{end_month}' AND src_id IN ({ids}) "
                  f"GROUP BY {M}, dst_id, dst_kind, is_self", "cp out")
    names = _names(list(inn.cpty_id) + list(out.cpty_id))
    for d in (inn, out):
        d["amount"] = pd.to_numeric(d.amount, errors="coerce").astype(float)
        d["n_txn"] = pd.to_numeric(d.n_txn, errors="coerce")
    return inn.merge(names, on="cpty_id", how="left"), out.merge(names, on="cpty_id", how="left")


def internal_ties(mdm_ids, end_month, n_months=6) -> pd.DataFrame:
    """Payments between the given PNC clients (ties among the counterparties)."""
    if len(mdm_ids) < 2: return pd.DataFrame(columns=["src_id", "dst_id", "amount", "n_txn"])
    ids = ids_sql(mdm_ids); m0 = ym_add(ym(end_month), -(n_months - 1)); M = MO()
    d = run_sql(f"SELECT src_id, dst_id, SUM(amount) AS amount, SUM(n_txn) AS n_txn FROM {T('edges')} "
                f"WHERE {M} BETWEEN '{m0}' AND '{end_month}' AND src_kind = 'CUST' AND dst_kind = 'CUST' "
                f"AND src_id IN ({ids}) AND dst_id IN ({ids}) AND src_id <> dst_id GROUP BY src_id, dst_id", "ties")
    d["amount"] = pd.to_numeric(d.amount, errors="coerce").astype(float)
    return d


def log_review(user, mdm_id, month, score, disposition, note):
    row = pd.DataFrame([dict(saved=dt.datetime.now().isoformat(timespec="seconds"), user=user, mdm_id=mdm_id, month=month,
                             score=round(float(score or 0), 1), disposition=disposition, note=note)])
    row.to_csv(FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False)


# ======================================================================================= signal logic
TIERS = ["High", "Elevated", "Watch"]
DISPOSITIONS = ["Not reviewed yet", "Explained — ordinary business", "Already known to Compliance", "Refer to Compliance / AML",
                "Data issue (pattern is wrong)", "Need more information"]


def latest(S, months, any_month=False) -> pd.DataFrame:
    """One row per flagged entity: its latest-month row (or, with any_month, its highest-scoring month)."""
    if not any_month:
        L = S[(S.month == months[-1]) & (S.score > 0)].copy()
    else:
        L = S[S.score > 0].sort_values(["score", "month"], ascending=False).drop_duplicates("mdm_id").copy()
    L["new"] = (L.months_flagged == 1) & (L.first_flagged == months[-1])
    return L.sort_values("score", ascending=False)


def flag_map(S, months) -> dict:
    """Customer key → (tier, score, primary pattern) in the latest month."""
    L = latest(S, months).drop_duplicates("key")
    return {k: (t, s, p) for k, t, s, p in zip(L.key, L.tier, L.score, L.primary) if k}


def counterparties(inn, out, mdm_ids) -> pd.DataFrame:
    """One row per counterparty: money in, money out, type, role, label, and a customer key for PNC clients."""
    def agg(d, col):
        cols = ["cpty_id", col, f"n_{col}", "name", "bank", "kind", "customer_pwr_id", "is_self"]
        if d is None or not len(d): return pd.DataFrame(columns=cols)
        d = d.copy()
        for c in ["name", "bank", "kind", "customer_pwr_id"]:
            if c not in d: d[c] = None
        d["is_self"] = d["is_self"].fillna(False).astype(bool) if "is_self" in d else False
        d["amount"] = pd.to_numeric(d.amount, errors="coerce").fillna(0.0); d["n_txn"] = pd.to_numeric(d.n_txn, errors="coerce").fillna(0.0)
        return (d.groupby("cpty_id", as_index=False)
                 .agg(**{col: ("amount", "sum"), f"n_{col}": ("n_txn", "sum"), "name": ("name", "first"), "bank": ("bank", "first"),
                         "kind": ("kind", "first"), "customer_pwr_id": ("customer_pwr_id", "first"), "is_self": ("is_self", "max")}))
    a = agg(inn, "amt_in").merge(agg(out, "amt_out"), on="cpty_id", how="outer", suffixes=("", "_o"))
    for c in ["name", "bank", "kind", "customer_pwr_id", "is_self"]:
        if f"{c}_o" in a: a[c] = a[c].where(a[c].notna(), a[f"{c}_o"]); a = a.drop(columns=f"{c}_o")
    for c in ["amt_in", "amt_out", "n_amt_in", "n_amt_out"]: a[c] = pd.to_numeric(a[c], errors="coerce").fillna(0.0)
    if not len(a): return a.assign(key=None, type=None, role=None, total=0.0, label=None)
    own = set(mdm_ids)
    a["is_self"] = a.is_self.astype(object).where(a.is_self.notna(), False).astype(bool)
    a["type"] = np.where(a.cpty_id.isin(own), "own entity", np.where(a.is_self, "own account",
                         np.where(a.kind.eq("CUST"), "PNC client", "other bank")))
    a["key"] = [cust_key(p, m) if t == "PNC client" else None for p, m, t in zip(a.customer_pwr_id, a.cpty_id, a.type)]
    a["total"] = a.amt_in + a.amt_out
    a["role"] = np.where((a.amt_in > 0) & (a.amt_out > 0), "both ways", np.where(a.amt_in > 0, "pays in", "receives"))
    a["label"] = [n if is_txt(n) else (f"own account at {b}" if t == "own account" else f"{b if is_txt(b) else 'Counterparty'} …{str(c)[-4:]}")
                  for n, b, c, t in zip(a.name, a.bank, a.cpty_id, a.type)]
    return a[a.total > 0].sort_values("total", ascending=False).reset_index(drop=True)


# ======================================================================================= the five patterns
# Thresholds mirror §0 of the fraud signals notebook (keep them in step).
TYPES = {
    "passthrough": dict(
        name="Pass-through", icon="🔁", color="red",
        what="Money comes in and goes straight back out; very little of it stays in the account.",
        why="Accounts used only to move money on for someone else (layering) look like this: high turnover and almost no balance "
            "left behind, month after month.",
        innocent=["payroll and payment processors", "title, escrow and trust accounts", "collection accounts swept to another entity",
                  "brokers and agents paying out client funds"]),
    "funnel": dict(
        name="Funnel account", icon="🔻", color="violet",
        what="Many payers send money in; it leaves to one or two recipients, often by wire and in much larger amounts.",
        why="A known way to gather money from many sources — sometimes many places — and move it on in bulk.",
        innocent=["a business collecting from customers and paying its main supplier", "franchise or dealer collections",
                  "insurance premium or tuition collection"]),
    "split": dict(
        name="Split payments", icon="✂️", color="orange",
        what="Payments cluster just under a reporting threshold, with several on the same day to the same counterparty.",
        why="Keeping each payment under a threshold (structuring) is a red flag in itself, whatever the source of the money.",
        innocent=["fixed invoices or instalments that happen to sit just under $10,000", "a payment-system limit on single payments"]),
    "spike": dict(
        name="Sudden spike", icon="⚡", color="blue",
        what="Activity jumps many times above the client's own normal, mostly with counterparties never seen before.",
        why="Quiet accounts that suddenly move large sums with new parties can point to account takeover, bust-out or mule activity.",
        innocent=["a one-off event: asset sale, refinancing, acquisition", "a seasonal business at its peak",
                  "operating accounts moving to PNC from another bank"]),
    "roundtrip": dict(
        name="Round-trip", icon="🔄", color="green",
        what="Money sent to a counterparty comes back from that same counterparty.",
        why="Circular flows can hide where money came from or make activity look bigger than it is.",
        innocent=["intercompany loans and repayments", "refunds and returned payments",
                  "cash pooling with a related company outside the recorded corporate family"]),
}
ORDER = list(TYPES)
PEER_LABEL = {"pr_pt_3m": "money in ≈ money out", "pr_turnover": "turnover (flow ÷ balance)", "pr_flow_3m": "size of flows",
              "pr_fan": "payers per payee", "pr_top1_out": "share sent to the largest recipient",
              "pr_ticket_ratio": "outgoing vs incoming payment size", "pr_rt_share": "money that came back"}
PEER_FOR = {"passthrough": ["pr_pt_3m", "pr_turnover", "pr_flow_3m"], "funnel": ["pr_fan", "pr_top1_out", "pr_ticket_ratio"],
            "split": [], "spike": ["pr_flow_3m"], "roundtrip": ["pr_rt_share", "pr_flow_3m"]}


def tname(k):
    return TYPES.get(k, {}).get("name", k or "—")


def ticon(k):
    return TYPES.get(k, {}).get("icon", "•")


def listed(r):
    return [k for k in str(getattr(r, "typologies", "") or "").split(",") if k in TYPES]


def key_stat(k, r):
    """(label, value) for the card's third metric."""
    g = lambda c: getattr(r, c, None)
    return {"passthrough": ("Paid straight out", pct(g("pt_3m"))),
            "funnel": ("Payers → payees", f"{num(g('payers_avg'))} → {num(g('payees_avg'))}"),
            "split": ("Just under / over", f"{num(g('n_below'))} / {num(g('n_above'))}"),
            "spike": ("vs its normal", f"{num(g('spike_x'))}×"),
            "roundtrip": ("Came back", money(g("rt_amt")))}.get(k, ("Score", num(g("score"))))


def evidence_lines(k, r):
    """Plain sentences with the numbers that triggered the pattern (markdown)."""
    g = lambda c: getattr(r, c, None)
    peer = f"similar clients ({g('peer_group')})" if g("peer_group") else "similar clients"
    if k == "passthrough":
        out = [f"Received **{money(g('in_3m'))}** and paid out **{money(g('out_3m'))}** in 3 months — **{pct(g('pt_3m'))}** matched.",
               f"In ≈ out in **{num(g('pt_months'))} of 3** months."]
        if ok(g("days_held")): out.append(f"The average balance holds only **{num(g('days_held'), 1)} days** of incoming money.")
        if ok(g("pr_turnover")):
            out.append(f"The highest turnover among {peer}." if g("pr_turnover") >= .99 else f"Turnover higher than **{pct(g('pr_turnover'))}** of {peer}.")
        return out
    if k == "funnel":
        return [f"**{num(g('payers_avg'))}** payers a month → **{num(g('payees_avg'))}** payees (**{num(g('fan'))}×** fan-in).",
                f"The largest recipient takes **{pct(g('top1_out'))}** of outgoing money; **{pct(g('wire_out'))}** leaves by wire.",
                f"Average payment in **{money(g('ticket_in'))}**, out **{money(g('ticket_out'))}** (**{num(g('ticket_ratio'))}×** larger)."]
    if k == "split":
        thr = money(g("split_thr") or 10_000)
        return [f"**{num(g('n_below'))}** payments just under {thr} (within 10%) against **{num(g('n_above'))}** just over, in 3 months.",
                f"**{num(g('split_days'))}** days when several under-threshold payments to one counterparty added up to more than {thr}.",
                f"**{money(g('amt_below'))}** moved this way."]
    if k == "spike":
        return [f"**{money(g('flow_m'))}** moved in {g('month')} — **{num(g('spike_x'))}×** its normal month ({money(g('base'))}).",
                f"**{pct(g('new_share_m'))}** of it with counterparties never seen before."]
    if k == "roundtrip":
        out = [f"**{money(g('rt_amt'))}** went out and came back from the same counterparties — **{pct(g('rt_share'))}** of outgoing money."]
        if g("rt_top_name") or g("rt_top_other"):
            out.append(f"Largest: **{g('rt_top_name') or g('rt_top_other')}** ({money(g('rt_top_amt'))}); "
                       f"**{num(g('n_rt'))}** counterparties involved.")
        return out
    return []


def rules(k, r):
    """(measure, this client, rule, met) rows — why the pattern fired."""
    g = lambda c: getattr(r, c, None)
    ge = lambda v, t: ok(v) and v >= t
    if k == "passthrough":
        return [("Money in ≈ money out, 3 months", pct(g("pt_3m")), "≥ 90%", ge(g("pt_3m"), .90)),
                ("Months with in ≈ out (≥ 85%)", f"{num(g('pt_months'))} of 3", "≥ 2", ge(g("pt_months"), 2)),
                ("Days of incoming money kept as balance", num(g("days_held"), 1), "≤ 5", ok(g("days_held")) and g("days_held") <= 5),
                ("Average balance (below: swept account)", money(g("bal_3m")), "≥ $1k", ge(g("bal_3m"), 1_000))]
    if k == "funnel":
        return [("Payers per month", num(g("payers_avg")), "≥ 20", ge(g("payers_avg"), 20)),
                ("Payers per payee", num(g("fan"), 1), "≥ 10", ge(g("fan"), 10)),
                ("Share sent to the largest recipient", pct(g("top1_out")), "≥ 50%", ge(g("top1_out"), .5)),
                ("Money in ≈ money out", pct(g("pt_3m")), "≥ 70%", ge(g("pt_3m"), .7))]
    if k == "split":
        return [("Payments within 10% under the threshold", num(g("n_below")), "≥ 10", ge(g("n_below"), 10)),
                ("Under vs over", f"{num(g('heap'), 1)}×", "≥ 3×", ge(g("heap"), 3)),
                ("How unusual the excess under is (z)", num(g("split_z"), 1), "≥ 4", ge(g("split_z"), 4)),
                ("Days with split payments", num(g("split_days")), "≥ 3", ge(g("split_days"), 3))]
    if k == "spike":
        return [("Money moved this month", money(g("flow_m")), "≥ $250k", ge(g("flow_m"), 250_000)),
                ("Times its normal month", f"{num(g('spike_x'))}×", "≥ 10×", ge(g("spike_x"), 10)),
                ("Share with new counterparties", pct(g("new_share_m")), "≥ 50%", ge(g("new_share_m"), .5)),
                ("Its normal month (established history)", money(g("base")), "≥ $25k", ge(g("base"), 25_000)),
                ("Active months in the 6 before", f"{num(g('base_active'))} of 6", "≥ 5", ge(g("base_active"), 5))]
    if k == "roundtrip":
        return [("Money that came back, 3 months", money(g("rt_amt")), "≥ $250k", ge(g("rt_amt"), 250_000)),
                ("Share of outgoing money", pct(g("rt_share")), "≥ 25%", ge(g("rt_share"), .25)),
                ("Counterparties two-way with many PNC clients", "left out", "hubs ignored", True)]
    return []


def guards(r):
    """Ordinary explanations the scoring already accounts for (each lowers or qualifies the score)."""
    out = []
    if bool(getattr(r, "processor_like", False)):
        out.append("Thousands of payers or payees — looks like a payment processor (pass-through and funnel scores × 0.5).")
    if bool(getattr(r, "industry_pt", False)):
        out.append(f"Industry where pass-through is normal ({getattr(r, 'naics_desc', '') or 'payroll, escrow, title, brokers'}) — "
                   "pass-through and funnel scores × 0.6.")
    fs = getattr(r, "family_share_3m", None)
    if ok(fs) and fs >= .05:
        out.append(f"{pct(fs)} of its money moves within its own corporate family at PNC; those transfers are left out of pass-through and funnel.")
    if str(getattr(r, "naics_cd", "") or "").startswith(("5411", "5259", "5311")) and float(getattr(r, "score_spike", 0) or 0) > 0:
        out.append("Law firm, trust or landlord — large one-off movements are normal (spike score × 0.6).")
    if bool(getattr(r, "treasury_sweep", False)):
        out.append("Half or more of outgoing money goes to its own accounts at other banks (treasury sweep); those transfers are left out.")
    return out


def case_summary(name, key, ent, r, rr) -> str:
    """Markdown case summary for the download button."""
    lines = [f"# Pattern review — {name}", "", f"Client ref {key} · payment entity {ent} · scored {r.month}",
             f"Tier **{r.tier}** · score {r.score:.0f} · {money(r.usd_involved)} involved over 3 months · "
             f"flagged {int(r.months_flagged)} of 3 months", ""]
    for k in listed(rr):
        lines += [f"## {tname(k)} (score {float(getattr(rr, f'score_{k}', 0) or 0):.0f})", TYPES[k]["what"], ""]
        lines += [f"- {x.replace('**', '')}" for x in evidence_lines(k, rr)] + [""]
    lines += ["## Ordinary explanations considered"] + ([f"- {x}" for x in guards(rr)] or ["- none applies"])
    lines += ["", "_Internal. A payment pattern is not evidence of wrongdoing. Do not discuss with the client._"]
    return "\n".join(lines)
