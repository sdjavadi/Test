"""
PKG attrition app (model 6): data access and calculations. No Streamlit inside, so it can be wrapped in FastAPI later.

Reads the tables written by pkg_attrition_v13_m6_app_export.ipynb (prefix pkg_attr_m6_) through Impala with the in-house
dbi module. Demo mode (ATTR6_MODE=demo) runs the same SQL with DuckDB over parquet copies in ./demo_data.

No free text from the UI reaches SQL: power ids are reduced to digits, names to letters / digits / spaces, portfolio
columns must be in the exported list, months must look like YYYY-MM, and numbers are formatted by Python.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import os
import pathlib
import re
import time

import numpy as np
import pandas as pd

log = logging.getLogger("attr6")

# ======================================================================================= configuration
DB = os.getenv("ATTR6_DB", "bdahd01p_dlcdi1_cdi_tm")
PFX = "pkg_attr_m6_"
MODE = os.getenv("ATTR6_MODE", "impala")                     # impala | demo
IMPALA = dict(dsn="DSN=bdpimp04-impala;", pool="root.CIB-AMG_Impala", conn_options={"SocketTimeout": 0})
DEMO_DIR = pathlib.Path(os.getenv("ATTR6_DEMO_DIR", pathlib.Path(__file__).parent / "demo_data"))
FEEDBACK = pathlib.Path(os.getenv("ATTR6_FEEDBACK", pathlib.Path(__file__).parent / "attr6_feedback_log.csv"))
TABLES = ["scores", "clients", "history", "backtest", "leadbands", "stages", "labels", "signals", "modelview", "examples",
          "audit", "meta"]

_MONTH = re.compile(r"^\d{4}-\d{2}$")
_DUCK = None


def T(name: str) -> str:
    return f"{DB}.{PFX}{name}"


def q(col: str) -> str:
    """Quote a column name: Impala uses backticks, DuckDB double quotes."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", col):
        raise ValueError(f"bad column name {col!r}")
    return f'"{col}"' if MODE == "demo" else f"`{col}`"


def lit(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    s = str(v)
    if not re.fullmatch(r"[A-Za-z0-9 &.,'/()\-_+#:%]{0,200}", s):
        raise ValueError("value not allowed in a query")
    return "'" + s.replace("'", "''") + "'"


def _duck():
    global _DUCK
    if _DUCK is None:
        import duckdb
        con = duckdb.connect()
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {DB}")
        for t in TABLES:
            p = DEMO_DIR / f"{t}.parquet"
            if p.exists():
                con.execute(f"CREATE VIEW {DB}.{PFX}{t} AS SELECT * FROM read_parquet('{p.as_posix()}')")
        _DUCK = con
    return _DUCK


def run_sql(sql: str, tag: str = "") -> pd.DataFrame:
    t0 = time.time()
    if MODE == "demo":
        df = _duck().execute(sql).df()
    else:
        import dbi
        df = dbi.db_get_query(sql, **IMPALA)
    df.columns = [str(c).lower().split(".")[-1] for c in df.columns]
    log.info("sql %-18s %5.1fs %7d rows", tag, time.time() - t0, len(df))
    return df


# ======================================================================================= small tables
def meta() -> dict:
    m = run_sql(f"SELECT * FROM {T('meta')}", "meta")
    d = dict(zip(m.iloc[:, 0].astype(str), m.iloc[:, 1].astype(str)))
    for k in ("thresholds", "min_normals", "portfolio_cols", "history_cols"):
        try:
            d[k] = json.loads(d.get(k, "[]"))
        except Exception:  # noqa: BLE001
            d[k] = []
    for k in ("default_threshold", "default_min_normal", "alpha", "early_ratio"):
        try:
            d[k] = float(d[k])
        except Exception:  # noqa: BLE001
            pass
    return d


def small(name: str) -> pd.DataFrame:
    return run_sql(f"SELECT * FROM {T(name)}", name)


def scored_months() -> list[str]:
    d = run_sql(f"SELECT DISTINCT {q('ym')} AS ym, {q('t')} AS t FROM {T('scores')}", "months")
    return d.sort_values("t").ym.tolist()


def t_of_ym(ym: str, months: list[str]) -> int:
    return months.index(ym)


def portfolio_values(col: str, allowed: list[str]) -> list[str]:
    if col not in allowed:
        raise ValueError("unknown portfolio column")
    d = run_sql(f"SELECT DISTINCT {q(col)} AS v FROM {T('clients')} WHERE {q(col)} IS NOT NULL", "portfolio values")
    return sorted(d.v.astype(str).tolist())


def _where_port(port: dict, allowed: list[str], alias="c") -> str:
    out = []
    for col, vals in (port or {}).items():
        if not vals:
            continue
        if col not in allowed:
            raise ValueError("unknown portfolio column")
        out.append(f"{alias}.{q(col)} IN ({', '.join(lit(v) for v in vals)})")
    return (" AND " + " AND ".join(out)) if out else ""


# ======================================================================================= alerts
SC_COLS = ["cust_pwr_id", "t", "ym", "y", "outcome_known", "exit_ym", "exit_type", "bal", "bal_norm", "capped", "ratio",
           "p_model", "p_alert", "queue_rank", "stage", "drain_reason", "r1", "r2", "r3"]


def _client_cols(allowed):
    return ["client_name", *allowed, "likely_destination", "own_name_accounts_at"]


def alerts(ym: str, thr: float, min_norm: float, port: dict, allowed: list[str], mode: str = "threshold",
           list_size: int = 1000) -> pd.DataFrame:
    """Clients on alert in month ym: probability ≥ thr (threshold mode) or queue rank ≤ list_size (ranked mode),
    with months on alert (consecutive, ending this month) and whether the alert is new."""
    if not _MONTH.match(ym):
        raise ValueError("bad month")
    cond = (f"s.{q('p_alert')} >= {lit(float(thr))}" if mode == "threshold" else f"s.{q('queue_rank')} <= {lit(int(list_size))}")
    sel = ", ".join([f"s.{q(c)}" for c in SC_COLS] + [f"c.{q(c)}" for c in _client_cols(allowed)])
    sql = (f"SELECT {sel} FROM {T('scores')} s LEFT JOIN {T('clients')} c ON s.{q('cust_pwr_id')} = c.{q('cust_pwr_id')} "
           f"WHERE s.{q('ym')} = {lit(ym)} AND {cond} AND s.{q('bal_norm')} >= {lit(float(min_norm))}" + _where_port(port, allowed))
    A = run_sql(sql, "alerts")
    if not len(A):
        return A
    t_now = int(A.t.iloc[0])
    prev = run_sql(f"SELECT s.{q('cust_pwr_id')} AS cust_pwr_id, s.{q('t')} AS t FROM {T('scores')} s "
                   f"WHERE s.{q('t')} BETWEEN {t_now - 12} AND {t_now - 1} AND "
                   + (f"s.{q('p_alert')} >= {lit(float(thr))}" if mode == "threshold" else f"s.{q('queue_rank')} <= {lit(int(list_size))}")
                   + f" AND s.{q('bal_norm')} >= {lit(float(min_norm))}", "alert history")
    on = set(zip(prev.cust_pwr_id.astype(str), prev.t.astype(int)))
    runs = []
    for c in A.cust_pwr_id.astype(str):
        n, t = 1, t_now - 1
        while (c, t) in on:
            n, t = n + 1, t - 1
        runs.append(n)
    A["months_on_alert"] = runs
    A["new_alert"] = (A.months_on_alert == 1).astype(int)
    return A.sort_values(["p_alert" if mode == "threshold" else "queue_rank"], ascending=mode != "threshold").reset_index(drop=True)


def volume(thr: float, min_norm: float, port: dict, allowed: list[str], months_back: int = 12, mode="threshold",
           list_size: int = 1000) -> pd.DataFrame:
    """Alerts per month for the last months: new vs continuing, early warning vs money already leaving."""
    cond = (f"s.{q('p_alert')} >= {lit(float(thr))}" if mode == "threshold" else f"s.{q('queue_rank')} <= {lit(int(list_size))}")
    join = f" LEFT JOIN {T('clients')} c ON s.{q('cust_pwr_id')} = c.{q('cust_pwr_id')}" if any(port.values()) else ""
    tmax = int(run_sql(f"SELECT MAX({q('t')}) AS m FROM {T('scores')}", "max t").m.iloc[0])
    d = run_sql(f"SELECT s.{q('cust_pwr_id')} AS cust_pwr_id, s.{q('t')} AS t, s.{q('ym')} AS ym, s.{q('stage')} AS stage, "
                f"s.{q('bal_norm')} AS bal_norm FROM {T('scores')} s{join} WHERE s.{q('t')} >= {tmax - months_back} AND {cond} "
                f"AND s.{q('bal_norm')} >= {lit(float(min_norm))}" + (_where_port(port, allowed) if join else ""), "volume")
    if not len(d):
        return pd.DataFrame(columns=["ym", "t", "new", "continuing", "early warning", "money already leaving", "money_at_stake"])
    on = set(zip(d.cust_pwr_id.astype(str), d.t.astype(int)))
    d["new"] = [int((c, t - 1) not in on) for c, t in zip(d.cust_pwr_id.astype(str), d.t.astype(int))]
    d = d[d.t > tmax - months_back]
    g = d.groupby(["t", "ym"]).agg(alerts=("new", "size"), new=("new", "sum"), money_at_stake=("bal_norm", "sum")).reset_index()
    g["continuing"] = g.alerts - g.new
    s = d.pivot_table(index="t", columns="stage", values="new", aggfunc="size", fill_value=0)
    for c in ("early warning", "money already leaving"):
        g[c] = g.t.map(s[c] if c in s else {}).fillna(0).astype(int)
    return g.sort_values("t")


def portfolio_table(ym: str, thr: float, min_norm: float, col: str, allowed: list[str], mode="threshold",
                    list_size: int = 1000) -> pd.DataFrame:
    if col not in allowed or not _MONTH.match(ym):
        raise ValueError("bad input")
    on = (f"s.{q('p_alert')} >= {lit(float(thr))}" if mode == "threshold" else f"s.{q('queue_rank')} <= {lit(int(list_size))}")
    big = f"s.{q('bal_norm')} >= {lit(float(min_norm))}"
    sql = (f"SELECT COALESCE(c.{q(col)}, '(not on record)') AS grp, COUNT(*) AS scored, "
           f"SUM(CASE WHEN {big} THEN 1 ELSE 0 END) AS scored_above_min, "
           f"SUM(CASE WHEN {on} AND {big} THEN 1 ELSE 0 END) AS alerts, "
           f"SUM(CASE WHEN {on} AND {big} AND s.{q('stage')} = 'early warning' THEN 1 ELSE 0 END) AS early_warning, "
           f"SUM(CASE WHEN {on} AND {big} THEN s.{q('bal_norm')} ELSE 0 END) AS money_at_stake, "
           f"SUM(s.{q('bal_norm')}) AS book "
           f"FROM {T('scores')} s LEFT JOIN {T('clients')} c ON s.{q('cust_pwr_id')} = c.{q('cust_pwr_id')} "
           f"WHERE s.{q('ym')} = {lit(ym)} GROUP BY COALESCE(c.{q(col)}, '(not on record)')")
    d = run_sql(sql, "portfolio")
    d["alert_rate"] = d.alerts / d.scored_above_min.clip(lower=1)
    return d.sort_values("money_at_stake", ascending=False).reset_index(drop=True)


# ======================================================================================= one client
def find_clients(text: str, limit: int = 30) -> pd.DataFrame:
    text = (text or "").strip()
    if not text:
        return pd.DataFrame(columns=["cust_pwr_id", "client_name"])
    digits = re.sub(r"\D", "", text)
    if digits and len(digits) >= 4 and digits == re.sub(r"\s", "", text):
        k = digits.lstrip("0") or "0"
        cand = sorted({digits, k, k.zfill(10)})
        where = f"{q('cust_pwr_id')} IN ({', '.join(lit(c) for c in cand)})"
    else:
        w = re.sub(r"[^A-Z0-9 ]", " ", text.upper()).split()
        if not w:
            return pd.DataFrame(columns=["cust_pwr_id", "client_name"])
        where = " AND ".join(f"UPPER({q('client_name')}) LIKE {lit('%' + x + '%')}" for x in w[:5])
    return run_sql(f"SELECT {q('cust_pwr_id')} AS cust_pwr_id, {q('client_name')} AS client_name FROM {T('clients')} "
                   f"WHERE {where} LIMIT {int(limit)}", "find client")


def client(cust: str):
    cust = re.sub(r"\D", "", str(cust))
    c = run_sql(f"SELECT * FROM {T('clients')} WHERE {q('cust_pwr_id')} = {lit(cust)}", "client")
    s = run_sql(f"SELECT {', '.join(q(x) for x in SC_COLS)} FROM {T('scores')} WHERE {q('cust_pwr_id')} = {lit(cust)}", "client scores")
    h = run_sql(f"SELECT * FROM {T('history')} WHERE {q('cust_pwr_id')} = {lit(cust)}", "client history")
    return (c.iloc[0].to_dict() if len(c) else {"cust_pwr_id": cust}), s.sort_values("t"), h.sort_values("ym")


def log_feedback(row: dict) -> None:
    new = not FEEDBACK.exists()
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["when", "user", "cust_pwr_id", "month", "outcome", "note"])
        if new:
            w.writeheader()
        w.writerow({"when": dt.datetime.now().isoformat(timespec="seconds"), **row})


# ======================================================================================= labels and formats
class Labels:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        self.label = dict(zip(df.feature, df.label))
        self.set = dict(zip(df.feature, df.get("set", pd.Series([""] * len(df)))))
        self.kind = dict(zip(df.feature, df.get("kind", pd.Series([""] * len(df)))))

    def __call__(self, f):
        return self.label.get(f, f) if isinstance(f, str) else ""

    def reasons(self, row, n=3) -> str:
        return " · ".join(self(row.get(f"r{i}")) for i in range(1, n + 1) if isinstance(row.get(f"r{i}"), str))

    def group(self, f) -> str:
        s = self.set.get(f, "") or ""
        return s.replace("new · ", "").replace("payment · ", "payments · ").replace("deposit · ", "deposits · ")


def usd(x) -> str:
    try:
        if x is None or pd.isna(x):
            return "—"
    except Exception:  # noqa: BLE001
        return "—"
    x = float(x)
    s = "−" if x < 0 else ""
    x = abs(x)
    if x >= 1e9:
        return f"{s}${x / 1e9:,.2f}B"
    if x >= 1e6:
        return f"{s}${x / 1e6:,.1f}M"
    return f"{s}${x:,.0f}"


def pct(x, d=0) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.{d}%}"
