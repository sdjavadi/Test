"""PKG embedding track: shared data loading, preprocessing and splits for Model 1 (no graph) and Model 2 (temporal GNN).

Reads the export of pkg_gnn_data_v1.ipynb (parquet folders partitioned by month + manifest.json).
Both models see the same customer features and the same customer-level edge aggregates, so the GNN's only extra is
the counterparties and neighbours it reaches through message passing.
"""
import json, os, time, pathlib
import numpy as np, pandas as pd
import pyarrow.dataset as ds

# ── months: the test period starts where the flows track's did; labels never cross into it during training ──
VAL_FIRST = "2025-11"      # probes: fitted on origins before this month
TEST_FIRST = "2026-01"     # origins from 2026-01: evaluation and probes
CLIP = 6.0                 # standardised features are clipped to ±CLIP
MISS_MIN, MISS_MAX = 0.01, 0.99   # a missing-value flag is added for columns missing this often in training


def mi_of(ym): y, m = map(int, str(ym)[:7].split("-")); return y * 12 + m - 1
def ym_of(i): i = int(i); return f"{i // 12:04d}-{i % 12 + 1:02d}"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read(data, name, columns=None, months=None):
    """One exported table as pandas (month as text)."""
    d = ds.dataset(str(pathlib.Path(data) / name), format="parquet", partitioning="hive")
    flt = ds.field("month").isin(list(months)) if months is not None else None
    t = d.to_table(columns=columns, filter=flt)
    df = t.to_pandas()
    if "month" in df: df["month"] = df["month"].astype(str)
    return df


def manifest(data):
    return json.loads((pathlib.Path(data) / "manifest.json").read_text())


EA_COLS = ["node_id", "dir_in", "own", "a0_log", "s12_log", "cnt12", "gap", "age", "trend", "rg_row", "rg_fc1_amt", "rg_cadence_class"]


def cls_codes_of(vocab):
    return sorted(vocab.get("rg_cadence_class", {}).values())[:6]


def aggregate_edges(e, cls_codes):
    """Per customer × direction aggregates of one month's edges (columns EA_COLS); wide, one row per node_id."""
    e = e.copy()
    e["usd"] = np.expm1(e.a0_log.astype("float64")); e["usd12"] = np.expm1(e.s12_log.astype("float64"))
    e["fc1"] = np.expm1(e.rg_fc1_amt.astype("float64").fillna(0.0)) if "rg_fc1_amt" in e else 0.0
    e["paid_t"] = (e.gap == 0).astype("float32"); e["est"] = (e.cnt12 >= 8).astype("float32")
    e["trend_c"] = e.trend.clip(0, 5)
    for c in cls_codes: e[f"cls{c}"] = (e.rg_cadence_class == c).astype("float32") * e.usd12
    g = e.groupby(["node_id", "dir_in"])
    a = g.agg(n=("usd", "size"), usd=("usd", "sum"), usd12=("usd12", "sum"), fc1=("fc1", "sum"), own=("own", "mean"),
              per=("rg_row", "mean"), paid_t=("paid_t", "mean"), est=("est", "mean"), age=("age", "mean"),
              trend=("trend_c", "median"), top=("usd12", "max"), **{f"cls{c}": (f"cls{c}", "sum") for c in cls_codes})
    a["top_share"] = a.top / a.usd12.where(a.usd12 > 0); a["fc1_vs_usd"] = a.fc1 / a.usd.where(a.usd > 0)
    for c in cls_codes: a[f"cls{c}"] = a[f"cls{c}"] / a.usd12.where(a.usd12 > 0)
    for c in ["usd", "usd12", "fc1", "n"]: a[c] = np.log1p(a[c])
    a = a.drop(columns=["top"]).unstack("dir_in")
    a.columns = [f"ea_{c}_{'in' if d == 1 else 'out'}" for c, d in a.columns]
    return a.reset_index()


def edge_aggregates(data, months, vocab):
    """Per customer × month × direction: what its own edges look like (both models get these).
    No counterparty or neighbour information: that is what the GNN adds."""
    cls_codes = cls_codes_of(vocab)
    out = []
    for m in months:
        e = read(data, "edges_cp", columns=EA_COLS, months=[m])
        if e.empty: continue
        out.append(aggregate_edges(e, cls_codes).assign(month=m))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["node_id", "month"])


def new_edge_counts(data, months):
    """New relationships first paid at t + 1, per customer and origin month t."""
    n = read(data, "new_edges", columns=["node_id", "cust_cust", "month"], months=months)
    if n.empty: return pd.DataFrame(columns=["node_id", "month", "n_new"])
    return n.groupby(["node_id", "month"]).size().rename("n_new").reset_index()


def customer_frame(data, man):
    """All customer-months with features, edge aggregates and labels."""
    months = man["months"]
    roles = man["roles"]["customers"]
    C = read(data, "customers")
    EA = edge_aggregates(data, months, man.get("vocab", {}))
    C = C.merge(EA, on=["node_id", "month"], how="left")
    NE = new_edge_counts(data, months)
    C = C.merge(NE, on=["node_id", "month"], how="left")
    C["n_new"] = C.n_new.fillna(0.0)
    last_m = months[-1]
    C.loc[C.month == last_m, "n_new"] = np.nan                       # the month after the last is unknown
    C["t"] = C.month.map(mi_of)
    feats = [c for c in roles["feature"] if c in C.columns] + [c for c in EA.columns if c.startswith("ea_")]
    labels = roles["label"]
    C = C.sort_values(["t", "node_id"]).reset_index(drop=True)
    return C, feats, labels


class Prep:
    """Signed log for raw levels, standardisation on training months, clip, missing flags; fitted once, saved as JSON.
    log_all=False: signed log only for f_ columns (customer features); True: for any column with values beyond ±50."""
    def __init__(self, log_all=False):
        self.log_all = log_all
    def fit(self, C, feats, train_mask):
        X = C.loc[train_mask, feats]
        if len(X) > 600_000: X = X.sample(600_000, random_state=13)     # statistics from a sample: same result, less memory
        X = X.astype("float64")
        self.feats = list(feats)
        self.logc = [c for c in feats if (self.log_all or c.startswith("f_")) and X[c].notna().any() and np.nanmax(np.abs(X[c].values)) > 50]
        Xl = self._log(X)
        self.mu = Xl.mean().fillna(0.0).to_dict(); self.sd = Xl.std().replace(0, 1).fillna(1.0).to_dict()
        miss = X.isna().mean()
        self.flags = [c for c in feats if MISS_MIN <= miss[c] <= MISS_MAX]
        return self
    def _log(self, X):
        X = X.copy()
        for c in self.logc: X[c] = np.sign(X[c]) * np.log1p(np.abs(X[c]))
        return X
    def transform(self, C, chunk=250_000):
        """In chunks, so ~3M customer-months × ~700 columns stay within the job's memory."""
        out = np.empty((len(C), self.dim), dtype="float32")
        mu, sd = pd.Series(self.mu)[self.feats], pd.Series(self.sd)[self.feats]
        for i in range(0, len(C), chunk):
            c = C.iloc[i:i + chunk]
            X = self._log(c[self.feats].astype("float64"))
            out[i:i + len(c), :len(self.feats)] = ((X - mu) / sd).clip(-CLIP, CLIP).fillna(0.0).values.astype("float32")
            if self.flags: out[i:i + len(c), len(self.feats):] = c[self.flags].isna().values.astype("float32")
        return out
    @property
    def dim(self): return len(self.feats) + len(self.flags)
    def save(self, p):
        pathlib.Path(p).write_text(json.dumps({"log_all": self.log_all, "feats": self.feats, "logc": self.logc, "mu": self.mu, "sd": self.sd, "flags": self.flags}))
    @classmethod
    def load(cls, p):
        o = cls(); d = json.loads(pathlib.Path(p).read_text())
        for k, v in d.items(): setattr(o, k, v)
        return o


# heads shared by both models: (name, kind, target builder, months its label needs after t)
def head_targets(C):
    """Training targets (NaN = no label). Regression targets are changes: next month's log dollars minus this month's."""
    T = pd.DataFrame(index=C.index)
    T["d_in"] = C.y_in1_log - C.flow_in_log
    T["d_out"] = C.y_out1_log - C.flow_out_log
    T["drop_in"] = C.drop_sus_in
    T["drop_out"] = C.drop_sus_out
    T["n_new"] = np.log1p(C.n_new)
    return T


HEADS = [("d_in", "reg", 1), ("d_out", "reg", 1), ("drop_in", "bin", 3), ("drop_out", "bin", 3), ("n_new", "reg", 1)]


def label_mask(C, T, test_first=TEST_FIRST):
    """Training labels may not look into the test period: label month t + k must be before TEST_FIRST."""
    tf = mi_of(test_first)
    M = pd.DataFrame(index=C.index)
    for h, _, k in HEADS:
        M[h] = T[h].notna() & (C.t + k < tf)
    return M


# persistence inputs: this month's level, given to the heads directly (--persist) so the head can say "same as now"
PERSIST = ["flow_in_log", "flow_out_log", "flow_in_med3_log", "flow_out_med3_log", "n_edges_in", "n_edges_out"]


def persist_idx(P):
    """Positions of the persistence columns in the prepared input."""
    return [P.feats.index(c) for c in PERSIST if c in P.feats]


VAL_SHARE = 10   # one customer in VAL_SHARE is held out of training for early stopping (same customers in every model)


def holdout(node_id):
    """Fixed validation customers: a hash of node_id, so both models and every rerun use the same ones."""
    h = (np.asarray(node_id).astype("uint64") * np.uint64(2654435761)) % np.uint64(2**32)
    return (h % np.uint64(VAL_SHARE)) == 0


def split(C, test_first=TEST_FIRST):
    """Training and validation: all months before the test period, split by customer (validation = held-out customers,
    so every head, the 3-month drop heads included, is checked for early stopping). Test: the test months, all customers.
    Labels still never reach into the test period (label_mask)."""
    tf = mi_of(test_first); pre = (C.t < tf).values; hold = holdout(C.node_id.values)
    return pd.Series(pre & ~hold, index=C.index), pd.Series(pre & hold, index=C.index), pd.Series(~pre, index=C.index)


def write_embeddings(out, node_id, month, E):
    """Embeddings as parquet, one folder per month: node_id, e00 … (float32)."""
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    cols = [f"e{i:02d}" for i in range(E.shape[1])]
    df = pd.DataFrame(E.astype("float32"), columns=cols); df.insert(0, "node_id", np.asarray(node_id, "int32"))
    df["month"] = np.asarray(month)
    for m, g in df.groupby("month"):
        p = out / f"month={m}"; p.mkdir(parents=True, exist_ok=True)
        g.drop(columns="month").to_parquet(p / "part.parquet", index=False)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(s)
    ok = ~(np.isnan(y.astype(float)) | np.isnan(s.astype(float)))
    y, s = y[ok], s[ok]
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


# ── scenario check (contagion): one payer stops paying at t; how do its PNC payees' predicted flows respond? ──
def scenario_tables(F):
    """F: one row per (payer, first-hop customer) with lost (dollars the payer paid at t), share (of the customer's outside
    inflow at t), d_out (change in predicted next-month outflow, dollars), d_in (change in predicted next-month inflow,
    dollars), dp_drop (change in predicted probability of a sustained outflow drop), tenure (months the payer paid in the
    last 12), cadence, buffer (balance ÷ monthly outflow). Returns the summary by group."""
    F = F.copy()
    F["pass"] = -F.d_out / F.lost
    F["share_band"] = pd.cut(F.share, [0, .1, .25, .5, np.inf], labels=["5–10%", "10–25%", "25–50%", "50%+"], right=False)
    F["tenure_band"] = pd.cut(F.tenure, [-1, 3, 10, 12], labels=["paid ≤ 3 of 12", "4–10 of 12", "11–12 of 12"])
    if F.buffer.notna().sum() >= 30:
        F["buffer_band"] = pd.qcut(F.buffer.rank(method="first"), 3, labels=["thin", "middle", "thick"])
    else:
        F["buffer_band"] = "n/a"
    rows = []
    def add(dim, key, g):
        if len(g) == 0: return
        rows.append(dict(group=dim, value=str(key), customers=len(g), lost_usd=float(g.lost.sum()),
                         pass_through_dollars=float(-g.d_out.sum() / g.lost.sum()), pass_through_median=float(g["pass"].median()),
                         share_outflow_falls=float((g.d_out < 0).mean()), income_back_next_month=float(1 + g.d_in.sum() / g.lost.sum()),
                         drop_prob_change_pts=float(100 * g.dp_drop.mean())))
    add("all", "all", F)
    for dim in ("share_band", "tenure_band", "cadence", "buffer_band"):
        for k, g in F.groupby(dim, observed=True): add(dim, k, g)
    return pd.DataFrame(rows)


SCENARIO_NOTE = ("pass_through_dollars = predicted fall in next month's outflow ÷ income lost at t (phase 1: 67% at +3 months); "
                 "income_back_next_month = share of the lost income the model expects back next month; "
                 "drop_prob_change_pts = change in predicted probability of a sustained outflow drop, in points")


# ── errors by customer size (v10) ──
SIZE_EDGES = [0, 1, 10_000, 100_000, 1_000_000, 10_000_000, np.inf]
SIZE_LABELS = ["none", "under 10k", "10k-100k", "100k-1M", "1M-10M", "10M+"]


def size_band_eval(C, T, O, tr, te, heads=None):
    """Head results by customer size, known at t: the 3-month median of the same direction's outside flow
    (n_new: inflow + outflow medians). Flow heads also in dollars: median miss and share of customers predicted within
    ±25% / ±50% of next month's actual dollars (customers whose next month is zero are counted apart), against no change.
    Drop heads: AUC by band against last month vs median."""
    rows = []
    med = {d: np.expm1(C[f"flow_{d}_med3_log"].astype("float64").fillna(0).values) for d in ("in", "out")}
    for j, (h, k, _) in enumerate(HEADS):
        if heads and h not in heads: continue
        d = "in" if h.endswith("in") else "out"
        size = med["in"] + med["out"] if h == "n_new" else med[d]
        band = np.asarray(pd.cut(size, SIZE_EDGES, labels=SIZE_LABELS, right=False).astype(str))
        for b in SIZE_LABELS:
            m = te.values & T[h].notna().values & (band == b)
            if m.sum() < 50: continue
            y, p = T.loc[m, h].values.astype("float64"), O[m, j].astype("float64")
            r = dict(head=h, size_band=b, rows=int(m.sum()))
            if k == "reg":
                b0 = 0.0 if h != "n_new" else float(np.median(T.loc[tr.values & T[h].notna().values, h]))
                r.update(mae_log=float(np.mean(np.abs(y - p))), base_mae_log=float(np.mean(np.abs(y - b0))))
                if h != "n_new":
                    f = C.loc[m, f"flow_{d}_log"].astype("float64").fillna(0).values
                    act, pred, base = np.expm1(f + y), np.expm1(f + p), np.expm1(f)
                    pos = act > 0; r["next_month_zero"] = float(np.mean(~pos))
                    if pos.any():
                        rel, rel0 = np.abs(pred[pos] - act[pos]) / act[pos], np.abs(base[pos] - act[pos]) / act[pos]
                        r.update(median_miss=float(np.median(rel)), base_median_miss=float(np.median(rel0)),
                                 within_25=float(np.mean(rel <= .25)), base_within_25=float(np.mean(rel0 <= .25)),
                                 within_50=float(np.mean(rel <= .5)), base_within_50=float(np.mean(rel0 <= .5)))
            else:
                base = 1 - np.expm1(C.loc[m, f"flow_{d}_log"]) / np.expm1(C.loc[m, f"flow_{d}_med3_log"]).replace(0, np.nan)
                r.update(auc=auc(y, p), base_auc=auc(y, base), positive=float(np.mean(y)))
            rows.append(r)
    return pd.DataFrame(rows)


SIZE_NOTE = ("size_band = 3-month median of the same direction's outside flow at t (n_new: in + out); median_miss = median of "
             "|predicted − actual| ÷ actual next-month dollars; within_25 / within_50 = share predicted within ±25% / ±50%; "
             "base_* = no change (last month carried forward); next_month_zero = share with no flow next month (left out of the dollar columns)")
