"""PKG embedding track · probes: the same tests for every embedding (Model 1, Model 2, …), on frozen embeddings.

Each probe is a simple model on the embedding alone (ridge / logistic), fitted on training months and scored on the
test months, so a better score means the embedding carries more of that information:
  flows      next month's outside inflow / outflow (log): the change from this month is probed, MAE against last month carried forward
  distress   new distress in / out (stable base, sustained drop): AUC, against last month vs median
  attrition  model 6 exits (its scored months): AUC, against model 6's own score on the same rows
  naics      two-digit NAICS, customers split 80 / 20 by id: accuracy and macro-F1, against the largest sector
  new_rel    any new relationship next month: AUC
  stability  cosine similarity of a customer's embedding between consecutive months (median by month)
  drift      1 − that similarity at t as a score for a sustained drop after t, and for attrition: AUC
Each score is also given for customers with at least one edge that month and for those without (the graph can only
help the first group).

Run:  python gnn_probes.py --emb ../metrics/gnn/m1/embeddings [--emb ../metrics/gnn/m2/embeddings] [--data ../data/gnn_v2]
Output: the job log and probes.csv / stability.csv next to each embedding folder.
"""
import argparse, pathlib, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression, HuberRegressor
from sklearn.metrics import f1_score, accuracy_score
# Huber at max_iter 300 stops before full convergence; kept as in earlier runs so scores stay comparable, warning silenced
warnings.filterwarnings("ignore", message="lbfgs failed to converge")
warnings.filterwarnings("ignore", message="All-NaN slice")
from gnn_common import log, read, manifest, new_edge_counts, mi_of, auc, VAL_FIRST, TEST_FIRST

ap = argparse.ArgumentParser()
ap.add_argument("--emb", action="append", required=True, help="embeddings folder; join folders with + to probe them side by side (e.g. m1/embeddings+m2/embeddings)"); ap.add_argument("--data", default="../data/gnn_v2")
ap.add_argument("--max_train", type=int, default=400_000); ap.add_argument("--seed", type=int, default=13)
A = ap.parse_args()
rng = np.random.default_rng(A.seed)
MAN = manifest(A.data)
LAB = ["n_edges_in", "n_edges_out", "y_in1_log", "y_out1_log", "flow_in_log", "flow_out_log", "flow_in_med3_log", "flow_out_med3_log",
       "drop_new_in", "drop_new_out", "drop_sus_in", "drop_sus_out"]
C = read(A.data, "customers", columns=["node_id", "month"] + LAB)
NE = new_edge_counts(A.data, MAN["months"]); C = C.merge(NE, on=["node_id", "month"], how="left")
C["new_rel"] = (C.n_new.fillna(0) > 0).astype(float); C.loc[C.month == MAN["months"][-1], "new_rel"] = np.nan
C["t"] = C.month.map(mi_of)
C["has_edge"] = (C.n_edges_in.fillna(0) + C.n_edges_out.fillna(0)) > 0
GROUPS = (("all", None), ("with edges", True), ("no edges", False))
ATT = pd.read_parquet(pathlib.Path(A.data) / "labels_attrition.parquet") if (pathlib.Path(A.data) / "labels_attrition.parquet").exists() else None
NAI = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet") if (pathlib.Path(A.data) / "labels_naics.parquet").exists() else None
TRAIN, TEST = mi_of(VAL_FIRST), mi_of(TEST_FIRST)            # probes fit on origins before VAL_FIRST, score from TEST_FIRST

def sample(ix, n):
    return ix if len(ix) <= n else rng.choice(ix, n, replace=False)

def groups(he, j):
    """Index sets of the scored rows: all, with edges, no edges."""
    for g, v in GROUPS:
        yield g, (j if v is None else j[he[j] == v])


def probe_reg(E, y, base, tr, te, he):
    """Predicts the change from this month (y − base) from the embedding and adds this month back, like the models' heads."""
    i = sample(np.where(tr & ~np.isnan(y))[0], A.max_train); j = np.where(te & ~np.isnan(y))[0]
    i = sample(i, 200_000)                                       # Huber (robust) like the models' heads: scored on MAE, tails are heavy
    m = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=300).fit(E[i], y[i] - base[i]); p = pd.Series(base[j] + m.predict(E[j]), index=j)
    for g, k in groups(he, j):
        if len(k): yield dict(group=g, score=float(np.mean(np.abs(y[k] - p[k].values))), baseline=float(np.mean(np.abs(y[k] - base[k]))),
                              metric="MAE (log dollars; lower is better)", n=len(k))


def probe_bin(E, y, base, tr, te, he, name_base):
    i = sample(np.where(tr & ~np.isnan(y))[0], A.max_train); j = np.where(te & ~np.isnan(y))[0]
    if len(np.unique(y[i])) < 2: return
    m = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced").fit(E[i], y[i]); p = pd.Series(m.predict_proba(E[j])[:, 1], index=j)
    for g, k in groups(he, j):
        if len(k): yield dict(group=g, score=auc(y[k], p[k].values), baseline=auc(y[k], base[k]) if base is not None else np.nan,
                              metric=f"AUC (baseline: {name_base})", n=len(k), positive=float(np.mean(y[k])))


for emb_dir in A.emb:
    t0 = time.time(); parts = [pathlib.Path(p) for p in emb_dir.split("+")]
    E = None
    for k, p in enumerate(parts):                                 # side by side: columns of each embedding, prefixed by its position
        e = read(p.parent, p.name)
        e = e.rename(columns={c: f"e{k}_{c[1:]}" for c in e.columns if c.startswith("e") and c[1:].isdigit()})
        E = e if E is None else E.merge(e, on=["node_id", "month"], how="inner")
    emb_dir = parts[0] if len(parts) == 1 else parts[0].parent.parent / ("concat_" + "_".join(p.parent.name for p in parts)) / "embeddings"
    emb_dir.parent.mkdir(parents=True, exist_ok=True)
    ecols = [c for c in E.columns if c.startswith("e") and c.split("_")[0][1:].isdigit() and "_" in c]
    D = C.merge(E, on=["node_id", "month"], how="inner")
    X = D[ecols].values.astype("float64"); tr = (D.t < TRAIN).values; te = (D.t >= TEST).values; HE = D.has_edge.values
    log(f"{emb_dir}: {len(D):,} customer-months with an embedding of {len(ecols)} numbers")
    rows = []
    for d in ("in", "out"):
        for r in probe_reg(X, D[f"y_{d}1_log"].values, D[f"flow_{d}_log"].values, tr, te, HE):
            rows.append(dict(probe=f"flows next month, {d}", baseline_name="last month carried forward", **r))
        base = (1 - np.expm1(D[f"flow_{d}_log"]) / np.expm1(D[f"flow_{d}_med3_log"]).replace(0, np.nan)).values
        for r in probe_bin(X, D[f"drop_new_{d}"].values.astype(float), base, tr, te, HE, "last month vs median"):
            rows.append(dict(probe=f"new distress, {d}", baseline_name="last month vs median", **r))
    nrel_base = np.log1p(D.n_edges_in.fillna(0) + D.n_edges_out.fillna(0)).values + 0.01 * D.flow_in_log.fillna(0).values
    for r in probe_bin(X, D.new_rel.values, nrel_base, tr, te, HE, "number of edges now"):
        rows.append(dict(probe="any new relationship next month", baseline_name="number of edges now", **r))
    if ATT is not None:
        Q = D[["node_id", "month", "t", "has_edge"] + ecols].merge(ATT[["node_id", "month", "y", "p"]].dropna(subset=["node_id"]), on=["node_id", "month"])
        if len(Q):
            Xa = Q[ecols].values; tra = (Q.t < TEST).values; tea = (Q.t >= TEST).values
            if tra.sum() < 1000:                                   # model 6's scored months start late: fit on the first half of them
                cut = np.sort(Q.t.unique())[len(Q.t.unique()) // 2]; tra, tea = (Q.t < cut).values, (Q.t >= cut).values
            for r in probe_bin(Xa, Q.y.values.astype(float), Q.p.values, tra, tea, Q.has_edge.values, "model 6 score"):
                rows.append(dict(probe="attrition (model 6 exits)", baseline_name="model 6 score", **r))
    if NAI is not None:
        last = D.month.max(); L = D[D.month == last][["node_id", "has_edge"] + ecols].merge(NAI[["node_id", "naics2"]], on="node_id")
        if len(L) > 100:
            k = (L.node_id.values.astype("int64") * 2654435761 % 100) < 80                # fixed 80 / 20 split by customer
            y = L.naics2.astype(str).values
            m = LogisticRegression(max_iter=1000, C=1.0).fit(L[ecols].values[k], y[k]); p = m.predict(L[ecols].values[~k])
            maj = pd.Series(y[k]).value_counts().index[0]; yt, he = y[~k], L.has_edge.values[~k]
            for g, v in GROUPS:
                s_ = np.ones(len(yt), bool) if v is None else he == v
                if s_.sum() == 0: continue
                rows.append(dict(probe=f"NAICS two-digit ({len(set(y))} sectors, month {last})", group=g, baseline_name="largest sector",
                                 score=float(accuracy_score(yt[s_], p[s_])), baseline=float(np.mean(yt[s_] == maj)),
                                 metric=f"accuracy (macro-F1 {f1_score(yt[s_], p[s_], average='macro'):.3f})", n=int(s_.sum())))
    # stability and drift: consecutive months of the same customer
    S = D[["node_id", "t"] + ecols].sort_values(["node_id", "t"])
    V = S[ecols].values; V = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
    same = (S.node_id.values[1:] == S.node_id.values[:-1]) & (S.t.values[1:] == S.t.values[:-1] + 1)
    cos = np.full(len(S), np.nan); cos[1:][same] = (V[1:] * V[:-1]).sum(1)[same]
    S = S[["node_id", "t"]].assign(drift=1 - cos)
    ST = S.groupby("t").drift.agg(["median", lambda x: np.nanquantile(x, 0.99)]).reset_index()
    ST.columns = ["t", "median_drift", "p99_drift"]; ST.insert(0, "month", ST.t.map(lambda i: f"{i // 12:04d}-{i % 12 + 1:02d}")); ST = ST.drop(columns="t")
    ST.to_csv(emb_dir.parent / "stability.csv", index=False)
    G = D[["node_id", "t", "has_edge", "drop_sus_in", "drop_sus_out"]].merge(S, on=["node_id", "t"])
    def drift_rows(name, g, ycol):
        for gn, v in GROUPS:
            h = g if v is None else g[g.has_edge == v]
            if len(h): rows.append(dict(probe=name, group=gn, baseline_name="—", score=auc(h[ycol], h.drift), baseline=np.nan,
                                        metric="AUC of drift alone", n=len(h)))
    for d in ("in", "out"):
        drift_rows(f"drift at t → sustained drop after t, {d}", G[(G.t >= TEST) & G[f"drop_sus_{d}"].notna() & G.drift.notna()], f"drop_sus_{d}")
    if ATT is not None:
        g = (ATT[["node_id", "month", "y"]].assign(t=ATT.month.map(mi_of)).merge(G[["node_id", "t", "has_edge", "drift"]], on=["node_id", "t"])
             .dropna(subset=["drift"]))
        drift_rows("drift at t → model 6 exit", g, "y")
    PR = pd.DataFrame(rows)[["probe", "group", "metric", "score", "baseline", "baseline_name", "n"] + (["positive"] if "positive" in pd.DataFrame(rows) else [])]
    PR.to_csv(emb_dir.parent / "probes.csv", index=False)
    log(f"probes for {emb_dir} ({time.time() - t0:.0f}s):\n" + PR.to_string(index=False) +
        "\nembedding change between months (median / 99th percentile of 1 − cosine):\n" + ST.to_string(index=False))
