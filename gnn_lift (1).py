"""PKG embedding track · lift test: do the embeddings add anything to the models we already have?

For each task, two gradient-boosted models are fitted on the same rows and months, one without and one with the
embedding, and compared on the test months:
  attrition       model 6 exits. Base A: model 6's score alone. Base B: model 6's features (the feature table, as exported).
  new distress    in / out (stable base, sustained drop). Base B: the same features plus this month's flows and medians.
Each base is fitted again with the embedding's numbers added (one run per --emb). Reported per task and base:
  AUC, dollars reached at K calls a month (attrition: model 6's capped balance of the exits in the top K; distress: this
  month's flow of the positives in the top K), and the difference with its 95% interval from a paired bootstrap over
  customers (the same resampled customers for both models).

No model is retrained: it reads the data export and the embeddings folders written by gnn_m1.py / gnn_m2.py.

Leak guards (v2): the GNN learned its embeddings from the drop labels of 9 in 10 customers in the months before the
test period, so a booster fitted on those rows would learn to trust numbers that already encode the answer. By default
the boosters are fitted only on the customers the GNN held out (holdout() in gnn_common, 1 in 10), and only on months
whose label window ends before the test period (attrition 6 months, sustained drop 3). Test: every customer, test months.

Run:  python gnn_lift.py --emb ../metrics/gnn/m1_mt_s13/embeddings --emb ../metrics/gnn/<model 2 run>/embeddings
Output: the job log and lift.csv in --out (default ../metrics/gnn/lift).
"""
import argparse, pathlib, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=UserWarning)
from gnn_common import log, read, manifest, mi_of, auc, holdout, TEST_FIRST

ap = argparse.ArgumentParser()
ap.add_argument("--emb", action="append", required=True, help="embeddings folder (repeat for several)")
ap.add_argument("--data", default="../data/gnn_v2")
ap.add_argument("--out", default="../metrics/gnn/lift")
ap.add_argument("--tasks", default="attrition,distress_in,distress_out")
ap.add_argument("--k", type=int, default=1000, help="calls a month for the dollar measure")
ap.add_argument("--train_max", type=int, default=600_000, help="training rows (sampled, positives kept)")
ap.add_argument("--boot", type=int, default=200, help="bootstrap rounds over customers")
ap.add_argument("--rounds", type=int, default=600); ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--leaves", type=int, default=63); ap.add_argument("--min_leaf", type=int, default=200)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--fit_on", default="holdout", choices=["holdout", "all"],
                help="holdout: fit only on the customers the GNN held out of training (its labels never shaped their embeddings)")
ap.add_argument("--gap_attrition", type=int, default=6, help="months an attrition label looks ahead (model 6 exit window)")
ap.add_argument("--gap_distress", type=int, default=3, help="months a sustained-drop label looks ahead")
A = ap.parse_args()
rng = np.random.default_rng(A.seed)
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
TEST = mi_of(TEST_FIRST)

try:
    import lightgbm as lgb
    ENGINE = "LightGBM"
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    ENGINE = "sklearn HistGradientBoosting (lightgbm not installed)"


def fit_predict(Xtr, ytr, Xte):
    """Same settings for every model, so the only difference between a pair is the embedding."""
    if ENGINE == "LightGBM":
        m = lgb.LGBMClassifier(n_estimators=A.rounds, learning_rate=A.lr, num_leaves=A.leaves, min_child_samples=A.min_leaf,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=A.seed,
                               verbose=-1, n_jobs=-1)
    else:
        m = HistGradientBoostingClassifier(max_iter=A.rounds, learning_rate=A.lr, max_leaf_nodes=A.leaves,
                                           min_samples_leaf=A.min_leaf, l2_regularization=1.0, random_state=A.seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def dollars_at_k(t, y, s, w, k):
    """Share of the positives' dollars that sit in the top k scores of each month."""
    d = pd.DataFrame(dict(t=t, y=y, s=s, w=w))
    d["r"] = d.groupby("t").s.rank(ascending=False, method="first")
    pos = d[d.y == 1]
    tot = pos.w.sum()
    return float(pos.loc[pos.r <= k, "w"].sum() / tot) if tot > 0 else np.nan


def boot_diff(node, t, y, w, s0, s1, k):
    """Paired bootstrap over customers: AUC and dollars-at-k of model 1 minus model 0, with 95% intervals."""
    ids = np.unique(node); pos = {c: np.where(node == c)[0] for c in ids}
    da, dd = [], []
    for _ in range(A.boot):
        ix = np.concatenate([pos[c] for c in rng.choice(ids, len(ids), replace=True)])
        if len(np.unique(y[ix])) < 2: continue
        da.append(auc(y[ix], s1[ix]) - auc(y[ix], s0[ix]))
        dd.append(dollars_at_k(t[ix], y[ix], s1[ix], w[ix], k) - dollars_at_k(t[ix], y[ix], s0[ix], w[ix], k))
    q = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if len(v) else (np.nan, np.nan)
    return q(da), q(dd)


t0 = time.time()
MAN = manifest(A.data)
cust = read(A.data, "customers")
cust["t"] = cust.month.map(mi_of)
FEATS = [c for c in cust.columns if c.startswith("f_")]
FLOW = [c for c in ["flow_in_log", "flow_out_log", "flow_in_med3_log", "flow_out_med3_log", "int_in_log", "int_out_log",
                    "n_edges_in", "n_edges_out"] if c in cust.columns]
ATT_P = pathlib.Path(A.data) / "labels_attrition.parquet"
ATT = pd.read_parquet(ATT_P) if ATT_P.exists() else None
log(f"lift test · engine {ENGINE} · {len(cust):,} customer-months · {len(FEATS)} model 6 features · test from {TEST_FIRST}")

EMB = {}
for e in A.emb:
    p = pathlib.Path(e)
    E = read(p.parent, p.name)
    ec = [c for c in E.columns if c.startswith("e") and c[1:].isdigit()]
    EMB[p.parent.name] = E.rename(columns={c: f"emb_{c}" for c in ec})
    log(f"embedding {p.parent.name}: {len(E):,} rows × {len(ec)}")


def task_frame(task):
    """Rows, label, dollar weight, and the base column sets for one task."""
    if task == "attrition":
        if ATT is None: return None
        a = ATT.dropna(subset=["node_id", "y"]).copy(); a["node_id"] = a.node_id.astype("int64")
        if "period" in a and (a.period.astype(str) != "train").any():  # model 6's in-sample scores would look better than they are
            n0 = len(a); a = a[a.period.astype(str) != "train"]
            log(f"attrition: model 6's training-period rows left out ({n0 - len(a):,} of {n0:,}); periods kept: "
                f"{', '.join(sorted(a.period.astype(str).unique()))}")
        D = cust.merge(a[["node_id", "month", "y", "p"] + (["capped"] if "capped" in a else [])], on=["node_id", "month"])
        D["w"] = D.capped if "capped" in D else (np.expm1(D.f_bal) if "f_bal" in D else 1.0)
        D["logit_p"] = np.log(D.p.clip(1e-6, 1 - 1e-6) / (1 - D.p.clip(1e-6, 1 - 1e-6)))
        bases = {"model 6 score": ["logit_p"], "model 6 features": FEATS}
        return D.rename(columns={"y": "label"}), bases, "capped balance of exits" if "capped" in D else "balance of exits"
    d = task.split("_")[1]
    col = f"drop_new_{d}"
    if col not in cust: return None
    D = cust[cust[col].notna()].copy(); D["label"] = D[col].astype(int)
    D["w"] = np.expm1(D[f"flow_{d}_log"]).clip(lower=0) if f"flow_{d}_log" in D else 1.0
    return D, {"features + flows": FEATS + FLOW}, f"this month's {d}flow of positives"


rows = []
for task in [t.strip() for t in A.tasks.split(",") if t.strip()]:
    tf = task_frame(task)
    if tf is None:
        log(f"{task}: no labels in the export, skipped"); continue
    D, bases, wname = tf
    for ename, E in EMB.items():
        Q = D.merge(E, on=["node_id", "month"])
        ecols = [c for c in Q.columns if c.startswith("emb_")]
        gap = A.gap_attrition if task == "attrition" else A.gap_distress
        tr = ((Q.t + gap) < TEST).to_numpy(copy=True)                   # the label is known before the test months start
        if A.fit_on == "holdout": tr &= holdout(Q.node_id.values)       # customers the GNN never fitted
        te = (Q.t >= TEST).values; guarded = True
        if tr.sum() < 1000 or len(np.unique(Q.label[tr])) < 2:          # labels start late: fit on the first half of the months
            ts = np.sort(Q.t.unique()); cut = ts[len(ts) // 2]; tr, te = (Q.t < cut).values, (Q.t >= cut).values; guarded = False
            log(f"{task} · {ename}: too few guarded rows; FALLBACK to a split at the middle month WITHOUT the leak guards")
        it = np.where(tr)[0]
        if len(it) > A.train_max:                                       # keep every positive, sample the rest
            p_, n_ = it[Q.label.values[it] == 1], it[Q.label.values[it] == 0]
            it = np.concatenate([p_, rng.choice(n_, max(A.train_max - len(p_), 1), replace=False)])
        jt = np.where(te)[0]
        log(f"{task} · {ename}: fit on {len(it):,} rows ({int(Q.label.values[it].sum()):,} positives; "
            f"{'NO GUARDS' if not guarded else ('held-out customers' if A.fit_on == 'holdout' else 'all customers') + ', label ends before ' + TEST_FIRST}); "
            f"test on {len(jt):,} rows")
        y, node, tt, w = Q.label.values, Q.node_id.values, Q.t.values, np.nan_to_num(Q.w.values.astype(float))
        for bname, bcols in bases.items():
            X0 = Q[bcols].values.astype("float32"); X1 = Q[bcols + ecols].values.astype("float32")
            s0 = fit_predict(X0[it], y[it], X0[jt]); s1 = fit_predict(X1[it], y[it], X1[jt])
            a0, a1 = auc(y[jt], s0), auc(y[jt], s1)
            k = min(A.k, max(1, int(pd.Series(tt[jt]).value_counts().min() * 0.05)))   # small data: 5% of a month
            d0, d1 = dollars_at_k(tt[jt], y[jt], s0, w[jt], k), dollars_at_k(tt[jt], y[jt], s1, w[jt], k)
            (al, ah), (dl, dh) = boot_diff(node[jt], tt[jt], y[jt], w[jt], s0, s1, k)
            rows.append(dict(task=task, embedding=ename, base=bname, rows_train=len(it), rows_test=len(jt),
                             positive=float(y[jt].mean()), auc_base=a0, auc_with_emb=a1, auc_gain=a1 - a0, auc_gain_lo=al, auc_gain_hi=ah,
                             calls_per_month=k, dollars_base=d0, dollars_with_emb=d1, dollars_gain=d1 - d0,
                             dollars_gain_lo=dl, dollars_gain_hi=dh, dollars_of=wname))
            log(f"{task} · {ename} · {bname}: AUC {a0:.4f} → {a1:.4f} ({a1 - a0:+.4f}, 95% {al:+.4f} … {ah:+.4f}) · "
                f"dollars at {k} calls {d0:.1%} → {d1:.1%}")

R = pd.DataFrame(rows)
R.to_csv(OUT / "lift.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    show = R[["task", "embedding", "base", "auc_base", "auc_with_emb", "auc_gain", "auc_gain_lo", "auc_gain_hi",
              "calls_per_month", "dollars_base", "dollars_with_emb", "dollars_gain", "dollars_gain_lo", "dollars_gain_hi"]] if len(R) else R
    log("lift (gain = with embedding − without; an interval above zero = a real gain):\n" + show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
