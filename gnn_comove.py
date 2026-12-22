"""PKG embedding track · do clients in the same line of business move together, and does it help to know?

Saeed's question: two oil companies in different states never trade, but a fall in oil prices hits both. Our models never
saw "how is this client's sector doing right now". This script measures that on the existing export; nothing is trained on a GPU.

Move of a client in month t (inflow and outflow outside PNC, separately): dollars at t against the median of the three
months before (t − 3 … t − 1), as 2 (x − b) / (x + b): 0 = no change, −0.67 = halved, −2 = nothing came. Only clients with b of at least
10,000. The average move of clients of the same size in the same month is taken out, so an economy-wide move is not counted
as a sector move. Corporate sisters are never compared with each other.

 1  Same month      average correlation of two clients' moves: same sector (2, 3, 4 digits), against sectors shuffled among
                    clients of the same size; clients sharing counterparties; direct partners. Split into the lasting part
                    (a sector that always grows), the part that repeats after 12 months (season) and the rest (shocks).
 2  Next months     does the state of the OTHER clients in the sector today improve the forecast of a new drop (or a model 6
                    exit) beyond the client's own history? Boosted trees give each client a risk from its own history; the
                    state of the others is then added as a simple correction (logistic, strength chosen on left-out months,
                    because trees memorise single sector-months). A control uses the state of a wrong sector.
 3  Bad months      corporate families split in two random halves: when one half of a sector has a bad month, how is the
                    other half doing in that month and the next three?

Run:  python gnn_comove.py                 (about 30 to 60 minutes, CPU)
      python gnn_comove.py --figs_only
Output in --out: comove_*.csv, fig_*.png, comove_report.html. Sector-level numbers only: no client ids.
"""
import argparse, base64, datetime, html, io, json, pathlib, time, warnings
import numpy as np, pandas as pd, pyarrow.dataset as ds
warnings.filterwarnings("ignore")
from gnn_common import log, read, manifest, mi_of, ym_of, auc, TEST_FIRST
import gnn_rel as REL

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2"); ap.add_argument("--out", default="../metrics/gnn/comove")
ap.add_argument("--perm", type=int, default=60); ap.add_argument("--splits", type=int, default=20); ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--min_group", type=int, default=60, help="clients a sector needs in a month (part 3) and others it needs for its state (part 2: a third of this)")
ap.add_argument("--train_max", type=int, default=400_000); ap.add_argument("--rounds", type=int, default=400); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--no_full", action="store_true", help="skip the models on all 845 features"); ap.add_argument("--figs_only", action="store_true")
A = ap.parse_args(); OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
MIN_B, HALF = 10_000, -2 / 3
DIRS = [("in", "inflow"), ("out", "outflow")]; LEV = [("2-digit sector", 2), ("3-digit industry", 3), ("4-digit industry", 4)]
NAME3 = {"111": "Crops", "211": "Oil and gas", "213": "Mining support", "221": "Utilities", "236": "Building construction", "237": "Heavy construction", "238": "Specialty trades", "311": "Food manufacturing", "325": "Chemicals", "331": "Primary metals",
         "332": "Metal products", "333": "Machinery", "334": "Computers and electronics", "336": "Vehicles and parts", "423": "Wholesale, durable", "424": "Wholesale, non-durable", "441": "Vehicle dealers", "445": "Food stores", "456": "Health stores",
         "457": "Fuel stations", "458": "Clothing stores", "481": "Airlines", "484": "Trucking", "488": "Transport support", "511": "Publishing", "513": "Publishing", "518": "Data hosting", "522": "Banks and lenders", "523": "Securities", "524": "Insurance",
         "525": "Funds and trusts", "531": "Real estate", "532": "Rental and leasing", "541": "Professional services", "551": "Holding companies", "561": "Admin services", "562": "Waste", "611": "Education", "621": "Doctors and clinics", "622": "Hospitals",
         "623": "Nursing care", "624": "Social assistance", "711": "Performing arts and sports", "713": "Recreation", "721": "Hotels", "722": "Restaurants", "811": "Repair shops", "812": "Personal services", "813": "Associations", "921": "Government"}
try:
    import lightgbm as lgb; ENGINE = "LightGBM"
except ImportError: ENGINE = "sklearn"


# ═══════════════════════════════ data ═══════════════════════════════
def load():
    M = manifest(A.data); ms = M["months"]
    cols = ["node_id", "flow_in_log", "flow_in_med3_log", "y_in1_log", "flow_out_log", "flow_out_med3_log", "y_out1_log"]
    C = read(A.data, "customers", columns=cols + ["month"]); C["t"] = C["month"].map(mi_of); n = int(C["node_id"].max()) + 1
    fam = REL.families(A.data, n); n = len(fam)
    N = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet").drop_duplicates("node_id"); s = N["naics"].astype(str).str.extract(r"^(\d{2,6})")[0]
    code, names = {}, {}
    for nm, k in LEV:
        v = s.str[:2].map(lambda c: REL.MERGE.get(c, c) if isinstance(c, str) else None) if k == 2 else s.where(s.str.len() >= k).str[:k]
        f, u = pd.factorize(v); a = np.full(n, -1, dtype=np.int64); a[N["node_id"].values] = f; code[nm], names[nm] = a, np.array(u, dtype=object)
    G = {}
    for d, _ in DIRS:                                                    # row of month t − 1 gives the baseline and the dollars of t
        q = C[["node_id", "t", f"flow_{d}_med3_log", f"y_{d}1_log"]].dropna(); b, x = np.expm1(q[f"flow_{d}_med3_log"].values.astype(float)), np.expm1(q[f"y_{d}1_log"].values.astype(float)); k = b >= MIN_B
        g = pd.DataFrame({"node": q["node_id"].values[k].astype(np.int64), "t": q["t"].values[k] + 1, "b": b[k], "g": 2 * (x[k] - b[k]) / (x[k] + b[k])})
        g["band"] = g.groupby("t")["b"].transform(lambda v: pd.qcut(v.rank(method="first"), min(10, max(1, len(v) // 50)), labels=False)).astype(int); g["half"] = (g["g"] <= HALF).astype(float)
        for c in ("g", "half"): g["e" if c == "g" else "h"] = g[c] - g.groupby(["t", "band"])[c].transform("mean")
        G[d] = g.reset_index(drop=True)
    return M, ms, C, n, fam, code, names, G


# ═══════════════════════════════ 1 · same month ═══════════════════════════════
def lagcov(e, c, f, ti, T, lags):
    """Average product of the moves of two clients of one group and two families, `lag` months apart (groups weighted by clients)."""
    k = c >= 0; e, c, f, ti = e[k], c[k], f[k], ti[k]; ng = int(c.max()) + 1
    u, gf = np.unique(c * (int(f.max()) + 1) + f, return_inverse=True); own = (u // (int(f.max()) + 1)).astype(int)
    m = lambda i, w, r: np.bincount(i * T + ti, w, minlength=r * T).reshape(r, T)
    S, N, Sf, Nf = m(c, e, ng), m(c, None, ng).astype(float), m(gf, e, len(u)), m(gf, None, len(u)).astype(float); w, out = N.sum(1), {}
    for L in lags:
        a, b = slice(0, T - L), slice(L, T); num = (S[:, a] * S[:, b]).sum(1) - np.bincount(own, (Sf[:, a] * Sf[:, b]).sum(1), minlength=ng); den = (N[:, a] * N[:, b]).sum(1) - np.bincount(own, (Nf[:, a] * Nf[:, b]).sum(1), minlength=ng)
        ok = den > 0; out[L] = float((w[ok] * num[ok] / den[ok]).sum() / max(w[ok].sum(), 1))
    return out


def part1(M, n, fam, code, G, rng):
    R, NET = [], []
    for d, dn in DIRS:
        g = G[d]; T0 = g["t"].min(); ti = (g["t"] - T0).values.astype(int); T = ti.max() + 1; e, nd = g["e"].values, g["node"].values; v = float(np.var(e)); fm = fam[nd]
        mb = pd.Series(g["band"].values).groupby(nd).mean(); size = np.full(n, -1); size[mb.index.values] = np.round(mb.values).astype(int)
        for nm, _ in LEV:
            c = code[nm]; r = lagcov(e, c[nd], fm, ti, T, range(0, min(13, T))); far = [r[L] for L in range(6, 12) if L in r]; last = float(np.mean(far)) if far else 0.0; sea = r.get(12, np.nan) - last
            idx = np.where((size >= 0) & (c >= 0))[0]; o = np.lexsort((rng.random(len(idx)), size[idx])); null = []
            for _ in range(A.perm):
                p = c.copy(); o = np.lexsort((rng.random(len(idx)), size[idx])); srt = idx[np.lexsort((idx, size[idx]))]; p[srt] = c[idx[o]]; null.append(lagcov(e, p[nd], fm, ti, T, [0])[0])
            R.append(dict(direction=dn, who=f"same {nm}", clients=int((c[np.unique(nd)] >= 0).sum()), corr=r[0] / v, lasting=last / v, season=sea / v, shock=(r[0] - last - max(np.nan_to_num(sea), 0)) / v, next_month=(r.get(1, np.nan) - last) / v,
                          null_hi=np.quantile(null, .975) / v, null_mean=np.mean(null) / v, swing=np.sqrt(max(r[0] - last, 0)), sd_client=np.sqrt(v)))
        # pairs that are linked in the network of the month before
        look = pd.Series(e, index=pd.MultiIndex.from_arrays([g["t"].values, nd])); P = {"clients sharing counterparties": [], "direct partners": []}
        for t in sorted(g["t"].unique()):
            m = ym_of(t - 1); s = look.loc[t]
            try: q = REL.peers(A.data, m, REL.PEER_KEEP, fam)[["i", "j"]]
            except Exception as ex: log(f"peers {m}: skipped ({type(ex).__name__})"); q = pd.DataFrame({"i": [], "j": []})
            z = read(A.data, "edges_cc", columns=["node_id", "dst_node_id"], months=[m]); z = pd.DataFrame({"i": z["node_id"].values, "j": z["dst_node_id"].values}); z = z[(fam[z["i"].values] != fam[z["j"].values])]
            for k, x in [("clients sharing counterparties", q), ("direct partners", z)]:
                a, b = s.reindex(x["i"].values).values, s.reindex(x["j"].values).values; ok = np.isfinite(a) & np.isfinite(b)
                if ok.any(): P[k].append(pd.DataFrame({"f": fam[x["i"].values[ok].astype(int)], "p": a[ok] * b[ok], "i": x["i"].values[ok]}))
        for k, L in P.items():
            if not L: continue
            Q = pd.concat(L); x = Q.groupby("f")["p"].agg(["sum", "size"]); W = rng.poisson(1.0, (A.boot, len(x))).astype(np.float32); bt = (W @ x["sum"].values) / np.maximum(W @ x["size"].values, 1)
            R.append(dict(direction=dn, who=k, clients=int(Q["i"].nunique()), corr=x["sum"].sum() / x["size"].sum() / v, lo=np.quantile(bt, .025) / v, hi=np.quantile(bt, .975) / v))
        nat = g.groupby("t")["g"].mean(); NET.append((dn, nat.std()))
        log(f"1 · {dn}: {len(g):,} client-months, {g['node'].nunique():,} clients, {ym_of(T0)} … {ym_of(g['t'].max())}; {(time.time() - t0) / 60:.1f} min")
    return pd.DataFrame(R)


# ═══════════════════════════════ 3 · bad months ═══════════════════════════════
def part3(fam, code, names, G, rng):
    R, TOP = [], []
    uf, fi = np.unique(fam, return_inverse=True)
    for d, dn in DIRS:
        g = G[d]; T0 = g["t"].min(); ti = (g["t"] - T0).values.astype(int); T = ti.max() + 1; nd = g["node"].values
        for nm, _ in LEV:
            c = code[nm][nd]; k = c >= 0; ng = int(c.max()) + 1; key = c[k] * T + ti[k]; acc = []
            for _ in range(A.splits):
                h = rng.integers(0, 2, len(uf))[fi][nd][k]; mat = lambda w, s: np.bincount(key[h == s], None if w is None else w[k][h == s], minlength=ng * T).reshape(ng, T)
                nA, nB = mat(None, 0), mat(None, 1); ok = (nA >= A.min_group / 2) & (nB >= A.min_group / 2); q = lambda w, s, N: np.where(N > 0, mat(w, s) / np.maximum(N, 1), np.nan)
                eA, eB, hB = q(g["e"].values, 0, nA), q(g["e"].values, 1, nB), q(g["h"].values, 1, nB); eA[~ok] = np.nan; eB[~ok] = np.nan; hB[~ok] = np.nan
                eA, eB, hB = [x - np.nanmean(np.where(ok.sum(1, keepdims=True) >= 6, x, np.nan), axis=1, keepdims=True) for x in (eA, eB, hB)]          # against the sector's own usual month
                if np.isfinite(eA).sum() < 40: continue
                bad = eA <= np.nanquantile(eA, .10); gi, tt = np.where(bad); r = {"A0": np.nanmean(eA[gi, tt])}
                for L in range(-1, 4):
                    z = (tt + L >= 0) & (tt + L < T); r[f"B{L}"] = np.nanmean(eB[gi[z], tt[z] + L]) if z.any() else np.nan; r[f"H{L}"] = np.nanmean(hB[gi[z], tt[z] + L]) if z.any() else np.nan
                f = np.isfinite(eA) & np.isfinite(eB); r["slope"] = np.cov(eA[f], eB[f])[0, 1] / np.var(eA[f]); acc.append(r)
            if acc: a = pd.DataFrame(acc); R.append(dict(direction=dn, who=nm, bad_months=int(bad.sum()), usual_halved=float(g["half"].mean()), **a.mean().to_dict(), **{f"{x}_sd": a[x].std() for x in ("B0", "B1", "B2", "B3")}))
        # the largest falls in the data, three-digit industries (all clients)
        nm = "3-digit industry"; q = pd.DataFrame({"c": code[nm][nd], "t": g["t"].values, "f": fam[nd], "e": g["e"].values, "h": g["h"].values}); q = q[q["c"] >= 0]
        z = q.groupby(["c", "t", "f"]).agg(s=("e", "sum"), h=("h", "sum"), n=("e", "size")).reset_index(); y = z.groupby(["c", "t"]).agg(s=("s", "sum"), h=("h", "sum"), n=("n", "sum"), fams=("f", "size")).reset_index(); y["m"], y["halved"] = y["s"] / y["n"], y["h"] / y["n"]
        z = z.merge(y[["c", "t", "m"]], on=["c", "t"]); z["r2"] = (z["s"] - z["m"] * z["n"]) ** 2; y = y.merge(z.groupby(["c", "t"])["r2"].sum().reset_index(), on=["c", "t"]); y["z"] = y["m"] / (np.sqrt(y["r2"]) / y["n"]); y = y[(y["fams"] >= A.min_group)]
        y["usual"] = y.groupby("c")["m"].transform("mean"); y["below"] = y["m"] - y["usual"]; y["zb"] = y["below"] / (np.sqrt(y["r2"]) / y["n"])
        w = y.nsmallest(8, "zb"); TOP += [dict(direction=dn, month=ym_of(r.t), industry=f"{names[nm][int(r.c)]} {NAME3.get(names[nm][int(r.c)], '')}".strip(), clients=int(r.n), move=r.below, halved=r.halved, z=r.zb) for r in w.itertuples()]
    log(f"3 · done; {(time.time() - t0) / 60:.1f} min"); return pd.DataFrame(R), pd.DataFrame(TOP)


# ═══════════════════════════════ 2 · next months ═══════════════════════════════
def state_of(g, c, fam, need):
    """State of the other clients of the group (own family left out) in month t: average move and share halved, net of the month,
    against the group's own past, and their 3-month average. All known at the end of t."""
    q = pd.DataFrame({"node": g["node"].values, "t": g["t"].values, "c": c[g["node"].values], "f": fam[g["node"].values], "e": g["e"].values, "h": g["h"].values}); q = q[q["c"] >= 0]
    a = q.groupby(["c", "t"]).agg(se=("e", "sum"), sh=("h", "sum"), n=("e", "size")).reset_index(); fa = q.groupby(["c", "f", "t"]).agg(fe=("e", "sum"), fh=("h", "sum"), fn=("e", "size")).reset_index()
    a = a.sort_values(["c", "t"]); a["me"], a["mh"] = a["se"] / a["n"], a["sh"] / a["n"]
    for v in ("me", "mh"): a[f"past_{v}"] = a.groupby("c")[v].transform(lambda s: s.shift(1).expanding(3).mean())
    return a, fa, need


def attach(D, st, c, fam, pre):
    a, fa, need = st; q = pd.DataFrame({"c": c[D["node_id"].values], "f": fam[D["node_id"].values], "t": D["t"].values}); r = q.merge(a, on=["c", "t"], how="left").merge(fa, on=["c", "f", "t"], how="left")
    n = r["n"] - r["fn"].fillna(0); ok = (n >= need).values & (q["c"].values >= 0); O = pd.DataFrame(index=D.index)
    e, h = (r["se"] - r["fe"].fillna(0)) / n.where(n > 0), (r["sh"] - r["fh"].fillna(0)) / n.where(n > 0)
    O[f"{pre}_move"], O[f"{pre}_halved"] = np.where(ok, e, np.nan), np.where(ok, h, np.nan); O[f"{pre}_move_vs_past"], O[f"{pre}_halved_vs_past"] = np.where(ok, e - r["past_me"], np.nan), np.where(ok, h - r["past_mh"], np.nan)
    for L in (1, 2):                                                     # the two months before (group average, own family out where it was there)
        r2 = q.assign(t=q["t"] - L).merge(a, on=["c", "t"], how="left").merge(fa, on=["c", "f", "t"], how="left"); n2 = r2["n"] - r2["fn"].fillna(0); O[f"{pre}_move_lag{L}"] = np.where(ok & (n2 >= need), (r2["se"] - r2["fe"].fillna(0)) / n2.where(n2 > 0), np.nan)
    return O.astype("float32")


def fit(Xa, ya, Xb):
    if ENGINE == "LightGBM":
        m = lgb.LGBMClassifier(n_estimators=A.rounds, learning_rate=.03, num_leaves=31, min_child_samples=200, subsample=.8, subsample_freq=1, colsample_bytree=.5, reg_lambda=1.0, random_state=A.seed, verbose=-1, n_jobs=-1)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier; m = HistGradientBoostingClassifier(max_iter=A.rounds, learning_rate=.03, max_leaf_nodes=31, min_samples_leaf=200, random_state=A.seed)
    m.fit(Xa, ya); return m.predict_proba(Xb)[:, 1], m


def correct(oa, Za, ya, ma, ob, Zb):
    """Risk from own history (log-odds oa, ob) plus a linear correction from the state columns; its strength is chosen by
    leaving months out, so a pattern seen in single months only is shrunk to nothing. Returns the corrected log-odds and the strength."""
    mu, sd = np.nanmean(Za, 0), np.nanstd(Za, 0); sd[~(sd > 0)] = 1; f = lambda Z: np.nan_to_num((Z - mu) / sd).clip(-5, 5); Xa, Xb = np.c_[np.ones(len(oa)), oa, f(Za)], np.c_[np.ones(len(ob)), ob, f(Zb)]
    def newton(X, y, lam):
        w = np.zeros(X.shape[1]); w[1] = 1.0; pen = np.full(X.shape[1], lam, dtype=float); pen[:2] = 1e-6
        for _ in range(12):
            q = 1 / (1 + np.exp(-(X @ w).clip(-30, 30))); st = np.linalg.solve((X * (q * (1 - q))[:, None]).T @ X + np.diag(pen), X.T @ (y - q) - pen * w); w += st
            if np.abs(st).max() < 1e-6: break
        return w
    u = np.unique(ma); folds = np.array_split(u, min(5, len(u))) if len(u) > 1 else []; best, lam = np.inf, 1e7
    for L in (1e1, 1e2, 1e3, 1e4, 1e5, 1e7):
        ls = 0.0
        for h in folds: te = np.isin(ma, h); z = (Xa[te] @ newton(Xa[~te], ya[~te], L)).clip(-30, 30); ls += np.sum(np.logaddexp(0, z) - ya[te] * z)
        if ls < best - 1e-9: best, lam = ls, L
    return Xb @ newton(Xa, ya, lam), lam


def gain_ci(y, p0, p1, f, rng):
    uf, fi = np.unique(f, return_inverse=True); from sklearn.metrics import roc_auc_score as ra; r = []
    for _ in range(A.boot):
        w = rng.poisson(1.0, len(uf))[fi].astype(float)
        if (w * y).sum() > 0 and (w * (1 - y)).sum() > 0: r.append(ra(y, p1, sample_weight=w) - ra(y, p0, sample_weight=w))
    return np.percentile(r, [2.5, 97.5])


def part2(M, ms, C, n, fam, code, G, rng):
    TEST = mi_of(TEST_FIRST); R, OE = [], []; feats_all = [] if A.no_full else [f for f in M["roles"]["customers"]["feature"]]
    lab = ["drop_new_in", "drop_new_out"]; own = ["flow_in_log", "flow_in_med3_log", "flow_out_log", "flow_out_med3_log", "n_edges_in", "n_edges_out", "int_in_log", "int_out_log"]
    have = ds.dataset(str(pathlib.Path(A.data) / "customers"), format="parquet", partitioning="hive").schema.names; own, feats_all = [c for c in own if c in have], [c for c in feats_all if c in have and c not in own]; parts = []
    ATT = None; fa = pathlib.Path(A.data) / "labels_attrition.parquet"
    if fa.exists():
        ATT = pd.read_parquet(fa); ATT["month"] = ATT["month"].astype(str)
        if "node_id" not in ATT: ATT = ATT.merge(read(A.data, "index_customers", columns=["node_id", "pwr"]), on="pwr")
        ATT = ATT.drop_duplicates(["node_id", "month"])[["node_id", "month", "y", "p"]].rename(columns={"y": "exit", "p": "m6"})
    for m in ms:                                                         # only rows that carry a label, to keep memory low
        q = read(A.data, "customers", columns=["node_id", "month"] + lab + own + feats_all, months=[m])
        if ATT is not None: q = q.merge(ATT[ATT["month"] == m].drop(columns="month"), on="node_id", how="left")
        else: q["exit"] = np.nan; q["m6"] = np.nan
        q = q[q[lab + ["exit"]].notna().any(axis=1)]; q[own + feats_all] = q[own + feats_all].astype("float32"); parts.append(q)
    D = pd.concat(parts, ignore_index=True); D["t"] = D["month"].map(mi_of); del parts
    for d, _ in DIRS:                                                    # own moves of this month and the two before
        s = G[d][["node", "t", "g"]].rename(columns={"node": "node_id"})
        for L in (0, 1, 2): D = D.merge(s.assign(t=s["t"] + L).rename(columns={"g": f"own_{d}_{L}"}), on=["node_id", "t"], how="left")
    D["month_of_year"] = D["t"] % 12
    for nm, k in LEV[:2]: D[f"naics{k}"] = code[nm][D["node_id"].values]
    BASE = own + [f"own_{d}_{L}" for d, _ in DIRS for L in (0, 1, 2)] + ["month_of_year", "naics2", "naics3"]
    act = np.where(code[LEV[0][0]] >= 0)[0]; sh = rng.permutation(len(act)); need = max(5, A.min_group // 3); S, W = [], []
    for nm, k in LEV:
        fake = np.full(n, -1); fake[act] = code[nm][act[sh]]             # the same wrong client's sector at every level
        for d, _ in DIRS: S.append(attach(D, state_of(G[d], code[nm], fam, need), code[nm], fam, f"s{k}_{d}")); W.append(attach(D, state_of(G[d], code[nm], fam, need), fake, fam, f"s{k}_{d}"))
    S, W = pd.concat(S, axis=1), pd.concat(W, axis=1); P = []
    try:                                                                 # state of the 20 closest clients by shared counterparties
        for m in ms:
            t = mi_of(m); q = REL.peers(A.data, m, REL.PEER_KEEP, fam); r = pd.DataFrame({"node_id": np.unique(q["i"].values)}); r["t"] = t
            for d, _ in DIRS:
                s = G[d][G[d]["t"] == t].set_index("node"); e, h = s["e"].reindex(q["j"].values).values, s["h"].reindex(q["j"].values).values; x = pd.DataFrame({"node_id": q["i"].values, f"peer_{d}_move": e, f"peer_{d}_halved": h}).groupby("node_id").mean(); r = r.merge(x.reset_index(), on="node_id", how="left")
            P.append(r)
        P = D[["node_id", "t"]].merge(pd.concat(P), on=["node_id", "t"], how="left").drop(columns=["node_id", "t"]).astype("float32"); P.index = D.index
    except Exception as ex: log(f"peers' state skipped ({type(ex).__name__}: {ex})"); P = pd.DataFrame(index=D.index)
    c3 = code[LEV[1][0]][D["node_id"].values]; clu = np.where(c3 >= 0, c3, 10_000 + fam[D["node_id"].values])                    # clients of an industry share its state: resample whole industries
    log(f"2 · {len(D):,} labelled client-months; {ENGINE}; {(time.time() - t0) / 60:.1f} min")
    tasks = [("new drop in", "drop_new_in", 3), ("new drop out", "drop_new_out", 3)] + ([("attrition (model 6 exit)", "exit", 6)] if ATT is not None else [])
    for tn, col, gap in tasks:
        ok = D[col].notna().values; y = D[col].fillna(0).values.astype(int); tr, te = ok & (D["t"].values + gap < TEST), ok & (D["t"].values >= TEST); note = ""
        if tr.sum() < 1000 or y[tr].sum() < 50:
            ts = np.sort(D["t"].values[ok]); u = np.unique(ts); cut = u[len(u) // 2] if len(u) else 0; tr, te, note = ok & (D["t"].values + gap < cut + gap), ok & (D["t"].values >= cut), " (split at the middle month: labels start late)"
        if tr.sum() < 500 or y[te].sum() < 20 or y[tr].sum() < 20: log(f"2 · {tn}: too few labels, skipped"); continue
        it = np.where(tr)[0]; it = np.sort(rng.choice(it, A.train_max, replace=False)) if len(it) > A.train_max else it; ie = np.where(te)[0]; extra = ["m6"] if col == "exit" else []
        for bn, bc in [("own recent history", BASE + extra)] + ([("all features", BASE + extra + feats_all)] if feats_all else []):
            Xa, Xb = D[bc].iloc[it], D[bc].iloc[ie]; p0, _ = fit(Xa, y[it], Xb); a0 = auc(y[ie], p0); lo_ = lambda q: np.log(q.clip(1e-6, 1 - 1e-6) / (1 - q.clip(1e-6, 1 - 1e-6)))
            fo = fam[D["node_id"].values[it]] * 2654435761 % 2**32 // 7 % 3; pa = np.zeros(len(it))                     # training risks from models that never saw the client's family
            for h in range(3): pa[fo == h] = fit(Xa[fo != h], y[it][fo != h], Xa[fo == h])[0]
            for sn, Z in [("+ state of the sector", S), ("+ state of a wrong sector (control)", W), ("+ state of clients sharing counterparties", P)]:
                if Z.shape[1] == 0: continue
                use = [c for c in Z.columns if c.startswith("peer_") or c.endswith(("_move", "_halved_vs_past", "_move_lag1", "_move_lag2"))]; za, zb = Z[use].values[it].astype(float), Z[use].values[ie].astype(float)
                p1, lam = correct(lo_(pa), za, y[it].astype(float), D["t"].values[it], lo_(p0), zb); lo, hi = gain_ci(y[ie], p0, p1, clu[ie], rng)
                R.append(dict(task=tn, base=bn, added=sn, shrink=lam, rows=len(ie), positives=int(y[ie].sum()), auc_base=a0, auc=auc(y[ie], p1), gain=auc(y[ie], p1) - a0, lo=lo, hi=hi)); log(f"2 · {tn}{note} · {bn} {sn}: AUC {a0:.4f} → {R[-1]['auc']:.4f} ({lo:+.4f} … {hi:+.4f})")
            if bn == "own recent history" and col != "exit":             # risk left over after the client's own history, by how the sector is doing
                d = col.split("_")[-1]; s = S[f"s4_{d}_halved_vs_past"].fillna(S[f"s3_{d}_halved_vs_past"]).fillna(S[f"s2_{d}_halved_vs_past"]).iloc[ie].values; k = np.isfinite(s); qn = pd.qcut(pd.Series(s[k]).rank(method="first"), 10, labels=False).values; yy, pp, ff = y[ie][k], p0[k], clu[ie][k]; tot = yy.sum() / pp.sum()
                for b in range(10):
                    z = qn == b; uf, fi = np.unique(ff[z], return_inverse=True); Y, Q = np.bincount(fi, yy[z]), np.bincount(fi, pp[z]); w = rng.poisson(1.0, (A.boot, len(uf))); bt = (w @ Y) / np.maximum(w @ Q, 1e-9) / tot
                    OE.append(dict(task=tn, decile=b + 1, clients=int(z.sum()), state=s[k][z].mean(), actual=yy[z].mean(), expected=pp[z].mean() * tot, ratio=yy[z].sum() / pp[z].sum() / tot, lo=np.quantile(bt, .025), hi=np.quantile(bt, .975)))
    return pd.DataFrame(R), pd.DataFrame(OE)


# ═══════════════════════════════ output ═══════════════════════════════
def show():
    rd = lambda x: pd.read_csv(OUT / f"comove_{x}.csv") if (OUT / f"comove_{x}.csv").stat().st_size > 5 else pd.DataFrame(); S, B, TOP, P, OE = [rd(x) for x in ("same_month", "bad_months", "largest", "next_months", "risk")]
    pc = lambda v: "—" if pd.isna(v) else f"{v:.1%}"; p2 = lambda v: "—" if pd.isna(v) else f"{100 * v:.2f}"
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        t = S.copy(); t["swing"] = t["swing"].map(pc)
        for c in ("corr", "null_hi", "lo", "hi", "lasting", "season", "shock", "next_month"): t[c] = t[c].map(p2)
        log("1 · same month: correlation of two clients' moves × 100 (null_hi: 97.5% of shuffled sectors; lo, hi: 95% interval for linked pairs; swing: typical sector move in a month, in % of normal flow):\n" + t[["direction", "who", "clients", "corr", "null_hi", "lo", "hi", "lasting", "season", "shock", "next_month", "swing"]].fillna("—").to_string(index=False))
        if len(P): t = P.copy(); log("2 · next months: does the state of others help beyond the client's own history? (AUC on the test months, 95% interval by industry; shrink 1e7 = the correction was switched off)\n" + t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if len(OE): t = OE.copy(); [t.__setitem__(c, t[c].map(pc)) for c in ("state", "actual", "expected")]; log("2b · drop risk by how the client's sector is doing (decile 10 = most sector clients halved, against the sector's past); ratio = actual ÷ expected from own history:\n" + t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        t = B[["direction", "who", "bad_months", "A0", "B-1", "B0", "B1", "B2", "B3", "usual_halved", "H0", "H1", "H2", "H3", "slope"]].copy(); [t.__setitem__(c, t[c].map(pc)) for c in t.columns if c[0] in "ABHu"]
        log("3 · worst 10% of sector-months, chosen on one half of the families (A0) and measured on the other half (B: move in the same month and 1 to 3 months later; H: extra share of clients halved):\n" + t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        t = TOP.copy(); t["move"], t["halved"] = t["move"].map(pc), t["halved"].map(pc); log("largest falls in the data, three-digit industries, against the industry's usual month (move and extra share halved):\n" + t.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    V = []
    s = S[S["who"].str.startswith("same")]; yes = s[(s["corr"] > s["null_hi"]) & (s["corr"] >= 5e-4)]; b = s.loc[s["corr"].idxmax()]
    V.append(f"Same month: {'yes' if len(yes) else 'no'}; {len(yes)} of {len(s)} sector groupings beat shuffled sectors with a correlation of at least 0.05 in 100. Strongest: {b['direction']}, {b['who']}, correlation {100 * b['corr']:.2f} in 100; a sector moves {b['swing']:.1%} in a typical month, a single client {b['sd_client']:.0%}.")
    if len(P):
        q = P[P["added"] == "+ state of the sector"].merge(P[P["added"].str.contains("control")][["task", "base", "gain"]].rename(columns={"gain": "ctl"}), on=["task", "base"]); k = q[(q["lo"] > 0) & (q["gain"] >= .002) & (q["gain"] > q["ctl"])]
        V.append("Next months: " + ("the sector's state helps for " + "; ".join(f"{r.task} on {r.base} ({r.gain:+.4f})" for r in k.itertuples()) if len(k) else f"no useful gain (largest {q['gain'].max():+.4f}; needed at least +0.002, interval above zero, better than the control)") + ".")
    b = B.loc[B["B0"].idxmin()]; V.append(f"Bad months: strongest for {b['direction']}, {b['who']}: when one half of a sector falls {-b['A0']:.0%}, the other half falls {-b['B0']:.0%} in the same month and {-b['B1']:.0%} the month after.")
    log("in short:\n  " + "\n  ".join(V)); report(S, B, TOP, P, OE, V)


def report(S, B, TOP, P, OE, V):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C1, C2, MUTE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"; FIG = []
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "axes.axisbelow": True})
    def save(f, k, t, c): b = io.BytesIO(); f.savefig(b, format="png"); plt.close(f); (OUT / f"fig_{k}.png").write_bytes(b.getvalue()); FIG.append((t, c, base64.b64encode(b.getvalue()).decode()))
    who = list(S[S["direction"] == "inflow"]["who"]); y = np.arange(len(who))[::-1]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True, sharex=True)
    for a, (_, dn) in zip(ax, DIRS):
        q = S[S["direction"] == dn].set_index("who").reindex(who); a.axvline(0, color=AXIS, lw=1); a.barh(y, 100 * q["corr"], height=.5, color=[C1 if w.startswith("same") else C2 for w in who]); a.scatter(100 * q["null_hi"], y, marker="|", s=220, color=INK, lw=1.6, zorder=4)
        for yi, v in zip(y, 100 * q["corr"]): a.annotate(f"{v:.2f}", (max(v, 0), yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        a.set_title(dn, loc="left", fontsize=10, color=INK); a.grid(axis="x", color=GRID, lw=.6); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.set_xlabel("correlation × 100"); a.margins(x=.14)
    ax[0].set_yticks(y); ax[0].set_yticklabels(who, color=INK); save(fig, "same_month", "Do two clients move together in the same month?", "Average correlation of two clients' monthly moves, from different corporate families, after taking out the move of all clients of that size. Black tick: 97.5% of shuffled sectors. Blue: same sector; orange: linked in the network the month before.")
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3), sharey=True); L = [-1, 0, 1, 2, 3]
    for a, (_, dn) in zip(ax, DIRS):
        a.axhline(0, color=AXIS, lw=1); q = B[B["direction"] == dn]
        for (_, r), c in zip(q.iterrows(), [MUTE, C1, C2]): a.plot(L, [100 * r[f"B{i}"] for i in L], color=c, lw=2, marker="o", ms=6, mec="white", label=r["who"])
        a.set_title(dn, loc="left", fontsize=10, color=INK); a.set_xticks(L); a.set_xticklabels(["month\nbefore", "bad\nmonth", "+1", "+2", "+3"]); a.grid(axis="y", color=GRID, lw=.6)
    ax[0].set_ylabel("move of the other half, % of normal flow"); ax[0].legend(fontsize=8.5, loc="lower right"); save(fig, "bad_months", "When half of a sector has a bad month, how does the other half do?", "Worst 10% of sector-months, chosen on one random half of the corporate families and measured on the other half, against the sector's usual month; average of repeated splits.")
    if len(OE):
        fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
        for a, tn in zip(ax, OE["task"].unique()):
            q = OE[OE["task"] == tn]; a.axhline(1, color=AXIS, lw=1); a.vlines(q["decile"], q["lo"], q["hi"], color=C1, lw=5, alpha=.28); a.scatter(q["decile"], q["ratio"], s=46, color=C1, edgecolor="white", zorder=3); a.set_title(tn, loc="left", fontsize=10, color=INK); a.set_xticks(range(1, 11)); a.grid(axis="y", color=GRID, lw=.6); a.set_xlabel("how the sector is doing (10 = worst)")
        ax[0].set_ylabel("actual ÷ expected drops"); save(fig, "risk", "Is a client riskier when its sector is doing badly?", "Drops in the test months against what the client's own history predicts; 1 = as expected. Bands: 95%, resampling whole industries, because the clients of an industry share its state.")
    ul = lambda v: "<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in v) + "</ul>"; figs = "".join(f"<figure><figcaption class='t'>Figure {i} · {html.escape(t)}</figcaption><img alt='{html.escape(t)}' src='data:image/png;base64,{x}'><figcaption>{html.escape(c)}</figcaption></figure>" for i, (t, c, x) in enumerate(FIG, 1))
    cav = ["Twenty months: only the shocks that happened in them can show, and a season is seen at most twice.", "A move shared by all clients of a size is taken out: an economy-wide fall is not counted as a sector effect.", "Moving together is not contagion: a shared cause is enough.", "NAICS does not mark AI companies; that group needs its own list."]
    css = "body{font-family:Segoe UI,Arial,sans-serif;color:#191919;max-width:960px;margin:32px auto;padding:0 20px;line-height:1.5}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}.s{color:#666;font-size:13px}figure{margin:22px 0 30px}img{max-width:100%}figcaption{color:#666;font-size:12.5px}figcaption.t{color:#191919;font-weight:600;font-size:14px;margin-bottom:6px}"
    (OUT / "comove_report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>PKG · Moving together</title><style>{css}</style></head><body><h1>Do clients in the same business move together?</h1><div class='s'>PKG embedding track · generated {datetime.date.today()} · Internal: sector-level numbers only</div><h2>Summary</h2>{ul(V)}<h2>Figures</h2>{figs}<h2>Limits</h2>{ul(cav)}</body></html>", encoding="utf-8")
    log(f"report: {(OUT / 'comove_report.html').resolve()}")


if not A.figs_only:
    rng = np.random.default_rng(A.seed); M, ms, C, n, fam, code, names, G = load(); log(f"moving together · {ms[0]} … {ms[-1]} · {len(C):,} client-months read")
    part1(M, n, fam, code, G, rng).to_csv(OUT / "comove_same_month.csv", index=False)
    b, top = part3(fam, code, names, G, rng); b.to_csv(OUT / "comove_bad_months.csv", index=False); top.to_csv(OUT / "comove_largest.csv", index=False)
    p, oe = part2(M, ms, C, n, fam, code, G, rng); p.to_csv(OUT / "comove_next_months.csv", index=False); oe.to_csv(OUT / "comove_risk.csv", index=False)
show(); log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
