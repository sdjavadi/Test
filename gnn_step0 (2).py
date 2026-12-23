"""PKG embedding track · item 37, step 0: is a partner profile worth anything for a business task, beyond the NAICS code?

Tasks (none of them is a training target of Models 1 and 2), all looking 6 months ahead from one test month:
  product   first use of a TM product, one model per product; only customers that use some other TM product now
  PD up     the probability of default is higher six months later (also: at least doubled); rated customers not in default.
            PD 0 = not rated. Months in which most rated customers move at once (the scale changed, as in 2025-09) are left out of every change
  NAICS     two-digit sector of the fifth of families whose sector is hidden

Inputs, added one at a time to the same boosted trees on the same rows:
  own           customer features, own NAICS, TM products in use, own PD
  + embedding   the Model 2 embedding
  + profile     partner profile: first and second order shares by kind of partner (as gnn_profiles.py)
  + both
  + control     the profile of ANOTHER customer of the same three-digit industry and size: what NAICS alone would give
  + alike       what the 50 customers with the most alike profile (both orders) did (use and recent start of the product; PD moves)
  + alike, control   the same for the other customer's 50

Known at the end of month t: network and flows of t; TM products and PD of t − 1 (they arrive a month late).
Training origins end 6 months before the test month, so no training label reaches past it.

Gate (test-suite doc, item 37): "+ profile" beats "own" for the products or for PD up, 95% interval above zero, corporate
families resampled. Also asked here: better than the control, and at least +0.002 AUC, or it is of no practical use.

Run:  python gnn_step0.py            (needs ../data/gnn_v2/step0 from pkg_gnn_step0_labels.ipynb)
      python gnn_step0.py --figs_only
      python gnn_step0.py --sector_check   (a few minutes: which own features give the sector away, and sector guessing without them)
Output in --out: step0_*.csv, fig_*.png, step0_report.html. No customer ids.
"""
import argparse, base64, datetime, html, io, json, pathlib, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from gnn_common import log, read, manifest, mi_of, ym_of
import gnn_rel as REL
try:
    import torch; DEV = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError: torch = None; DEV = "numpy"
try:
    import lightgbm as lgb; ENGINE = "LightGBM"
except ImportError: ENGINE = "sklearn"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2"); ap.add_argument("--out", default="../metrics/gnn/step0"); ap.add_argument("--emb", default="../metrics/gnn/m2_b1/embeddings")
ap.add_argument("--horizon", type=int, default=6); ap.add_argument("--n_train", type=int, default=4, help="training origins, two months apart")
ap.add_argument("--products", type=int, default=12); ap.add_argument("--skip", default="DDA,BRANCH SERVICES DDA,EARNINGS CREDIT USED,OTHER TM FEE BASED,CASH MANAGEMENT ACCOUNT FEES,ADJ FOR WAIVED BDF,STANDBY NOT TM", help="account and billing lines, not products a customer is sold"); ap.add_argument("--min_test", type=int, default=100, help="first uses a product needs in the test window")
ap.add_argument("--k", type=int, default=50); ap.add_argument("--keep", type=int, default=150, help="own features kept per task (chosen on training rows)")
ap.add_argument("--neg", type=int, default=150_000, help="most training rows without the event"); ap.add_argument("--rounds", type=int, default=300); ap.add_argument("--fits", type=int, default=2, help="models averaged per input set")
ap.add_argument("--boot", type=int, default=300); ap.add_argument("--seed", type=int, default=13); ap.add_argument("--figs_only", action="store_true"); ap.add_argument("--sector_check", action="store_true")
A = ap.parse_args(); OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); S0 = pathlib.Path(A.data) / "step0"; H = A.horizon
SETS = ["+ embedding", "+ profile", "+ both", "+ control", "+ alike", "+ alike, control"]
MINS = lambda: f"{(time.time() - t0) / 60:.1f} min"


def profiles_module():
    """The building blocks of gnn_profiles.py (class Net, rownorm, ready), without running it."""
    src = (pathlib.Path(__file__).parent / "gnn_profiles.py").read_text(encoding="utf-8"); cut = src.find("# ═══════════════════════════════ the run"); assert cut > 0, "gnn_profiles.py: marker not found"
    old, sys.argv = sys.argv, ["gnn_profiles.py", "--data", A.data, "--out", str(OUT)]; ns = {"__name__": "gnn_profiles_parts"}
    try: exec(compile(src[:cut], "gnn_profiles.py", "exec"), ns)
    finally: sys.argv = old
    return ns


# ═══════════════════════════════ inputs ═══════════════════════════════
class Inputs:
    def __init__(self):
        self.M = manifest(A.data); ms = self.M["months"]; self.last = mi_of(ms[-1]); self.test = self.last - H
        self.train = [t for t in (self.test - H - 2 * i for i in range(A.n_train)) if ym_of(t) in ms][::-1]; assert self.train, "no training month"
        ix = read(A.data, "index_customers", columns=["node_id"]); self.n = int(ix["node_id"].max()) + 1; self.fam = REL.families(A.data, self.n); self.n = len(self.fam)
        self.lab = REL.sectors(A.data, self.n); self.hid = REL.hidden_nodes(self.fam); self.PR = profiles_module()
        N = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet").drop_duplicates("node_id"); s = N["naics"].astype(str).str.extract(r"^(\d{2,6})")[0]
        self.n3 = np.full(self.n, -1); f = pd.factorize(s.where(s.str.len() >= 3).str[:3])[0]; self.n3[N["node_id"].values] = f
        fu = pd.read_parquet(S0 / "first_use.parquet"); self.names = pd.read_csv(S0 / "products.csv").set_index("prod")["name"].astype(str).to_dict(); self.np = max(self.names) + 1
        self.first = np.full((self.n, self.np), 10**6, dtype=np.int32); self.first[fu["node_id"].values, fu["prod"].values] = fu["first_mi"].values
        # months in which far more customers than usual "start" a product: a renamed or split product, not a choice
        ms_ = np.arange(mi_of(ms[0]), self.last + 1); g = np.stack([(self.first == m).sum(0) for m in ms_]); med = np.median(g, 0); self.spike = {(p, m) for i, m in enumerate(ms_) for p in range(self.np) if g[i, p] > max(5 * med[p], 100)}
        self.pd_ = {}; self.use_ = {}; self.net_ = {}; self.scale = set(); mv = {}
        for m in range(int(ms_[0]), self.last + 1):
            a, b = self.pdm(m - 1)[:, 0], self.pdm(m)[:, 0]; k = np.isfinite(a) & np.isfinite(b); mv[m] = float((np.abs(np.log(b[k] / a[k])) > 1e-4).mean()) if k.sum() >= 50 else 0.0
            if mv[m] > .30: self.scale.add(m)
        k = np.isfinite(self.pdm(self.test)[:, 0]).sum(); log(f"PD: {k:,} customers really rated in {ym_of(self.test)} (PD above 0); in a usual month {np.median(list(mv.values())):.1%} of them move; scale changes left out: " + (", ".join(f"{ym_of(m)} ({mv[m]:.0%} moved)" for m in sorted(self.scale)) or "none"))
        log(f"step 0 · test month {ym_of(self.test)}, labels to {ym_of(self.last)} · training months {', '.join(ym_of(t) for t in self.train)} · {self.n:,} customers · {self.np} TM products, {len(self.spike)} product-months left out as catalogue changes · {ENGINE}, {DEV}")

    def pdm(self, t):
        if t not in self.pd_:
            a = np.full((self.n, 3), np.nan, dtype=np.float64); f = S0 / "pd" / f"month={ym_of(t)}" / "part.parquet"
            if f.exists(): q = pd.read_parquet(f).drop_duplicates("node_id"); a[q["node_id"].values] = q[["pd_pct", "is_default", "past_due_days"]].values; a[~(a[:, 0] > 0), 0] = np.nan                 # PD 0 = not rated
            self.pd_[t] = a
        return self.pd_[t]

    def rank(self, t):
        """PD as a percentile among the rated customers of the month: the same meaning before and after a change of scale."""
        return pd.Series(self.pdm(t)[:, 0]).rank(pct=True).values

    def change(self, a, b):
        """Sum of the monthly changes in log PD from month a to b, scale changes left out; and the months it is built on."""
        d, n = np.zeros(self.n), np.zeros(self.n)
        for m in range(max(a + 1, mi_of(self.M["months"][0])), b + 1):
            if m in self.scale: continue
            x, y = self.pdm(m - 1)[:, 0], self.pdm(m)[:, 0]; k = np.isfinite(x) & np.isfinite(y); d[k] += np.log(y[k] / x[k]); n += k
        return np.where(n > 0, d, np.nan), n

    def used(self, t):
        if t not in self.use_:
            a = np.zeros((self.n, self.np), dtype=bool); q = pd.read_parquet(S0 / "use" / f"month={ym_of(t)}" / "part.parquet"); a[q["node_id"].values, q["prod"].values] = True; self.use_[t] = a
        return self.use_[t]

    def profile(self, t, lab):
        net = self.net_.get(t) or self.PR["Net"](ym_of(t), pd.Series(self.fam)); self.net_ = {t: net}
        P = []; miss = []
        for X in (net.first(lab), net.second(lab)):
            X = self.PR["rownorm"](X).tocsr()[:self.n]; r = np.asarray(X.sum(1)).ravel() > 0; X = np.asarray(X.todense(), dtype=np.float32); P.append(X); miss.append(~r)
        T = [x.replace("PNC client", "client") for x in net.types]; self.pcols = [f"p1 {d} {x}" for d in ("pays", "paid by") for x in T] + [f"p2 {d}{e} {x}" for d in ("pays", "paid by") for e in (" → who pays", " → who is paid") for x in T]
        return P[0], P[1], miss[0], miss[1]

    def month(self, t):
        """All inputs of one origin month, one row per customer in the export's customer table."""
        tm = time.time(); roles = self.M["roles"]["customers"]; C = read(A.data, "customers", columns=["node_id"] + roles["feature"], months=[ym_of(t)]).drop_duplicates("node_id"); nd = C["node_id"].values.astype(np.int64)
        X = C[roles["feature"]].astype("float32").reset_index(drop=True); u, pd1 = self.used(t - 1), self.pdm(t - 1)
        own = pd.DataFrame({"naics2": self.lab[nd], "naics3": self.n3[nd], "tm_products_now": u[nd].sum(1), "tm_products_ever": (self.first[nd] < t).sum(1), "pd_now": self.rank(t - 1)[nd], "in_default": pd1[nd, 1], "past_due": pd1[nd, 2]}).astype("float32")
        pop = [p for p in range(self.np) if (self.first[:, p] < 10**6).sum() >= max(50, .002 * self.n)]; own = pd.concat([own, pd.DataFrame(u[nd][:, pop].astype("float32"), columns=[f"uses {p}" for p in pop])], axis=1); own["month"] = t % 12
        R = dict(t=t, node=nd, own=pd.concat([own, X], axis=1))
        try: E = read(pathlib.Path(A.emb).parent, pathlib.Path(A.emb).name, months=[ym_of(t)]); ec = [c for c in E.columns if c[0] == "e" and c[1:].isdigit()]; R["emb"] = E.drop_duplicates("node_id").set_index("node_id")[ec].reindex(nd).astype("float32").reset_index(drop=True); assert len(ec)
        except Exception as ex: raise SystemExit(f"embeddings for {ym_of(t)} not found in {A.emb} ({type(ex).__name__}): pass --emb") from ex
        P1, P2, m1, m2 = self.profile(t, self.lab); full = np.hstack([P1, P2]); full[m1, :P1.shape[1]] = np.nan; full[m2, P1.shape[1]:] = np.nan
        if t == self.test or not hasattr(self, "other"): self.other = self.other if hasattr(self, "other") else self.swap(C, nd, ~m2)
        R["prof"], R["ctl"], R["has"] = full[nd], full[self.other[nd]], ~m2[nd]
        # what the most alike customers did, all known at t − 1
        J = self.alike(P1, P2, ~m1 & ~m2); z1 = self.rank(t - 1); up, n_ = self.change(t - 1 - H, t - 1); up = np.where(n_ > 0, (up > 1e-4) / np.maximum(n_, 1), np.nan)          # rises per month seen
        def did(J):
            v = J >= 0; k = v.sum(1).clip(1); a = np.where((v.sum(1) > 0)[:, None], np.stack([(u[:, p][J] & v).sum(1) / k for p in range(self.np)], 1), np.nan); st = np.where((v.sum(1) > 0)[:, None], np.stack([((self.first[:, p][J] >= t - H) & (self.first[:, p][J] < t) & v).sum(1) / k for p in range(self.np)], 1), np.nan)
            g = np.where(v, up[J], np.nan); l = np.where(v, z1[J], np.nan); return dict(use=a.astype("float32"), start=st.astype("float32"), pd=np.c_[np.nanmean(g, 1), np.nanmean(l, 1), np.isfinite(l).sum(1)].astype("float32"))
        R["alike"], R["alike_ctl"] = did(J[nd]), did(J[self.other[nd]])
        log(f"{ym_of(t)}: {len(nd):,} customers, {R['has'].mean():.0%} with a second-order profile, {(own['tm_products_now'] > 0).mean():.0%} using a TM product, {np.isfinite(pd1[nd, 0]).mean():.0%} rated; {(time.time() - tm) / 60:.1f} min"); return R

    def swap(self, C, nd, has):
        """For every customer another one of the same three-digit industry and size band, with a profile if it has one itself. Fixed for all months."""
        rng = np.random.default_rng(A.seed); sz = np.zeros(self.n); f = [c for c in ("flow_in_med3_log", "flow_out_med3_log", "flow_in_log", "flow_out_log") if c in C]
        if f: sz[nd] = C[f].fillna(0).max(axis=1).values
        band = pd.qcut(pd.Series(sz).rank(method="first"), 5, labels=False).values; out = np.arange(self.n)
        for lev in ([self.n3, band, has], [self.lab, band, has], [self.lab, has]):                # a finer group first; whoever is alone in it falls to the next
            left = out == np.arange(self.n); g = pd.DataFrame(np.stack(lev, 1)).groupby(list(range(len(lev))), sort=False).ngroup().values; o = np.lexsort((rng.random(self.n), g)); o = o[left[o]]; go = g[o]
            st = np.r_[True, go[1:] != go[:-1]]; en = np.r_[st[1:], True]; nxt = np.r_[o[1:], o[:1]]; first = o[np.maximum.accumulate(np.where(st, np.arange(len(o)), 0))]; out[o] = np.where(en, first, nxt)
        same = self.fam[out] == self.fam; log(f"control: {1 - same.mean():.1%} of customers paired with another family's customer"); return out

    def alike(self, P1, P2, has):
        """Positions of the k customers with the most alike profile (first and second order, equal weight), sisters left out; ties broken at random."""
        ids = np.where(has)[0]; X = np.hstack([self.PR["ready"](P1[ids]), self.PR["ready"](P2[ids])]) / np.float32(np.sqrt(2)); J = np.full((self.n, A.k), -1, dtype=np.int64); f = self.fam[ids]; k = min(A.k, len(ids) - 1); B = 2048
        if torch is not None:
            T, ft = torch.from_numpy(X).to(DEV), torch.from_numpy(f).to(DEV); gen = torch.Generator(device=DEV); gen.manual_seed(A.seed)
            for a in range(0, len(ids), B):
                s = T[a:a + B] @ T.T; s += torch.rand(s.shape, device=DEV, generator=gen) * 1e-5; s[ft[a:a + B, None] == ft[None]] = -9; v, j = torch.topk(s, k, dim=1); j = torch.where(v < -5, -1, j).cpu().numpy(); J[ids[a:a + B], :k] = np.where(j >= 0, ids[j], -1)
        else:
            rng = np.random.default_rng(A.seed)
            for a in range(0, len(ids), B):
                s = X[a:a + B] @ X.T + rng.random((min(B, len(ids) - a), len(ids)), dtype=np.float32) * 1e-5; s[f[a:a + B, None] == f[None]] = -9; j = np.argpartition(-s, k, axis=1)[:, :k]; bad = np.take_along_axis(s, j, 1) < -5; J[ids[a:a + B], :k] = np.where(bad, -1, ids[j])
        return J


# ═══════════════════════════════ models ═══════════════════════════════
def booster(seed, rounds, cls=None):
    if ENGINE == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=rounds, learning_rate=.04 if cls is None else .08, num_leaves=31, min_child_samples=100, subsample=.8, subsample_freq=1, colsample_bytree=.4, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier; return HistGradientBoostingClassifier(max_iter=min(rounds, 150 if cls is None else 60), learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5.0, random_state=seed)


def screen(X, y, always, cls=None):
    """Own features worth keeping, by importance in one model on the training rows."""
    if ENGINE != "LightGBM" or X.shape[1] <= A.keep: return list(range(X.shape[1]))
    m = booster(A.seed, 120 if cls is None else 30, cls).fit(X, y); g = m.booster_.feature_importance("gain"); top = np.argsort(-g)[:A.keep]; return sorted(set(top[g[top] > 0]) | set(always))


def auc_w(y, s, W=None):
    """AUC, or one per row of family weights W (customers × draws)."""
    o = np.argsort(s, kind="stable"); y = y[o].astype(np.float32)
    if W is None: c = np.cumsum(1 - y); return float((y * c).sum() / max(y.sum() * (1 - y).sum(), 1))
    r = []
    for a in range(0, W.shape[1], 50): w = W[o, a:a + 50].astype(np.float32); q = w * (1 - y)[:, None]; p = w * y[:, None]; r.append((p.astype(float) * np.cumsum(q, 0, dtype=np.float64)).sum(0) / np.maximum(p.sum(0, dtype=float) * q.sum(0, dtype=float), 1))
    return np.concatenate(r)


def top5(y, s): k = max(int(.05 * len(y)), 1); return y[np.argsort(-s, kind="stable")[:k]].sum() / max(y.sum(), 1)


def run_task(name, TR, te, rows, label, extra, rng):
    """rows(R) → positions of the eligible customers, label(R, pos) → 0/1, extra(R, which, pos) → columns for '+ alike'. Returns the scores per input set on the test rows."""
    P = [(R, rows(R)) for R in TR]; P = [(R, i, label(R, i)) for R, i in P]; ntr = sum(int(y.sum()) for *_, y in P); it = rows(te); yt = label(te, it)
    if ntr < 100 or yt.sum() < 20: log(f"{name}: too few events ({ntr} train, {int(yt.sum())} test), skipped"); return None
    share = min(1.0, A.neg / max(sum(int((y == 0).sum()) for *_, y in P), 1)); keep = [(R, i[k], y[k]) for R, i, y in P for k in [(y > 0) | (rng.random(len(y)) < share)]]; ya = np.concatenate([y for *_, y in keep]).astype(int)
    Oa, Ob = pd.concat([R["own"].iloc[i] for R, i, _ in keep]).values, te["own"].iloc[it].values; al = [j for j, c in enumerate(te["own"].columns) if c in ("naics2", "naics3", "pd_now", "tm_products_now", "tm_products_ever", "month")]; sel = screen(Oa, ya, al); Oa, Ob = Oa[:, sel], Ob[:, sel]
    st = lambda f: (np.concatenate([f(R, i) for R, i, _ in keep]), f(te, it)); E, F, G = st(lambda R, i: R["emb"].values[i]), st(lambda R, i: R["prof"][i]), st(lambda R, i: R["ctl"][i]); ok = np.nanmean(F[0] > 0, 0) >= .005; F, G = (F[0][:, ok], F[1][:, ok]), (G[0][:, ok], G[1][:, ok])
    L, K = st(lambda R, i: extra(R, "alike", i)), st(lambda R, i: extra(R, "alike_ctl", i)); D = {"own": [], "+ embedding": [E], "+ profile": [F], "+ both": [E, F], "+ control": [G], "+ alike": [L], "+ alike, control": [K]}; S = {}
    for nm, add in D.items():
        Xa, Xb = np.hstack([Oa] + [a for a, _ in add]), np.hstack([Ob] + [b for _, b in add]); S[nm] = np.mean([booster(A.seed + s, A.rounds).fit(Xa, ya).predict_proba(Xb)[:, 1] for s in range(A.fits)], 0) + rng.random(len(it)) * 1e-9
    log(f"{name}: {len(ya):,} training rows, {ntr:,} events; test {len(it):,} customers, {int(yt.sum()):,} events ({yt.mean():.2%}); own features kept {len(sel)}, profile columns {int(ok.sum())} · AUC " + " · ".join(f"{k} {auc_w(yt, v):.4f}" for k, v in S.items()) + f" · {MINS()}")
    return dict(node=te["node"][it], has=te["has"][it], y=yt.astype(int), S=S, ntr=ntr)


def summarise(task, res, fam, rng, only_has=False):
    """Average over the models of a task (one per product) of AUC and of its gain over 'own'; one set of family weights for all of them."""
    u = np.unique(np.concatenate([r["node"] for r in res])); uf, fi = np.unique(fam[u], return_inverse=True); W = rng.poisson(1.0, (len(uf), A.boot)).astype(np.float32); acc = {}
    for r in res:
        k = r["has"] if only_has else np.ones(len(r["y"]), bool); y = r["y"][k]
        if y.sum() < 10: continue
        w = W[fi[np.searchsorted(u, r["node"][k])]]
        for nm, s in r["S"].items(): acc.setdefault(nm, []).append((auc_w(y, s[k]), auc_w(y, s[k], w), top5(y, s[k])))
    if not acc: return []
    mean = {nm: (np.mean([a for a, *_ in v]), np.mean([b for _, b, _ in v], 0), np.mean([c for *_, c in v])) for nm, v in acc.items()}; a0, b0, c0 = mean["own"]; ctl = {"+ profile": "+ control", "+ alike": "+ alike, control"}; O = []
    for nm, (a, b, c) in mean.items():
        r = dict(task=task, clients="with a profile" if only_has else "all", inputs=nm, models=len(acc[nm]), events=int(sum(r["y"][r["has"] if only_has else slice(None)].sum() for r in res)), auc=a, gain=a - a0, lo=np.quantile(b - b0, .025), hi=np.quantile(b - b0, .975), found_top5=c)
        if nm in ctl: ca, cb, _ = mean[ctl[nm]]; r.update(vs_control=a - ca, vs_lo=np.quantile(b - cb, .025), vs_hi=np.quantile(b - cb, .975))
        O.append(r)
    return O


def naics_task(I, te, rng):
    """Two-digit sector of customers in hidden families; every profile built with the hidden sectors unknown."""
    t = te["t"]; lab = I.lab.copy(); lab[I.hid] = REL.NS; P1, P2, m1, m2 = I.profile(t, lab); full = np.hstack([P1, P2]); full[m1, :P1.shape[1]] = np.nan; full[m2, P1.shape[1]:] = np.nan
    nd = te["node"]; know = (I.lab[nd] < REL.NS) & ~m1[nd]; tr, ts = np.where(know & ~I.hid[nd])[0], np.where(know & I.hid[nd])[0]; tr = np.sort(rng.choice(tr, min(len(tr), 80_000), replace=False)); y = I.lab[nd]
    cl = pd.Series(y[tr]).value_counts(); cl = cl.index[cl >= 30]; tr, ts = tr[np.isin(y[tr], cl)], ts[np.isin(y[ts], cl)]
    if len(ts) < 50 or len(cl) < 3: log("NAICS: too few customers, skipped"); return []
    O = te["own"].drop(columns=["naics2", "naics3"]).values; sel = screen(O[tr], y[tr], [], cls=len(cl)); O = O[:, sel]; F = full[nd]; F = F[:, np.nanmean(F[tr] > 0, 0) >= .005]; E = te["emb"].values; G = {}
    for nm, X in [("own", [O]), ("+ embedding", [O, E]), ("+ profile", [O, F]), ("+ both", [O, E, F]), ("profile alone", [F])]:
        X = np.hstack(X); m = booster(A.seed, 150, len(cl)).fit(X[tr], y[tr]); q = m.predict_proba(X[ts]); o = np.argsort(-q, 1)[:, :3]; h = m.classes_[o] == y[ts][:, None]; G[nm] = (h[:, 0].astype(float), h.any(1).astype(float)); log(f"NAICS, {nm}: right first time {h[:, 0].mean():.1%}, in the first three {h.any(1).mean():.1%} · {MINS()}")
    uf, fi = np.unique(I.fam[nd[ts]], return_inverse=True); W = rng.poisson(1.0, (A.boot, len(uf))).astype(np.float32); N = np.bincount(fi); den = np.maximum(W @ N, 1); O_ = []
    for nm, (a, b) in G.items(): d = (W @ np.bincount(fi, a - G["own"][0])) / den; O_.append(dict(inputs=nm, customers=len(ts), first=a.mean(), three=b.mean(), gain=(a - G["own"][0]).mean(), lo=np.quantile(d, .025), hi=np.quantile(d, .975)))
    big = pd.Series(y[ts]).value_counts(normalize=True).iloc[0]; O_.append(dict(inputs="always the largest sector", customers=len(ts), first=big)); return O_


def measure():
    rng = np.random.default_rng(A.seed); I = Inputs(); te = I.month(I.test); TR = [I.month(t) for t in I.train]
    # products: ranked on the training windows only; the test window must hold enough first uses to measure anything
    skip = {x.strip().upper() for x in A.skip.split(",")}; elig = lambda R, p: np.where((R["own"]["tm_products_now"].values > 0) & (I.first[R["node"], p] > R["t"]) & ~np.isin(I.first[R["node"], p], [m for q, m in I.spike if q == p]))[0]
    lab = lambda R, i, p: ((I.first[R["node"][i], p] <= R["t"] + H)).astype(int); cnt = [(sum(int(lab(R, elig(R, p), p).sum()) for R in TR), int(lab(te, elig(te, p), p).sum()), p) for p in range(I.np)]
    PD = pd.DataFrame(cnt, columns=["train", "test", "prod"]); PD["name"] = PD["prod"].map(I.names); pick = PD[~PD["name"].str.strip().str.upper().isin(skip) & (PD["test"] >= A.min_test) & (PD["train"] >= A.min_test)].nlargest(A.products, "train"); log(f"products tested ({len(pick)} of {I.np}; first uses in the training and test windows):\n" + pick[["name", "train", "test"]].to_string(index=False))
    res, per = [], []
    for r in pick.itertuples():
        p = r.prod; x = run_task(f"product {r.name}", TR, te, lambda R: elig(R, p), lambda R, i: lab(R, i, p), lambda R, w, i: np.c_[R[w]["use"][i, p], R[w]["start"][i, p], R[w]["use"][i]], rng)
        if x is None: continue
        res.append(x); per += [dict(product=r.name, **o) for o in summarise("product", [x], I.fam, rng)]
    T = (summarise("first use of a TM product", res, I.fam, rng) + summarise("first use of a TM product", res, I.fam, rng, True)) if res else []
    for R in TR + [te]: R["pd0"] = I.pdm(R["t"])[:, 0]; R["dpd"], _ = I.change(R["t"], R["t"] + H)
    rated = lambda R: np.where((R["pd0"][R["node"]] < 1) & np.isfinite(R["dpd"][R["node"]]))[0]
    mv = {ym_of(R["t"]): float(np.mean(R["dpd"][R["node"][rated(R)]] > 1e-4)) if len(rated(R)) else np.nan for R in TR + [te]}; log("share of rated customers whose PD is higher six months later: " + ", ".join(f"{k} {v:.1%}" for k, v in mv.items()) + " (very different months would mean the scale changed)")
    for nm, f in [("PD up", 1e-4), ("PD at least doubled", np.log(2) - 1e-6)]:
        x = run_task(nm, TR, te, rated, lambda R, i: (R["dpd"][R["node"][i]] >= f).astype(int), lambda R, w, i: R[w]["pd"][i], rng)
        if x: T += summarise(nm, [x], I.fam, rng) + summarise(nm, [x], I.fam, rng, True)
    for n_, v in [("tasks", T), ("products", per), ("naics", naics_task(I, te, rng))]: pd.DataFrame(v).to_csv(OUT / f"step0_{n_}.csv", index=False)
    (OUT / "step0_meta.json").write_text(json.dumps(dict(test=ym_of(I.test), train=[ym_of(t) for t in I.train], horizon=H, k=A.k, engine=ENGINE, pd_up_share=mv)))


# ═══════════════════════════════ output ═══════════════════════════════
def show():
    rd = lambda x: pd.read_csv(OUT / f"step0_{x}.csv") if (OUT / f"step0_{x}.csv").stat().st_size > 5 else pd.DataFrame(); T, P, N = rd("tasks"), rd("products"), rd("naics"); M = json.loads((OUT / "step0_meta.json").read_text()); V = []
    pc = lambda v: "—" if pd.isna(v) else f"{v:.1%}"; g4 = lambda v: "—" if pd.isna(v) else f"{v:+.4f}"
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        for tn in (T["task"].unique() if len(T) else []):
            t = T[(T["task"] == tn) & (T["clients"] == "all")]; h = T[(T["task"] == tn) & (T["clients"] != "all") & (T["inputs"] == "+ profile")]; iv = lambda a, b: "—" if pd.isna(a) else f"{a:+.4f} … {b:+.4f}"
            q = pd.DataFrame({"inputs": t["inputs"], "AUC": t["auc"].map("{:.4f}".format), "gain": t["gain"].map(g4), "95% interval": [iv(*v) for v in t[["lo", "hi"]].values], "against control": t["vs_control"].map(g4), "95% interval ": [iv(*v) for v in t[["vs_lo", "vs_hi"]].values], "events in top 5%": t["found_top5"].map(pc)}).replace("+0.0000", "—").replace("+0.0000 … +0.0000", "—")
            log(f"{tn} · {int(t['events'].iloc[0]):,} events, {int(t['models'].iloc[0])} model(s)" + (f" · profile's gain where there is a profile {h['gain'].iloc[0]:+.4f}" if len(h) else "") + "\n" + q.to_string(index=False))
        if len(P): q = P.pivot(index="product", columns="inputs", values="gain")[SETS]; q.insert(0, "own AUC", P[P["inputs"] == "own"].set_index("product")["auc"]); q.insert(0, "events", P[P["inputs"] == "own"].set_index("product")["events"]); log("by product: gain in AUC\n" + q.sort_values("events", ascending=False).round(4).to_string())
        if len(N): t = N.copy(); [t.__setitem__(c, t[c].map(pc)) for c in ("first", "three", "gain", "lo", "hi")]; log("NAICS sector of customers in hidden families\n" + t.to_string(index=False))
    passed = []
    for tn in ("first use of a TM product", "PD up"):
        q = T[(T["task"] == tn) & (T["clients"] == "all")].set_index("inputs") if len(T) else T
        if not len(q): V.append(f"{tn}: not measured."); continue
        for s, what in (("+ profile", "profile as inputs"), ("+ alike", "what alike customers did")):
            r = q.loc[s]; gate, real, size = r["lo"] > 0, r["vs_lo"] > 0, r["gain"] >= .002; good = gate and real and size
            if good: passed.append((tn, s))
            V.append(f"{tn}, {what}: {r['gain']:+.4f} AUC ({r['lo']:+.4f} to {r['hi']:+.4f}); " + ("above zero" if gate else "not clearly above zero") + f"; against the control {r['vs_control']:+.4f} ({r['vs_lo']:+.4f} to {r['vs_hi']:+.4f}); " + ("large enough to matter" if size else "below +0.002") + (" → PASS." if good else " → no."))
    m = [p for p in passed if p[1] == "+ profile"]; V.insert(0, ("Gate passed: the profile helps for " + " and ".join(a for a, _ in m) + ", beyond NAICS and by a useful amount.") if m else ("Gate not passed with the profile as inputs, but what alike customers did helps for " + " and ".join(a for a, _ in passed) + ". Use look-alikes; training a new embedding is not justified by this alone.") if passed else "Gate not passed: a partner profile adds nothing useful beyond the customer's own features and NAICS. Keep it for look-alikes and missing NAICS codes.")
    if len(N): q = N.set_index("inputs"); V.append(f"Missing NAICS: right first time {q.loc['own', 'first']:.0%} from own features, {q.loc['+ profile', 'first']:.0%} with the profile ({q.loc['+ profile', 'gain']:+.1%}, {q.loc['+ profile', 'lo']:+.1%} to {q.loc['+ profile', 'hi']:+.1%}).")
    log("in short:\n  " + "\n  ".join(V)); report(T, P, N, M, V)


def report(T, P, N, M, V):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C1, C2, MUTE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"; FIG = []; col = {"+ embedding": C2, "+ profile": C1, "+ both": C1, "+ control": MUTE, "+ alike": C1, "+ alike, control": MUTE}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "axes.axisbelow": True})
    def save(f, k, t, c): b = io.BytesIO(); f.savefig(b, format="png"); plt.close(f); (OUT / f"fig_{k}.png").write_bytes(b.getvalue()); FIG.append((t, c, base64.b64encode(b.getvalue()).decode()))
    if len(T):
        ts = list(T["task"].unique()); y = np.arange(len(SETS))[::-1]; fig, ax = plt.subplots(1, len(ts), figsize=(3.6 * len(ts), 2.9), sharey=True, squeeze=False)
        for a, tn in zip(ax[0], ts):
            q = T[(T["task"] == tn) & (T["clients"] == "all")].set_index("inputs").reindex(SETS); a.axvline(0, color=AXIS, lw=1)
            for yi, s in zip(y, SETS): r = q.loc[s]; a.plot([1000 * r["lo"], 1000 * r["hi"]], [yi, yi], color=col[s], lw=2.2, alpha=.45, solid_capstyle="round"); a.scatter(1000 * r["gain"], yi, s=52, color=col[s], edgecolor="white", zorder=3)
            a.set_title(tn, loc="left", fontsize=10, color=INK); a.set_xlabel("gain in AUC × 1000"); a.grid(axis="x", color=GRID, lw=.6); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
        ax[0][0].set_yticks(y); ax[0][0].set_yticklabels(SETS, color=INK); save(fig, "gain", "What each input adds to the customer's own features and NAICS", "Dot: gain in AUC; line: 95% interval, corporate families resampled. Grey: the same input taken from another customer of the same industry and size, so only a gap between blue and grey is about the customer itself.")
    if len(P):
        q = P.pivot(index="product", columns="inputs", values="gain"); o = q["+ profile"].sort_values().index; q = q.loc[o]; y = np.arange(len(q)); fig, a = plt.subplots(figsize=(7.4, .36 * len(q) + 1.2)); a.axvline(0, color=AXIS, lw=1); a.hlines(y, 1000 * q["+ control"], 1000 * q["+ profile"], color=GRID, lw=2)
        a.scatter(1000 * q["+ control"], y, s=46, color=MUTE, edgecolor="white", zorder=3, label="another customer of the industry"); a.scatter(1000 * q["+ profile"], y, s=52, color=C1, edgecolor="white", zorder=4, label="the customer's own profile"); a.set_yticks(y); a.set_yticklabels(q.index, color=INK); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.set_xlabel("gain in AUC × 1000"); a.grid(axis="x", color=GRID, lw=.6); a.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.0 + .35 / (.36 * len(q) + 1.2) * 1.6), ncol=2, borderaxespad=0); save(fig, "products", "First use, product by product", "Gain in AUC from the partner profile, for each TM product tested.")
    ul = lambda v: "<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in v) + "</ul>"; figs = "".join(f"<figure><figcaption class='t'>Figure {i} · {html.escape(t)}</figcaption><img alt='{html.escape(t)}' src='data:image/png;base64,{x}'><figcaption>{html.escape(c)}</figcaption></figure>" for i, (t, c, x) in enumerate(FIG, 1)); nt = ""
    if len(N): nt = "<h2>Sector of customers without a NAICS code</h2><table><tr><th>Inputs</th><th>Right first time</th><th>In the first three</th></tr>" + "".join(f"<tr><td>{html.escape(r.inputs)}</td><td>{r.first:.1%}</td><td>{'' if pd.isna(r.three) else f'{r.three:.1%}'}</td></tr>" for r in N.itertuples()) + "</table>"
    cav = [f"One test month ({M['test']}), looking {M['horizon']} months ahead; trained on {', '.join(M['train'])}.", "First use counts from 2023-01: a customer that used a product before then and came back looks new.", "Only customers that use a TM product now are scored, so this is cross-sell, not winning new customers.", "Months in which the PD scale changed are left out of every change.", "A PD can change because it was reviewed, not because the customer changed that month."]
    css = "body{font-family:Segoe UI,Arial,sans-serif;color:#191919;max-width:960px;margin:32px auto;padding:0 20px;line-height:1.5}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}.s{color:#666;font-size:13px}figure{margin:22px 0 30px}img{max-width:100%}figcaption{color:#666;font-size:12.5px}figcaption.t{color:#191919;font-weight:600;font-size:14px;margin-bottom:6px}table{border-collapse:collapse;font-size:13px}td,th{padding:4px 14px 4px 0;text-align:left;border-bottom:1px solid #e7e7e7}"
    (OUT / "step0_report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>PKG · Partner profiles, step 0</title><style>{css}</style></head><body><h1>Is a partner profile worth anything beyond the NAICS code?</h1><div class='s'>PKG embedding track · generated {datetime.date.today()} · Internal: no customer ids</div><h2>Summary</h2>{ul(V)}<h2>Figures</h2>{figs}{nt}<h2>Limits</h2>{ul(cav)}</body></html>", encoding="utf-8"); log(f"report: {(OUT / 'step0_report.html').resolve()}")


def sector_check():
    """Does an own feature carry the client's industry? Each feature alone, then models with and without the ones that do. Fitted on visible families, measured on hidden ones."""
    rng = np.random.default_rng(A.seed); I = Inputs(); te = I.month(I.test); nd = te["node"]; feats = [c for c in te["own"].columns if c not in ("naics2", "naics3")]; X = te["own"][feats]; y = I.lab[nd]; k = y < REL.NS; tr, ts = np.where(k & ~I.hid[nd])[0], np.where(k & I.hid[nd])[0]
    top = pd.Series(y[tr]).mode()[0]; base = (y[ts] == top).mean(); R = []
    for c in feats:                                                      # best guess per value (or per 1/500 of the customers when there are many values)
        v = X[c].values.astype(float); u = np.unique(v[tr][np.isfinite(v[tr])]); 
        if len(u) < 2: continue
        e = u if len(u) <= 2000 else np.unique(np.quantile(v[tr][np.isfinite(v[tr])], np.linspace(0, 1, 501))); b = np.where(np.isfinite(v), np.searchsorted(e, np.nan_to_num(v), side="right"), len(e) + 1)
        T = np.zeros((len(e) + 2, REL.NS)); np.add.at(T, (b[tr], y[tr]), 1); g = np.where(T.sum(1) > 0, T.argmax(1), top); R.append((c, len(u), np.isfinite(v).mean(), (g[b[ts]] == y[ts]).mean()))
    R = pd.DataFrame(R, columns=["feature", "values", "filled", "right_first_time"]).sort_values("right_first_time", ascending=False); names = set(R.loc[R["right_first_time"] > max(.45, base + .20), "feature"]) | {c for c in feats if "iris" in c.lower()}
    log(f"each own feature alone: how often it gives the right sector ({len(ts):,} customers in hidden families; always guessing the largest sector: {base:.1%})\n" + R.head(12).assign(filled=R["filled"].map("{:.0%}".format), right_first_time=R["right_first_time"].map("{:.1%}".format)).to_string(index=False)); log(f"treated as industry codes in disguise: {', '.join(sorted(names)) or 'none'}")
    un = ~k; log(f"customers without a NAICS sector: {un.sum():,} of {len(nd):,}" + "".join(f"; {c} filled for {np.isfinite(X[c].values[un].astype(float)).mean():.0%} of them" for c in sorted(names)[:4]) + f"; {te['has'][un].mean():.0%} have a second-order profile")
    t = te["t"]; lab = I.lab.copy(); lab[I.hid] = REL.NS; P1, P2, m1, m2 = I.profile(t, lab); F = np.hstack([P1, P2])[nd]; F[:, :P1.shape[1]][m1[nd]] = np.nan; F[:, P1.shape[1]:][m2[nd]] = np.nan; E = te["emb"].values; Z = X.values; clean = [j for j, c in enumerate(feats) if c not in names]; h = ~m2[nd]
    fit_ = np.sort(rng.choice(tr, min(len(tr), 80_000), replace=False)); cl = pd.Series(y[fit_]).value_counts(); fit_ = fit_[np.isin(y[fit_], cl.index[cl >= 30])]; F = F[:, np.nanmean(F[fit_] > 0, 0) >= .002]; sa, sc = [screen(q[fit_], y[fit_], [], cls=1) for q in (Z, Z[:, clean])]; O = []
    for nm, q in [("own features, all", Z[:, sa]), ("own features, clean", Z[:, clean][:, sc]), ("clean + profile", np.hstack([Z[:, clean][:, sc], F])), ("clean + embedding", np.hstack([Z[:, clean][:, sc], E])), ("profile alone", F), ("embedding alone", E)]:
        m = booster(A.seed, 150, 1).fit(q[fit_], y[fit_]); pr = m.predict_proba(q[ts]); o = m.classes_[np.argsort(-pr, 1)[:, :3]] == y[ts][:, None]; w = h[ts]; O.append(dict(inputs=nm, first=o[:, 0].mean(), three=o.any(1).mean(), first_with_profile=o[w, 0].mean(), three_with_profile=o[w].any(1).mean())); log(f"{nm}: {o[:, 0].mean():.1%} · {MINS()}")
    q = pd.DataFrame(O); q.to_csv(OUT / "step0_sector_check.csv", index=False); R.to_csv(OUT / "step0_sector_features.csv", index=False)
    log(f"guessing the sector: right first time and within the first three, all {len(ts):,} customers and the {int(h[ts].sum()):,} with a second-order profile\n" + q.assign(**{c: q[c].map("{:.1%}".format) for c in q.columns[1:]}).to_string(index=False))


if A.sector_check: sector_check(); log(f"done in {MINS()} → {OUT.resolve()}"); sys.exit()
if not A.figs_only: measure()
show(); log(f"done in {MINS()} → {OUT.resolve()}")
