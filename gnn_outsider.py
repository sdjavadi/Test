"""PKG embedding track · the outsider test (item 40; use case #5, counterparty NAICS): can we name the industry of a company
from nothing but its payments with PNC clients?

PNC clients whose sector we know play the outsiders. For each of them everything is hidden except what PNC would see if it banked
elsewhere: its links with other PNC clients (sister companies left out). No own features, no name, no links outside PNC.
Two views:
  all links      every link the client has with other PNC clients
  as outside     links dropped at random until the number of links per company is spread as among the real outside businesses
Steps, each adding one thing (right first time, measured on a fifth of the corporate families never used for fitting):
  largest sector     always the same guess
  payments only      number of links, dollars and rhythm, both directions
  simple rule        one table, "what is a company that deals with a restaurant?", multiplied over its links
  + kinds of partner boosted trees: payments + dollar share by the sector and industry of its PNC partners, by direction
  + second order     + what those partners' OTHER links are (who else they pay and are paid by), own family taken out. Labels of
                     companies in the same fold are blanked: otherwise two companies sharing a partner would differ by exactly their own label
  sectors shuffled   the last step with sector labels shuffled among clients: must fall back to the largest sector

Pass mark, set before running, on the view "as outside":
  1  the last step is right at least twice as often as "largest sector", and beats "payments only" by 5 points or more, 95% interval above zero
  2  useful alone: right 8 times in 10 for at least a tenth of the companies, picking the ones it is surest about
Real outside companies are only counted here (how many links they have); none is scored.

Run:  python gnn_outsider.py          (a few minutes)
Output in --out: outsider_*.csv, fig_*.png, outsider_report.html. No company ids.
"""
import argparse, base64, datetime, html, io, pathlib, time, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
warnings.filterwarnings("ignore")
from gnn_common import log, read, manifest
import gnn_rel as REL
try:
    import lightgbm as lgb; ENGINE = "LightGBM"
except ImportError: ENGINE = "sklearn"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2"); ap.add_argument("--out", default="../metrics/gnn/outsider"); ap.add_argument("--month", default="", help="default: the last month")
ap.add_argument("--hub_max", type=int, default=200, help="partners with more client links than this say nothing about who else they deal with"); ap.add_argument("--rounds", type=int, default=200); ap.add_argument("--train_max", type=int, default=120_000)
ap.add_argument("--sure", type=float, default=.80); ap.add_argument("--boot", type=int, default=500); ap.add_argument("--seed", type=int, default=13); ap.add_argument("--figs_only", action="store_true")
A = ap.parse_args(); OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); NS = REL.NS; EPS = 1e-9
SECTOR = dict(zip(REL.SECS, ["Agriculture", "Mining, oil and gas", "Utilities", "Construction", "Manufacturing", "Wholesale", "Retail", "Transport and warehousing", "Information", "Finance and insurance", "Real estate", "Professional services", "Holding companies", "Admin and support",
                             "Education", "Health care", "Arts and recreation", "Accommodation and food", "Other services", "Public administration"]))
VIEWS = ["all links", "as outside"]; STEPS = ["largest sector", "payments only", "simple rule", "+ kinds of partner", "+ second order"]; MINS = lambda: f"{(time.time() - t0) / 60:.1f} min"


class Data:
    def __init__(self):
        self.M = manifest(A.data); self.m = A.month or self.M["months"][-1]; m = self.m
        have = lambda t: set(self.M.get("roles", {}).get(t, {}).get("feature", [])); extra = [c for c in ("cnt12", "age", "rg_row") if c in have("edges_cc")]
        cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id", "s12_log"] + extra, months=[m]).drop(columns="month", errors="ignore"); cp = read(A.data, "edges_cp", columns=["node_id", "cp_id", "dir_in", "own", "s12_log"], months=[m])
        n = int(max(cc["node_id"].max(), cc["dst_node_id"].max(), cp["node_id"].max())) + 1; self.fam = REL.families(A.data, n); self.n = n = len(self.fam); self.lab = REL.sectors(A.data, n); self.hid = REL.hidden_nodes(self.fam)
        self.fold = np.where(self.hid, 0, 1 + (self.fam * 2654435761 % 2**32 // 13) % 4)                     # fold 0 is the hidden fifth; whole families stay together
        N = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet").drop_duplicates("node_id"); s = N["naics"].astype(str).str.extract(r"^(\d{2,6})")[0]; s = s.where(s.str.len() >= 3).str[:3]; vc = s.value_counts(); f = pd.Categorical(s, categories=sorted(vc.index[vc >= 100]))
        self.l3 = np.full(n, -1); self.l3[N["node_id"].values] = f.codes; self.n3 = len(f.categories)
        cc = cc[(self.fam[cc["node_id"].values] != self.fam[cc["dst_node_id"].values])]; cc["usd"] = np.expm1(cc["s12_log"].astype(float)); x, y = cc["node_id"].values.astype(np.int64), cc["dst_node_id"].values.astype(np.int64)
        rest = {c: np.r_[cc[c].fillna(0).values, cc[c].fillna(0).values].astype(float) for c in extra}; self.extra = extra
        self.L = pd.DataFrame({"x": np.r_[x, y], "z": np.r_[y, x], "d": np.r_[np.zeros(len(x), int), np.ones(len(x), int)], "usd": np.r_[cc["usd"].values, cc["usd"].values], **rest}); self.L = self.L[self.L["usd"] > 0].reset_index(drop=True)      # d = 0: x pays z; 1: x is paid by z
        # outside companies: only how many PNC clients each one deals with
        names = {int(v): str(k) for k, v in self.M.get("vocab", {}).get("name_class", {}).items()}; cls = np.zeros(int(cp["cp_id"].max()) + 1, int); hub = np.zeros(len(cls), int)
        try: C = read(A.data, "counterparties", columns=["cp_id", "hub_tier", "name_class"], months=[m]); C = C[C["cp_id"] < len(cls)]; cls[C["cp_id"].values] = C["name_class"].fillna(0).values.astype(int); hub[C["cp_id"].values] = C["hub_tier"].fillna(0).values.astype(int)
        except (FileNotFoundError, KeyError) as e: log(f"counterparty types not read ({type(e).__name__})")
        biz = [k for k, v in names.items() if "business" in v.lower() or "org" in v.lower() or "company" in v.lower()]; own = np.zeros(len(cls), bool); own[cp.loc[cp["own"].fillna(0) > 0, "cp_id"].values] = True
        q = cp.drop_duplicates(["node_id", "cp_id"]); k = ~own[q["cp_id"].values] & (hub[q["cp_id"].values] < 2) & (np.isin(cls[q["cp_id"].values], biz) if biz else True); self.out_deg = np.sort(q[k].groupby("cp_id").size().values); self.out_usd = np.expm1(cp.loc[~own[cp["cp_id"].values], "s12_log"].astype(float)).median()
        log(f"outside companies used for the link counts: {', '.join(names[b] for b in biz) if biz else 'all name classes (no business class found: ' + ', '.join(names.values()) + ')'}; hubs and own accounts left out")
        # partner side: every link of every client (client links by sector and industry, outside links by name class)
        nc = max([0] + list(names)) + 1; self.T = NS + 1 + self.n3 + nc; L = self.L; j3 = self.l3[L["z"].values]; one = np.ones(len(L)); self.cls = cls; self.nc = nc
        cpn = cp.drop_duplicates(["node_id", "cp_id", "dir_in"]); self.cpn = (cpn["node_id"].values.astype(np.int64), cpn["dir_in"].values.astype(int), NS + 1 + self.n3 + cls[cpn["cp_id"].values]); self.deg = L.drop_duplicates(["x", "z"]).groupby("x").size().reindex(range(n), fill_value=0).values

    def view(self, name, ids, rng):
        """Links of the focal clients under one view."""
        L = self.L[np.isin(self.L["x"].values, ids)]
        if name == VIEWS[0]: return L
        p = L.drop_duplicates(["x", "z"])[["x", "z"]].copy(); p["r"] = rng.random(len(p)); p = p.sort_values(["x", "r"]); p["k"] = p.groupby("x").cumcount(); deg = p.groupby("x").size(); o = np.lexsort((rng.random(len(deg)), deg.values)); want = np.empty(len(deg), int)
        want[o] = self.out_deg[np.minimum(((np.arange(len(deg)) + .5) / len(deg) * len(self.out_deg)).astype(int), len(self.out_deg) - 1)]; p = p[p["k"] < p["x"].map(pd.Series(np.minimum(want, deg.values), index=deg.index))]; return L.merge(p[["x", "z"]], on=["x", "z"])

    def features(self, L, ids, lab, l3):
        """Rows in the order of ids: payments, kinds of partner, second order; built fold by fold, the fold's own labels blank at second order."""
        P = [None] * 3; f = self.fold[ids]
        for g in np.unique(f):
            k = np.where(f == g)[0]; l2_, l3_ = np.where(self.fold == g, NS, lab), np.where(self.fold == g, -1, l3); q = self.rows(L[np.isin(L["x"].values, ids[k])], ids[k], lab, l3, l2_, l3_)
            for i, v in enumerate(q): P[i] = np.empty((len(ids), v.shape[1]), np.float32) if P[i] is None else P[i]; P[i][k] = v
        return P

    def rows(self, L, ids, lab, l3, lab2, l32):
        pos = pd.Index(ids); xi = pos.get_indexer(L["x"].values); n = len(ids); d, z, u = L["d"].values, L["z"].values, L["usd"].values; tot = np.bincount(xi, u, minlength=n); w = u / tot[xi]; F = []
        for s in (0, 1):
            k = d == s; c = np.bincount(xi[k], minlength=n); a = np.bincount(xi[k], u[k], minlength=n); mx = np.zeros(n); np.maximum.at(mx, xi[k], u[k]); F += [c, np.log1p(a), np.log1p(a / np.maximum(c, 1)), mx / np.maximum(a, 1)] + [np.where(c > 0, np.bincount(xi[k], L[e].values[k], minlength=n) / np.maximum(c, 1), np.nan) for e in self.extra]
        pay = np.column_stack(F + [np.bincount(xi, w * d, minlength=n)]).astype(np.float32)
        S, T3 = NS + 1, self.n3; mk = lambda col, m, k=slice(None): sp.csr_matrix((w[k], (xi[k], col)), shape=(n, m)); k3 = l3[z] >= 0
        kinds = sp.hstack([mk(d * S + lab[z], 2 * S), mk(d[k3] * T3 + l3[z][k3], 2 * T3, k3)]).toarray().astype(np.float32)
        # second order: links of the partners, the client's own family taken out
        zs = np.unique(z[self.deg[z] <= A.hub_max]); zi = pd.Index(zs); G = self.L[np.isin(self.L["x"].values, zs)]; gx, gz, gd = zi.get_indexer(G["x"].values), G["z"].values, G["d"].values; T = self.T; g3 = l32[gz] >= 0; cx, cd, ct = self.cpn; ck = np.isin(cx, zs)
        rr = np.r_[gx, gx[g3], zi.get_indexer(cx[ck])]; cc_ = np.r_[gd * T + lab2[gz], gd[g3] * T + S + l32[gz][g3], cd[ck] * T + ct[ck]]; C = sp.csr_matrix((np.ones(len(rr)), (rr, cc_)), shape=(len(zs), 2 * T)); cnt = np.bincount(gx, minlength=len(zs)) + np.bincount(zi.get_indexer(cx[ck]), minlength=len(zs))
        big = int(self.fam.max()) + 1; key = gx * big + self.fam[gz]; uk, ki = np.unique(key, return_inverse=True); O = sp.csr_matrix((np.ones(len(key) + g3.sum()), (np.r_[ki, ki[g3]], np.r_[gd * T + lab2[gz], gd[g3] * T + S + l32[gz][g3]])), shape=(len(uk), 2 * T)); on = np.bincount(ki, minlength=len(uk))
        li = zi.get_indexer(z); ok = li >= 0; q = li * big + self.fam[L["x"].values]; oi = np.searchsorted(uk, q).clip(0, len(uk) - 1); hit = ok & (uk[oi] == q); left = np.where(ok, cnt[li] - np.where(hit, on[oi], 0), 0); use = ok & (left > 0); B = []
        for s in (0, 1):
            a = use & (d == s); h = a & hit; v = lambda k: w[k] / left[k]; B.append(sp.csr_matrix((v(a), (xi[a], li[a])), shape=(n, len(zs))) @ C - sp.csr_matrix((v(h), (xi[h], oi[h])), shape=(n, len(uk))) @ O)
        sec = sp.hstack(B).toarray().astype(np.float32); sec[np.abs(sec) < EPS] = 0; return pay, kinds, sec


def simple_rule(L, ids, lab, tr, te, y):
    """Naive Bayes over links: P(sector | sector of the partner, direction), learned on the training companies."""
    pos = pd.Index(ids); xi = pos.get_indexer(L["x"].values); t = L["d"].values * (NS + 1) + lab[L["z"].values]; intr = np.zeros(len(ids), bool); intr[tr] = True; k = intr[xi]; T = np.zeros((2 * (NS + 1), NS)); np.add.at(T, (t[k], y[xi[k]]), 1); pr = np.bincount(y[tr], minlength=NS) + 1.0; pr /= pr.sum()
    R = np.log((T + 20 * pr) / (T.sum(1, keepdims=True) + 20)) - np.log(pr); S = np.zeros((len(ids), NS)); np.add.at(S, xi, R[t]); S = np.log(pr) + S; P = np.exp(S - S.max(1, keepdims=True)); return (P / P.sum(1, keepdims=True))[te]


def trees(X, y, tr, te):
    if ENGINE == "LightGBM": m = lgb.LGBMClassifier(n_estimators=A.rounds, learning_rate=.06, num_leaves=31, min_child_samples=60, subsample=.8, subsample_freq=1, colsample_bytree=.3, reg_lambda=5.0, random_state=A.seed, verbose=-1, n_jobs=-1)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier; m = HistGradientBoostingClassifier(max_iter=min(A.rounds, 60), learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=5.0, random_state=A.seed)
    keep = (X[tr] != 0).mean(0) >= .002; m.fit(X[tr][:, keep], y[tr]); P = np.zeros((len(te), NS)); P[:, m.classes_.astype(int)] = m.predict_proba(X[te][:, keep]); return P


def surest(P, y, half):
    """How many companies can be named with --sure right: the cut is chosen on one half of the families and counted on the other, both ways round."""
    c, r = P.max(1), P.argmax(1) == y; got = hit = 0
    for h in (True, False):
        a = half == h; o = np.argsort(-c[a]); acc = np.cumsum(r[a][o]) / np.arange(1, a.sum() + 1); g = np.where(acc >= A.sure)[0]; g = g[g >= 49]
        if len(g): cut = c[a][o][g[-1]]; b = ~a & (c >= cut); got += b.sum(); hit += r[b].sum()
    return got / len(y), hit / max(got, 1), got


def measure():
    rng = np.random.default_rng(A.seed); D = Data(); y_all = D.lab; ids = np.unique(D.L["x"].values); ids = ids[y_all[ids] < NS]; y = y_all[ids]; hid = D.hid[ids]; tr, te = np.where(~hid)[0], np.where(hid)[0]; tr = np.sort(rng.choice(tr, min(len(tr), A.train_max), replace=False)); half = (D.fam[ids[te]] * 2654435761 % 2**32 // 11) % 2 == 0
    dg = lambda v: "  ".join(f"{n_} {p:.0%}" for n_, p in zip(["1:", "2:", "3-5:", "6-10:", "more:"], np.bincount(np.digitize(v, [2, 3, 6, 11]), minlength=5) / max(len(v), 1)))
    log(f"outsider test · {D.m} · {len(ids):,} PNC clients with a known sector and a link to another client (of {(y_all < NS).sum():,}); fitted on {len(tr):,}, measured on {len(te):,} from other families; {ENGINE}"); log(f"links with PNC clients · our clients: {dg(D.deg[ids])} · {len(D.out_deg):,} real outside businesses: {dg(D.out_deg)}")
    log(f"median dollars per link in 12 months · between clients {D.L['usd'].median():,.0f} · with outside companies {D.out_usd:,.0f}"); fi = np.unique(D.fam[ids[te]], return_inverse=True)[1]; W = rng.poisson(1.0, (A.boot, fi.max() + 1)).astype(np.float32); W[W.sum(1) == 0] = 1; ci = lambda v: np.percentile((W @ np.bincount(fi, v)) / np.maximum(W @ np.bincount(fi).astype(float), 1), [2.5, 97.5]); R, LK, SE = [], [], []
    top = np.bincount(y[tr], minlength=NS).argmax(); yt = y[te]
    for vw in VIEWS:
        L = D.view(vw, ids, np.random.default_rng(A.seed)); pay, kinds, sec = D.features(L, ids, D.lab, D.l3); nl = L.drop_duplicates(["x", "z"]).groupby("x").size().reindex(ids, fill_value=0).values; log(f"{vw}: {dg(nl)} links; {(np.abs(sec).sum(1) > 0).mean():.0%} have a second order · {MINS()}")
        P = {STEPS[0]: np.eye(NS)[np.full(len(te), top)], STEPS[1]: trees(pay, y, tr, te), STEPS[2]: simple_rule(L, ids, D.lab, tr, te, y), STEPS[3]: trees(np.hstack([pay, kinds]), y, tr, te), STEPS[4]: trees(np.hstack([pay, kinds, sec]), y, tr, te)}
        if vw == VIEWS[1]:                                               # control: shuffle the sectors among clients, rebuild everything
            s2 = D.lab.copy(); q = np.where(s2 < NS)[0]; pm = rng.permutation(q); s2[q] = D.lab[pm]; s3 = D.l3.copy(); s3[q] = D.l3[pm]; _, k2, x2 = D.features(L, ids, s2, s3); P["sectors shuffled"] = trees(np.hstack([pay, k2, x2]), s2[ids], tr, te)
        base = None
        for nm, p in P.items():
            t = s2[ids][te] if nm == "sectors shuffled" else yt; o = np.argsort(-p, 1)[:, :3]; h1, h3 = (o[:, 0] == t).astype(float), (o == t[:, None]).any(1).astype(float); lo, hi = ci(h1); r = dict(view=vw, step=nm, first=h1.mean(), chance=(t == np.bincount(t, minlength=NS).argmax()).mean(), lo=lo, hi=hi, three=h3.mean() if nm != STEPS[0] else np.nan)
            if nm == STEPS[1]: base = h1
            if nm in STEPS[2:]: g = ci(h1 - base); r.update(over_payments=(h1 - base).mean(), g_lo=g[0], g_hi=g[1])
            if nm in STEPS[1:]: sh, ac, cn = surest(p, t, half); r.update(sure_share=sh, sure_right=ac if cn else np.nan)
            R.append(r); log(f"  {nm}: right first time {h1.mean():.1%} · {MINS()}")
        p = P[STEPS[4]]; h = p.argmax(1) == yt; b = np.digitize(nl[te], [2, 3, 6, 11])
        for i, n_ in enumerate(["1", "2", "3 to 5", "6 to 10", "more than 10"]):
            k = b == i
            if k.sum() >= 30: LK.append(dict(view=vw, links=n_, companies=int(k.sum()), payments=(P[STEPS[1]].argmax(1) == yt)[k].mean(), first=h[k].mean(), three=(np.argsort(-p, 1)[:, :3] == yt[:, None]).any(1)[k].mean()))
        for s in range(NS):
            k = yt == s
            if k.sum() >= 30: g = p.argmax(1) == s; SE.append(dict(view=vw, sector=SECTOR[REL.SECS[s]], companies=int(k.sum()), found=h[k].mean(), right_when_named=h[g].mean() if g.sum() >= 10 else np.nan))
    for n_, v in [("steps", R), ("links", LK), ("sectors", SE)]: pd.DataFrame(v).to_csv(OUT / f"outsider_{n_}.csv", index=False)
    pd.DataFrame([dict(month=D.m, clients=len(ids), test=len(te), outside=len(D.out_deg), sure=A.sure)]).to_csv(OUT / "outsider_meta.csv", index=False)


def show():
    R, LK, SE, M = [pd.read_csv(OUT / f"outsider_{x}.csv") for x in ("steps", "links", "sectors", "meta")]; M = M.iloc[0]; pc = lambda v: "—" if pd.isna(v) else f"{v:.1%}"; iv = lambda a, b: "—" if pd.isna(a) else f"{a:.1%} … {b:.1%}"
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for vw in VIEWS:
            q = R[R["view"] == vw]; log(f"{vw} · {int(M['test']):,} hidden companies\n" + pd.DataFrame({"step": q["step"], "right first time": q["first"].map(pc), "95% interval": [iv(*v) for v in q[["lo", "hi"]].values], "in first three": q["three"].map(pc), "over payments only": q["over_payments"].map(pc), "95% interval ": [iv(*v) for v in q[["g_lo", "g_hi"]].values],
                  f"named with {A.sure:.0%} right": q["sure_share"].map(pc), "really right": q["sure_right"].map(pc)}).to_string(index=False))
        q = LK.pivot(index="links", columns="view", values=["companies", "payments", "first", "three"]).reindex(["1", "2", "3 to 5", "6 to 10", "more than 10"]).dropna(how="all"); q = q.apply(lambda c: c.map(lambda v: "—" if pd.isna(v) else f"{v:,.0f}") if c.name[0] == "companies" else c.map(pc)); log("last step by number of links (payments: payments only; first, three: last step)\n" + q.to_string())
        q = SE[SE["view"] == VIEWS[1]].sort_values("found", ascending=False).copy(); q["found"], q["right_when_named"] = q["found"].map(pc), q["right_when_named"].map(pc); log("by sector, as outside (found: share of the sector's companies named correctly; right_when_named: of those given this sector)\n" + q.drop(columns="view").to_string(index=False))
    q = R[R["view"] == VIEWS[1]].set_index("step"); a, b = q.loc[STEPS[4]], q.loc[STEPS[0]]; one = a["first"] >= 2 * b["first"] and a["over_payments"] >= .05 and a["g_lo"] > 0; two = a["sure_share"] >= .10; s = q.loc["sectors shuffled"]; clean = s["first"] <= s["chance"] + .02
    V = [("PASS on both marks" if one and two else "Mark 1 passed, mark 2 not: the links say something, but not enough on their own" if one else "Mark 1 not passed: stop here") + ("" if clean else " · WARNING: the shuffled control is too high, check before using") + ".",
         f"As an outside company would look: right first time {a['first']:.0%}, in the first three {a['three']:.0%}; always guessing the largest sector gives {b['first']:.0%}, payments alone {q.loc[STEPS[1], 'first']:.0%}.",
         f"Partners add {100 * a['over_payments']:.1f} points over payments alone ({100 * a['g_lo']:.1f} to {100 * a['g_hi']:.1f}); second order adds {100 * (a['first'] - q.loc[STEPS[3], 'first']):.1f} of them.",
         f"Surest guesses: {a['sure_share']:.0%} of the companies can be named with {a['sure_right']:.0%} right." if a["sure_share"] > 0 else f"No group of companies can be named with {A.sure:.0%} right.", f"Control: with sectors shuffled {s['first']:.1%}, chance {s['chance']:.1%}."]
    log("in short:\n  " + "\n  ".join(V)); report(R, LK, M, V)


def report(R, LK, M, V):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    C1, C2, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"; FIG = []
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight", "axes.axisbelow": True})
    def save(f, k, t, c): b = io.BytesIO(); f.savefig(b, format="png"); plt.close(f); (OUT / f"fig_{k}.png").write_bytes(b.getvalue()); FIG.append((t, c, base64.b64encode(b.getvalue()).decode()))
    st = STEPS + ["sectors shuffled"]; y = np.arange(len(st))[::-1]; fig, a = plt.subplots(figsize=(7.6, 3.4))
    for vw, c, off in zip(VIEWS, [C2, C1], [.16, -.16]):
        q = R[R["view"] == vw].set_index("step").reindex(st); a.barh(y + off, 100 * q["first"], height=.28, color=c, label=vw)
        for yi, v in zip(y + off, 100 * q["first"]):
            if np.isfinite(v): a.annotate(f"{v:.0f}%", (v, yi), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    a.set_yticks(y); a.set_yticklabels(st, color=INK); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.grid(axis="x", color=GRID, lw=.6); a.set_xlabel("sector right first time, %"); a.margins(x=.1); a.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0, fontsize=8.5); save(fig, "steps", "How often the industry of a hidden company is named correctly", "Each step adds one kind of information. Blue: with as few links as a real outside business.")
    q = LK[LK["view"] == VIEWS[1]]; x = np.arange(len(q)); fig, a = plt.subplots(figsize=(6.4, 2.9)); a.plot(x, 100 * q["first"], color=C1, lw=2, marker="o", ms=7, mec="white", label="all steps"); a.plot(x, 100 * q["payments"], color="#9c9c9c", lw=2, marker="o", ms=7, mec="white", label="payments only"); a.set_xticks(x); a.set_xticklabels(q["links"]); a.set_xlabel("PNC clients the company deals with"); a.set_ylabel("right first time, %"); a.set_ylim(0); a.grid(axis="y", color=GRID, lw=.6); a.legend(fontsize=8.5, loc="upper left"); save(fig, "links", "More links, better guess?", "Hidden companies seen as outsiders, by the number of PNC clients they deal with.")
    ul = lambda v: "<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in v) + "</ul>"; figs = "".join(f"<figure><figcaption class='t'>Figure {i} · {html.escape(t)}</figcaption><img alt='{html.escape(t)}' src='data:image/png;base64,{b}'><figcaption>{html.escape(c)}</figcaption></figure>" for i, (t, c, b) in enumerate(FIG, 1))
    cav = ["The hidden companies are PNC clients. Real outsiders may differ in ways that cannot be tested here; the next check is outside accounts whose name matches a client.", "Only links of $120,000 or more in 12 months are seen.", "Names are not used. A company's name often gives its business away, so the network has to add to it to be useful.", "No real outside company was scored; doing that for prospecting needs the permissible-use review first."]
    css = "body{font-family:Segoe UI,Arial,sans-serif;color:#191919;max-width:960px;margin:32px auto;padding:0 20px;line-height:1.5}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}.s{color:#666;font-size:13px}figure{margin:22px 0 30px}img{max-width:100%}figcaption{color:#666;font-size:12.5px}figcaption.t{color:#191919;font-weight:600;font-size:14px;margin-bottom:6px}"
    (OUT / "outsider_report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>PKG · The outsider test</title><style>{css}</style></head><body><h1>Can we name a company's industry from its payment links alone?</h1><div class='s'>PKG embedding track · {M['month']} · generated {datetime.date.today()} · Internal: sector-level numbers only</div><h2>Summary</h2>{ul(V)}<h2>Figures</h2>{figs}<h2>Limits</h2>{ul(cav)}</body></html>", encoding="utf-8"); log(f"report: {(OUT / 'outsider_report.html').resolve()}")


if not A.figs_only: measure()
show(); log(f"done in {MINS()} → {OUT.resolve()}")
