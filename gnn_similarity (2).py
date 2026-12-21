"""PKG embedding track · item 34: are similar customers found one step away or two?

For each industry sector, compares how often a customer's neighbours share its sector:
  first order   customers it pays or is paid by directly (PNC-to-PNC links, both directions)
  second order  customers that share a common node Z: a counterparty outside PNC, another PNC customer, or (when the export
                holds common_pnc_out, from pkg_gnn_common_nodes.ipynb) a PNC power id outside the population, weighted
                Adamic–Adar style (a common node counts 1 / log(its number of customers), hubs above --hub_max customers
                left out), top --k per customer, direct partners left out. Kinds: through any common node ("either"),
                through a counterparty only, through a PNC customer only, through a PNC power id outside the population only,
                through the population's own nodes only (no outside power ids), shared payees (both pay Z), shared payers (Z pays both).
  third order   two steps over the customer links above (direct then shared, shared then direct, shared then shared, and
                all three together), as a random walk: each step split by weight; customers already reached at first or
                second order left out; top --k per customer. (Direct then direct, A–Z–B through a PNC customer Z, is second order.)
  NAICS depth   at two to six digits: the share of each order's neighbours (equal count) with the customer's exact code,
                and its lift, overall and by two-digit sector: how fine the likeness goes.
  equal count   the --k_eq strongest neighbours at each order, on customers that have all three, so the orders compare fairly.
  embedding     (optional, --emb) the k nearest customers by cosine in an embedding folder: does the GNN already find them?
Each share is set against the sector's share of all customers (lift = share ÷ base share; 1 = no better than chance).
Read per sector: first-order lift > second-order lift → partners look alike (supply chain); the reverse → peers are
found through shared counterparties (the insurer case). Customers with both kinds of neighbours are also compared alone.

No model is trained. Reads the data export (edges_cp, edges_cc, labels_naics). No ids are printed or written.

Run:  python gnn_similarity.py
      python gnn_similarity.py --emb ../metrics/gnn/m1_mt_s13/embeddings
Output: the job log, sim_sector_l2.csv, sim_sector_l3.csv, sim_overall.csv, sim_mix_l2.csv, sim_lift_l2.png and
        sim_lift_by_order_l2.png, sim_naics_depth.csv and sim_naics_depth.png in --out.
"""
import argparse, pathlib, time
import numpy as np, pandas as pd
import scipy.sparse as sp
from gnn_common import log, read, manifest, mi_of, ym_of

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2")
ap.add_argument("--out", default="../metrics/gnn/similarity")
ap.add_argument("--months", default="", help="comma-separated YYYY-MM; default: the last month and 12 months before")
ap.add_argument("--k", type=int, default=20, help="second-order and embedding neighbours kept per customer")
ap.add_argument("--hub_max", type=int, default=200, help="counterparties with more customers than this are left out")
ap.add_argument("--min_sector", type=int, default=200, help="smallest sector shown (customers with a known sector)")
ap.add_argument("--block_cost", type=float, default=4e7, help="work per block of the sparse product (memory guard)")
ap.add_argument("--emb", action="append", default=[], help="embeddings folder (optional, repeatable)")
ap.add_argument("--k_eq", type=int, default=4, help="neighbours per customer in the equal-count comparison of the three orders")
A = ap.parse_args()
t0 = time.time()
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
MF = manifest(A.data)
months = [m.strip() for m in A.months.split(",") if m.strip()] or \
    [m for m in (ym_of(mi_of(MF["months"][-1]) - 12), MF["months"][-1]) if m in MF["months"]]

# ── sectors: two-digit NAICS with the combined codes, and three-digit subsectors ──
SECTOR = {"11": "Agriculture", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
          "31-33": "Manufacturing", "42": "Wholesale", "44-45": "Retail", "48-49": "Transport and warehousing",
          "51": "Information", "52": "Finance and insurance", "53": "Real estate", "54": "Professional services",
          "55": "Holding companies", "56": "Admin and support", "61": "Education", "62": "Health care",
          "71": "Arts and recreation", "72": "Accommodation and food", "81": "Other services", "92": "Public administration"}
MERGE = {"31": "31-33", "32": "31-33", "33": "31-33", "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}
NAI = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet")
NAI["naics"] = NAI.naics.astype(str).str.extract(r"^(\d{2,6})")[0]
NAI["l2"] = NAI.naics.str[:2].map(lambda c: MERGE.get(c, c) if isinstance(c, str) else None)
NAI.loc[~NAI.l2.isin(SECTOR), "l2"] = None                          # placeholders and unknown codes
NAI["l3"] = np.where(NAI.l2.notna() & (NAI.naics.str.len() >= 3), NAI.naics.str[:3], None)
for d in (4, 5, 6):                                                 # finer codes, where the customer has them
    NAI[f"l{d}"] = np.where(NAI.l2.notna() & (NAI.naics.str.len() >= d), NAI.naics.str[:d], None)
LEVELS = ["l2", "l3", "l4", "l5", "l6"]
NAI = NAI.dropna(subset=["l2"])[["node_id"] + LEVELS].drop_duplicates("node_id")
log(f"similarity · months {', '.join(months)} · {len(NAI):,} customers with a known sector · k {A.k} · hubs above {A.hub_max} left out")


def lab(level, s):
    return f"{s} {SECTOR.get(s, '')}".strip() if level == "l2" else s


def topk_rows(S, k):
    """Top k columns per row of a CSR matrix (values kept), as (row, col, value) arrays."""
    S = S.tocsr(); S.sum_duplicates()
    r, c, v = [], [], []
    ip, ix, dv = S.indptr, S.indices, S.data
    for i in range(S.shape[0]):
        a, b = ip[i], ip[i + 1]
        if a == b: continue
        if b - a > k:
            j = np.argpartition(-dv[a:b], k - 1)[:k] + a
        else:
            j = np.arange(a, b)
        r.append(np.full(len(j), i, np.int64)); c.append(ix[j]); v.append(dv[j])
    if not r: return np.array([], np.int64), np.array([], np.int64), np.array([])
    return np.concatenate(r), np.concatenate(c), np.concatenate(v)


def second_order(e, n, direct):
    """Adamic–Adar weighted shared common nodes (column cp_id: counterparty or PNC customer key), top k per customer,
    direct partners and self removed."""
    cp_deg = e.groupby("cp_id").node_id.nunique()
    keep = cp_deg[(cp_deg >= 2) & (cp_deg <= A.hub_max)]
    e = e[e.cp_id.isin(keep.index)]
    if e.empty: return pd.DataFrame(columns=["i", "j", "w"])
    cps = keep.index.values; cpos = pd.Series(np.arange(len(cps)), index=cps)
    rows, cols = e.node_id.values, cpos.loc[e.cp_id.values].values
    M = sp.csr_matrix((np.ones(len(e), np.float32), (rows, cols)), shape=(n, len(cps)))
    M.data[:] = 1.0                                                  # several streams to one counterparty count once
    wt = (1.0 / np.log(keep.values.astype(float))).astype(np.float32)  # Adamic–Adar: deg ≥ 2, so log ≥ 0.69
    R = (M @ sp.diags(wt)).T.tocsr()                                 # counterparties × customers, weighted
    cost = np.asarray(M @ keep.values.astype(np.float64)).ravel()  # pairs a row produces
    out, i0 = [], 0
    while i0 < n:
        cs = np.cumsum(cost[i0:]); i1 = i0 + max(1, int(np.searchsorted(cs, A.block_cost)))
        S = (M[i0:i1] @ R).tocsr()
        r, c, v = topk_rows(S, A.k + 1)
        r = r + i0; ok = (r != c)
        out.append(pd.DataFrame({"i": r[ok], "j": c[ok], "w": v[ok]}))
        i0 = i1
    P = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["i", "j", "w"])
    if len(direct):
        P = P.merge(direct.assign(d=1), on=["i", "j"], how="left"); P = P[P.d.isna()].drop(columns="d")
    P = P.sort_values(["i", "w"], ascending=[True, False]).groupby("i").head(A.k)
    return P


def walk(P, n):
    """Row-normalised customer-to-customer step (weights split over a customer's neighbours)."""
    M = sp.csr_matrix((P.w.values.astype(np.float64), (P.i.values.astype(np.int64), P.j.values.astype(np.int64))), shape=(n, n))
    s_ = np.asarray(M.sum(1)).ravel(); s_[s_ == 0] = 1.0
    return (sp.diags(1.0 / s_) @ M).tocsr()


def pure_top(S, near, k):
    """Top k per customer of a two-step score, self and customers already reached at first or second order left out."""
    r, c, v = topk_rows(S, 3 * k)
    P = pd.DataFrame({"i": r, "j": c, "w": v}); P = P[P.i != P.j]
    P = P.merge(near.assign(d=1), on=["i", "j"], how="left"); P = P[P.d.isna()].drop(columns="d")
    return P.sort_values(["i", "w"], ascending=[True, False]).groupby("i").head(k)


def capk(P, k):
    return P.sort_values(["i", "w"], ascending=[True, False]).groupby("i").head(k) if len(P) else P


def embedding_knn(m, nodes):
    """k nearest customers by cosine among the customers with a known sector, in month m."""
    res = {}
    for f in A.emb:
        p = pathlib.Path(f)
        E = read(p.parent, p.name, months=[m])
        if E.empty: log(f"{p.parent.name}: no embeddings for {m}"); continue
        ec = [c for c in E.columns if c.startswith("e") and c[1:].isdigit()]
        E = E[E.node_id.isin(nodes)].drop_duplicates("node_id")
        X = E[ec].values.astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True).clip(1e-6)
        ids = E.node_id.values; rr, cc = [], []
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            T = torch.from_numpy(X).to(dev)
            for a in range(0, len(X), 4096):
                s = T[a:a + 4096] @ T.T
                s[torch.arange(s.shape[0]), torch.arange(a, a + s.shape[0])] = -2
                j = torch.topk(s, A.k, dim=1).indices.cpu().numpy()
                rr.append(np.repeat(np.arange(a, a + len(j)), A.k)); cc.append(j.ravel())
        except ImportError:
            for a in range(0, len(X), 2048):
                s = X[a:a + 2048] @ X.T
                s[np.arange(s.shape[0]), np.arange(a, a + s.shape[0])] = -2
                j = np.argpartition(-s, A.k, axis=1)[:, :A.k]
                rr.append(np.repeat(np.arange(a, a + len(j)), A.k)); cc.append(j.ravel())
        r, c = np.concatenate(rr), np.concatenate(cc)
        res[p.parent.name] = pd.DataFrame({"i": ids[r], "j": ids[c], "w": 1.0})
    return res


def shares(P, lev, name):
    """Per customer: weighted share of its neighbours in its own sector (neighbours with a known sector only)."""
    if P is None or len(P) == 0: return pd.DataFrame(columns=["i", name])
    Q = P.merge(SEC.rename(columns={"node_id": "i", lev: "si"})[["i", "si"]], on="i") \
         .merge(SEC.rename(columns={"node_id": "j", lev: "sj"})[["j", "sj"]], on="j")
    Q = Q[Q.si.notna() & Q.sj.notna()]
    Q["same"] = (Q.si == Q.sj) * Q.w
    g = Q.groupby("i").agg(s=("same", "sum"), w=("w", "sum"))
    return (g.s / g.w).rename(name).reset_index()


ALL, OVR, MIX, DEP, MIXF = [], [], [], [], []
for m in months:
    tm = time.time()
    cp = read(A.data, "edges_cp", columns=["node_id", "cp_id", "dir_in"], months=[m])
    cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id", "a0_log", "s12_log"], months=[m])
    n = int(max(cp.node_id.max() if len(cp) else 0, cc.node_id.max() if len(cc) else 0,
                cc.dst_node_id.max() if len(cc) else 0, NAI.node_id.max())) + 1
    active = np.union1d(cp.node_id.unique(), np.union1d(cc.node_id.unique(), cc.dst_node_id.unique()))
    SEC = NAI[NAI.node_id.isin(active)].copy()
    # first order: both directions, one row per pair; weight = 12-month dollars (count-weighted too)
    D = pd.concat([cc.rename(columns={"node_id": "i", "dst_node_id": "j"}),
                   cc.rename(columns={"node_id": "j", "dst_node_id": "i"})])[["i", "j", "s12_log"]]
    D = D[D.i != D.j]; D["usd"] = np.expm1(D.s12_log.astype(float))
    D = D.groupby(["i", "j"], as_index=False).usd.sum()
    direct = D[["i", "j"]]
    NB = {"first order": D.assign(w=1.0)[["i", "j", "w"]], "first order ($)": D.rename(columns={"usd": "w"})[["i", "j", "w"]]}
    # common nodes: counterparties outside PNC, and PNC customers (keys after the counterparty ids);
    # dir_in = 1 when Z pays the customer, 0 when the customer pays Z
    off = int(cp.cp_id.max()) + 1 if len(cp) else 0
    zc = pd.concat([pd.DataFrame({"node_id": cc.node_id.values, "cp_id": off + cc.dst_node_id.values, "dir_in": 0}),
                    pd.DataFrame({"node_id": cc.dst_node_id.values, "cp_id": off + cc.node_id.values, "dir_in": 1})])
    zc = zc[zc.node_id != zc.cp_id - off]
    parts = [cp[["node_id", "cp_id", "dir_in"]].assign(via="cp"), zc.assign(via="pnc")]
    has_out = (pathlib.Path(A.data) / "common_pnc_out" / f"month={m}").exists()
    if has_out:                                                      # PNC power ids outside the population (keys after customers)
        po = read(A.data, "common_pnc_out", columns=["node_id", "ck", "dir_in"], months=[m])
        off2 = off + n + 1
        parts.append(pd.DataFrame({"node_id": po.node_id.values, "cp_id": off2 + po.ck.values.astype(np.int64),
                                   "dir_in": po.dir_in.values}).assign(via="pnc_out"))
    common = pd.concat(parts, ignore_index=True)
    common["cp_id"] = common.cp_id.astype(np.int64)
    kinds2 = [("second order, either", None), ("second order, via counterparty", "cp"), ("second order, via PNC customer", "pnc")]
    if has_out:
        kinds2 += [("second order, via PNC outside population", "pnc_out"), ("second order, population only", ("cp", "pnc"))]
    kinds2 += [("second order, shared payees", 0), ("second order, shared payers", 1)]
    for kind, sel in kinds2:
        e = (common if sel is None else common[common.via == sel] if isinstance(sel, str)
             else common[common.via.isin(sel)] if isinstance(sel, tuple) else common[common.dir_in == sel])
        NB[kind] = second_order(e[["node_id", "cp_id"]].drop_duplicates(), n, direct)
    # third order: two steps over direct and shared-counterparty links
    W1, W2 = walk(NB["first order ($)"], n), walk(NB["second order, either"], n)
    near = pd.concat([direct, NB["second order, either"][["i", "j"]]]).drop_duplicates()
    paths = {"direct-shared": W1 @ W2, "shared-direct": W2 @ W1, "shared-shared": W2 @ W2}
    for name, S in paths.items():
        NB[f"third order, {name}"] = pure_top(S, near, A.k)
    NB["third order, any"] = pure_top(sum(paths.values()), near, A.k)
    del W1, W2, paths
    # equal count: the k_eq strongest neighbours at each order
    NB["eq: first"] = capk(NB["first order ($)"], A.k_eq)
    NB["eq: second"] = capk(NB["second order, either"], A.k_eq)
    NB["eq: third"] = capk(NB["third order, any"], A.k_eq)
    NB.update({f"embedding {k}": v for k, v in embedding_knn(m, SEC.node_id.values).items()})
    log(f"{m}: {len(SEC):,} active customers with a sector · " +
        " · ".join(f"{k}: {P.i.nunique() if len(P) else 0:,} customers, {len(P):,} pairs" for k, P in NB.items()))

    for lev in ["l2", "l3"]:
        C = SEC[["node_id", lev]].rename(columns={"node_id": "i", lev: "sec"}).dropna()
        base = C.sec.value_counts(normalize=True).rename("base")
        for k, P in NB.items():
            C = C.merge(shares(P, lev, k), on="i", how="left")
        both = C["first order"].notna() & C["second order, either"].notna()
        kinds = list(NB)
        g = C.groupby("sec")
        T = pd.DataFrame({"customers": g.size()}).join(base)
        for k in kinds:
            T[f"has: {k}"] = g[k].apply(lambda s: s.notna().mean())
            T[f"same: {k}"] = g[k].mean()
            T[f"lift: {k}"] = T[f"same: {k}"] / T.base
        T["both: first lift"] = C[both].groupby("sec")["first order"].mean() / T.base
        T["both: second lift"] = C[both].groupby("sec")["second order, either"].mean() / T.base
        T["both: customers"] = C[both].groupby("sec").size()
        all3 = C["eq: first"].notna() & C["eq: second"].notna() & C["eq: third"].notna()
        T["all3: customers"] = C[all3].groupby("sec").size()
        for o_ in ["first", "second", "third"]:
            T[f"all3: {o_} lift"] = C[all3].groupby("sec")[f"eq: {o_}"].mean() / T.base
        fresh = C["first order"].isna() & C["second order, either"].isna()
        T["new: customers without 1st or 2nd"] = C[fresh].groupby("sec").size()
        T["new: reached at 3rd"] = C[fresh].groupby("sec")["third order, any"].apply(lambda s_: s_.notna().mean())
        T["new: lift at 3rd"] = C[fresh].groupby("sec")["third order, any"].mean() / T.base
        T["closer"] = np.where(T["both: second lift"] > T["both: first lift"] * 1.1, "second order",
                               np.where(T["both: first lift"] > T["both: second lift"] * 1.1, "first order", "similar"))
        T = T[T.customers >= (A.min_sector if lev == "l2" else max(A.min_sector, 300))].sort_values("customers", ascending=False)
        T.insert(0, "sector", [lab(lev, s) for s in T.index]); T.insert(0, "month", m); T.insert(0, "level", lev)
        ALL.append(T.reset_index(drop=True))
        if lev == "l2":
            o = {"month": m, "customers": len(C)}
            for k in kinds:
                o[f"has: {k}"] = C[k].notna().mean()
                o[f"lift: {k}"] = (C[k] / C.sec.map(base)).mean()          # mean per-customer lift over chance
            o["both: customers"] = int(both.sum())
            o["both: first lift"] = (C.loc[both, "first order"] / C.loc[both, "sec"].map(base)).mean()
            o["both: second lift"] = (C.loc[both, "second order, either"] / C.loc[both, "sec"].map(base)).mean()
            all3 = C["eq: first"].notna() & C["eq: second"].notna() & C["eq: third"].notna()
            o["all3: customers"] = int(all3.sum())
            for o_ in ["first", "second", "third"]:
                o[f"all3: {o_} lift (k_eq)"] = (C.loc[all3, f"eq: {o_}"] / C.loc[all3, "sec"].map(base)).mean()
            fresh = C["first order"].isna() & C["second order, either"].isna()
            o["new: customers without 1st or 2nd"] = int(fresh.sum())
            o["new: share reached at 3rd"] = C.loc[fresh, "third order, any"].notna().mean()
            o["new: lift at 3rd"] = (C.loc[fresh, "third order, any"] / C.loc[fresh, "sec"].map(base)).mean()
            OVR.append(o)
            # which sector a customer's neighbours mostly come from (two-digit, first vs second order)
            for k in ["first order", "second order, either", "third order, any"]:
                P = NB[k]
                if len(P) == 0: continue
                Q = P.merge(SEC.rename(columns={"node_id": "i", "l2": "si"})[["i", "si"]], on="i") \
                     .merge(SEC.rename(columns={"node_id": "j", "l2": "sj"})[["j", "sj"]], on="j")
                q = Q.groupby(["si", "sj"]).w.sum().rename("w").reset_index()
                q["share"] = q.w / q.groupby("si").w.transform("sum")
                MIXF.append(q.assign(kind=k, month=m)[["month", "kind", "si", "sj", "share"]])
                q = q.sort_values(["si", "share"], ascending=[True, False]).groupby("si").head(3)
                q["kind"] = k; q["month"] = m
                MIX.append(q[["month", "kind", "si", "sj", "share"]])
    # NAICS depth: equal-count neighbours, customers with all three orders (at two digits)
    C2 = SEC[["node_id", "l2"]].rename(columns={"node_id": "i", "l2": "s2"})
    for k in ["eq: first", "eq: second", "eq: third"]: C2 = C2.merge(shares(NB[k], "l2", k), on="i", how="left")
    keep = C2.dropna(subset=["eq: first", "eq: second", "eq: third"])[["i", "s2"]]
    for lev in LEVELS:
        C = keep.merge(SEC[["node_id", lev]].rename(columns={"node_id": "i", lev: "code"}), on="i").dropna(subset=["code"])
        base = SEC[lev].value_counts(normalize=True)
        for o_ in ["first", "second", "third"]:
            sh = shares(NB[f"eq: {o_}"], lev, "same")
            Q = C.merge(sh, on="i", how="left"); Q["lift"] = Q.same / Q.code.map(base)
            row = dict(month=m, level=lev, order=o_, customers=int(Q.same.notna().sum()), same=Q.same.mean(), lift=Q.lift.mean())
            DEP.append(dict(row, sector="all"))
            for s2, q in Q.groupby("s2"):
                DEP.append(dict(row, sector=s2, customers=int(q.same.notna().sum()), same=q.same.mean(), lift=q.lift.mean()))
    log(f"{m}: done in {(time.time() - tm) / 60:.1f} min")

R = pd.concat(ALL, ignore_index=True); R.drop(columns=[]).to_csv(OUT / "sim_sector_all.csv", index=False)
for lev in ["l2", "l3"]: R[R.level == lev].to_csv(OUT / f"sim_sector_{lev}.csv", index=False)
O = pd.DataFrame(OVR); O.to_csv(OUT / "sim_overall.csv", index=False)
DP = pd.DataFrame(DEP); DP.to_csv(OUT / "sim_naics_depth.csv", index=False)
if MIXF:
    XF = pd.concat(MIXF, ignore_index=True)
    XF.rename(columns={"si": "from_code", "sj": "to_code"}).to_csv(OUT / "sim_mix_full_l2.csv", index=False)
(OUT / "sim_run.json").write_text(__import__("json").dumps({"months": months, "k": A.k, "k_eq": A.k_eq, "hub_max": A.hub_max,
                                                            "emb": [pathlib.Path(e).parent.name for e in A.emb]}))
X = pd.concat(MIX, ignore_index=True) if MIX else pd.DataFrame()
if len(X):
    X["from"] = [lab("l2", s) for s in X.si]; X["to"] = [lab("l2", s) for s in X.sj]
    X.drop(columns=["si", "sj"]).to_csv(OUT / "sim_mix_l2.csv", index=False)

f2 = lambda v: f"{v:.2f}"; pc = lambda v: f"{v:.0%}"
with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
    o = O.copy()
    log("overall (lift = share of neighbours in the customer's own sector ÷ that sector's share; 1 = chance):\n" +
        o.T.to_string(header=False, float_format=f2))
    last = months[-1]
    for lev, title in [("l2", "two-digit sectors"), ("l3", "three-digit subsectors")]:
        t = R[(R.level == lev) & (R.month == last)]
        cols = ["sector", "customers", "base", "lift: first order", "lift: first order ($)", "lift: second order, either",
                "lift: second order, via counterparty", "lift: second order, via PNC customer",
                "lift: second order, via PNC outside population", "lift: second order, population only",
                "lift: second order, shared payees", "lift: second order, shared payers"] + \
               [c for c in t.columns if c.startswith("lift: embedding")] + \
               ["has: first order", "has: second order, either", "both: customers", "both: first lift", "both: second lift", "closer"]
        t = t[[c for c in cols if c in t.columns]].copy()
        t.columns = [c.replace("lift: ", "").replace("second order", "2nd").replace("first order", "1st").replace("via counterparty", "via cpty").replace("via PNC customer", "via PNC").replace("via PNC outside population", "via PNC out").replace("population only", "pop only") for c in t.columns]
        log(f"{title}, {last} (lift over chance; has = share of customers with such neighbours; both = customers with both):\n" +
            t.to_string(index=False, float_format=f2, formatters={"base": pc, "has: 1st": pc, "has: 2nd, either": pc}))
    t = R[(R.level == "l2") & (R.month == last)]
    cols = ["sector", "customers", "has: first order", "has: second order, either", "has: third order, any",
            "lift: third order, any", "lift: third order, direct-shared",
            "lift: third order, shared-direct", "lift: third order, shared-shared",
            "all3: customers", "all3: first lift", "all3: second lift", "all3: third lift",
            "new: customers without 1st or 2nd", "new: reached at 3rd", "new: lift at 3rd"]
    t = t[[c for c in cols if c in t.columns]].copy()
    t.columns = [c.replace("third order", "3rd").replace("second order", "2nd").replace("first order", "1st")
                  .replace("lift: ", "").replace("customers without 1st or 2nd", "without 1st/2nd") for c in t.columns]
    log(f"third order, two-digit sectors, {last} (all3 = customers with all three orders, {A.k_eq} strongest neighbours each; "
        f"new = customers with no 1st or 2nd neighbour):\n" +
        t.to_string(index=False, float_format=f2, formatters={c: pc for c in t.columns if c.startswith("has") or c == "new: reached at 3rd"}))
    if len(DP):
        d = DP[(DP.month == last) & (DP.sector == "all")].copy()
        d["digits"] = d.level.str[1]
        w = d.pivot_table(index="digits", columns="order", values=["same", "lift"]).reindex(columns=["first", "second", "third"], level=1)
        w.columns = [f"{a} {b}" for a, b in w.columns]
        log(f"NAICS depth, {last}: share of the {A.k_eq} strongest neighbours with the customer's exact code, and lift over chance "
            f"(customers with all three orders):\n" + w.to_string(float_format=f2))
        d = DP[(DP.month == last) & (DP.sector != "all")].copy()
        d["col"] = d.order.str[:3] + " " + d.level.str[1] + "d"
        w = d.pivot_table(index="sector", columns="col", values="same")
        w = w[[f"{o_} {n_}d" for o_ in ["fir", "sec", "thi"] for n_ in "23456" if f"{o_} {n_}d" in w.columns]]
        w.columns = [c.replace("fir", "1st").replace("sec", "2nd").replace("thi", "3rd") for c in w.columns]
        w.insert(0, "customers", d[d.level == "l2"].groupby("sector").customers.max())
        w = w[w.customers >= A.min_sector].sort_values("customers", ascending=False)
        w.index = [lab("l2", s_) for s_ in w.index]
        log(f"NAICS depth by sector, {last}: share of neighbours with the customer's exact code at 2 to 6 digits:\n" +
            w.to_string(formatters={c: pc for c in w.columns if c != "customers"}))
    if len(X):
        x = X[X.month == last].copy()
        x = x.assign(top=x["to"] + " " + (x.share * 100).round(0).astype(int).astype(str) + "%") \
             .groupby(["kind", "from"]).top.apply(" · ".join).unstack("kind")
        log(f"where neighbours come from, {last} (top three sectors by weight):\n" + x.to_string())

# ── one chart: first-order against second-order lift per sector, customers with both kinds ──
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = R[(R.level == "l2") & (R.month == months[-1])].dropna(subset=["both: first lift", "both: second lift"])
    fig, ax = plt.subplots(figsize=(8, 7), dpi=130)
    fx, fy = t["both: first lift"].clip(lower=0.05), t["both: second lift"].clip(lower=0.05)   # log axes: zero shown at 0.05
    lim = [min(fx.min(), fy.min(), 1) * 0.8, max(fx.max(), fy.max(), 2) * 1.25]
    ax.plot(lim, lim, color="#b8b8b8", lw=1, zorder=1)
    ax.axhline(1, color="#dddddd", lw=0.8, ls="--", zorder=0); ax.axvline(1, color="#dddddd", lw=0.8, ls="--", zorder=0)
    ax.scatter(fx, fy, s=np.sqrt(t["both: customers"]) * 2.5,
               color="#2a6fdb", alpha=0.75, edgecolor="white", linewidth=1.5, zorder=2)
    for _, r in t.iterrows():
        ax.annotate(r.sector, (max(r["both: first lift"], 0.05), max(r["both: second lift"], 0.05)), fontsize=7.5, color="#333",
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    from matplotlib.ticker import FuncFormatter
    for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("first order: lift of direct partners in the same sector"); ax.set_ylabel("second order: lift of customers sharing counterparties")
    ax.set_title(f"Same-sector neighbours, {months[-1]} (customers with both kinds; above the line = second order closer)", fontsize=9)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(color="#eeeeee", lw=0.6); fig.tight_layout(); fig.savefig(OUT / "sim_lift_l2.png"); plt.close(fig)
except Exception as ex:
    log(f"chart skipped: {ex}")
try:
    t = R[(R.level == "l2") & (R.month == months[-1])].dropna(subset=["all3: first lift", "all3: second lift", "all3: third lift"])
    t = t.sort_values("customers", ascending=False)
    nc = 5; nr = int(np.ceil(len(t) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(12, 2.3 * nr), dpi=130, sharex=True)
    axs = np.atleast_1d(axs).ravel()
    for ax, (_, r) in zip(axs, t.iterrows()):
        y = [r["all3: first lift"], r["all3: second lift"], r["all3: third lift"]]
        ax.plot([1, 2, 3], y, color="#2a6fdb", lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
        ax.axhline(1, color="#cccccc", lw=0.8, ls="--")
        ax.set_title(r.sector, fontsize=8); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1st", "2nd", "3rd"], fontsize=7)
        ax.set_ylim(0, max(y) * 1.2); ax.tick_params(labelsize=7)
        for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
    for ax in axs[len(t):]: ax.axis("off")
    fig.suptitle(f"Same-sector lift by order, {months[-1]} ({A.k_eq} strongest neighbours at each order; customers with all three; 1 = chance)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "sim_lift_by_order_l2.png"); plt.close(fig)
except Exception as ex:
    log(f"order chart skipped: {ex}")
try:
    d = DP[(DP.month == months[-1]) & (DP.sector == "all")].copy(); d["digits"] = d.level.str[1].astype(int)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=130)
    for o_, col in [("first", "#2a6fdb"), ("second", "#e07b39"), ("third", "#7a7a7a")]:
        q = d[d.order == o_].sort_values("digits")
        ax.plot(q.digits, q.same * 100, color=col, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{o_} order", (q.digits.iloc[-1], q.same.iloc[-1] * 100), xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color=col, va="center")
    ax.set_xticks([2, 3, 4, 5, 6]); ax.set_xlabel("NAICS digits"); ax.set_ylabel("neighbours with the same code (%)")
    ax.set_xlim(1.8, 6.9); ax.set_ylim(0, None)
    ax.set_title(f"How fine the likeness goes, {months[-1]} ({A.k_eq} strongest neighbours, customers with all three orders)", fontsize=9)
    for s_ in ["top", "right"]: ax.spines[s_].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.6); fig.tight_layout(); fig.savefig(OUT / "sim_naics_depth.png"); plt.close(fig)
except Exception as ex:
    log(f"depth chart skipped: {ex}")
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
