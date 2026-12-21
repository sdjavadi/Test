"""PKG embedding track · item 34: are similar customers found one step away or two?

For each industry sector, compares how often a customer's neighbours share its sector:
  first order   customers it pays or is paid by directly (PNC-to-PNC links, both directions)
  second order  customers that share its counterparties outside PNC, weighted Adamic–Adar style (a shared counterparty
                counts 1 / log(its number of customers), hubs above --hub_max customers left out), top --k per customer,
                direct partners left out. Three kinds: shared payees (both pay Z), shared payers (Z pays both), either.
  embedding     (optional, --emb) the k nearest customers by cosine in an embedding folder: does the GNN already find them?
Each share is set against the sector's share of all customers (lift = share ÷ base share; 1 = no better than chance).
Read per sector: first-order lift > second-order lift → partners look alike (supply chain); the reverse → peers are
found through shared counterparties (the insurer case). Customers with both kinds of neighbours are also compared alone.

No model is trained. Reads the data export (edges_cp, edges_cc, labels_naics). No ids are printed or written.

Run:  python gnn_similarity.py
      python gnn_similarity.py --emb ../metrics/gnn/m1_mt_s13/embeddings
Output: the job log, sim_sector_l2.csv, sim_sector_l3.csv, sim_overall.csv, sim_mix_l2.csv and sim_lift_l2.png in --out.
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
NAI = NAI.dropna(subset=["l2"])[["node_id", "l2", "l3"]].drop_duplicates("node_id")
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
    """Adamic–Adar weighted shared counterparties, top k per customer, direct partners and self removed."""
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


ALL, OVR, MIX = [], [], []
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
    for kind, sel in [("second order, either", None), ("second order, shared payees", 0), ("second order, shared payers", 1)]:
        e = cp if sel is None else cp[cp.dir_in == sel]
        NB[kind] = second_order(e[["node_id", "cp_id"]].drop_duplicates(), n, direct)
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
            OVR.append(o)
            # which sector a customer's neighbours mostly come from (two-digit, first vs second order)
            for k in ["first order", "second order, either"]:
                P = NB[k]
                if len(P) == 0: continue
                Q = P.merge(SEC.rename(columns={"node_id": "i", "l2": "si"})[["i", "si"]], on="i") \
                     .merge(SEC.rename(columns={"node_id": "j", "l2": "sj"})[["j", "sj"]], on="j")
                q = Q.groupby(["si", "sj"]).w.sum().rename("w").reset_index()
                q["share"] = q.w / q.groupby("si").w.transform("sum")
                q = q.sort_values(["si", "share"], ascending=[True, False]).groupby("si").head(3)
                q["kind"] = k; q["month"] = m
                MIX.append(q[["month", "kind", "si", "sj", "share"]])
    log(f"{m}: done in {(time.time() - tm) / 60:.1f} min")

R = pd.concat(ALL, ignore_index=True); R.drop(columns=[]).to_csv(OUT / "sim_sector_all.csv", index=False)
for lev in ["l2", "l3"]: R[R.level == lev].to_csv(OUT / f"sim_sector_{lev}.csv", index=False)
O = pd.DataFrame(OVR); O.to_csv(OUT / "sim_overall.csv", index=False)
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
                "lift: second order, shared payees", "lift: second order, shared payers"] + \
               [c for c in t.columns if c.startswith("lift: embedding")] + \
               ["has: first order", "has: second order, either", "both: customers", "both: first lift", "both: second lift", "closer"]
        t = t[[c for c in cols if c in t.columns]].copy()
        t.columns = [c.replace("lift: ", "").replace("second order", "2nd").replace("first order", "1st") for c in t.columns]
        log(f"{title}, {last} (lift over chance; has = share of customers with such neighbours; both = customers with both):\n" +
            t.to_string(index=False, float_format=f2, formatters={"base": pc, "has: 1st": pc, "has: 2nd, either": pc}))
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
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
