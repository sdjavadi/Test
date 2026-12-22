"""PKG embedding track · item 34, weighted: does counting the dollars change who looks alike?

Same network, clients, sectors and lift as gnn_similarity.py; only the second-order score changes. Two clients x and y
share a common node z (a counterparty outside PNC or another PNC client; nodes with more than --hub_max clients and
direct partners are left out, as before). Scores, each summed over the shared nodes z:

  AA (unweighted)      1 / log(deg z)                                    the current measure (baseline)
  weighted AA          (w_xz + w_yz) / log(1 + s_z)                      Murata & Moriyasu 2007; Lü & Zhou 2010
  weighted RA          (w_xz + w_yz) / s_z                               resource allocation: big money hubs count less
  shared reliance      min(u_xz, u_yz) / log(deg z)                      both must rely on z; AA's hub penalty
  weighted Jaccard     Σ min(u_xz, u_yz) / (U_x + U_y − Σ min)            Ruzicka overlap of the two spend profiles

  w = log(1 + dollars over 12 months) between a client and z (both directions added); s_z = Σ w over z's clients
  u = dollars with z ÷ the client's dollars with all its common nodes (its spend share); U_x = Σ u over non-hub nodes
  deg z = clients linked to z

Each score keeps the --k strongest per client. Reported for each score: reach, lift over chance, lift of the --k_eq
strongest, share with the exact six-digit NAICS code, and by sector the lift against first order (clients with both).
The baseline row repeats gnn_similarity.py's "population only" measure, as a check that the two scripts agree.
PNC power ids outside the population are not used here (no dollar amounts in common_pnc_out; they add no reach).

Run:  python gnn_similarity_weighted.py
Output: the job log, simw_overall.csv, simw_sector_l2.csv in --out (default ../metrics/gnn/similarity_weighted).
"""
import argparse, pathlib, time
import numpy as np, pandas as pd
from gnn_common import log, read, manifest, mi_of, ym_of

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2")
ap.add_argument("--out", default="../metrics/gnn/similarity_weighted")
ap.add_argument("--months", default="", help="comma-separated YYYY-MM; default: the last month and 12 months before")
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--k_eq", type=int, default=4)
ap.add_argument("--hub_max", type=int, default=200)
ap.add_argument("--min_sector", type=int, default=200)
ap.add_argument("--block_rows", type=float, default=3e7, help="candidate rows per block (memory guard)")
A = ap.parse_args()
t0 = time.time()
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
MF = manifest(A.data)
months = [m.strip() for m in A.months.split(",") if m.strip()] or \
    [m for m in (ym_of(mi_of(MF["months"][-1]) - 12), MF["months"][-1]) if m in MF["months"]]

SECTOR = {"11": "Agriculture", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
          "31-33": "Manufacturing", "42": "Wholesale", "44-45": "Retail", "48-49": "Transport and warehousing",
          "51": "Information", "52": "Finance and insurance", "53": "Real estate", "54": "Professional services",
          "55": "Holding companies", "56": "Admin and support", "61": "Education", "62": "Health care",
          "71": "Arts and recreation", "72": "Accommodation and food", "81": "Other services", "92": "Public administration"}
MERGE = {"31": "31-33", "32": "31-33", "33": "31-33", "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}
NAI = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet")
NAI["naics"] = NAI.naics.astype(str).str.extract(r"^(\d{2,6})")[0]
NAI["l2"] = NAI.naics.str[:2].map(lambda c: MERGE.get(c, c) if isinstance(c, str) else None)
NAI.loc[~NAI.l2.isin(SECTOR), "l2"] = None
NAI["l6"] = np.where(NAI.l2.notna() & (NAI.naics.str.len() >= 6), NAI.naics.str[:6], None)
NAI = NAI.dropna(subset=["l2"])[["node_id", "l2", "l6"]].drop_duplicates("node_id")
SCORES = ["AA (unweighted)", "weighted AA", "weighted RA", "shared reliance", "weighted Jaccard"]
log(f"weighted similarity · months {', '.join(months)} · k {A.k} · k_eq {A.k_eq} · hubs above {A.hub_max} left out")


def shares(P, lev, name, SEC):
    if P is None or len(P) == 0: return pd.DataFrame(columns=["i", name])
    Q = P.merge(SEC.rename(columns={"node_id": "i", lev: "si"})[["i", "si"]], on="i") \
         .merge(SEC.rename(columns={"node_id": "j", lev: "sj"})[["j", "sj"]], on="j")
    Q = Q[Q.si.notna() & Q.sj.notna()]
    Q["same"] = (Q.si == Q.sj) * Q.w
    g = Q.groupby("i").agg(s=("same", "sum"), w=("w", "sum"))
    return (g.s / g.w).rename(name).reset_index()


def topk(P, k):
    return P.sort_values(["i", "w"], ascending=[True, False]).groupby("i").head(k)


def second_order_all(E, direct):
    """All five scores for every pair of clients sharing a non-hub common node. E: node_id, z, usd (one row per pair)."""
    deg = E.groupby("z").node_id.size()
    E = E.assign(wl=np.log1p(E.usd))
    S_x = E.groupby("node_id").usd.sum()                          # a client's dollars with all its common nodes
    E["u"] = E.usd / E.node_id.map(S_x)
    keep = deg[(deg >= 2) & (deg <= A.hub_max)].index
    E = E[E.z.isin(keep)].copy()
    s_z = E.groupby("z").wl.sum()
    E["g_aa"] = 1.0 / np.log(E.z.map(deg).astype(float))
    E["g_waa"] = 1.0 / np.log1p(E.z.map(s_z))
    E["g_wra"] = 1.0 / E.z.map(s_z)
    U = E.groupby("node_id").u.sum()
    E = E[["node_id", "z", "wl", "u", "g_aa", "g_waa", "g_wra"]]
    R = E.rename(columns={"node_id": "j", "wl": "wl_j", "u": "u_j"})[["j", "z", "wl_j", "u_j"]]
    cost = E.z.map(deg).groupby(E.node_id).sum().sort_index()
    ids, cs = cost.index.values, np.cumsum(cost.values)
    out, start = {s: [] for s in SCORES}, 0
    while start < len(ids):
        stop = int(np.searchsorted(cs, (cs[start - 1] if start else 0) + A.block_rows, side="right"))
        stop = max(stop, start + 1); blk = ids[start:stop]
        L = E[E.node_id.isin(blk)].merge(R, on="z")
        L = L[L.node_id != L.j]
        L["aa"] = L.g_aa
        L["waa"] = (L.wl + L.wl_j) * L.g_waa
        L["wra"] = (L.wl + L.wl_j) * L.g_wra
        L["mn"] = np.minimum(L.u, L.u_j)
        L["rel"] = L.mn * L.g_aa
        G = L.groupby(["node_id", "j"], sort=False)[["aa", "waa", "wra", "rel", "mn"]].sum().reset_index()
        G["jac"] = G.mn / (G.node_id.map(U) + G.j.map(U) - G.mn).clip(lower=1e-12)
        if len(direct):                                               # direct partners are first order, not second
            G = G.merge(direct.rename(columns={"i": "node_id"}).assign(_d=1), on=["node_id", "j"], how="left")
            G = G[G._d.isna()].drop(columns="_d")
        for s_, c in zip(SCORES, ["aa", "waa", "wra", "rel", "jac"]):
            out[s_].append(topk(G[["node_id", "j", c]].rename(columns={"node_id": "i", c: "w"}), A.k))
        start = stop
    return {s_: (pd.concat(v, ignore_index=True) if v else pd.DataFrame(columns=["i", "j", "w"])) for s_, v in out.items()}


OVR, SECT = [], []
for m in months:
    tm = time.time()
    cp = read(A.data, "edges_cp", columns=["node_id", "cp_id", "dir_in", "s12_log"], months=[m])
    cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id", "s12_log"], months=[m])
    active = np.union1d(cp.node_id.unique(), np.union1d(cc.node_id.unique(), cc.dst_node_id.unique()))
    SEC = NAI[NAI.node_id.isin(active)].copy()
    # first order (as gnn_similarity.py): both directions, one row per pair
    D = pd.concat([cc.rename(columns={"node_id": "i", "dst_node_id": "j"}), cc.rename(columns={"node_id": "j", "dst_node_id": "i"})])
    D = D[D.i != D.j]; D["usd"] = np.expm1(D.s12_log.astype(float))
    D = D.groupby(["i", "j"], as_index=False).usd.sum()
    direct = D[["i", "j"]]
    first = D.assign(w=1.0)[["i", "j", "w"]]
    first_eq = topk(D.rename(columns={"usd": "w"})[["i", "j", "w"]], A.k_eq)
    # common nodes with dollars: counterparties outside PNC and PNC clients (keys after the counterparty ids)
    off = int(cp.cp_id.max()) + 1 if len(cp) else 0
    e1 = cp.assign(z=cp.cp_id.astype(np.int64), usd=np.expm1(cp.s12_log.astype(float)))[["node_id", "z", "usd"]]
    e2 = pd.concat([pd.DataFrame({"node_id": cc.node_id.values, "z": off + cc.dst_node_id.values.astype(np.int64), "usd": np.expm1(cc.s12_log.astype(float))}),
                    pd.DataFrame({"node_id": cc.dst_node_id.values, "z": off + cc.node_id.values.astype(np.int64), "usd": np.expm1(cc.s12_log.astype(float))})])
    e2 = e2[e2.node_id != e2.z - off]
    E = pd.concat([e1, e2], ignore_index=True).groupby(["node_id", "z"], as_index=False).usd.sum()
    E = E[E.usd > 0]
    NB = second_order_all(E, direct)
    log(f"{m}: {len(SEC):,} active clients with a sector · " + " · ".join(f"{k}: {P.i.nunique():,} clients" for k, P in NB.items())
        + f" · {(time.time() - tm) / 60:.1f} min")
    base2 = SEC.l2.value_counts(normalize=True); base6 = SEC.l6.value_counts(normalize=True)
    C = SEC[["node_id", "l2"]].rename(columns={"node_id": "i", "l2": "sec"})
    C = C.merge(shares(first, "l2", "first", SEC), on="i", how="left")
    for s_, P in NB.items():
        C = C.merge(shares(P, "l2", s_, SEC), on="i", how="left")
        C = C.merge(shares(topk(P, A.k_eq), "l2", f"eq: {s_}", SEC), on="i", how="left")
        C = C.merge(shares(topk(P, A.k_eq), "l6", f"6d: {s_}", SEC), on="i", how="left")
    C = C.merge(shares(first_eq, "l6", "6d: first", SEC), on="i", how="left")
    C = C.merge(shares(first_eq, "l2", "eq: first", SEC), on="i", how="left")
    C["b"] = C.sec.map(base2)
    row = dict(month=m, measure="first order (direct partners)", reach=C["first"].notna().mean(), lift=(C["first"] / C.b).mean(),
               lift_eq=(C["eq: first"] / C.b).mean(), same_6d=C["6d: first"].mean())
    OVR.append(row)
    for s_ in SCORES:
        both = C["first"].notna() & C[s_].notna()
        OVR.append(dict(month=m, measure=s_, reach=C[s_].notna().mean(), lift=(C[s_] / C.b).mean(), lift_eq=(C[f"eq: {s_}"] / C.b).mean(),
                        same_6d=C[f"6d: {s_}"].mean(), both_first=(C.loc[both, "first"] / C.loc[both, "b"]).mean(),
                        both_second=(C.loc[both, s_] / C.loc[both, "b"]).mean()))
        g = C[both].groupby("sec")
        t = pd.DataFrame({"clients_both": g.size(), "first": g["first"].mean() / base2, "second": g[s_].mean() / base2}).dropna()
        t["ratio"] = t["second"] / t["first"]
        t = t.join(C.groupby("sec").size().rename("clients"))
        SECT.append(t.rename_axis("sec").reset_index().assign(month=m, measure=s_))

O = pd.DataFrame(OVR); O.to_csv(OUT / "simw_overall.csv", index=False)
T = pd.concat(SECT, ignore_index=True); T.to_csv(OUT / "simw_sector_l2.csv", index=False)
last = months[-1]
pc = lambda v: "—" if pd.isna(v) else f"{v:.0%}"; f2 = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
    for m in months:
        o = O[O.month == m].set_index("measure")[["reach", "lift", "lift_eq", "same_6d", "both_first", "both_second"]]
        log(f"overall, {m} (lift over chance; lift_eq = {A.k_eq} strongest; same_6d = share of the {A.k_eq} strongest with the exact "
            f"six-digit code; both_* = clients with first- and second-order neighbours):\n" +
            o.to_string(formatters={"reach": pc, "same_6d": pc, "lift": f2, "lift_eq": f2, "both_first": f2, "both_second": f2}))
    t = T[(T.month == last) & (T.clients >= A.min_sector)].copy()
    t["sector"] = t["sec"].map(lambda c: SECTOR.get(c, c))
    w = t.pivot_table(index="sector", columns="measure", values="ratio")[SCORES]
    w.insert(0, "clients", t.groupby("sector").clients.max())
    w = w.sort_values("clients", ascending=False)
    log(f"by sector, {last}: second-order lift ÷ first-order lift, clients with both (above 1.1 = second order closer):\n" +
        w.to_string(float_format=lambda v: f"{v:.2f}"))
    cnt = t.assign(cl=np.where(t.ratio > 1.1, "second closer", np.where(t.ratio < 1 / 1.1, "first closer", "similar"))) \
           .groupby(["measure", "cl"]).size().unstack(fill_value=0).reindex(SCORES)
    log(f"sectors by which order is closer, {last}:\n" + cnt.to_string())
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
