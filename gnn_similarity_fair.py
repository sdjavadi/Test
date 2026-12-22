"""PKG embedding track · item 34, fair comparison: direct partners against shared counterparties, scored the same way.

Same network, clients, sectors, hub rule and lift as gnn_similarity.py and gnn_similarity_weighted.py. Two things change:

1. Both orders get the same weighting.
     counts        first order: every direct partner counts 1            second order: Σ_z 1 / log(deg z)   (as before)
     money share   first order: min(u_xy, u_yx)                          second order: Σ_z min(u_xz, u_yz) / log(deg z)
   u_xz = dollars between client x and node z over 12 months ÷ x's dollars with all its nodes (counterparties outside PNC
   and PNC clients, both directions). A neighbour is strong only when the link matters to BOTH sides.
2. Everything is run twice: with all pairs, and with pairs of the same corporate family (same master power id) left out
   of both orders. A client without a master power id is its own family.

Sector results use the same clients in all four settings (those with a first- and a second-order neighbour in each), so a
difference between settings comes from the scoring or the families, not from different clients. 95% intervals: bootstrap
over corporate families (--boot draws), first and second order drawn together.

Run:  python gnn_similarity_fair.py                  (measures, figures, report)
      python gnn_similarity_fair.py --figs_only      (figures and report again from the saved CSVs)
Output in --out: simf_overall.csv, simf_sector.csv, simf_k.csv, simf_family.csv, simf_meta.json,
        fig_*.png and similarity_fair_report.html. Sector-level numbers only: no client, account or power id is written.
"""
import argparse, base64, datetime, html, io, json, pathlib, time
import numpy as np, pandas as pd
from gnn_common import log, read, manifest, mi_of, ym_of

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2")
ap.add_argument("--out", default="../metrics/gnn/similarity_fair")
ap.add_argument("--months", default="", help="comma-separated YYYY-MM; default: the last month and 12 months before")
ap.add_argument("--k", type=int, default=20, help="strongest neighbours kept per client")
ap.add_argument("--k_eq", type=int, default=4)
ap.add_argument("--k_list", default="1,2,4,8")
ap.add_argument("--hub_max", type=int, default=200)
ap.add_argument("--min_sector", type=int, default=200)
ap.add_argument("--block_rows", type=float, default=3e7, help="candidate rows per block (memory guard)")
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--figs_only", action="store_true")
A = ap.parse_args()
t0 = time.time()
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
SECTOR = {"11": "Agriculture", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
          "31-33": "Manufacturing", "42": "Wholesale", "44-45": "Retail", "48-49": "Transport and warehousing",
          "51": "Information", "52": "Finance and insurance", "53": "Real estate", "54": "Professional services",
          "55": "Holding companies", "56": "Admin and support", "61": "Education", "62": "Health care",
          "71": "Arts and recreation", "72": "Accommodation and food", "81": "Other services", "92": "Public administration"}
MERGE = {"31": "31-33", "32": "31-33", "33": "31-33", "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}
WTS, FAMS = ["counts", "money share"], ["all pairs", "other families only"]
SETS = [(w, f) for w in WTS for f in FAMS]


# ═══════════════════════════════ measures ═══════════════════════════════
def topk(P, k, by="w"):
    """The k strongest per client. Equal scores are common (one shared node = the same score), so ties are broken by a fixed
    pseudo-random order of the pair, not by the order of the ids in the export."""
    i, j = P["i"].values.astype(np.uint64), P["j"].values.astype(np.uint64)
    h = (i * np.uint64(11400714819323198485)) ^ (j * np.uint64(14029467366897019727)); h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(29)
    v = P[by].values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"): e = np.where(v > 0, np.floor(np.log10(np.where(v > 0, v, 1))), 0)
    v = np.round(v / 10.0 ** e, 9) * 10.0 ** e                        # float noise must not decide a tie
    P = P.iloc[np.lexsort((h, -v, i))]
    return P[P.groupby("i").cumcount() < k]


def shares(P, code, name):
    """Per client: weighted share of its neighbours with its own code. code: Series node_id → sector or NAICS code."""
    if len(P) == 0: return pd.Series(dtype=float, name=name)
    a, b = P["i"].map(code), P["j"].map(code)
    ok = (a.notna() & b.notna()).values
    Q = pd.DataFrame({"i": P["i"].values[ok], "w": P["w"].values[ok].astype(float), "s": (a.values[ok] == b.values[ok])})
    Q["s"] = Q["s"] * Q["w"]
    g = Q.groupby("i")[["s", "w"]].sum()
    return (g["s"] / g["w"].where(g["w"] > 0)).rename(name)


def second_order(E, direct, fam):
    """Second-order neighbours under both weightings, with and without same-family pairs. E: node_id, z, usd, u."""
    deg = E.groupby("z")["node_id"].size()
    E = E[E["z"].isin(deg[(deg >= 2) & (deg <= A.hub_max)].index)].copy()
    E["g"] = 1.0 / np.log(E["z"].map(deg).astype(float))
    L0 = E[["node_id", "z", "u", "g"]]
    R0 = E[["node_id", "z", "u"]].rename(columns={"node_id": "j", "u": "uj"})
    cost = E["z"].map(deg).groupby(E["node_id"]).sum().sort_index()
    ids, cs = cost.index.values, np.cumsum(cost.values)
    out, start = {s: [] for s in SETS}, 0
    while start < len(ids):
        stop = max(int(np.searchsorted(cs, (cs[start - 1] if start else 0) + A.block_rows, side="right")), start + 1)
        L = L0[L0["node_id"].between(ids[start], ids[stop - 1])].merge(R0, on="z")
        L = L[L["node_id"] != L["j"]]
        L["rel"] = np.minimum(L["u"], L["uj"]) * L["g"]
        G = L.groupby(["node_id", "j"], sort=False)[["g", "rel"]].sum().reset_index().rename(columns={"node_id": "i"})
        if len(direct):                                               # direct partners are first order, not second
            G = G.merge(direct.assign(_d=1), on=["i", "j"], how="left"); G = G[G["_d"].isna()].drop(columns="_d")
        other = G["i"].map(fam).values != G["j"].map(fam).values
        for w_, c in zip(WTS, ["g", "rel"]):
            P = G[["i", "j", c]].rename(columns={c: "w"})
            out[(w_, FAMS[0])].append(topk(P, A.k)); out[(w_, FAMS[1])].append(topk(P[other], A.k))
        start = stop
    return {s: (pd.concat(v, ignore_index=True) if v else pd.DataFrame(columns=["i", "j", "w"])) for s, v in out.items()}


def boot_ratio(x1, x2, base, famc, rng):
    """Point and 95% interval of mean lift 1, mean lift 2 and their ratio; whole families drawn together (Poisson weights)."""
    f, fi = np.unique(famc, return_inverse=True)
    a = np.bincount(fi, x1 / base); b = np.bincount(fi, x2 / base); n = np.bincount(fi).astype(float)
    W = rng.poisson(1.0, size=(A.boot, len(f))).astype(np.float32)
    N = np.maximum(W @ n, 1e-9); m1, m2 = (W @ a) / N, (W @ b) / N
    q = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(m1 > 0, m2 / np.maximum(m1, 1e-12), np.nan)
        p1, p2 = a.sum() / n.sum(), b.sum() / n.sum()
    return p1, p2, (p2 / p1 if p1 > 0 else np.nan), q(m1), q(m2), (q(r) if np.isfinite(r).any() else (np.nan, np.nan))


def measure():
    rng = np.random.default_rng(A.seed)
    MF = manifest(A.data)
    months = [m.strip() for m in A.months.split(",") if m.strip()] or \
        [m for m in (ym_of(mi_of(MF["months"][-1]) - 12), MF["months"][-1]) if m in MF["months"]]
    ks = [int(k) for k in A.k_list.split(",")]
    N = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet")
    N["naics"] = N["naics"].astype(str).str.extract(r"^(\d{2,6})")[0]
    N["l2"] = N["naics"].str[:2].map(lambda c: MERGE.get(c, c) if isinstance(c, str) else None)
    N.loc[~N["l2"].isin(SECTOR), "l2"] = None
    N["l6"] = np.where(N["l2"].notna() & (N["naics"].str.len() >= 6), N["naics"].str[:6], None)
    N = N.dropna(subset=["l2"]).drop_duplicates("node_id")
    IX = read(A.data, "index_customers", columns=["node_id", "pwr", "master_pwr_id"]).drop_duplicates("node_id")
    clean = lambda s: s.astype("string").str.strip().str.replace(r"^0+(?=.)", "", regex=True)
    mst, own = clean(IX["master_pwr_id"]), clean(IX["pwr"])
    bad = mst.isna() | mst.isin(["", "0", "nan", "None", "<NA>"])
    fam = pd.Series(pd.factorize(mst.where(~bad, "own:" + own.fillna("") + ":" + IX["node_id"].astype(str)))[0], index=IX["node_id"].values)
    log(f"fair similarity · months {', '.join(months)} · k {A.k} · hubs above {A.hub_max} left out · {len(IX):,} clients in the export, "
        f"{1 - bad.mean():.1%} with a master power id, {fam.value_counts().loc[lambda v: v >= 2].sum() / len(IX):.1%} in a family of two or more")
    OVR, SEC_, KS, FM = [], [], [], []
    for m in months:
        tm = time.time()
        cp = read(A.data, "edges_cp", columns=["node_id", "cp_id", "s12_log"], months=[m])
        cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id", "s12_log"], months=[m])
        active = np.union1d(cp["node_id"].unique(), np.union1d(cc["node_id"].unique(), cc["dst_node_id"].unique()))
        S = N[N["node_id"].isin(active)]
        l2 = S.set_index("node_id")["l2"]; l6 = S.dropna(subset=["l6"]).set_index("node_id")["l6"]
        ucc = np.expm1(cc["s12_log"].astype(float)).values; src, dst = cc["node_id"].values, cc["dst_node_id"].values
        D = pd.DataFrame({"i": np.r_[src, dst], "j": np.r_[dst, src], "usd": np.r_[ucc, ucc]})
        D = D[D["i"] != D["j"]].groupby(["i", "j"], as_index=False)["usd"].sum()
        # nodes with dollars: counterparties outside PNC, and PNC clients (keys after the counterparty ids)
        off = int(cp["cp_id"].max()) + 1 if len(cp) else 0
        E = pd.concat([pd.DataFrame({"node_id": cp["node_id"].values, "z": cp["cp_id"].values.astype(np.int64), "usd": np.expm1(cp["s12_log"].astype(float)).values}),
                       pd.DataFrame({"node_id": D["i"].values, "z": off + D["j"].values.astype(np.int64), "usd": D["usd"].values})], ignore_index=True)
        E = E.groupby(["node_id", "z"], as_index=False)["usd"].sum(); E = E[E["usd"] > 0]
        tot = E.groupby("node_id")["usd"].sum(); E["u"] = E["usd"] / E["node_id"].map(tot)
        D["rel"] = np.minimum(D["usd"] / D["i"].map(tot), D["usd"] / D["j"].map(tot))
        dother = D["i"].map(fam).values != D["j"].map(fam).values
        F1 = {("counts", f): (D if f == FAMS[0] else D[dother]).assign(w=1.0)[["i", "j", "w", "usd"]] for f in FAMS}
        F1.update({("money share", f): topk((D if f == FAMS[0] else D[dother]).rename(columns={"rel": "w"})[["i", "j", "w", "usd"]], A.k) for f in FAMS})
        F2 = second_order(E, D[["i", "j"]], fam)

        base = l2.value_counts(normalize=True)
        C = pd.DataFrame({"sec": l2}); C["b"] = C["sec"].map(base); C["fam"] = C.index.map(fam)
        for s in SETS:
            C[("1", s)] = shares(F1[s], l2, "x"); C[("2", s)] = shares(F2[s], l2, "x")
            rank1 = "usd" if s[0] == "counts" else "w"
            P1 = topk(F1[s], A.k_eq, rank1); P2 = topk(F2[s], A.k_eq)
            if s[0] == "counts": P1 = P1.assign(w=P1["usd"])          # as before: the strongest by dollars, dollar-weighted
            C[("1e", s)] = shares(P1, l2, "x"); C[("2e", s)] = shares(P2, l2, "x")
            C[("1x", s)] = shares(P1, l6, "x"); C[("2x", s)] = shares(P2, l6, "x")
        same = np.logical_and.reduce([C[(o, s)].notna().values for o in "12" for s in SETS])
        K = C[same]
        for s in SETS:
            r = boot_ratio(K[("1", s)].values, K[("2", s)].values, K["b"].values, K["fam"].values, rng)
            for o, nm in [("1", "first order"), ("2", "second order")]:
                i_ = int(o) - 1
                OVR.append(dict(month=m, weighting=s[0], families=s[1], order=nm, reach=C[(o, s)].notna().mean(), lift=(C[(o, s)] / C["b"]).mean(),
                                lift_eq=(C[(o + "e", s)] / C["b"]).mean(), same_6d=C[(o + "x", s)].mean(), clients=len(C), clients_same=len(K),
                                lift_same=r[i_], lo=r[3 + i_][0], hi=r[3 + i_][1], ratio=r[2], ratio_lo=r[5][0], ratio_hi=r[5][1]))
            for sec, g in K.groupby("sec"):
                r = boot_ratio(g[("1", s)].values, g[("2", s)].values, g["b"].values, g["fam"].values, rng)
                SEC_.append(dict(month=m, sec=sec, weighting=s[0], families=s[1], clients=int((C["sec"] == sec).sum()), clients_same=len(g),
                                 first=r[0], second=r[1], ratio=r[2], lo=r[5][0], hi=r[5][1],
                                 six_first=g[("1x", s)].mean(), six_second=g[("2x", s)].mean()))
        # equal counts: the k strongest with a known sector at each order, same clients for every k and setting
        kn = {}
        for s in SETS:
            a = F1[s][F1[s]["j"].isin(l2.index) & F1[s]["i"].isin(K.index)]; b = F2[s][F2[s]["j"].isin(l2.index) & F2[s]["i"].isin(K.index)]
            for k in ks:
                p1 = topk(a, k, "usd" if s[0] == "counts" else "w")
                r = boot_ratio(shares(p1, l2, "x").reindex(K.index).values, shares(topk(b, k), l2, "x").reindex(K.index).values, K["b"].values, K["fam"].values, rng)
                KS.append(dict(month=m, weighting=s[0], families=s[1], k=k, first=r[0], first_lo=r[3][0], first_hi=r[3][1],
                               second=r[1], second_lo=r[4][0], second_hi=r[4][1], ratio=r[2], lo=r[5][0], hi=r[5][1]))
        # how many neighbours are sister companies (all pairs, money share)
        size = fam.loc[fam.index.isin(active)].value_counts()
        for nm, P in [("first order", F1[("money share", FAMS[0])]), ("second order", F2[("money share", FAMS[0])])]:
            P = P[P["i"].isin(l2.index)]
            q = pd.DataFrame({"sec": P["i"].map(l2).values, "i": P["i"].values, "same": P["i"].map(fam).values == P["j"].map(fam).values}).groupby(["sec", "i"])["same"].mean().reset_index()
            for sec, v in list(q.groupby("sec")["same"].mean().items()) + [("all", q["same"].mean())]:
                FM.append(dict(month=m, sec=sec, order=nm, same_family=v))
        insec = pd.DataFrame({"sec": l2, "has": pd.Series(l2.index.map(fam), index=l2.index).map(size) >= 2})
        for sec, v in list(insec.groupby("sec")["has"].mean().items()) + [("all", insec["has"].mean())]:
            FM.append(dict(month=m, sec=sec, order="in a family", same_family=v))
        log(f"{m}: {len(C):,} active clients with a sector · {len(K):,} with both orders in every setting · {(time.time() - tm) / 60:.1f} min")
    pd.DataFrame(OVR).to_csv(OUT / "simf_overall.csv", index=False); pd.DataFrame(SEC_).to_csv(OUT / "simf_sector.csv", index=False)
    pd.DataFrame(KS).to_csv(OUT / "simf_k.csv", index=False); pd.DataFrame(FM).to_csv(OUT / "simf_family.csv", index=False)
    (OUT / "simf_meta.json").write_text(json.dumps(dict(months=months, k=A.k, k_eq=A.k_eq, hub_max=A.hub_max, boot=A.boot,
                                                         min_sector=A.min_sector, edge_min=MF.get("edge_min"))))


# ═══════════════════════════════ tables in the log ═══════════════════════════════
def load():
    meta = json.loads((OUT / "simf_meta.json").read_text())
    rd = lambda n: pd.read_csv(OUT / n, dtype={"month": str, "sec": str})
    return meta, rd("simf_overall.csv"), rd("simf_sector.csv"), rd("simf_k.csv"), rd("simf_family.csv")


def verdict(r):
    return np.where(r > 1.1, "second order", np.where(r < 1 / 1.1, "first order", "similar"))


def tables(meta, O, S, KS, FM):
    last = meta["months"][-1]
    pc = lambda v: "—" if pd.isna(v) else f"{v:.0%}"; f2 = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 100):
        for m in meta["months"]:
            o = O[O["month"] == m][["weighting", "families", "order", "reach", "lift", "lift_eq", "same_6d", "lift_same", "lo", "hi", "ratio", "ratio_lo", "ratio_hi"]]
            log(f"overall, {m} (lift: each setting's own clients; lift_same, lo, hi, ratio: the {int(O[O['month'] == m]['clients_same'].iloc[0]):,} clients "
                f"with both orders in every setting; ratio = second ÷ first):\n" +
                o.to_string(index=False, formatters={c: (pc if c in ("reach", "same_6d") else f2) for c in o.columns[3:]}))
        t = S[(S["month"] == last) & (S["clients"] >= meta["min_sector"])].copy()
        t["sector"] = t["sec"].map(SECTOR); t["col"] = t["weighting"].map({"counts": "count", "money share": "share"}) + ", " + t["families"].map({FAMS[0]: "all", FAMS[1]: "no fam"})
        w = t.pivot_table(index="sector", columns="col", values="ratio", dropna=False)[["count, all", "count, no fam", "share, all", "share, no fam"]]
        z = t[(t["weighting"] == "money share") & (t["families"] == FAMS[1])].set_index("sector")
        w.insert(0, "clients", z["clients"]); w.insert(1, "used", z["clients_same"])
        w["95% low"], w["95% high"] = z["lo"], z["hi"]; w["closer"] = verdict(z["ratio"].reindex(w.index).values)
        log(f"by sector, {last}: second-order lift ÷ first-order lift, same clients in every column (interval and verdict: share, no fam):\n" +
            w.sort_values("clients", ascending=False).to_string(float_format=lambda v: f"{v:.2f}"))
        c = t.assign(v=verdict(t["ratio"].values)).groupby(["weighting", "families", "v"]).size().unstack(fill_value=0)
        log(f"sectors by which order is closer (more than 10%), {last}:\n" + c.to_string())
        kk = KS[KS["month"] == last][["weighting", "families", "k", "first", "second", "ratio", "lo", "hi"]]
        log(f"equal counts, {last}: lift of the k strongest neighbours at each order:\n" + kk.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        f = FM[FM["month"] == last].pivot_table(index="sec", columns="order", values="same_family")
        f.index = [SECTOR.get(i, "All sectors") for i in f.index]
        log(f"sister companies, {last}: clients in a family of two or more, and share of neighbours in the same family (money share):\n" +
            f.sort_values("second order", ascending=False).to_string(float_format=pc))


# ═══════════════════════════════ figures and report ═══════════════════════════════
def report(meta, O, S, KS, FM):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter, FixedLocator, NullFormatter, NullLocator
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    C1, C2, MUTE = "#257de0", "#f47230", "#9c9c9c"
    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 140, "savefig.dpi": 160,
                         "savefig.bbox": "tight", "font.family": "DejaVu Sans", "axes.axisbelow": True})
    last = meta["months"][-1]; prev = meta["months"][0] if len(meta["months"]) > 1 else None
    FIG = {}

    def save(fig, key, title, cap):
        b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig); (OUT / f"fig_{key}.png").write_bytes(b.getvalue())
        FIG[key] = (title, cap, base64.b64encode(b.getvalue()).decode())

    def logx(ax, lo, hi, ticks):
        ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
        ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    lab = {("counts", FAMS[0]): "Counts, all pairs", ("counts", FAMS[1]): "Counts, sister companies left out",
           ("money share", FAMS[0]): "Money share, all pairs", ("money share", FAMS[1]): "Money share, sister companies left out"}
    get = lambda m, s, o: O[(O["month"] == m) & (O["weighting"] == s[0]) & (O["families"] == s[1]) & (O["order"] == o)].iloc[0]
    FINAL, START = SETS[3], SETS[0]
    n_same = int(O[O["month"] == last]["clients_same"].iloc[0])
    T = S[(S["month"] == last) & (S["clients"] >= meta["min_sector"])].copy(); T["name"] = T["sec"].map(SECTOR)
    pick = lambda d, s: d[(d["weighting"] == s[0]) & (d["families"] == s[1])].set_index("name")
    Z, Z0 = pick(T, FINAL), pick(T, START)
    Z = Z[np.isfinite(Z["ratio"])].sort_values("ratio"); Z["v"] = verdict(Z["ratio"].values)
    nm = lambda v: ", ".join(x[0].lower() + x[1:] for x in v) if len(v) else "none"

    # 1 · overall lift by setting
    fig, ax = plt.subplots(figsize=(8.2, 3.1)); y = np.arange(len(SETS))[::-1]
    for yi, s in zip(y, SETS):
        a, b = get(last, s, "first order"), get(last, s, "second order")
        ax.plot([a["lift_same"], b["lift_same"]], [yi, yi], color=AXIS, lw=2, zorder=1)
        for r, c, dy in [(a, C1, .0), (b, C2, .0)]:
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=c, lw=5, alpha=.28, solid_capstyle="butt", zorder=2)
            ax.scatter(r["lift_same"], yi, s=62, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{r['lift_same']:.1f}", (r["lift_same"], yi), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([lab[s] for s in SETS], color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_ylim(-.6, len(SETS) - .35); ax.set_xlim(0, None); ax.grid(axis="x", color=GRID, lw=.6); ax.set_xlabel("lift over chance (1 = chance)")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=7) for c in (C1, C2)]
    ax.legend(h, ["direct partners (first order)", "shared counterparties (second order)"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5)
    f, f0 = get(last, FINAL, "second order"), get(last, START, "second order")
    save(fig, "overall", "Same yardstick for both orders",
         f"{last}, the same {n_same:,} clients in every row; bands are 95% intervals. Second ÷ first order: {f0['ratio']:.2f} with counts and all pairs, "
         f"{f['ratio']:.2f} ({f['ratio_lo']:.2f} to {f['ratio_hi']:.2f}) with money shares and sister companies left out.")

    # 2 · sector forest, final setting, with the starting point
    fig, ax = plt.subplots(figsize=(8.2, .31 * len(Z) + 1.5)); y = np.arange(len(Z))
    z0 = Z0["ratio"].reindex(Z.index)
    col = Z["v"].map({"second order": C2, "first order": C1, "similar": MUTE})
    ax.axvspan(1 / 1.1, 1.1, color="#f3f3f3", zorder=0); ax.axvline(1, color=AXIS, lw=1, zorder=1)
    ax.hlines(y, Z["lo"], Z["hi"], color=col, lw=2, zorder=2)
    ax.scatter(z0, y, marker="|", s=90, color=INK, linewidth=1.4, zorder=3)
    ax.scatter(Z["ratio"], y, s=52, color=col, edgecolor="white", linewidth=1.5, zorder=4)
    vals = np.r_[Z["lo"], Z["hi"], z0.dropna()]; vals = vals[np.isfinite(vals) & (vals > 0)]
    lo, hi = max(vals.min() * .9, .1), min(vals.max() * 1.1, 20)
    logx(ax, lo, hi, [.1, .2, .3, .5, .7, 1, 1.5, 2, 3, 5, 10, 20])
    ax.set_yticks(y); ax.set_yticklabels(Z.index, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_ylim(-.7, len(Z) - .3)
    ax.set_xlabel("second-order lift ÷ first-order lift (log scale)")
    h = [plt.Line2D([], [], marker="o", color=c, lw=2, ms=6) for c in (C2, MUTE, C1)] + [plt.Line2D([], [], marker="|", ls="", color=INK, ms=9, mew=1.4)]
    ax.legend(h, ["second order closer", "within 10%", "first order closer", "counts, all pairs"], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=4, fontsize=8, columnspacing=1.2, handletextpad=.4)
    sec_, fir_ = list(Z.index[Z["v"] == "second order"][::-1]), list(Z.index[Z["v"] == "first order"])
    sure2, sure1 = list(Z.index[(Z["lo"] > 1) & (Z["v"] == "second order")][::-1]), list(Z.index[(Z["hi"] < 1) & (Z["v"] == "first order")])
    save(fig, "sectors", "Which order finds peers, by sector",
         f"{last}, money shares, sister companies left out; bars are 95% intervals, black ticks the earlier measure on the same clients. Second order is closer by more than "
         f"10% in {len(sec_)} of {len(Z)} sectors ({len(sure2)} with an interval above 1); first order in {len(fir_)} ({len(sure1)} with an interval below 1).")

    # 3 · how the verdict depends on the choices
    order_ = Z.index[::-1]; M = np.column_stack([pick(T, s)["ratio"].reindex(order_).values for s in SETS])
    cm = LinearSegmentedColormap.from_list("d", [C1, "#a9cbf2", "#f3f3f3", "#fac3a6", C2]); lim = 1.5
    fig, ax = plt.subplots(figsize=(7.4, .31 * len(order_) + 1.1))
    ax.imshow(np.clip(np.log2(M), -lim, lim), cmap=cm, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v): ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold" if (v > 1.1 or v < 1 / 1.1) else "normal")
    ax.set_xticks(range(4)); ax.set_xticklabels(["Counts,\nall pairs", "Counts,\nno sisters", "Money share,\nall pairs", "Money share,\nno sisters"], color=INK)
    ax.xaxis.tick_top(); ax.set_yticks(range(len(order_))); ax.set_yticklabels(order_, color=INK); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, len(order_)), minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    V = verdict(M); solid2 = [n for n, r in zip(order_, V) if (r == "second order").all()]; solid1 = [n for n, r in zip(order_, V) if (r == "first order").all()]
    save(fig, "choices", "Does the verdict depend on the choices?",
         f"{last}. Second ÷ first-order lift under each setting, same clients; orange = second order closer, blue = first order closer, bold = more than 10%. "
         f"Second order under all four: {nm(solid2)}. First order under all four: {nm(solid1)}.")

    # 4 · sister companies
    F = FM[(FM["month"] == last) & (FM["sec"] != "all")].pivot_table(index="sec", columns="order", values="same_family")
    F = F[F.index.isin(T["sec"])].fillna(0); F.index = [SECTOR[i] for i in F.index]; F = F.sort_values("second order"); y = np.arange(len(F))
    FA = FM[(FM["month"] == last) & (FM["sec"] == "all")].set_index("order")["same_family"]
    fig, ax = plt.subplots(figsize=(8.2, .3 * len(F) + 1.4))
    ax.hlines(y, F["first order"], F["second order"], color=AXIS, lw=2, zorder=1)
    ax.scatter(F["first order"], y, s=46, color=C1, edgecolor="white", linewidth=1.4, zorder=3, label="direct partners")
    ax.scatter(F["second order"], y, s=46, color=C2, edgecolor="white", linewidth=1.4, zorder=3, label="shared counterparties")
    ax.set_yticks(y); ax.set_yticklabels(F.index, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.set_xlim(0, None); ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_xlabel("neighbours in the client's own corporate family"); ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, fontsize=8.5)
    save(fig, "families", "How many neighbours are sister companies",
         f"{last}, money shares, average over clients. Overall {FA['first order']:.0%} of direct partners and {FA['second order']:.0%} of second-order neighbours share the client's "
         f"master power id; {FA['in a family']:.0%} of these clients have at least one active sister company.")

    # 5 · equal counts
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True); ks = sorted(KS["k"].unique()); ymax = 0
    for ax, w_ in zip(axs, WTS):
        q = KS[(KS["month"] == last) & (KS["weighting"] == w_) & (KS["families"] == FAMS[1])].sort_values("k"); x = np.arange(len(q)); ymax = max(ymax, q[["first_hi", "second_hi"]].values.max())
        for o, c, n_ in [("first", C1, "direct partners"), ("second", C2, "shared counterparties")]:
            ax.fill_between(x, q[f"{o}_lo"], q[f"{o}_hi"], color=c, alpha=.16, lw=0)
            ax.plot(x, q[o], color=c, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.4, label=n_)
        ax.set_xticks(x); ax.set_xticklabels(q["k"]); ax.set_xlabel("strongest neighbours used at each order"); ax.set_title(w_.capitalize()); ax.grid(axis="y", color=GRID, lw=.6)
    axs[0].set_ylim(0, ymax * 1.12); axs[0].set_ylabel("lift over chance"); axs[0].legend(loc="lower left", fontsize=8.5); fig.tight_layout()
    q = KS[(KS["month"] == last) & (KS["weighting"] == "money share") & (KS["families"] == FAMS[1])].sort_values("k")
    save(fig, "equal_counts", "Is it because second order has more neighbours to choose from?",
         f"{last}, sister companies left out, same clients; bands are 95% intervals. Second ÷ first order with money shares: "
         + ", ".join(f"{r['ratio']:.2f} at {int(r['k'])}" for _, r in q.iterrows()) + ".")

    # 6 · exact six-digit code
    X = Z.dropna(subset=["six_first", "six_second"]).copy(); X["gap"] = X["six_second"] - X["six_first"]; X = X.sort_values("gap"); y = np.arange(len(X))
    fig, ax = plt.subplots(figsize=(8.2, .3 * len(X) + 1.4))
    ax.hlines(y, X["six_first"], X["six_second"], color=AXIS, lw=2, zorder=1)
    ax.scatter(X["six_first"], y, s=46, color=C1, edgecolor="white", linewidth=1.4, zorder=3, label="direct partners")
    ax.scatter(X["six_second"], y, s=46, color=C2, edgecolor="white", linewidth=1.4, zorder=3, label="shared counterparties")
    ax.set_yticks(y); ax.set_yticklabels(X.index, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.set_xlim(0, None); ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_xlabel(f"{meta['k_eq']} strongest neighbours with the client's exact six-digit NAICS code"); ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, fontsize=8.5)
    tp = X.iloc[::-1].head(3)
    save(fig, "six_digit", "Down to the exact industry code",
         f"{last}, money shares, sister companies left out. Largest second-order gains: " + ", ".join(f"{i[0].lower() + i[1:]} {r['six_first']:.0%} → {r['six_second']:.0%}" for i, r in tp.iterrows())
         + f". Second order is higher in {(X['gap'] > 0).sum()} of {len(X)} sectors.")

    # text, every number from the CSVs
    a1, a2 = get(last, FINAL, "first order"), get(last, FINAL, "second order"); b1, b2 = get(last, START, "first order"), get(last, START, "second order")
    m1, m2 = get(last, SETS[2], "first order"), get(last, SETS[2], "second order"); chg = lambda x, y_: f"{(y_ / x - 1):+.0%}"
    head = "Second order stays ahead once both orders are scored the same way." if a2["ratio_lo"] > 1 else \
        ("Direct partners are ahead once both orders are scored the same way." if a2["ratio_hi"] < 1 else "Overall the two orders are level once both are scored the same way.")
    summ = [f"<b>{head}</b> Lift {a2['lift_same']:.1f} against {a1['lift_same']:.1f}, ratio {a2['ratio']:.2f} (95% {a2['ratio_lo']:.2f} to {a2['ratio_hi']:.2f}), money shares and no sister companies.",
            f"<b>Money shares and first order.</b> Weighting by mutual money share moves first-order lift by {chg(b1['lift_same'], m1['lift_same'])} and second-order lift by {chg(b2['lift_same'], m2['lift_same'])} (all pairs).",
            f"<b>Sister companies.</b> Leaving them out moves first-order lift by {chg(m1['lift_same'], a1['lift_same'])} and second-order lift by {chg(m2['lift_same'], a2['lift_same'])} (money shares).",
            f"<b>By sector.</b> Second order is closer in {len(sec_)} of {len(Z)} sectors ({nm(sec_)}), first order in {len(fir_)} ({nm(fir_)}).",
            f"<b>What does not depend on the choices.</b> Second order under all four settings: {nm(solid2)}. First order under all four: {nm(solid1)}.",
            f"<b>Reach.</b> With sister companies left out, {a2['reach']:.0%} of clients have a second-order neighbour and {a1['reach']:.0%} a direct partner."]
    if prev:
        P = S[(S["month"] == prev)].copy(); P["name"] = P["sec"].map(SECTOR); P = pick(P, FINAL)["ratio"].reindex(Z.index)
        summ.append(f"<b>A year earlier.</b> {(verdict(P.values) == Z['v'].values).sum()} of {len(Z)} sectors have the same verdict in {prev}; overall ratio {get(prev, FINAL, 'second order')['ratio']:.2f}.")
    tb = Z.iloc[::-1]; tb = pd.DataFrame({"Sector": tb.index, "Clients": tb["clients"].map("{:,}".format), "Used": tb["clients_same"].map("{:,}".format), "First": tb["first"].map("{:.1f}".format),
                                          "Second": tb["second"].map("{:.1f}".format), "Second ÷ first": tb["ratio"].map("{:.2f}".format),
                                          "95% interval": [f"{l:.2f} to {h_:.2f}" for l, h_ in zip(tb["lo"], tb["hi"])], "Closer": tb["v"]})
    edge = f"${meta['edge_min']:,}" if meta.get("edge_min") else "the export's threshold"
    meth = [f"<b>Clients:</b> active in the month with a valid NAICS code. Sector results use the {n_same:,} clients that have a first- and a second-order neighbour in every setting. Edges are payment streams of at least {edge} over 12 months.",
            "<b>Money share:</b> a client's dollars with a node divided by its dollars with all its nodes. A pair is scored by the smaller of the two shares, so the link has to matter to both sides. Second order adds the 1 / log(degree) penalty for common nodes with many clients.",
            f"<b>Kept:</b> the {meta['k']} strongest per client (counts keep every direct partner, as in the earlier report); common nodes with more than {meta['hub_max']} clients and direct partners are left out of second order.",
            "<b>Sister companies:</b> clients with the same master power id.", "<b>Lift:</b> share of a client's neighbours in its own sector ÷ that sector's share of clients, averaged over clients.",
            f"<b>Intervals:</b> {meta['boot']} bootstrap draws of whole corporate families."]
    cav = ["Families are only as good as the master power id: related companies without a shared id still count as unrelated.",
           "Clients used in the sector comparison need a direct partner outside their family, so they lean towards larger, better-connected clients.",
           "Compare orders within a sector, not lifts across sectors: lift is higher for small sectors.", "The intervals cover sampling of clients, not the choice of the dollar threshold."]
    ul = lambda v: "<ul>" + "".join(f"<li>{i}</li>" for i in v) + "</ul>"
    figs = "".join(f"<figure><figcaption class='t'>Figure {n} · {html.escape(t)}</figcaption><img alt='{html.escape(t)}' src='data:image/png;base64,{b}'><figcaption>{html.escape(c)}</figcaption></figure>"
                   for n, (t, c, b) in enumerate(FIG.values(), 1))
    css = ("body{font-family:Segoe UI,Arial,sans-serif;color:#191919;max-width:960px;margin:32px auto;padding:0 20px;line-height:1.5}h1{font-size:24px;margin:0 0 4px}"
           "h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}.s{color:#666;font-size:13px}li{margin:4px 0}figure{margin:22px 0 30px}img{max-width:100%}"
           "figcaption{color:#666;font-size:12.5px}figcaption.t{color:#191919;font-weight:600;font-size:14px;margin-bottom:6px}table{border-collapse:collapse;font-size:12.5px}"
           "th{text-align:left;color:#666;border-bottom:1px solid #c2c2c2;padding:4px 10px}td{border-bottom:1px solid #f0f0f0;padding:4px 10px}")
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>PKG · Near or far, a fair comparison</title><style>{css}</style></head><body><h1>Near or far: a fair comparison</h1>"
           f"<div class='s'>PKG embedding track · item 34 · data {', '.join(meta['months'])} · generated {datetime.date.today()} · Internal: sector-level numbers only</div>"
           f"<h2>Summary</h2>{ul(summ)}<h2>Figures</h2>{figs}<h2>By sector, {last}</h2>{tb.to_html(index=False, border=0)}<h2>Method</h2>{ul(meth)}<h2>Caveats</h2>{ul(cav)}</body></html>")
    (OUT / "similarity_fair_report.html").write_text(doc, encoding="utf-8")
    log(f"report: {(OUT / 'similarity_fair_report.html').resolve()} · {len(FIG)} figures")


if not A.figs_only: measure()
data = load(); tables(*data); report(*data)
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
