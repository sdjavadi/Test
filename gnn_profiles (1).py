"""PKG embedding track · partner profiles: are two clients alike when they deal with the same KINDS of partners?

Saeed's idea: an insurer pays law firms, body shops and people; another insurer in another state has a different pool of
partners but the same mix. Direct links and shared counterparties cannot see that. This script measures how far the mix
alone goes, at first and second order, and puts the saved embeddings through the same measure.

Profile of a client (month m, 12-month dollars, corporate sisters never counted):
  first order   its share of dollars by partner type and direction (pays / is paid by)
  second order  for each partner, the types of that partner's OTHER clients and partners (each counted once, the client
                itself and its sisters taken out), averaged with the client's share of dollars with that partner
  both          the two together, equal weight
  hidden        both, but every PNC client partner is just "PNC client" (what the current models can see of a partner's type)
Partner types: the NAICS sector for a PNC client; own-name account; name class × hub or not for a counterparty outside PNC.
Likeness of two profiles: cosine of the square-root shares, after taking out the average profile.

Measure: each client's --k most alike clients → share in its own two-digit sector ÷ that sector's share of the clients
that could be picked (lift; 1 = chance). Two versions:
  no connection   sisters, direct partners and clients sharing a counterparty are left out (the test of the idea)
  any client      only sisters left out
Checks built in: sector labels shuffled among clients and everything rebuilt (must give about 1), and size only.

Run:  python gnn_profiles.py                  (measures, figures, report; finds every ../metrics/gnn/*/embeddings folder)
      python gnn_profiles.py --figs_only
Output in --out: prof_*.csv, prof_meta.json, fig_*.png, profiles_report.html. Sector-level numbers only: no ids.
"""
import argparse, base64, datetime, html, io, json, pathlib, time
import numpy as np, pandas as pd, scipy.sparse as sp
from gnn_common import log, read, manifest, mi_of, ym_of
try:
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None; DEV = "numpy"

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2")
ap.add_argument("--out", default="../metrics/gnn/profiles")
ap.add_argument("--emb", action="append", default=[], help="embeddings folder (repeatable); default: every ../metrics/gnn/*/embeddings")
ap.add_argument("--months", default="", help="comma-separated YYYY-MM; default: the last month and 12 months before")
ap.add_argument("--k", type=int, default=20)
ap.add_argument("--hub_max", type=int, default=200)
ap.add_argument("--min_sector", type=int, default=200)
ap.add_argument("--min_sub", type=int, default=100, help="clients needed to show a three-digit industry")
ap.add_argument("--block", type=int, default=2048)
ap.add_argument("--block_rows", type=float, default=3e7)
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--figs_only", action="store_true")
ap.add_argument("--only_hidden", action="store_true", help="average only over customers whose sector item 35's models never see (gnn_rel.hidden_nodes)")
A = ap.parse_args()
t0 = time.time()
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
SECTOR = {"11": "Agriculture", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
          "31-33": "Manufacturing", "42": "Wholesale", "44-45": "Retail", "48-49": "Transport and warehousing",
          "51": "Information", "52": "Finance and insurance", "53": "Real estate", "54": "Professional services",
          "55": "Holding companies", "56": "Admin and support", "61": "Education", "62": "Health care",
          "71": "Arts and recreation", "72": "Accommodation and food", "81": "Other services", "92": "Public administration"}
MERGE = {"31": "31-33", "32": "31-33", "33": "31-33", "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}
SECS = list(SECTOR); NS = len(SECS)
MODES = ["no connection", "any client"]
M1, M2, MB, MH, MS = "first-order profile", "second-order profile", "both profiles", "both, partner sectors hidden", "size only"
R1, R2 = "direct partners", "shared counterparties"
SHUF = "both, sector labels shuffled"


# ═══════════════════════════════ building blocks ═══════════════════════════════
def rownorm(X):
    s = np.asarray(X.sum(1)).ravel(); return sp.diags(np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)) @ X


def ready(X):
    """Shares → square roots, average profile taken out, unit length (dense float32)."""
    X = np.sqrt(np.asarray(rownorm(sp.csr_matrix(X)).todense(), dtype=np.float32)); X -= X.mean(0, keepdims=True)
    return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-6)


def unit(X):
    X = np.asarray(X, dtype=np.float32); return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-6)


class Net:
    """One month: links seen from every client, with types that depend on the sector labels passed in."""
    def __init__(self, m, fam):
        cp = read(A.data, "edges_cp", columns=["node_id", "cp_id", "dir_in", "own", "s12_log"], months=[m])
        cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id", "s12_log"], months=[m]); cc = cc[cc["node_id"] != cc["dst_node_id"]]
        self.n = int(fam.index.max()) + 1; off = int(cp["cp_id"].max()) + 1 if len(cp) else 0; self.off = off
        self.fam = int(fam.max()) + 1 + np.arange(self.n, dtype=np.int64); self.fam[fam.index.values] = fam.values
        u12 = np.expm1(cc["s12_log"].astype(float)).values
        E = pd.concat([
            pd.DataFrame({"x": cp["node_id"].values, "z": cp["cp_id"].values.astype(np.int64), "d": cp["dir_in"].values.astype(int), "own": cp["own"].fillna(0).values.astype(int),
                          "usd": np.expm1(cp["s12_log"].astype(float)).values}),
            pd.DataFrame({"x": cc["node_id"].values, "z": off + cc["dst_node_id"].values.astype(np.int64), "d": 0, "own": 0, "usd": u12}),       # payer's view: pays
            pd.DataFrame({"x": cc["dst_node_id"].values, "z": off + cc["node_id"].values.astype(np.int64), "d": 1, "own": 0, "usd": u12})], ignore_index=True)
        E = E.groupby(["x", "z", "d"], as_index=False).agg(usd=("usd", "sum"), own=("own", "max")); E = E[E["usd"] > 0].reset_index(drop=True)
        E["cl"] = E["z"] >= off
        zc = np.where(E["cl"], E["z"] - off, 0); E["sis"] = E["cl"].values & (self.fam[zc] == self.fam[E["x"].values])
        E["u"] = E["usd"] / E["x"].map(E.groupby("x")["usd"].sum())
        self.E = E; self.active = np.unique(E["x"].values)
        self.deg = E.drop_duplicates(["x", "z"]).groupby("z")["x"].size()
        # type of the counterparties outside PNC: name class and hub tier, latest known value in the 12 months
        ms = [ym_of(mi_of(m) - i) for i in range(12)]; have = set(manifest(A.data)["months"])
        names = {int(v): str(k_) for k_, v in manifest(A.data).get("vocab", {}).get("name_class", {}).items()}
        self.cls = np.zeros(off, dtype=int); self.hub = np.zeros(off, dtype=int)
        try:
            for mm in reversed([q for q in ms if q in have]):
                C = read(A.data, "counterparties", columns=["cp_id", "hub_tier", "name_class"], months=[mm]); C = C[C["cp_id"] < off]
                c, h, i = C["name_class"].fillna(0).values.astype(int), C["hub_tier"].fillna(0).values.astype(int), C["cp_id"].values
                self.cls[i[c > 0]] = c[c > 0]; self.hub[i] = np.maximum(self.hub[i], (h > 0).astype(int))
        except (FileNotFoundError, KeyError) as e: log(f"counterparty types not read ({type(e).__name__}): all outside counterparties share one type")
        nc = max([0] + list(names)) + 1
        self.types = [SECTOR[s] for s in SECS] + ["PNC client, sector unknown", "Own account elsewhere"] + \
                     [f"Outside: {names.get(c, 'not classified')}{', hub' if h else ''}" for c in range(nc) for h in (0, 1)]
        self.T = len(self.types)

    def ztype(self, E, lab):
        t = np.empty(len(E), dtype=int); cl = E["cl"].values; z = E["z"].values
        t[cl] = lab[z[cl] - self.off]; o = ~cl
        t[o] = np.where(E["own"].values[o] > 0, NS + 1, NS + 2 + 2 * self.cls[z[o]] + self.hub[z[o]]); return t

    def first(self, lab):
        """clients × (direction, partner type): share of dollars; sisters left out."""
        E = self.E[~self.E["sis"]]
        return sp.csr_matrix((E["u"].values, (E["x"].values, E["d"].values * self.T + self.ztype(E, lab))), shape=(self.n, 2 * self.T))

    def second(self, lab):
        """clients × (direction to the partner, direction at the partner, type of the partner's other links)."""
        E, T, off = self.E, self.T, self.off
        ok = E["z"].map(self.deg).fillna(0).values <= A.hub_max
        ex = E[ok & ~E["sis"].values]                                                     # client → partner
        a = pd.DataFrame({"z": E["z"].values[ok], "d2": E["d"].values[ok], "t": lab[E["x"].values[ok]], "f": self.fam[E["x"].values[ok]]})      # partner's clients
        mid = np.unique(ex["z"].values[ex["cl"].values]) - off                             # partners that are clients: their outside links count too
        b = E[(~E["cl"].values) & np.isin(E["x"].values, mid)]
        b = pd.DataFrame({"z": b["x"].values + off, "d2": 1 - b["d"].values, "t": self.ztype(b, lab), "f": -1})
        Mb = pd.concat([a, b], ignore_index=True)
        zi = pd.Index(ex["z"].unique()); Mb = Mb[Mb["z"].isin(zi)]; mz = zi.get_indexer(Mb["z"]); col = Mb["d2"].values * T + Mb["t"].values
        C = sp.csr_matrix((np.ones(len(Mb)), (mz, col)), shape=(len(zi), 2 * T)); n_all = np.asarray(C.sum(1)).ravel()
        key = lambda z, f: z.astype(np.int64) * (int(self.fam.max()) + 2) + f.astype(np.int64) + 1
        kg = key(mz, Mb["f"].values); g = pd.Index(np.unique(kg))
        G = sp.csr_matrix((np.ones(len(Mb)), (g.get_indexer(kg), col)), shape=(len(g), 2 * T)); n_g = np.asarray(G.sum(1)).ravel()
        x, z, d = ex["x"].values, zi.get_indexer(ex["z"]), ex["d"].values
        gi = g.get_indexer(key(z, self.fam[x])); own = np.where(gi >= 0, n_g[np.maximum(gi, 0)], 0)      # the client's own family at that partner
        left = n_all[z] - own; k = left > 0; w = ex["u"].values[k] / left[k]
        out = []
        for dd in (0, 1):
            q = d[k] == dd; h = q & (gi[k] >= 0)
            P = sp.csr_matrix((w[q], (x[k][q], z[k][q])), shape=(self.n, len(zi))) @ C - sp.csr_matrix((w[h], (x[k][h], gi[k][h])), shape=(self.n, len(g))) @ G
            out.append(P)
        X = sp.hstack(out).tocsr(); X.data[X.data < 1e-9] = 0; X.eliminate_zeros(); return X

    def connected(self, ids):
        """clients × clients (positions in ids): direct partners or at least one shared counterparty (hubs do not count)."""
        E = self.E; e = E[(E["z"].map(self.deg) <= A.hub_max).values & np.isin(E["x"].values, ids)].drop_duplicates(["x", "z"])
        pos = pd.Index(ids); zi, zu = pd.factorize(e["z"])
        B = sp.csr_matrix((np.ones(len(e), dtype=np.float32), (pos.get_indexer(e["x"]), zi)), shape=(len(ids), max(len(zu), 1)))
        dd = E[E["cl"].values]; i, j = pos.get_indexer(dd["x"]), pos.get_indexer(dd["z"].values - self.off); k = (i >= 0) & (j >= 0)
        D = sp.csr_matrix((np.ones(int(k.sum()), dtype=np.float32), (i[k], j[k])), shape=(len(ids),) * 2); D = D + D.T
        BT, R = B.T.tocsr(), []
        for a in range(0, len(ids), 4096):
            c = (B[a:a + 4096] @ BT + D[a:a + 4096]).tocsr(); c.data = np.ones(len(c.data), dtype=np.int8); R.append(c.astype(np.int8))
        return sp.vstack(R).tocsr()

    def references(self, l2):
        """Direct partners and shared counterparties by mutual money share, sisters left out (as in the fair comparison): share of own sector per client."""
        E = self.E.groupby(["x", "z"], as_index=False)["u"].sum(); lab = pd.Series(l2)
        D = E[E["z"] >= self.off]; D = pd.DataFrame({"i": D["x"].values, "j": D["z"].values - self.off, "u": D["u"].values})
        r = D.rename(columns={"i": "j", "j": "i", "u": "uj"}); D = D.merge(r, on=["i", "j"], how="left"); D["w"] = np.minimum(D["u"], D["uj"].fillna(0))
        F = E[E["z"].map(self.deg).between(2, A.hub_max)].copy(); F["g"] = 1 / np.log(F["z"].map(self.deg).astype(float))
        cost = F["z"].map(self.deg).groupby(F["x"]).sum().sort_index(); cost = cost[cost.index.isin(lab.index)]; ids, cs = cost.index.values, np.cumsum(cost.values)
        L0, R0, dk = F[["x", "z", "u", "g"]], F[["x", "z", "u"]].rename(columns={"x": "j", "u": "uj"}), set((D["i"].values.astype(np.int64) * self.n + D["j"].values).tolist())
        dk = np.fromiter(dk, dtype=np.int64, count=len(dk)); out, a = [], 0
        while a < len(ids):
            b = max(int(np.searchsorted(cs, (cs[a - 1] if a else 0) + A.block_rows, side="right")), a + 1)
            L = L0[L0["x"].between(ids[a], ids[b - 1])].merge(R0, on="z"); L = L[(self.fam[L["x"].values] != self.fam[L["j"].values])]
            L["w"] = np.minimum(L["u"], L["uj"]) * L["g"]; G = L.groupby(["x", "j"], sort=False)["w"].sum().reset_index().rename(columns={"x": "i"})
            G = G[~np.isin(G["i"].values.astype(np.int64) * self.n + G["j"].values, dk)]; out.append(self._top(G)); a = b
        S2 = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["i", "j", "w"])
        S1 = self._top(D[self.fam[D["i"].values] != self.fam[D["j"].values]][["i", "j", "w"]]); res = {}
        for nm, P in [(R1, S1), (R2, S2)]:
            si, sj = P["i"].map(lab), P["j"].map(lab); k = (si.notna() & sj.notna()).values
            Q = pd.DataFrame({"i": P["i"].values[k], "w": P["w"].values[k].astype(float), "s": (si.values[k] == sj.values[k])}); Q["s"] = Q["s"] * Q["w"]
            q = Q.groupby("i")[["s", "w"]].sum(); res[nm] = (q["s"] / q["w"].where(q["w"] > 0)).dropna()
        return res

    @staticmethod
    def _top(P):
        h = (P["i"].values.astype(np.uint64) * np.uint64(11400714819323198485)) ^ (P["j"].values.astype(np.uint64) * np.uint64(14029467366897019727)); h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB)
        P = P.iloc[np.lexsort((h, -np.round(P["w"].values.astype(float), 10), P["i"].values))]; return P[P.groupby("i").cumcount() < A.k]


def nearest(X, famc, conn, seed):
    """Positions of the k most alike clients, in both modes. Equal scores (identical profiles are common) are ordered at random."""
    n, res = len(X), {m: np.full((len(X), A.k), -1, dtype=np.int64) for m in MODES}
    if torch is not None:
        T = torch.from_numpy(X).to(DEV); f = torch.from_numpy(famc).to(DEV); gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    else: rng = np.random.default_rng(seed)
    for a in range(0, n, A.block):
        b = min(a + A.block, n); c = conn[a:b].tocoo()
        if torch is not None:
            s = T[a:b] @ T.T; s += torch.rand(s.shape, device=DEV, generator=gen) * 1e-5; s[f[a:b, None] == f[None, :]] = -9
            for m in MODES[::-1]:
                if m == MODES[0]: s[torch.from_numpy(c.row.astype(np.int64)).to(DEV), torch.from_numpy(c.col.astype(np.int64)).to(DEV)] = -9
                v, j = torch.topk(s, A.k, dim=1); j[v < -5] = -1; res[m][a:b] = j.cpu().numpy()
        else:
            s = X[a:b] @ X.T; s += rng.random(s.shape, dtype=np.float32) * 1e-5; s[famc[a:b, None] == famc[None, :]] = -9
            for m in MODES[::-1]:
                if m == MODES[0]: s[c.row, c.col] = -9
                j = np.argpartition(-s, A.k, axis=1)[:, :A.k]; j[np.take_along_axis(s, j, 1) < -5] = -1; res[m][a:b] = j
    return res


def same_share(J, lab):
    """Share of each client's neighbours with its own code; −1 in lab = no code."""
    ok = (J >= 0) & (lab[J] >= 0); hit = ok & (lab[J] == lab[:, None]); n = ok.sum(1)
    return np.where((n > 0) & (lab >= 0), hit.sum(1) / np.maximum(n, 1), np.nan)


def boot(v, famc, rng):
    ok = np.isfinite(v); v, fi = v[ok], np.unique(famc[ok], return_inverse=True)[1]
    if len(v) == 0: return np.nan, np.nan, np.nan
    s, n = np.bincount(fi, v), np.bincount(fi).astype(float); W = rng.poisson(1.0, size=(A.boot, len(n))).astype(np.float32)
    return (s.sum() / n.sum(), *np.percentile((W @ s) / np.maximum(W @ n, 1e-9), [2.5, 97.5]))


# ═══════════════════════════════ the run ═══════════════════════════════
def measure():
    rng = np.random.default_rng(A.seed); MF = manifest(A.data)
    months = [m.strip() for m in A.months.split(",") if m.strip()] or [m for m in (ym_of(mi_of(MF["months"][-1]) - 12), MF["months"][-1]) if m in MF["months"]]
    N = pd.read_parquet(pathlib.Path(A.data) / "labels_naics.parquet"); N["naics"] = N["naics"].astype(str).str.extract(r"^(\d{2,6})")[0]
    N["l2"] = N["naics"].str[:2].map(lambda c: MERGE.get(c, c) if isinstance(c, str) else None); N = N[N["l2"].isin(SECTOR)].drop_duplicates("node_id")
    IX = read(A.data, "index_customers", columns=["node_id", "pwr", "master_pwr_id"]).drop_duplicates("node_id")
    clean = lambda s: s.astype("string").str.strip().str.replace(r"^0+(?=.)", "", regex=True); mst, own = clean(IX["master_pwr_id"]), clean(IX["pwr"])
    bad = mst.isna() | mst.isin(["", "0", "nan", "None", "<NA>"])
    fam = pd.Series(pd.factorize(mst.where(~bad, "own:" + own.fillna("") + ":" + IX["node_id"].astype(str)))[0], index=IX["node_id"].values)
    n = int(fam.index.max()) + 1; lab = np.full(n, NS, dtype=np.int64); lab[N["node_id"].values] = N["l2"].map({s: i for i, s in enumerate(SECS)}).values
    sub = N[N["naics"].str.len() >= 3]; s3u = sorted(sub["naics"].str[:3].unique()); lab3 = np.full(n, -1, dtype=np.int64); lab3[sub["node_id"].values] = sub["naics"].str[:3].map({s: i for i, s in enumerate(s3u)}).values
    embs = [pathlib.Path(e) for e in A.emb] or sorted(p for p in (OUT.parent).glob("*/embeddings") if p.is_dir())
    log(f"partner profiles · months {', '.join(months)} · k {A.k} · {DEV} · embeddings: {', '.join(p.parent.name for p in embs) or 'none found'}")
    OV, SE, SU, NP, HM = [], [], [], [], []
    for m in months:
        tm = time.time(); net = Net(m, fam); has = np.zeros(n, bool); has[net.active] = True
        ids_all = np.where(has & (lab < NS))[0]; l2 = pd.Series(lab[ids_all], index=ids_all)
        P1, P2 = net.first(lab), net.second(lab); r1, r2 = np.asarray(P1.sum(1)).ravel() > 0, np.asarray(P2.sum(1)).ravel() > 0
        hid = np.full(n, NS); H1, H2 = net.first(hid), net.second(hid)                    # every client partner = "PNC client"
        sl = lab.copy(); q = np.where(lab < NS)[0]; sl[q] = rng.permutation(lab[q])        # labels shuffled, profiles rebuilt from them
        Q1, Q2 = net.first(sl), net.second(sl)
        ref = net.references(l2)
        partners = net.E[~net.E["sis"]].drop_duplicates(["x", "z"]).groupby("x").size()
        lg = np.zeros((n, 3), dtype=np.float32); lg[net.active, 0] = np.log1p(net.E.groupby("x")["usd"].sum().reindex(net.active).values)
        lg[partners.index.values, 1] = np.log1p(partners.values); lg[net.active, 2] = net.E[net.E["d"] == 1].groupby("x")["usd"].sum().reindex(net.active).fillna(0).values / np.expm1(lg[net.active, 0])
        log(f"{m}: {len(ids_all):,} active clients with a sector · first-order profile {r1[ids_all].mean():.0%} · second-order {r2[ids_all].mean():.0%} · {net.T} partner types · {(time.time() - tm) / 60:.1f} min")
        poolA = ids_all[r1[ids_all]]; poolB = ids_all[r1[ids_all] & r2[ids_all]]; two = lambda a, b, p: np.hstack([ready(a[p]), ready(b[p])]) / np.sqrt(2)
        jobs = [(M1, poolA, lambda p: ready(P1[p]), lab), (M2, poolB, lambda p: ready(P2[p]), lab), (MB, poolB, lambda p: two(P1, P2, p), lab), (MH, poolB, lambda p: two(H1, H2, p), lab),
                (MS, poolA, lambda p: unit(np.c_[(lg[p] - lg[p].mean(0)) / lg[p].std(0).clip(1e-6), np.full(len(p), 3.0)]), lab), (SHUF, poolB, lambda p: two(Q1, Q2, p), sl)]
        for f in embs:
            try: X = read(f.parent, f.name, months=[m])
            except Exception as e: log(f"  {f.parent.name}: skipped ({type(e).__name__})"); continue
            ec = [c for c in X.columns if c.startswith("e") and c[1:].isdigit()]
            if X.empty or not ec: log(f"  {f.parent.name}: no embeddings for {m}"); continue
            X = X.drop_duplicates("node_id").set_index("node_id")[ec]; p = np.intersect1d(ids_all, X.index.values)
            jobs.append((f"embedding {f.parent.name}", p, (lambda p, X=X: unit(X.loc[p].values)), lab))
        conn_all = net.connected(ids_all); pos = pd.Index(ids_all)
        L = {}; S3 = {}                                                                     # (method, mode) → lift per client
        cache = {}
        for nm, p, build, lb in jobs:
            if len(p) <= A.k + 1: log(f"  {nm}: only {len(p)} clients, skipped"); continue
            kk = p.tobytes()
            if kk not in cache: i = pos.get_indexer(p); cache.clear(); cache[kk] = conn_all[i][:, i]
            J = nearest(build(p), net.fam[p], cache[kk], A.seed); b2 = np.bincount(lb[p], minlength=NS + 1) / len(p)
            c3 = lab3[p]; b3 = np.bincount(c3[c3 >= 0], minlength=len(s3u)) / max((c3 >= 0).sum(), 1)
            for mode in MODES:
                L[(nm, mode)] = pd.Series(same_share(J[mode], lb[p]) / b2[lb[p]], index=p)
                S3[(nm, mode)] = pd.Series(same_share(J[mode], c3) / np.where(c3 >= 0, b3[c3], np.nan), index=p)
            log(f"  {nm}: {len(p):,} clients · lift {L[(nm, MODES[0])].mean():.2f} with no connection, {L[(nm, MODES[1])].mean():.2f} any client")
        b2 = np.bincount(lab[ids_all], minlength=NS) / len(ids_all)
        for nm, v in ref.items(): L[(nm, MODES[1])] = v / b2[lab[v.index.values]]
        if A.only_hidden:
            from gnn_rel import families, hidden_nodes
            hid = hidden_nodes(families(A.data, n)); L = {k: v[hid[v.index.values]] for k, v in L.items()}; S3 = {k: v[hid[v.index.values]] for k, v in S3.items()}
            log(f"  averages over the {hid[ids_all].sum():,} customers with a hidden sector only")
        # same clients for every method built from the network or the embeddings (the two references keep the ones they can reach)
        same = poolB
        for (nm, mode), v in L.items():
            if nm not in ref: same = np.intersect1d(same, v.index.values)
        for (nm, mode), v in L.items():
            w = v.reindex(same); r = boot(w.values, net.fam[same], rng)
            OV.append(dict(month=m, method=nm, mode=mode, clients=int(v.notna().sum()), reach=v.notna().sum() / len(ids_all), lift=v.mean(), clients_same=int(w.notna().sum()), lift_same=r[0], lo=r[1], hi=r[2]))
            for s in range(NS):
                g = v[lab[v.index.values] == s]
                if len(g): r = boot(g.values, net.fam[g.index.values], rng); SE.append(dict(month=m, method=nm, mode=mode, sec=SECS[s], clients=int((lab[ids_all] == s).sum()), used=int(g.notna().sum()), lift=r[0], lo=r[1], hi=r[2]))
        for (nm, mode), v in S3.items():
            if nm in (M1, M2, MB, MH) or nm.startswith("embedding"):
                c = lab3[v.index.values]; g = v.groupby(c).agg(["mean", "size"])
                SU += [dict(month=m, method=nm, mode=mode, naics3=s3u[i], clients=int(r_["size"]), lift=r_["mean"]) for i, r_ in g[(g.index >= 0) & (g["size"] >= A.min_sub)].iterrows()]
        unlinked = ~np.isin(poolA, np.union1d(ref[R1].index.values, ref[R2].index.values))
        for nm, p in [(M1, poolA), (M2, poolB), (MB, poolB)]:
            v = L[(nm, MODES[0])]; c = partners.reindex(v.index).fillna(0)
            for bn, k_ in [("1 to 2", c.between(1, 2)), ("3 to 5", c.between(3, 5)), ("6 to 10", c.between(6, 10)), ("11 to 25", c.between(11, 25)), ("more than 25", c > 25), ("no other link at all", pd.Series(np.isin(v.index.values, poolA[unlinked]), index=v.index))]:
                NP.append(dict(month=m, method=nm, partners=bn, clients=int(k_.sum()), lift=v[k_.values].mean()))
        # partner mix by sector: average share of dollars by partner type, both directions together
        S = np.asarray(rownorm(P1[poolA]).todense()); S = S[:, :net.T] + S[:, net.T:]; avg = S.mean(0); grp = [(SECTOR[SECS[s]], lab[poolA] == s) for s in range(NS)]
        if "524" in s3u: grp.append(("Insurance (524)", lab3[poolA] == s3u.index("524")))
        for g, k_ in grp:
            if k_.sum() >= 30: HM += [dict(month=m, group=g, clients=int(k_.sum()), type=t, share=a, average=b) for t, a, b in zip(net.types, S[k_].mean(0), avg)]
        log(f"{m}: done in {(time.time() - tm) / 60:.1f} min")
    for nm, v in [("overall", OV), ("sector", SE), ("sub", SU), ("partners", NP), ("mix", HM)]: pd.DataFrame(v).to_csv(OUT / f"prof_{nm}.csv", index=False)
    (OUT / "prof_meta.json").write_text(json.dumps(dict(months=months, k=A.k, hub_max=A.hub_max, min_sector=A.min_sector, min_sub=A.min_sub, boot=A.boot, edge_min=MF.get("edge_min"))))


SUBN = {"524": "Insurance", "522": "Banks and lenders", "523": "Securities and investments", "541": "Professional services", "531": "Real estate", "236": "Building construction", "238": "Specialty trades",
        "621": "Doctors and clinics", "622": "Hospitals", "623": "Nursing and residential care", "624": "Social assistance", "441": "Vehicle dealers", "722": "Restaurants", "721": "Hotels", "611": "Education", "423": "Wholesale, durable goods",
        "424": "Wholesale, non-durable goods", "484": "Trucking", "561": "Admin services", "813": "Associations and nonprofits", "811": "Repair shops", "237": "Heavy construction", "551": "Holding companies", "713": "Recreation", "332": "Metal products", "333": "Machinery",
        "325": "Chemicals", "311": "Food manufacturing", "445": "Food stores", "921": "Government", "221": "Utilities", "511": "Publishing", "513": "Publishing", "518": "Data hosting", "334": "Computers and electronics", "488": "Transport support", "525": "Funds and trusts", "812": "Personal services"}


def load():
    rd = lambda x: pd.read_csv(OUT / f"prof_{x}.csv", dtype={"month": str, "sec": str, "naics3": str})
    return (json.loads((OUT / "prof_meta.json").read_text()), rd("overall"), rd("sector"), rd("sub"), rd("partners"), rd("mix"))


def order_of(O):
    e = sorted(x for x in O["method"].unique() if x.startswith("embedding")); return [M1, M2, MB, MH] + e + [MS, SHUF, R1, R2]


def tables(meta, O, S, U, P, H):
    last = meta["months"][-1]; f2 = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        for m in meta["months"]:
            t = O[O["month"] == m].copy(); t["o"] = t["method"].map({x: i for i, x in enumerate(order_of(O))}); t = t.sort_values(["mode", "o"], ascending=[False, True])
            log(f"overall, {m} (lift 1 = chance; lift_same with 95% interval: the same clients for every method):\n" +
                t[["mode", "method", "clients", "reach", "lift", "clients_same", "lift_same", "lo", "hi"]].to_string(index=False, formatters={"reach": "{:.0%}".format, "lift": f2, "lift_same": f2, "lo": f2, "hi": f2}))
        t = S[(S["month"] == last) & (S["clients"] >= meta["min_sector"])]; q = t[t["mode"] == MODES[0]]; w = q.pivot_table(index="sec", columns="method", values="lift")
        w = w[[c for c in [M1, M2, MB, MH] + [x for x in order_of(O) if x.startswith("embedding")] if c in w]]; z = q[q["method"] == MB].set_index("sec"); w["both 95% low"], w["both 95% high"] = z["lo"], z["hi"]
        r = t[(t["mode"] == MODES[1]) & (t["method"] == R2)].set_index("sec")["lift"]; w["(shared cptys)"] = r; w.insert(0, "clients", q.groupby("sec")["clients"].first()); w.index = [SECTOR[i] for i in w.index]
        w.columns = [c.replace(" profile", "").replace(" profiles", "").replace("partner sectors ", "").replace("embedding ", "emb ") for c in w.columns]
        log(f"by sector, {last}, no connection between the clients (last column: the shared-counterparty measure, for reference):\n" + w.sort_values("clients", ascending=False).to_string(float_format=f2))
        t = U[(U["month"] == last) & (U["mode"] == MODES[0])]; w = t.pivot_table(index="naics3", columns="method", values="lift"); w.insert(0, "clients", t[t["method"] == M1].set_index("naics3")["clients"]); w = w[["clients"] + [c for c in [M1, M2, MB, MH] if c in w]]
        w = w.sort_values(MB, ascending=False); w = pd.concat([w.head(15), w.loc[[i for i in ["524"] if i in w.index and i not in w.head(15).index]]]); w.index = [f"{i} {SUBN.get(i, '')}" for i in w.index]
        log(f"three-digit industries, {last}, no connection: lift for the same three-digit code (15 highest, and insurance):\n" + w.to_string(float_format=f2))
        t = P[P["month"] == last]; w = t.pivot_table(index="partners", columns="method", values="lift", sort=False)[[M1, M2, MB]]; w.insert(0, "clients", t[t["method"] == M1].set_index("partners")["clients"])
        log(f"by number of partners, {last}, no connection:\n" + w.to_string(float_format=f2))


# ═══════════════════════════════ figures and report ═══════════════════════════════
def report(meta, O, S, U, P, H):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    C1, C2, MUTE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "figure.dpi": 140, "savefig.dpi": 160, "savefig.bbox": "tight", "font.family": "DejaVu Sans", "axes.axisbelow": True})
    last = meta["months"][-1]; FIG = []

    def save(fig, key, title, cap):
        b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig); (OUT / f"fig_{key}.png").write_bytes(b.getvalue()); FIG.append((title, cap, base64.b64encode(b.getvalue()).decode()))

    T = O[O["month"] == last]; get = lambda nm, mode=MODES[0]: T[(T["method"] == nm) & (T["mode"] == mode)].iloc[0]
    # 1 · overall
    rows = [x for x in order_of(O) if ((T["method"] == x) & T["lift_same"].notna()).any()]; y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(8.4, .36 * len(rows) + 1.3)); ax.axvline(1, color=AXIS, lw=1)
    for yi, nm in zip(y, rows):
        for mode, c in [(MODES[1], MUTE), (MODES[0], C2)]:
            q = T[(T["method"] == nm) & (T["mode"] == mode)]
            if len(q) and np.isfinite(q["lift_same"].iloc[0]):
                q = q.iloc[0]; c = C1 if nm in (R1, R2) else c; ax.plot([q["lo"], q["hi"]], [yi, yi], color=c, lw=5, alpha=.28, solid_capstyle="butt"); ax.scatter(q["lift_same"], yi, s=54, color=c, edgecolor="white", linewidth=1.4, zorder=3)
                if mode == MODES[0] or nm in (R1, R2): ax.annotate(f"{q['lift_same']:.1f}", (q["lift_same"], yi), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(rows, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_ylim(-.6, len(rows) - .3); ax.set_xlim(0, None); ax.grid(axis="x", color=GRID, lw=.6)
    ax.set_xlabel("lift over chance for the client's own sector (line = chance)")
    ax.legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=7) for c in (C2, MUTE, C1)], ["no connection", "any client", "linked clients (reference)"], loc="lower left", bbox_to_anchor=(-.02, 1), ncol=3, fontsize=8.5)
    b, b1, b2, h, sh = get(MB), get(M1), get(M2), get(MH), get(SHUF)
    save(fig, "overall", "Can peers be found with no connection at all?", f"{last}, the same clients in every row where a method can reach them; bands are 95% intervals. Shuffled labels give {sh['lift_same']:.2f}: the measure itself does not create likeness.")
    # 2 · sectors
    q = S[(S["month"] == last) & (S["mode"] == MODES[0]) & (S["clients"] >= meta["min_sector"])]; z = q[q["method"] == MB].set_index("sec").sort_values("lift"); y = np.arange(len(z))
    fig, ax = plt.subplots(figsize=(8.4, .31 * len(z) + 1.4)); ax.axvline(1, color=AXIS, lw=1); ax.hlines(y, z["lo"], z["hi"], color=INK, lw=1.6, alpha=.55)
    ax.scatter(z["lift"], y, s=58, color=INK, edgecolor="white", linewidth=1.4, zorder=3)
    for nm, c in [(M1, C1), (M2, C2)]: ax.scatter(q[q["method"] == nm].set_index("sec")["lift"].reindex(z.index), y, s=34, color=c, edgecolor="white", linewidth=1.1, zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([SECTOR[i] for i in z.index], color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlim(0, None); ax.grid(axis="x", color=GRID, lw=.6); ax.set_ylim(-.7, len(z) - .3)
    ax.set_xlabel("lift over chance, clients with no connection"); ax.legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=6) for c in (INK, C1, C2)], ["both profiles (95% interval)", "first order", "second order"], loc="lower left", bbox_to_anchor=(-.02, 1), ncol=3, fontsize=8.5)
    sure = z[z["lo"] > 1]; save(fig, "sectors", "Which sectors have a recognisable partner mix", f"{last}. With both profiles the interval is above 1 in {len(sure)} of {len(z)} sectors. Lift is easier to reach in small sectors, so compare methods within a sector.")
    # 3 · partner mix
    q = H[H["month"] == last]; pw = q.pivot_table(index="group", columns="type", values="share"); av = q.groupby("type")["average"].first(); keep = [t for t in q["type"].unique() if av[t] >= .002]
    og = [g for g in q["group"].unique() if g in pw.index]; V = np.log2((pw.loc[og, keep] + 1e-4) / (av[keep] + 1e-4)); cm = LinearSegmentedColormap.from_list("d", [C1, "#a9cbf2", "#f3f3f3", "#fac3a6", C2])
    fig, ax = plt.subplots(figsize=(.36 * len(keep) + 3, .3 * len(og) + 2.4)); im = ax.imshow(V.values, cmap=cm, vmin=-2.5, vmax=2.5, aspect="auto")
    ax.set_xticks(range(len(keep))); ax.set_xticklabels(keep, rotation=50, ha="right", color=INK, fontsize=8); ax.set_yticks(range(len(og))); ax.set_yticklabels(og, color=INK, fontsize=8.5); ax.tick_params(length=0)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(keep)), minor=True); ax.set_yticks(np.arange(-.5, len(og)), minor=True); ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)
    ax.set_xlabel("partner type"); ax.set_ylabel("client's sector"); cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.015, ticks=[-2, -1, 0, 1, 2]); cb.ax.set_yticklabels(["¼×", "½×", "average", "2×", "4×"]); cb.outline.set_visible(False)
    save(fig, "mix", "Who each sector deals with", f"{last}. Average share of dollars with each partner type, against the average client; orange = more than average, blue = less. Sister companies left out; partner types under 0.2% of dollars not shown.")
    head = "Yes: the partner mix alone finds peers with no connection." if b["lo"] > 1.5 else ("The partner mix alone finds peers only weakly." if b["lo"] > 1 else "The partner mix alone does not find peers.")
    em = [x for x in rows if x.startswith("embedding")]; r2 = get(R2, MODES[1])
    summ = [f"<b>{head}</b> Lift {b['lift_same']:.1f} (95% {b['lo']:.1f} to {b['hi']:.1f}) with both profiles; first order {b1['lift_same']:.1f}, second order {b2['lift_same']:.1f}. Shared counterparties, for reference: {r2['lift_same']:.1f}.",
            f"<b>Partner sectors matter.</b> With the sector of PNC client partners hidden, the lift is {h['lift_same']:.1f}.", f"<b>Checks.</b> Shuffled labels {sh['lift_same']:.2f}; size only {get(MS)['lift_same']:.1f}."]
    if em: summ.insert(2, "<b>Embeddings, no connection.</b> " + "; ".join(f"{x.replace('embedding ', '')} {get(x)['lift_same']:.1f}" for x in em) + ".")
    edge = f"${meta['edge_min']:,}" if meta.get("edge_min") else "the export's threshold"
    cav = [f"Only links of at least {edge} over 12 months are in the network: small payments to people, repair shops and the like are missing from the mix.", "Counterparties outside PNC have a name class and a hub flag, no industry.",
           f"Counterparties with more than {meta['hub_max']} clients count in the first-order mix, but not as a connection and not in the second order.", "The second-order profile uses the known sectors of other clients; the pair compared never see each other's sector.",
           "'No connection' means no direct link and no shared counterparty; the clients can still be linked over longer paths."]
    ul = lambda v: "<ul>" + "".join(f"<li>{i}</li>" for i in v) + "</ul>"
    figs = "".join(f"<figure><figcaption class='t'>Figure {i} · {html.escape(t)}</figcaption><img alt='{html.escape(t)}' src='data:image/png;base64,{x}'><figcaption>{html.escape(c)}</figcaption></figure>" for i, (t, c, x) in enumerate(FIG, 1))
    css = ("body{font-family:Segoe UI,Arial,sans-serif;color:#191919;max-width:960px;margin:32px auto;padding:0 20px;line-height:1.5}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}"
           ".s{color:#666;font-size:13px}li{margin:4px 0}figure{margin:22px 0 30px}img{max-width:100%}figcaption{color:#666;font-size:12.5px}figcaption.t{color:#191919;font-weight:600;font-size:14px;margin-bottom:6px}")
    (OUT / "profiles_report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>PKG · Partner profiles</title><style>{css}</style></head><body><h1>Same kinds of partners, no connection</h1><div class='s'>PKG embedding track · data {', '.join(meta['months'])} · "
                                              f"generated {datetime.date.today()} · Internal: sector-level numbers only</div><h2>Summary</h2>{ul(summ)}<h2>Figures</h2>{figs}<h2>Caveats</h2>{ul(cav)}</body></html>", encoding="utf-8")
    log(f"report: {(OUT / 'profiles_report.html').resolve()} · {len(FIG)} figures")


if not A.figs_only: measure()
if A.only_hidden:                                                    # used by gnn_item35.py: one table is enough
    O = pd.read_csv(OUT / "prof_overall.csv", dtype={"month": str}); O = O[(O["month"] == O["month"].max()) & (O["mode"] == MODES[0])]
    log("no connection, customers with a hidden sector only:\n" + O[["method", "clients_same", "lift_same", "lo", "hi"]].round(2).to_string(index=False))
else: data = load(); tables(*data); report(*data)
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
