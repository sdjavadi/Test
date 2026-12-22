"""PKG embedding track · item 35 helpers: corporate families, sectors with a fifth of the families hidden, second-order
peers by mutual money share, and the sector mix of a counterparty's other customers. Used by gnn_m2.py, gnn_profiles.py
and gnn_item35.py. Definitions are those of gnn_similarity_fair.py and gnn_profiles.py."""
import os, pathlib, time
import numpy as np, pandas as pd, scipy.sparse as sp
from gnn_common import log, read

SECS = ["11", "21", "22", "23", "31-33", "42", "44-45", "48-49", "51", "52", "53", "54", "55", "56", "61", "62", "71", "72", "81", "92"]
MERGE = {"31": "31-33", "32": "31-33", "33": "31-33", "44": "44-45", "45": "44-45", "48": "48-49", "49": "48-49"}
NS = len(SECS)                    # sector code NS = unknown or hidden
PEER_KEEP = 20                    # peers stored per customer
MIX_DIM = 2 * (NS + 1) + 1


def families(data, n):
    """Family code per node_id (same master power id; without one, a customer is its own family)."""
    ix = read(data, "index_customers", columns=["node_id", "pwr", "master_pwr_id"]).drop_duplicates("node_id")
    clean = lambda s: s.astype("string").str.strip().str.replace(r"^0+(?=.)", "", regex=True)
    mst, own = clean(ix["master_pwr_id"]), clean(ix["pwr"]); bad = mst.isna() | mst.isin(["", "0", "nan", "None", "<NA>"])
    f = pd.factorize(mst.where(~bad, "own:" + own.fillna("") + ":" + ix["node_id"].astype(str)))[0].astype("int64")
    n = max(n, int(ix["node_id"].max()) + 1); out = f.max() + 1 + np.arange(n, dtype="int64"); out[ix["node_id"].values] = f
    return out


def hidden_nodes(fam):
    """True for customers of the fifth of families whose sector no model input may use (a fixed hash of the family's smallest node id)."""
    first = pd.Series(np.arange(len(fam))).groupby(fam).min(); h = (first.values.astype("uint64") * np.uint64(2654435761)) % np.uint64(2**32)
    return pd.Series((h // np.uint64(7)) % np.uint64(5) == 0, index=first.index).reindex(fam).values


def sectors(data, n):
    """Two-digit sector code per node_id, NS where unknown."""
    lab = np.full(n, NS, dtype="int64"); N = pd.read_parquet(pathlib.Path(data) / "labels_naics.parquet").drop_duplicates("node_id")
    c = N["naics"].astype(str).str.extract(r"^(\d{2,6})")[0].str[:2].map(lambda v: MERGE.get(v, v) if isinstance(v, str) else None).map({s: i for i, s in enumerate(SECS)})
    k = c.notna().values & (N["node_id"].values < n); lab[N["node_id"].values[k]] = c.values[k].astype("int64"); return lab


def mix_of_others(p, din, c_node, fam, lab, ncp):
    """For every customer-counterparty link: what the counterparty's OTHER customers are (the customer and its sister companies
    taken out). Columns: share by sector (last = unknown) of the customers that pay it, then of the customers it pays, each
    customer counted once per direction; log of how many there are."""
    T = NS + 1; col = din.astype("int64") * T + lab[c_node]; one = np.ones(len(p), dtype="float32"); f = fam[c_node]
    C = sp.csr_matrix((one, (p, col)), shape=(ncp, 2 * T))
    g, _ = pd.factorize(p.astype("int64") * (int(fam.max()) + 1) + f); G = sp.csr_matrix((one, (g, col)), shape=(int(g.max()) + 1 if len(g) else 1, 2 * T))
    out = np.zeros((len(p), MIX_DIM), dtype="float16")
    for a in range(0, len(p), 200_000):
        s = slice(a, a + 200_000); m = np.asarray(C[p[s]].todense() - G[g[s]].todense()); n = m.sum(1)
        out[s, :-1] = np.divide(m, n[:, None], out=np.zeros_like(m), where=n[:, None] > 0); out[s, -1] = np.log1p(n) / 5
    return out


def _top(P, k):
    i, j = P["i"].values.astype("uint64"), P["j"].values.astype("uint64"); h = (i * np.uint64(11400714819323198485)) ^ (j * np.uint64(14029467366897019727))
    h ^= h >> np.uint64(31); h *= np.uint64(0x94D049BB133111EB); h ^= h >> np.uint64(29)
    P = P.iloc[np.lexsort((h, -np.round(P["w"].values.astype(float), 10), P["i"].values))].copy(); P["rank"] = P.groupby("i").cumcount(); return P[P["rank"] < k]


def peers(data, m, k, fam, hub_max=200, block_rows=3e7):
    """The k closest customers of every customer in month m by shared counterparties: Σ over shared nodes of
    min(share of i's dollars, share of j's dollars) ÷ log(customers of the node). Left out: sister companies, direct partners,
    nodes with more than hub_max customers. Columns i, j, w, n (shared nodes). Kept on disk next to the export after the first run."""
    f = pathlib.Path(data) / f"peers_h{hub_max}" / f"month={m}" / "part.parquet"
    if f.exists(): P = pd.read_parquet(f, columns=["i", "j", "w", "n", "rank"]); return P[P["rank"] < k].reset_index(drop=True)
    cp = read(data, "edges_cp", columns=["node_id", "cp_id", "s12_log"], months=[m]); cc = read(data, "edges_cc", columns=["node_id", "dst_node_id", "s12_log"], months=[m])
    cc = cc[cc["node_id"] != cc["dst_node_id"]]; off = int(cp["cp_id"].max()) + 1 if len(cp) else 0; u = np.expm1(cc["s12_log"].astype(float)).values
    a, b = cc["node_id"].values.astype("int64"), cc["dst_node_id"].values.astype("int64")
    E = pd.DataFrame({"i": np.r_[cp["node_id"].values.astype("int64"), a, b], "z": np.r_[cp["cp_id"].values.astype("int64"), off + b, off + a], "usd": np.r_[np.expm1(cp["s12_log"].astype(float)).values, u, u]})
    E = E.groupby(["i", "z"], as_index=False)["usd"].sum(); E = E[E["usd"] > 0]; E["u"] = E["usd"] / E["i"].map(E.groupby("i")["usd"].sum())
    n_ = len(fam); direct = np.unique(np.r_[a * n_ + b, b * n_ + a]); deg = E.groupby("z").size(); d = E["z"].map(deg)
    E = E[((d >= 2) & (d <= hub_max)).values].copy(); E["g"] = 1 / np.log(E["z"].map(deg).astype(float))
    cost = E["z"].map(deg).groupby(E["i"]).sum().sort_index(); ids, cs = cost.index.values, np.cumsum(cost.values)
    L0, R0 = E[["i", "z", "u", "g"]], E[["i", "z", "u"]].rename(columns={"i": "j", "u": "uj"}); out, s = [], 0
    while s < len(ids):
        t = max(int(np.searchsorted(cs, (cs[s - 1] if s else 0) + block_rows, side="right")), s + 1)
        L = L0[L0["i"].between(ids[s], ids[t - 1])].merge(R0, on="z"); L = L[fam[L["i"].values] != fam[L["j"].values]]
        L["w"] = np.minimum(L["u"], L["uj"]) * L["g"]; q = L.groupby(["i", "j"], sort=False)["w"].agg(["sum", "size"]).reset_index(); q.columns = ["i", "j", "w", "n"]
        q = q[~np.isin(q["i"].values * n_ + q["j"].values, direct)]; out.append(_top(q, PEER_KEEP)); s = t
    P = pd.concat(out, ignore_index=True) if out else pd.DataFrame({"i": [], "j": [], "w": [], "n": [], "rank": []})
    P = P.astype({"i": "int64", "j": "int64", "w": "float32", "n": "int32", "rank": "int32"})
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f"tmp_{os.getpid()}.pq"); P.to_parquet(tmp, index=False); os.replace(tmp, f)
    return P[P["rank"] < k].reset_index(drop=True)
