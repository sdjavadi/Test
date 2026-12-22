"""PKG embedding track · Model 2: temporal graph network.

Each month is one graph: customers and outside counterparties, joined by that month's payment relationships (both
directions), plus customer-to-customer payments. Two attention layers pass messages along the edges, using the edges'
own features (dollars, counts, cadence, periodicity). A memory per customer (GRU) carries what was learned from month
to month. The customer's embedding goes to the same five heads as Model 1, plus a link head that scores which
counterparties PNC already sees a customer will start paying (or being paid by) next month.

Same customer features as Model 1 (including the aggregates of its own edges), so what Model 2 adds is the
counterparties, the other customers it reaches through them, and the memory.

Written in plain PyTorch (no torch_scatter / pyg_lib / torch_sparse needed). Trained full-batch per month, months in
order; memory is carried across months and detached each month. Each kind of edge is recomputed in the backward pass
(checkpointing), so GPU memory stays near one kind's edge tensors.

Options added in v7 (all off by default, so the default run is the v2b model with the new link evaluation):
  --ema D          average the weights over steps (decay D, e.g. 0.95); validate, save and embed with the average
  --persist        heads also see this month's level (flows, 3-month medians, edge counts) directly
  --pair           link head also gets pair features: estimated count of peers who already pay the counterparty
                   (random-projection sketch, as in TPNet), customer–customer neighbours who pay it, popularity, degree
  --walk_neg       hard training negatives: counterparties the customer's peers pay (customer → counterparty → peer →
                   counterparty), never the customer's current counterparties
  --live K         test months: K fine-tuning steps on the previous month (1-month heads + links, all known by then)
                   before scoring each month, as a monthly refresh would
  --load DIR       skip training, use DIR/model.pt (same architecture flags) — e.g. to test --live cheaply
  --no_mem / --no_edge_feat / --no_cc   ablations
Item 35 (three kinds of customer links; helpers in gnn_rel.py):
  --split_sis      payments between sister companies (same master power id) get their own message, apart from trade
  --peers K        links to the K closest customers by shared counterparties (mutual money share; sisters, direct partners
                   and hubs left out), rebuilt every month from that month's edges; K up to 20
  --sector         links towards a customer carry the sector mix of that counterparty's other customers, or the partner's
                   sector when it is a PNC customer. Sectors of a fifth of the corporate families are hidden from every input
Link evaluation (always): each new relationship ranked against 100 negatives (40 any counterparty, 30 by popularity,
30 peers pay it; never a current or earlier pair of the customer), MRR and Hits@10, for the model and two baselines:
popularity and peers (sketch). EdgeBank does not apply: a new relationship has nothing in the 12+ months before.

Run on the GPU server:  python gnn_m2.py [--data ../data/gnn_v2] [--out ../metrics/gnn/m2] [--epochs 120] [options]
Output: the job log, plus in --out: model.pt, prep*.json, embeddings/month=…/part.parquet, train_log.csv,
heads_eval.csv, link_eval.csv, link_rank.csv, run.json
"""
import argparse, copy, json, math, os, pathlib, time
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # avoids fragmentation (v2 run: 6.7 GB reserved but unusable)
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from gnn_common import (size_band_eval, SIZE_NOTE, persist_idx, cls_codes_of, aggregate_edges, scenario_tables, SCENARIO_NOTE, log, read, manifest, customer_frame, Prep, head_targets, label_mask, split, holdout, HEADS, write_embeddings,
                        auc, mi_of, VAL_FIRST, TEST_FIRST)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2"); ap.add_argument("--out", default="../metrics/gnn/m2")
ap.add_argument("--emb", type=int, default=64); ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--heads", type=int, default=4); ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--edge_dim", type=int, default=32); ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--patience", type=int, default=10); ap.add_argument("--link_w", type=float, default=1.0)
ap.add_argument("--steps_per_month", type=int, default=1, help="optimiser steps on each training month per epoch")
ap.add_argument("--no_ckpt", action="store_true", help="keep all layer activations (faster, more GPU memory)")
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--ema", type=float, default=0.0); ap.add_argument("--persist", action="store_true")
ap.add_argument("--pair", action="store_true"); ap.add_argument("--walk_neg", action="store_true")
ap.add_argument("--sketch", type=int, default=64, help="width of the random projection for peer counts")
ap.add_argument("--peer_cap", type=int, default=2000, help="counterparties with more customers than this are not used to find peers")
ap.add_argument("--live", type=int, default=0); ap.add_argument("--live_lr", type=float, default=2e-4)
ap.add_argument("--load", default=""); ap.add_argument("--n_neg_eval", type=int, default=100)
ap.add_argument("--scenario", type=int, default=0, help="with --load: payers to stop per scenario month (contagion check); skips the usual outputs")
ap.add_argument("--scenario_months", default="2026-01,2026-02,2026-03"); ap.add_argument("--shock_min", type=float, default=10_000)
ap.add_argument("--split_sis", action="store_true"); ap.add_argument("--peers", type=int, default=0); ap.add_argument("--sector", action="store_true")
ap.add_argument("--no_mem", action="store_true"); ap.add_argument("--no_edge_feat", action="store_true"); ap.add_argument("--no_cc", action="store_true")
A = ap.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed)
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Model 2 · torch {torch.__version__} · device {DEV}" + (
    f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)" if DEV.type == "cuda" else ""))
assert A.hidden % A.heads == 0, "--hidden must be divisible by --heads"

# ═════════════════════════ data ═════════════════════════
t0 = time.time()
MAN = manifest(A.data); MONTHS = MAN["months"]; ROLES = MAN["roles"]
C, FEATS, LABELS = customer_frame(A.data, MAN)
T = head_targets(C); M = label_mask(C, T); tr, va, te = split(C)
VF, TF = mi_of(VAL_FIRST), mi_of(TEST_FIRST)
log(f"customer-months {len(C):,} · features {len(FEATS)} · months {MONTHS[0]} … {MONTHS[-1]} · "
    f"train {int(tr.sum()):,} / val {int(va.sum()):,} / test {int(te.sum()):,} · {time.time() - t0:.0f}s")
LD = pathlib.Path(A.load) if A.load else None
P = Prep.load(LD / "prep.json") if LD else Prep().fit(C, FEATS, tr); P.save(OUT / "prep.json")
X = P.transform(C)
HN = [h for h, _, _ in HEADS]; KIND = [k for _, k, _ in HEADS]
Y = T[HN].fillna(0.0).values.astype("float32"); MK = M[HN].values.astype("float32")
NID = C.node_id.values.astype("int64"); CT = C.t.values
N_NODE = int(NID.max()) + 1
ROWS = {m: (int(np.searchsorted(CT, mi_of(m), "left")), int(np.searchsorted(CT, mi_of(m), "right"))) for m in MONTHS}
HOLD = holdout(NID)
PI = persist_idx(P)
if A.persist: log(f"persistence inputs to the heads: {[P.feats[i] for i in PI]}")
HAS_EDGE = ((C.n_edges_in.fillna(0) + C.n_edges_out.fillna(0)) > 0).values
log(f"input width {P.dim} · customers with an edge {HAS_EDGE.mean():.1%} of customer-months")

E_CAT = ["rg_cadence", "rg_cadence_class", "rg_status"]                 # coded categories (0 = none)
E_NUM = [c for c in ROLES["edges_cp"]["feature"] if c not in E_CAT + ["dir_in"]]
CC_NUM = [c for c in ROLES["edges_cc"]["feature"] if c not in E_CAT]
P_CAT = ["hub_tier", "name_class"]
P_NUM = [c for c in ROLES["counterparties"]["feature"] if c not in P_CAT]


def fix_cp(p):
    """Counterparties with no history at t carry age = t − 10⁶ in the export: make that 'no history' (missing)."""
    p = p.copy(); p.loc[p.age < 0, "age"] = np.nan
    return p


# preprocessing for edges and counterparties: fitted on a sample of training months
fit_m = [m for m in MONTHS if mi_of(m) < VF]
fit_m = [fit_m[i] for i in np.unique(np.linspace(0, len(fit_m) - 1, min(4, len(fit_m))).round().astype(int))]
_e = read(A.data, "edges_cp", columns=E_NUM, months=fit_m)
EP = Prep.load(LD / "prep_edges_cp.json") if LD else Prep(log_all=True).fit(_e, E_NUM, np.ones(len(_e), bool)); EP.save(OUT / "prep_edges_cp.json")
_c = read(A.data, "edges_cc", columns=CC_NUM, months=fit_m)
CP_ = (Prep.load(LD / "prep_edges_cc.json") if LD and (LD / "prep_edges_cc.json").exists() else Prep(log_all=True).fit(_c, CC_NUM, np.ones(len(_c), bool))) if len(_c) else None
if CP_: CP_.save(OUT / "prep_edges_cc.json")
_p = fix_cp(read(A.data, "counterparties", columns=P_NUM, months=fit_m))
PP = Prep.load(LD / "prep_counterparties.json") if LD else Prep(log_all=True).fit(_p, P_NUM, np.ones(len(_p), bool)); PP.save(OUT / "prep_counterparties.json")
del _e, _c, _p


def locate(ids_sorted, x):
    """Position of each x in ids_sorted, −1 where absent."""
    if len(ids_sorted) == 0: return np.full(len(x), -1)
    i = np.searchsorted(ids_sorted, x).clip(0, len(ids_sorted) - 1)
    return np.where(ids_sorted[i] == x, i, -1)


def cats(df, cols):
    return np.stack([df[c].fillna(0).clip(lower=0).astype("int64").values for c in cols], 1) if cols else np.zeros((len(df), 0), "int64")


def month_edges(m, ids, cpid):
    """This month's customer–counterparty edges in the order the model uses (out-edges first, then in-edges)."""
    e = read(A.data, "edges_cp", columns=["node_id", "cp_id", "dir_in"] + E_NUM + E_CAT, months=[m])
    ec, ep = locate(ids, e.node_id.values), locate(cpid, e.cp_id.values); ok = (ec >= 0) & (ep >= 0)
    e, ec, ep = e[ok], ec[ok], ep[ok]
    od = np.argsort(e.dir_in.values, kind="stable")
    return e.iloc[od].reset_index(drop=True), ec[od], ep[od], ok


ITEM35 = A.split_sis or A.peers > 0 or A.sector
if ITEM35:
    import gnn_rel as REL
    assert A.peers <= REL.PEER_KEEP, f"--peers is at most {REL.PEER_KEEP}"
    FAM = REL.families(A.data, N_NODE); HID = REL.hidden_nodes(FAM); SEC = REL.sectors(A.data, len(FAM)); known_ = SEC < REL.NS
    log(f"item 35 · sisters apart {A.split_sis} · peers {A.peers} · sector mix {A.sector}: sector known for {known_[:N_NODE].mean():.0%} of customers, "
        f"hidden from the model for {HID[known_].mean():.0%} of those")
    SEC = np.where(HID, REL.NS, SEC)


def item35_edges(m, ids, cpid, e, ec, ep, cc, ca, cb):
    """The extra tensors of this month's graph (only those the options ask for)."""
    out = {}
    if A.split_sis or A.sector: sis = FAM[ids[ca]] == FAM[ids[cb]]
    if A.split_sis: out["sis"] = torch.from_numpy(sis)
    if A.sector:
        out["mix"] = torch.from_numpy(REL.mix_of_others(ep, e.dir_in.values, ids[ec], FAM, SEC, len(cpid)))
        out["sp"] = torch.from_numpy(np.where(sis, REL.NS, SEC[ids[ca]])); out["sq"] = torch.from_numpy(np.where(sis, REL.NS, SEC[ids[cb]]))   # payer's, payee's sector
    if A.peers:
        q = REL.peers(A.data, m, A.peers, FAM); i, j = locate(ids, q["i"].values), locate(ids, q["j"].values); k = (i >= 0) & (j >= 0); w = q["w"].values[k].astype("float32")
        out["pd"], out["ps"] = torch.from_numpy(i[k]), torch.from_numpy(j[k])
        out["px"] = torch.from_numpy(np.stack([w, np.log1p(1000 * w) / 7, np.log1p(q["n"].values[k]) / 3], 1).astype("float32"))
    return out


D, STAT = {}, []
for m in MONTHS:
    r0, r1 = ROWS[m]; ids = NID[r0:r1]
    p = fix_cp(read(A.data, "counterparties", months=[m]).sort_values("cp_id"))
    cpid = p.cp_id.values.astype("int64")
    e, ec, ep, ok = month_edges(m, ids, cpid)
    cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id"] + CC_NUM + E_CAT, months=[m])
    ca, cb = locate(ids, cc.node_id.values), locate(ids, cc.dst_node_id.values); okc = (ca >= 0) & (cb >= 0)
    cc = cc[okc]
    nw = read(A.data, "new_edges", columns=["node_id", "cp_id", "dir_in", "cust_cust", "cp_new"], months=[m])
    nw = nw[nw.cust_cust == 0]
    deg = np.bincount(ep, minlength=len(cpid))
    nc, npp = locate(ids, nw.node_id.values), locate(cpid, nw.cp_id.fillna(-1).values.astype("int64"))
    known = (nc >= 0) & (npp >= 0) & (deg[npp.clip(0)] > 0)          # counterparty already has PNC edges at t
    D[m] = dict(
        r0=r0, r1=r1, ncp=len(cpid), cpid=torch.from_numpy(cpid),
        xp=torch.from_numpy(PP.transform(p)), pc=torch.from_numpy(cats(p, P_CAT)),
        es=torch.from_numpy(ec), ed=torch.from_numpy(ep), din=torch.from_numpy(e.dir_in.values.astype(bool)),
        no=int((e.dir_in.values == 0).sum()),
        ex=torch.from_numpy(EP.transform(e)), ecat=torch.from_numpy(cats(e, E_CAT)),
        cs=torch.from_numpy(ca[okc]), cd=torch.from_numpy(cb[okc]),
        cx=torch.from_numpy(CP_.transform(cc)) if CP_ and len(cc) else torch.zeros((0, CP_.dim if CP_ else 1)),
        ccat=torch.from_numpy(cats(cc, E_CAT)),
        **(item35_edges(m, ids, cpid, e, ec, ep, cc, ca[okc], cb[okc]) if ITEM35 else {}),
        lc=torch.from_numpy(nc[known]), lp=torch.from_numpy(npp[known]), ldir=torch.from_numpy(nw.dir_in.values[known].astype(bool)))
    STAT.append(dict(month=m, customers=r1 - r0, counterparties=len(cpid), edges_cp=len(e), edges_cp_dropped=int((~ok).sum()),
                     edges_cc=int(okc.sum()), new_known=int(known.sum()), new_other=int((~known).sum()),
                     **({"sister_edges": int(D[m]["sis"].sum())} if A.split_sis else {}), **({"peer_links": len(D[m]["ps"])} if A.peers else {})))
ST = pd.DataFrame(STAT)
NCPG = int(max(int(D[m]["cpid"].max()) if len(D[m]["cpid"]) else 0 for m in MONTHS)) + 1   # global counterparty ids < NCPG
assert N_NODE * NCPG * 2 < 2**62, "pair keys would overflow int64"
for m in MONTHS:   # this month's (customer, counterparty, direction) keys, global ids (earlier pairs are kept out of the negatives)
    d_ = D[m]; gc = torch.from_numpy(NID[d_["r0"]:d_["r1"]])[d_["es"]]; gp = d_["cpid"][d_["ed"]]
    d_["gk"] = torch.unique((gc * NCPG + gp) * 2 + d_["din"].long())
CARD_E = [int(max(D[m]["ecat"][:, i].max().item() if len(D[m]["ecat"]) else 0 for m in MONTHS)) + 2 for i in range(len(E_CAT))]
CARD_P = [int(max(D[m]["pc"][:, i].max().item() if len(D[m]["pc"]) else 0 for m in MONTHS)) + 2 for i in range(len(P_CAT))]
log(f"graphs built in {time.time() - t0:.0f}s · edge input {EP.dim} · customer–customer edge input {CP_.dim if CP_ else 0} · "
    f"counterparty input {PP.dim}\n" + ST.to_string(index=False) +
    "\n(new_known: next month's new relationships with a counterparty PNC already sees at t — the link head's positives; "
    "new_other: counterparty new to PNC or not a node)")


# ═════════════════════════ model ═════════════════════════
def seg_softmax(a, idx, n):
    """Softmax of a [E, h] over edges sharing the same destination idx."""
    mx = torch.full((n, a.shape[1]), -1e30, device=a.device, dtype=a.dtype)
    mx = mx.scatter_reduce(0, idx[:, None].expand_as(a), a, "amax", include_self=True)
    ex = (a - mx[idx]).exp()
    s = torch.zeros((n, a.shape[1]), device=a.device, dtype=a.dtype).index_add_(0, idx, ex)
    return ex / (s[idx] + 1e-16)


class Enc(nn.Module):
    """Numbers + small categories → width H."""
    def __init__(s, d, cards, H, p):
        super().__init__()
        s.cat = nn.ModuleList(nn.Embedding(k, 4) for k in cards)
        s.net = nn.Sequential(nn.Linear(d + 4 * len(cards), H), nn.GELU(), nn.Dropout(p), nn.Linear(H, H)); s.ln = nn.LayerNorm(H)
    def forward(s, x, c):
        z = torch.cat([x] + [e(c[:, i].clamp(max=e.num_embeddings - 1)) for i, e in enumerate(s.cat)], 1)
        return s.ln(s.net(z))


class Rel(nn.Module):
    """Messages along one kind of edge (src → dst): message from the sender and the edge's features; attention by the
    receiver over its edges; plus the log of how many edges it has (attention alone would hide the count)."""
    def __init__(s, H, De, heads):
        super().__init__()
        s.h, s.dk = heads, H // heads
        s.ws, s.we = nn.Linear(H, H), nn.Linear(De, H, bias=False)
        s.q, s.k = nn.Linear(H, H), nn.Linear(H, H, bias=False)
        s.deg = nn.Parameter(torch.zeros(H))
    def forward(s, xs, xd, src, dst, ea):
        n = xd.shape[0]
        if len(src) == 0: return torch.zeros_like(xd)
        msg = F.gelu(s.ws(xs)[src] + s.we(ea))
        a = (s.q(xd)[dst].view(-1, s.h, s.dk) * s.k(msg).view(-1, s.h, s.dk)).sum(-1) / math.sqrt(s.dk)
        al = seg_softmax(a, dst, n)
        out = torch.zeros((n, s.h, s.dk), device=xd.device, dtype=xd.dtype).index_add_(0, dst, al.unsqueeze(-1) * msg.view(-1, s.h, s.dk))
        deg = torch.zeros(n, device=xd.device, dtype=xd.dtype).index_add_(0, dst, torch.ones(len(dst), device=xd.device, dtype=xd.dtype))
        return out.view(n, -1) + torch.log1p(deg)[:, None] * s.deg


RELS = ["c2p_out", "c2p_in", "p2c_out", "p2c_in", "c2c_payer", "c2c_payee"] + (["sis_payer", "sis_payee"] if A.split_sis else []) + (["peer"] if A.peers else [])


class Layer(nn.Module):
    def __init__(s, H, De, heads, p):
        super().__init__()
        s.r = nn.ModuleDict({k: Rel(H, De, heads) for k in RELS})
        s.oc, s.op = nn.Linear(H, H), nn.Linear(H, H); s.lc, s.lp = nn.LayerNorm(H), nn.LayerNorm(H); s.dp = nn.Dropout(p)
    def forward(s, xc, xp, ea, eac, G, ckpt=False, x35=None):
        """ckpt: each kind of edge is recomputed separately in the backward pass, so GPU memory holds one kind's edge
        tensors at a time (layer-level recomputation held all six: 31 GB on the v2 data)."""
        def r(k, *a):
            return checkpoint(s.r[k], *a, use_reentrant=False) if ckpt else s.r[k](*a)
        no, es, ed = G["no"], G["es"], G["ed"]              # edges [:no] customer pays counterparty · [no:] counterparty pays customer
        hp = r("c2p_out", xc, xp, es[:no], ed[:no], ea[:no]) + r("c2p_in", xc, xp, es[no:], ed[no:], ea[no:])
        ec_, ea1, ea2, epe = x35 if x35 else (ea, eac, eac, None)      # edge inputs towards customers: with the sector information when it is on
        cs, cd = G["cs"], G["cd"]
        hc = r("p2c_out", xp, xc, ed[:no], es[:no], ec_[:no]) + r("p2c_in", xp, xc, ed[no:], es[no:], ec_[no:])
        if "sis" in G:                                      # sister companies apart from other customers
            q, f = G["sis"], ~G["sis"]
            hc = (hc + r("c2c_payer", xc, xc, cs[f], cd[f], ea1[f]) + r("c2c_payee", xc, xc, cd[f], cs[f], ea2[f])
                  + r("sis_payer", xc, xc, cs[q], cd[q], ea1[q]) + r("sis_payee", xc, xc, cd[q], cs[q], ea2[q]))
        else:
            hc = hc + r("c2c_payer", xc, xc, cs, cd, ea1) + r("c2c_payee", xc, xc, cd, cs, ea2)
        if epe is not None: hc = hc + r("peer", xc, xc, G["ps"], G["pd"], epe)
        return s.lc(xc + s.dp(s.oc(F.gelu(hc)))), s.lp(xp + s.dp(s.op(F.gelu(hp))))


NPF = 5   # pair features: popularity, customer degree, peers (sketch), peers normalised, customer–customer neighbours


class M2(nn.Module):
    def __init__(s, d, dp, de, dc, H, De, E, heads, L, p, n_heads):
        super().__init__()
        s.cust = nn.Sequential(nn.Linear(d, 2 * H), nn.GELU(), nn.Dropout(p), nn.Linear(2 * H, H))
        s.mem_in = nn.Linear(H, H, bias=False); s.cln = nn.LayerNorm(H)
        s.cp = Enc(dp, CARD_P, H, p)
        s.ecp = Enc(de, CARD_E, De, p); s.ecc = Enc(max(dc, 1), CARD_E, De, p)
        s.layers = nn.ModuleList(Layer(H, De, heads, p) for _ in range(L))
        s.gru = nn.GRUCell(H, H)
        s.emb = nn.Sequential(nn.Linear(2 * H, E), nn.LayerNorm(E))
        s.heads = nn.Linear(E, n_heads)                     # linear heads, as in Model 1
        s.skip = nn.Linear(len(PI), n_heads) if A.persist else None
        s.lc = nn.ModuleDict({"in": nn.Linear(E, 64), "out": nn.Linear(E, 64)})
        s.lp = nn.ModuleDict({"in": nn.Linear(H, 64), "out": nn.Linear(H, 64)})
        s.lb = nn.Parameter(torch.zeros(2))
        s.e_mix = nn.Sequential(nn.Linear(REL.MIX_DIM, De), nn.GELU(), nn.Linear(De, De)) if A.sector else None
        s.e_sec = nn.Embedding(REL.NS + 1, De) if A.sector else None
        s.e_peer = nn.Sequential(nn.Linear(3, De), nn.GELU(), nn.Linear(De, De)) if A.peers else None
        s.pf = nn.ModuleDict({k: nn.Sequential(nn.Linear(NPF, 32), nn.GELU(), nn.Linear(32, 1)) for k in ("in", "out")}) if A.pair else None
    def forward(s, x, hprev, G, ckpt):
        xc = s.cln(s.cust(x) + s.mem_in(hprev))
        xp = s.cp(G["xp"], G["pc"])
        ea = s.ecp(G["ex"], G["ecat"]); eac = s.ecc(G["cx"], G["ccat"]) if len(G["cx"]) else G["cx"].new_zeros((0, ea.shape[1]))
        x35 = None
        if ITEM35:
            sec = A.sector and "mix" in G
            x35 = (ea + s.e_mix(G["mix"].float()) if sec else ea, eac + s.e_sec(G["sp"]) if sec else eac, eac + s.e_sec(G["sq"]) if sec else eac,
                   s.e_peer(G["px"]) if A.peers else None)
        for lay in s.layers:
            xc, xp = lay(xc, xp, ea, eac, G, ckpt and s.training, x35)
        h = s.gru(xc, hprev)
        z = s.emb(torch.cat([xc, h], 1))
        o = s.heads(z)
        if s.skip is not None: o = o + s.skip(x[:, PI])
        return z, o, h, xp
    def link(s, z, xp, c, p, d_in, f=None):
        """Score of a new relationship customer c ↔ counterparty p next month (d_in: the counterparty pays the customer);
        f: pair features (with --pair)."""
        sc = torch.empty(len(c), device=z.device)
        for k, msk in (("in", d_in), ("out", ~d_in)):
            if msk.any():
                v = (s.lc[k](z[c[msk]]) * s.lp[k](xp[p[msk]])).sum(1) / 8 + s.lb[int(k == "in")]
                if s.pf is not None: v = v + s.pf[k](f[msk] / 5).squeeze(1)
                sc[msk] = v
        return sc


model = M2(P.dim, PP.dim, EP.dim, CP_.dim if CP_ else 1, A.hidden, A.edge_dim, A.emb, A.heads, A.layers, A.dropout, len(HEADS)).to(DEV)
log(f"Model 2 parameters {sum(q.numel() for q in model.parameters()):,} · hidden {A.hidden} · heads {A.heads} · layers {A.layers} · "
    f"options: " + (", ".join(k for k in ("ema", "persist", "pair", "walk_neg", "live", "no_mem", "no_edge_feat", "no_cc", "split_sis", "peers", "sector") if getattr(A, k)) or "none"))
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, A.epochs * A.steps_per_month * sum(mi_of(m) < TF for m in MONTHS)), eta_min=A.lr / 20)
ema = copy.deepcopy(model) if A.ema else None

pos = torch.tensor([float(T.loc[M[h] & tr, h].mean()) if k == "bin" else 0.5 for h, k, _ in HEADS])
ISBIN = torch.tensor([k == "bin" for k in KIND], device=DEV)
POSW = torch.where(ISBIN.cpu(), ((1 - pos) / pos.clamp(min=1e-3)).sqrt(), torch.ones(len(KIND))).to(DEV)
for h, k, _ in HEADS:
    m_ = M[h] & tr
    log(f"  head {h:9s} {k}: {int(m_.sum()):,} training labels" + (f", positive {T.loc[m_, h].mean():.1%}" if k == "bin" else
                                                                      f", mean {T.loc[m_, h].mean():+.3f}"))
# live updates use only the 1-month heads, whose label for month t-1 is known at t
MK1 = (T[HN].notna().values & np.array([hz == 1 for _, _, hz in HEADS])[None, :]).astype("float32")


def head_loss(out, y, mk):
    bce = F.binary_cross_entropy_with_logits(out, y, pos_weight=POSW, reduction="none")
    hub = F.huber_loss(out, y, reduction="none", delta=1.0)
    l = torch.where(ISBIN, bce, hub) * mk
    return (l.sum(0) / mk.sum(0).clamp(min=1)).sum()


def to_dev(m):
    r0, r1 = D[m]["r0"], D[m]["r1"]
    G = {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in D[m].items()}
    if A.no_edge_feat:
        for k in ("ex", "ecat", "cx", "ccat"): G[k] = torch.zeros_like(G[k])
    if A.no_cc:
        for k in ("cs", "cd", "cx", "ccat", "sis", "sp", "sq"):
            if k in G: G[k] = G[k][:0]
    G["nid"] = torch.from_numpy(NID[r0:r1]).to(DEV)
    return G, torch.from_numpy(X[r0:r1]).to(DEV), torch.from_numpy(Y[r0:r1]).to(DEV), torch.from_numpy(MK[r0:r1]).to(DEV), G["nid"]


def mem_get(mem, ids):
    return torch.zeros((len(ids), A.hidden), device=DEV) if A.no_mem else mem[ids]


# ───────── pair structure: sketch for peer counts, CSR for walks, current and earlier pairs ─────────
def prepare(G, m, past):
    """Adds to G, per direction (False = customer pays, True = counterparty pays the customer):
    peer sketch (TPNet-style random projection), adjacency in CSR form for walks, sorted keys of current pairs;
    and 'past': pairs seen in any earlier month (not candidates for a new relationship)."""
    nc, ncp, k = len(G["nid"]), G["ncp"], A.sketch
    g = torch.Generator(device=DEV); g.manual_seed(A.seed * 1000 + MONTHS.index(m))   # same projection for a month in every epoch
    R = torch.randn((ncp, k), device=DEV, generator=g) / math.sqrt(k)
    G["S"], G["csr"], G["cur"] = {}, {}, {}
    for f in (False, True):
        sel = G["din"] == f; c, p = G["es"][sel], G["ed"][sel]
        degp = torch.bincount(p, minlength=ncp).float(); degc = torch.bincount(c, minlength=nc).float()
        w = (1 / torch.log(2 + degp)) * (degp <= A.peer_cap)                       # hubs are not used to find peers
        U = torch.zeros((nc, k), device=DEV).index_add_(0, c, R[p])
        Ua = torch.zeros((nc, k), device=DEV).index_add_(0, c, R[p] * w[p, None])
        Va = torch.zeros((ncp, k), device=DEV).index_add_(0, p, Ua[c])             # Ua[c]·Va[p] ≈ Σ over p's customers of shared (weighted) counterparties with c
        Tc = torch.zeros((nc, k), device=DEV)
        if len(G["cs"]): Tc.index_add_(0, G["cs"], U[G["cd"]]); Tc.index_add_(0, G["cd"], U[G["cs"]])   # Tc[c]·R[p] ≈ c's customer neighbours that have p
        G["S"][f] = dict(R=R, Ua=Ua, Va=Va, T=Tc, nUa=Ua.norm(dim=1), nVa=Va.norm(dim=1), degp=degp, degc=degc)
        del U
        G["csr"][f] = (csr(c, p, nc), csr(p, c, ncp))
        G["cur"][f] = torch.unique(c * ncp + p)
    G["past"] = past


def csr(src, dst, n):
    o = torch.argsort(src); ptr = torch.zeros(n + 1, dtype=torch.long, device=DEV)
    ptr[1:] = torch.cumsum(torch.bincount(src, minlength=n), 0)
    return ptr, dst[o]


def step_walk(cs, u, gen):
    ptr, nb = cs; deg = ptr[u + 1] - ptr[u]
    if len(nb) == 0: return torch.zeros_like(u), torch.zeros_like(u, dtype=torch.bool)
    r = (torch.rand(len(u), device=DEV, generator=gen) * deg).long()
    return nb[(ptr[u] + r).clamp(max=len(nb) - 1)], deg > 0


def slog(v): return torch.sign(v) * torch.log1p(v.abs())


def past_has(G, c, p, d):
    if G["past"] is None or len(G["past"]) == 0: return torch.zeros(len(c), dtype=torch.bool, device=DEV)
    key = (G["nid"][c] * NCPG + G["cpid"][p]) * 2 + d.long()
    return torch.isin(key, G["past"])


def pair_feats(G, c, p, d):
    out = torch.empty((len(c), NPF), device=DEV)
    for f in (False, True):
        msk = d == f
        if not msk.any(): continue
        S = G["S"][f]; cc, pp = c[msk], p[msk]
        peers = (S["Ua"][cc] * S["Va"][pp]).sum(1)
        out[msk] = torch.stack([torch.log1p(S["degp"][pp]), torch.log1p(S["degc"][cc]), slog(peers),
                                10 * peers / (S["nUa"][cc] * S["nVa"][pp] + 1e-6), slog((S["T"][cc] * S["R"][pp]).sum(1))], 1)
    return out


def negatives(G, d, gen, n_uni=1, n_pop=1, n_walk=0, c=None, pos=None):
    """Negatives per positive (d: its direction; c, pos: its customer and counterparty), shape [n, k] each:
    uniform over counterparties PNC sees at t; drawn by popularity on that side; walk = a counterparty of a peer
    (customer → counterparty → peer → counterparty). Never the positive itself, a counterparty the customer has now, or one it
    had in an earlier month: a new relationship means nothing in the 12+ months before (data notebook), so those are not candidates."""
    known = torch.unique(G["ed"])
    if len(known) == 0: return None
    n = len(d); out = {}
    def fill(draw, k):
        q = torch.empty((n, k), dtype=torch.long, device=DEV)
        for f in (False, True):
            msk = d == f
            if not msk.any(): continue
            v = draw(f, msk, k)
            for i in range(6):            # redraw the bad ones: twice the same way, then from all counterparties
                b = bad_sel(v, f, msk)
                if not b.any(): break
                v = torch.where(b, (draw if i < 2 else d_uni)(f, msk, k), v)
            q[msk] = v
        return q
    def bad_sel(v, f, msk):
        cc = c[msk][:, None].expand_as(v) if c is not None else None
        b = torch.zeros_like(v, dtype=torch.bool)
        if cc is not None and "cur" in G:
            b |= torch.isin(cc * G["ncp"] + v, G["cur"][f])
            if G.get("past") is not None and len(G["past"]):
                b |= torch.isin((G["nid"][cc] * NCPG + G["cpid"][v]) * 2 + int(f), G["past"])
        if pos is not None: b |= v == pos[msk][:, None]
        return b
    def d_uni(f, msk, k): return known[torch.randint(len(known), (int(msk.sum()), k), device=DEV, generator=gen)]
    def d_pop(f, msk, k):
        pool = G["ed"][G["din"] == f]; pool = pool if len(pool) else known
        return pool[torch.randint(len(pool), (int(msk.sum()), k), device=DEV, generator=gen)]
    def d_walk(f, msk, k):
        cc = c[msk].repeat_interleave(k); (cp_, pc_) = G["csr"][f]
        p1, ok1 = step_walk(cp_, cc, gen); c2, ok2 = step_walk(pc_, p1, gen); p3, ok3 = step_walk(cp_, c2, gen)
        ok = ok1 & ok2 & ok3; fb = d_pop(f, msk, k).reshape(-1)                  # no walk possible: popularity negative
        return torch.where(ok, p3, fb).view(-1, k)
    if n_uni: out["uni"] = fill(d_uni, n_uni)
    if n_pop: out["pop"] = fill(d_pop, n_pop)
    if n_walk: out["walk"] = fill(d_walk, n_walk)
    return out


def link_loss(net, z, xp, G, gen, sel):
    """New-relationship loss on the positives of the selected customers (training or validation customers)."""
    c, p, d = G["lc"][sel], G["lp"][sel], G["ldir"][sel]
    if len(c) == 0: return None
    ng = negatives(G, d, gen, 1, 1, 1 if A.walk_neg else 0, c=c, pos=p)
    if ng is None: return None
    pf = (lambda q: pair_feats(G, c, q, d)) if A.pair else (lambda q: None)
    s_pos = net.link(z, xp, c, p, d, pf(p))
    l = F.binary_cross_entropy_with_logits(s_pos, torch.ones_like(s_pos))
    for q in ng.values():
        s_n = net.link(z, xp, c, q[:, 0], d, pf(q[:, 0]))
        l = l + (1 / len(ng)) * F.binary_cross_entropy_with_logits(s_n, torch.zeros_like(s_n))
    return l


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if DEV.type == "cuda" else 0.0


class Past:
    """(customer, counterparty, direction) pairs seen in any earlier month."""
    def __init__(s): s.k = torch.zeros(0, dtype=torch.long, device=DEV)
    def add(s, m): s.k = torch.unique(torch.cat([s.k, D[m]["gk"].to(DEV)]))


def month_pass(net, m, mem, past, train):
    G, x, y, mk, ids = to_dev(m); prepare(G, m, past.k)
    z, o, h, xp = net(x, mem_get(mem, ids), G, train and not A.no_ckpt)
    return G, x, y, mk, ids, z, o, h, xp


def val_pass(net):
    """Validation loss of net (the averaged weights) on the held-out customers, months in order with its own memory."""
    net.eval(); mem = torch.zeros((N_NODE, A.hidden), device=DEV); past = Past(); tot, n = 0.0, 0
    g = torch.Generator(device=DEV); g.manual_seed(A.seed + 7)
    with torch.no_grad():
        for m in MONTHS:
            t = mi_of(m)
            if t >= TF: break
            G, x, y, mk, ids, z, o, h, xp = month_pass(net, m, mem, past, False)
            hv = torch.from_numpy(HOLD[D[m]["r0"]:D[m]["r1"]]).to(DEV)
            lv = head_loss(o, y, mk * hv[:, None].float())
            if t + 1 < TF and len(G["lc"]):
                llv = link_loss(net, z, xp, G, g, hv[G["lc"]])
                if llv is not None: lv = lv + A.link_w * llv
            tot += lv.item(); n += 1; mem[ids] = h; past.add(m)
            del G
    return tot / max(n, 1)


# ═════════════════════════ training ═════════════════════════
hist, best, bad = [], np.inf, 0
gen = torch.Generator(device=DEV); gen.manual_seed(A.seed)
if A.load:
    model.load_state_dict(torch.load(pathlib.Path(A.load) / "model.pt", map_location=DEV)); log(f"loaded {A.load}/model.pt · no training")
    torch.save(model.state_dict(), OUT / "model.pt"); A.epochs = 0
for ep in range(1, A.epochs + 1):
    te_ = time.time(); mem = torch.zeros((N_NODE, A.hidden), device=DEV); past = Past()
    ltr, lva, ntr, nva = 0.0, 0.0, 0, 0
    model.train()
    for m in MONTHS:
        t = mi_of(m)
        if t >= TF: break                                        # test months are not needed while training
        for step in range(A.steps_per_month):
            G, x, y, mk, ids, z, o, h, xp = month_pass(model, m, mem, past, True)
            hv = torch.from_numpy(HOLD[D[m]["r0"]:D[m]["r1"]]).to(DEV)
            l = head_loss(o, y, mk * (~hv)[:, None].float())    # training customers
            with torch.no_grad(): lv = head_loss(o, y, mk * hv[:, None].float())   # validation customers, same pass
            if t + 1 < TF:                                       # the link label is next month's: never inside the test period
                hl = hv[G["lc"]] if len(G["lc"]) else hv[:0]
                ll = link_loss(model, z, xp, G, gen, ~hl)
                if ll is not None: l = l + A.link_w * ll
                with torch.no_grad():
                    llv = link_loss(model, z, xp, G, gen, hl)
                    if llv is not None: lv = lv + A.link_w * llv
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, p_ in zip(ema.parameters(), model.parameters()): pe.lerp_(p_, 1 - A.ema)
        ltr += l.item(); lva += lv.item(); ntr += 1; nva += 1
        mem[ids] = h.detach(); past.add(m)
        del G, x, y, mk, z, o, xp, l, lv
        if DEV.type == "cuda": torch.cuda.empty_cache()
    ltr, lva = ltr / max(ntr, 1), lva / max(nva, 1)
    if ema is not None: lva = val_pass(ema)                       # validate the averaged weights
    hist.append(dict(epoch=ep, train=ltr, val=lva, sec=time.time() - te_, gpu_peak_gb=peak_gb()))
    log(f"epoch {ep:3d} · train {ltr:.4f} · val {lva:.4f}{' (averaged weights)' if ema is not None else ''} · {time.time() - te_:.0f}s · GPU peak {peak_gb():.1f} GB")
    if lva < best - 1e-4: best, bad = lva, 0; torch.save((ema if ema is not None else model).state_dict(), OUT / "model.pt")
    else:
        bad += 1
        if bad >= A.patience: log(f"early stop (best val {best:.4f})"); break
pd.DataFrame(hist).to_csv(OUT / "train_log.csv", index=False)
model.load_state_dict(torch.load(OUT / "model.pt", map_location=DEV)); model.eval()

# ═════════════════════════ scenario check (contagion), with --load --scenario N ═════════════════════════
def scenario_month(m, G, x, hin, z0, o0, rng):
    """Stop payers one at a time at month t (their payments at t become zero) and read the change in predicted next-month
    flows of: its PNC payees (first hop), the customers those payees pay (second hop: a real payment chain), and everyone
    else (spread through shared counterparties, not a payment chain: should be near zero)."""
    r0, r1 = D[m]["r0"], D[m]["r1"]; nid = NID[r0:r1]; cpid = D[m]["cpid"].numpy(); nc = r1 - r0
    e, ec, ep, _ = month_edges(m, nid, cpid)
    Cm = C.iloc[r0:r1].reset_index(drop=True)
    din = e.dir_in.values == 1; usd = np.expm1(e.a0_log.astype("float64").fillna(0).values)
    fo = Cm.flow_out_log.astype("float64").fillna(0).values; fi = Cm.flow_in_log.astype("float64").fillna(0).values
    inflow = np.expm1(fi); share = usd / inflow[ec].clip(min=1)
    own = e["own"].fillna(0).values > 0 if "own" in e else np.zeros(len(e), bool)
    shockable = din & (usd > 0) & ~own                                       # payments at t from an outside, non-own payer
    degp = np.bincount(ep[din], minlength=len(cpid))
    elig = np.unique(ep[shockable & (usd >= A.shock_min) & (share >= 0.05)])
    elig = elig[degp[elig] <= 200]                                           # no hubs: their shock is not one payer's
    rng.shuffle(elig); elig = elig[:A.scenario]
    cs, cd = G["cs"].cpu().numpy(), G["cd"].cpu().numpy()
    pay_to = pd.Series(cd).groupby(cs).apply(list).to_dict() if len(cs) else {}
    rows_by_p = pd.Series(np.arange(len(e))).groupby(ep).apply(np.array).to_dict()
    ea_in = [c for c in FEATS if c.startswith("ea_") and c.endswith("_in")]
    bal = Cm["f_bal"].astype("float64").values if "f_bal" in Cm else np.full(nc, np.nan)
    j_in, j_out, j_dout = HN.index("d_in"), HN.index("d_out"), HN.index("drop_out")
    o0n = o0.cpu().numpy(); ex0 = G["ex"]; sg = lambda v: 1 / (1 + np.exp(-v))
    base_in = np.expm1(fi + o0n[:, j_in])
    first, second, xrows, spread = [], [], [], []
    for p in elig:
        sel = rows_by_p[p]; sel = sel[shockable[sel]]
        u = usd[sel]; aff = np.unique(ec[sel]); lost = pd.Series(u).groupby(ec[sel]).sum()
        ea_rows = np.where(np.isin(ec, aff))[0]
        e2 = e.iloc[ea_rows].copy(); hit = np.isin(ea_rows, sel); uu = usd[ea_rows][hit]
        e2.loc[e2.index[hit], "a0_log"] = 0.0
        for col in ("s3_log", "s12_log"):
            if col in e2: e2.loc[e2.index[hit], col] = np.log1p(np.maximum(np.expm1(e2.loc[e2.index[hit], col].astype("float64").values) - uu, 0))
        for col in ("cnt3", "cnt12"):
            if col in e2: e2.loc[e2.index[hit], col] = (e2.loc[e2.index[hit], col] - 1).clip(lower=0)
        if "gap" in e2: e2.loc[e2.index[hit], "gap"] = np.where(e2.loc[e2.index[hit], "gap"].values == 0, 1, e2.loc[e2.index[hit], "gap"].values)
        G2 = dict(G); ex2 = ex0.clone(); hr = ea_rows[hit]
        ex2[torch.from_numpy(hr).to(DEV)] = torch.from_numpy(EP.transform(e2.iloc[np.where(hit)[0]])).to(DEV); G2["ex"] = ex2
        C2 = Cm.iloc[aff].copy(); C2["flow_in_log"] = np.log1p(np.maximum(inflow[aff] - lost.reindex(aff).values, 0))
        agg = aggregate_edges(e2[EA_COLS_], CLS).set_index("node_id").reindex(C2.node_id.values)
        for c in ea_in: C2[c] = agg[c].values if c in agg else np.nan
        x2 = x.clone(); x2[torch.from_numpy(aff).to(DEV)] = torch.from_numpy(P.transform(C2)).to(DEV)
        z1, o1, _, _ = model(x2, hin, G2, False)
        o1n = o1.cpu().numpy(); dz = (z1 - z0).norm(dim=1).cpu().numpy()
        fi2 = fi.copy(); fi2[aff] = C2.flow_in_log.values
        d_in_all = np.expm1(fi2 + o1n[:, j_in]) - base_in
        sec = np.unique(np.concatenate([np.asarray(pay_to.get(c_, []), int) for c_ in aff] + [np.zeros(0, int)]))
        sec = sec[~np.isin(sec, aff)]
        other = np.ones(nc, bool); other[aff] = False; other[sec] = False
        dout_aff = {}
        for c_ in aff:
            sh = lost[c_] / max(inflow[c_], 1)
            dout = np.expm1(fo[c_] + o1n[c_, j_out]) - np.expm1(fo[c_] + o0n[c_, j_out]); dout_aff[c_] = dout
            if sh < 0.05: continue
            k_ = sel[ec[sel] == c_][np.argmax(usd[sel][ec[sel] == c_])]          # the payer's stream to this payee
            first.append(dict(month=m, payer=int(cpid[p]), node_id=int(nid[c_]), lost=lost[c_], share=sh, inflow=inflow[c_],
                              outflow=np.expm1(fo[c_]), d_out=dout, d_in=d_in_all[c_], dp_drop=sg(o1n[c_, j_dout]) - sg(o0n[c_, j_dout]),
                              tenure=e.at[k_, "cnt12"] if "cnt12" in e else np.nan,
                              cadence=CADN.get(int(e.at[k_, "rg_cadence_class"]) if "rg_cadence_class" in e and pd.notna(e.at[k_, "rg_cadence_class"]) else 0, "none"),
                              buffer=bal[c_] / max(np.expm1(fo[c_]), 1), emb_shift=dz[c_]))
            xrows.append(dict(month=m, node_id=int(nid[c_]), flow_in_log=C2.flow_in_log.values[aff == c_][0],
                              **{c: C2[c].values[aff == c_][0] for c in ea_in}))
        for c2 in sec:
            second.append(dict(month=m, payer=int(cpid[p]), node_id=int(nid[c2]), d_in=d_in_all[c2]))
        spread.append(dict(month=m, payer=int(cpid[p]), lost=float(u.sum()), payees_out=float(sum(dout_aff.values())),
                           second_in=float(d_in_all[sec].sum()), other_in_abs=float(np.abs(d_in_all[other]).sum()),
                           other_changed=int((dz[other] > 1e-4).sum())))
    log(f"  {m}: {len(elig):,} payers stopped one at a time · {len(first):,} payees with ≥ 5% of outside inflow lost · "
        f"{len(second):,} second-hop customers")
    return first, second, xrows, spread


if A.scenario:
    assert A.load, "--scenario needs --load"
    EA_COLS_ = __import__("gnn_common").EA_COLS; CLS = cls_codes_of(MAN.get("vocab", {}))
    CADN = {v: k for k, v in MAN.get("vocab", {}).get("rg_cadence_class", {}).items()}
    SCM = [s_.strip() for s_ in A.scenario_months.split(",")]
    log(f"scenario check: up to {A.scenario} payers stopped (one at a time) in each of {SCM}; payments at t set to zero (edges, the payee's outside inflow and edge aggregates); "
        "feature-table columns left as they were")
    mem = torch.zeros((N_NODE, A.hidden), device=DEV); rng = np.random.default_rng(A.seed); F1, F2, XR, SP = [], [], [], []
    with torch.no_grad():
        for m in MONTHS:
            if m > max(SCM): break
            G, x, y, mk, ids = to_dev(m); hin = mem_get(mem, ids)
            z0, o0, h0, _ = model(x, hin, G, False)
            if m in SCM:
                a_, b_, c_, d_ = scenario_month(m, G, x, hin, z0, o0, rng); F1 += a_; F2 += b_; XR += c_; SP += d_
            mem[ids] = h0; del G
            if DEV.type == "cuda": torch.cuda.empty_cache()
    F1, F2 = pd.DataFrame(F1), pd.DataFrame(F2)
    F1.to_csv(OUT / "scenario_first_hop.csv", index=False); F2.to_csv(OUT / "scenario_second_hop.csv", index=False)
    pd.DataFrame(XR).to_parquet(OUT / "scenario_rows.parquet", index=False)
    if len(F1):
        S = scenario_tables(F1); S.to_csv(OUT / "scenario_summary.csv", index=False)
        log("first hop: payees of a payer that stopped (≥ 5% of their outside inflow lost):\n" + S.round(3).to_string(index=False) + "\n" + SCENARIO_NOTE)
    SP = pd.DataFrame(SP); SP.to_csv(OUT / "scenario_payers.csv", index=False)
    if len(SP):
        L_ = SP.lost.sum()
        log(f"per payer stopped ({len(SP):,}), as a share of the income it took away: payees' predicted outflow change "
            f"{SP.payees_out.sum() / L_:+.1%} · second hop (customers the payees pay) predicted inflow change {SP.second_in.sum() / L_:+.1%} · "
            f"spread to everyone else (shared counterparties, not a payment chain; should be near 0) {SP.other_in_abs.sum() / L_:.1%} in absolute "
            f"dollars, median {SP.other_changed.median():,.0f} other customers' embeddings changed")
    log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
    raise SystemExit(0)

# ═════════════════════════ embeddings for every month, heads, links ═════════════════════════
Z, O, LK, RK = np.zeros((len(C), A.emb), "float32"), np.zeros((len(C), len(HEADS)), "float32"), [], []
mem = torch.zeros((N_NODE, A.hidden), device=DEV); past = Past()
geval = torch.Generator(device=DEV); geval.manual_seed(A.seed + 1)   # evaluation negatives: same for every configuration
live_opt = torch.optim.AdamW(model.parameters(), lr=A.live_lr, weight_decay=1e-4) if A.live else None
prev = None                                                       # (month, memory before it) for live updates
NU = int(round(A.n_neg_eval * 0.4)); NP_ = int(round(A.n_neg_eval * 0.3)); NW = A.n_neg_eval - NU - NP_
for m in MONTHS:
    t = mi_of(m)
    if A.live and t >= TF and prev is not None:                   # refresh on last month's outcomes, known now
        pm, hp_ = prev
        Gp, xq, yq, _, idq = to_dev(pm); prepare(Gp, pm, past_before_prev)
        mk1 = torch.from_numpy(MK1[D[pm]["r0"]:D[pm]["r1"]]).to(DEV)
        model.train()
        for _ in range(A.live):
            z, o, h, xp = model(xq, hp_, Gp, not A.no_ckpt)
            l = head_loss(o, yq, mk1); ll = link_loss(model, z, xp, Gp, gen, torch.ones(len(Gp["lc"]), dtype=torch.bool, device=DEV))
            if ll is not None: l = l + A.link_w * ll
            live_opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); live_opt.step()
        model.eval(); del Gp, z, o, h, xp, l
        if DEV.type == "cuda": torch.cuda.empty_cache()
    with torch.no_grad():
        G, x, y, mk, ids = to_dev(m); prepare(G, m, past.k)
        hin = mem_get(mem, ids); prev = (m, hin.clone()); past_before_prev = past.k.clone()
        z, o, h, xp = model(x, hin, G, False); mem[ids] = h
        r0, r1 = D[m]["r0"], D[m]["r1"]; Z[r0:r1] = z.cpu().numpy(); O[r0:r1] = o.cpu().numpy()
        if t >= TF and len(G["lc"]) and len(G["ed"]):
            c, p, d = G["lc"], G["lp"], G["ldir"]
            def score_all(q, c_, d_):   # q: [n, k] counterparties → model, popularity, peers, each [n, k]
                n_, k_ = q.shape; cc = c_.repeat_interleave(k_); dd = d_.repeat_interleave(k_); qq = q.reshape(-1)
                f = pair_feats(G, cc, qq, dd)
                sm = model.link(z, xp, cc, qq, dd, f if A.pair else None)
                return [v.view(n_, k_) for v in (sm, f[:, 0], f[:, 2])]
            for i in range(0, len(c), 10_000):                    # positives in chunks
                sl = slice(i, i + 10_000); cs_, ps_, ds_ = c[sl], p[sl], d[sl]
                ng = negatives(G, ds_, geval, NU, NP_, NW, c=cs_, pos=ps_)
                q = torch.cat([ps_[:, None], ng["uni"], ng["pop"], ng["walk"]], 1)
                S4 = score_all(q, cs_, ds_)
                fpos = pair_feats(G, cs_, ps_, ds_)
                row = dict(month=m, d_in=ds_.cpu().numpy(), peer_known=(fpos[:, 2] >= 1).cpu().numpy(),
                           paid_before=past_has(G, cs_, ps_, ds_).cpu().numpy())
                for nm, sc in zip(("model", "popularity", "peers"), S4):
                    sp, sn = sc[:, :1], sc[:, 1:]
                    rank = 1 + (sn > sp).sum(1).float() + 0.5 * (sn == sp).sum(1).float()
                    row[f"rank_{nm}"] = rank.cpu().numpy()
                    row[f"pos_{nm}"] = sp[:, 0].cpu().numpy()
                    row[f"uni_{nm}"], row[f"pop_{nm}"], row[f"walk_{nm}"] = (sn[:, 0].cpu().numpy(), sn[:, NU].cpu().numpy(), sn[:, NU + NP_].cpu().numpy())
                RK.append(pd.DataFrame(row))
        past.add(m)
        del G
write_embeddings(OUT / "embeddings", NID, C.month.values, Z)
log(f"embeddings written: {Z.shape[0]:,} × {Z.shape[1]} → {OUT / 'embeddings'}" + (f" (test months refreshed with {A.live} steps a month)" if A.live else ""))

# heads on the test months, against the same baselines as Model 1, also split by customers with / without edges
rows = []
for grp, gm in (("all", np.ones(len(C), bool)), ("with edges", HAS_EDGE), ("no edges", ~HAS_EDGE)):
    for j, (h, k, _) in enumerate(HEADS):
        m_ = te.values & T[h].notna().values & gm
        if m_.sum() == 0: continue
        y = T.loc[m_, h].values; p = O[m_, j]
        if k == "reg":
            b0 = 0.0 if h != "n_new" else float(np.median(T.loc[tr & T[h].notna(), h]))
            rows.append(dict(group=grp, head=h, rows=int(m_.sum()), model_mae=float(np.mean(np.abs(y - p))),
                             baseline="no change" if h != "n_new" else "training median", baseline_mae=float(np.mean(np.abs(y - b0)))))
        else:
            d = "in" if h.endswith("in") else "out"
            base = 1 - np.expm1(C.loc[m_, f"flow_{d}_log"]) / np.expm1(C.loc[m_, f"flow_{d}_med3_log"]).replace(0, np.nan)
            rows.append(dict(group=grp, head=h, rows=int(m_.sum()), model_auc=auc(y, p), baseline="last month vs median",
                             baseline_auc=auc(y, base), positive=float(np.mean(y))))
H = pd.DataFrame(rows); H.to_csv(OUT / "heads_eval.csv", index=False)
log("heads on the test months:\n" + H.to_string(index=False))
SB = size_band_eval(C, T, O, tr, te); SB.to_csv(OUT / "heads_by_size.csv", index=False)
log("heads by customer size (test months):\n" + "\n\n".join(g.dropna(axis=1, how="all").round(3).to_string(index=False) for _, g in SB.groupby(SB["auc"].notna() if "auc" in SB else pd.Series(False, index=SB.index))) + "\n" + SIZE_NOTE)

# links: ranking against 100 negatives (MRR, Hits@10) and AUC against each kind of negative
if RK:
    L = pd.concat(RK, ignore_index=True); SC = ("model", "popularity", "peers")
    rr = []
    for nm, sel in (("all", np.ones(len(L), bool)), ("counterparty pays customer (in)", L.d_in.values),
                    ("customer pays counterparty (out)", ~L.d_in.values), ("a peer already has it (estimated)", L.peer_known.values),
                    ("no peer has it (estimated)", ~L.peer_known.values)):
        l_ = L[sel]
        if len(l_) == 0: continue
        r = dict(relationships=nm, positives=len(l_))
        for s_ in SC: r[f"{s_}_mrr"] = float((1 / l_[f"rank_{s_}"]).mean()); r[f"{s_}_hits10"] = float((l_[f"rank_{s_}"] <= 10).mean())
        rr.append(r)
    RR = pd.DataFrame(rr); RR.to_csv(OUT / "link_rank.csv", index=False)
    log(f"new relationships next month, ranked against {A.n_neg_eval} negatives ({NU} any counterparty, {NP_} by popularity, "
        f"{NW} peers have it); MRR and share in the top 10:\n" + RR.round(3).to_string(index=False) +
        "\n(popularity = customers on that side of the counterparty; peers = estimated count of customers sharing counterparties "
        "with this customer who have it)")
    lr = []
    for neg, lab in (("uni", "any counterparty PNC sees"), ("pop", "drawn by popularity"), ("walk", "peers have it")):
        y = np.r_[np.ones(len(L)), np.zeros(len(L))]
        lr.append(dict(negatives=lab, positives=len(L), **{f"{s_}_auc": auc(y, np.r_[L[f"pos_{s_}"], L[f"{neg}_{s_}"]]) for s_ in SC}))
    LR = pd.DataFrame(lr); LR.to_csv(OUT / "link_eval.csv", index=False)
    log("new relationships, AUC against one negative of each kind:\n" + LR.round(3).to_string(index=False))
    log(f"check: share of new relationships the customer had in an earlier month (should be ~0 by definition): {L.paid_before.mean():.2%} · "
        f"with a peer who has it (estimated): {L.peer_known.mean():.1%}")
(OUT / "run.json").write_text(json.dumps({"args": vars(A), "features": len(FEATS), "input_width": P.dim, "val_first": VAL_FIRST,
                                          "test_first": TEST_FIRST, "best_val": best, "epochs": len(hist)}, indent=1))
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
