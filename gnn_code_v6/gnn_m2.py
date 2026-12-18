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

Run on the GPU server:  python gnn_m2.py [--data ../data/gnn_v2] [--out ../metrics/gnn/m2] [--epochs 120] [--steps_per_month 1]
Output: the job log, plus in --out: model.pt, prep*.json, embeddings/month=…/part.parquet, train_log.csv,
heads_eval.csv, link_eval.csv, run.json
"""
import argparse, json, math, os, pathlib, time
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")   # avoids fragmentation (v2 run: 6.7 GB reserved but unusable)
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from gnn_common import (log, read, manifest, customer_frame, Prep, head_targets, label_mask, split, holdout, HEADS, write_embeddings,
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
P = Prep().fit(C, FEATS, tr); P.save(OUT / "prep.json")
X = P.transform(C)
HN = [h for h, _, _ in HEADS]; KIND = [k for _, k, _ in HEADS]
Y = T[HN].fillna(0.0).values.astype("float32"); MK = M[HN].values.astype("float32")
NID = C.node_id.values.astype("int64"); CT = C.t.values
N_NODE = int(NID.max()) + 1
ROWS = {m: (int(np.searchsorted(CT, mi_of(m), "left")), int(np.searchsorted(CT, mi_of(m), "right"))) for m in MONTHS}
HOLD = holdout(NID)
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
EP = Prep(log_all=True).fit(_e, E_NUM, np.ones(len(_e), bool)); EP.save(OUT / "prep_edges_cp.json")
_c = read(A.data, "edges_cc", columns=CC_NUM, months=fit_m)
CP_ = Prep(log_all=True).fit(_c, CC_NUM, np.ones(len(_c), bool)) if len(_c) else None
if CP_: CP_.save(OUT / "prep_edges_cc.json")
_p = fix_cp(read(A.data, "counterparties", columns=P_NUM, months=fit_m))
PP = Prep(log_all=True).fit(_p, P_NUM, np.ones(len(_p), bool)); PP.save(OUT / "prep_counterparties.json")
del _e, _c, _p


def locate(ids_sorted, x):
    """Position of each x in ids_sorted, −1 where absent."""
    if len(ids_sorted) == 0: return np.full(len(x), -1)
    i = np.searchsorted(ids_sorted, x).clip(0, len(ids_sorted) - 1)
    return np.where(ids_sorted[i] == x, i, -1)


def cats(df, cols):
    return np.stack([df[c].fillna(0).clip(lower=0).astype("int64").values for c in cols], 1) if cols else np.zeros((len(df), 0), "int64")


D, STAT = {}, []
for m in MONTHS:
    r0, r1 = ROWS[m]; ids = NID[r0:r1]
    p = fix_cp(read(A.data, "counterparties", months=[m]).sort_values("cp_id"))
    cpid = p.cp_id.values.astype("int64")
    e = read(A.data, "edges_cp", columns=["node_id", "cp_id", "dir_in"] + E_NUM + E_CAT, months=[m])
    ec, ep = locate(ids, e.node_id.values), locate(cpid, e.cp_id.values); ok = (ec >= 0) & (ep >= 0)
    e, ec, ep = e[ok], ec[ok], ep[ok]
    od = np.argsort(e.dir_in.values, kind="stable"); e, ec, ep = e.iloc[od], ec[od], ep[od]   # out-edges first, then in-edges
    cc = read(A.data, "edges_cc", columns=["node_id", "dst_node_id"] + CC_NUM + E_CAT, months=[m])
    ca, cb = locate(ids, cc.node_id.values), locate(ids, cc.dst_node_id.values); okc = (ca >= 0) & (cb >= 0)
    cc = cc[okc]
    nw = read(A.data, "new_edges", columns=["node_id", "cp_id", "dir_in", "cust_cust", "cp_new"], months=[m])
    nw = nw[nw.cust_cust == 0]
    deg = np.bincount(ep, minlength=len(cpid))
    nc, npp = locate(ids, nw.node_id.values), locate(cpid, nw.cp_id.fillna(-1).values.astype("int64"))
    known = (nc >= 0) & (npp >= 0) & (deg[npp.clip(0)] > 0)          # counterparty already has PNC edges at t
    D[m] = dict(
        r0=r0, r1=r1, ncp=len(cpid),
        xp=torch.from_numpy(PP.transform(p)), pc=torch.from_numpy(cats(p, P_CAT)),
        es=torch.from_numpy(ec), ed=torch.from_numpy(ep), din=torch.from_numpy(e.dir_in.values.astype(bool)),
        no=int((e.dir_in.values == 0).sum()),
        ex=torch.from_numpy(EP.transform(e)), ecat=torch.from_numpy(cats(e, E_CAT)),
        cs=torch.from_numpy(ca[okc]), cd=torch.from_numpy(cb[okc]),
        cx=torch.from_numpy(CP_.transform(cc)) if CP_ and len(cc) else torch.zeros((0, CP_.dim if CP_ else 1)),
        ccat=torch.from_numpy(cats(cc, E_CAT)),
        lc=torch.from_numpy(nc[known]), lp=torch.from_numpy(npp[known]), ldir=torch.from_numpy(nw.dir_in.values[known].astype(bool)))
    STAT.append(dict(month=m, customers=r1 - r0, counterparties=len(cpid), edges_cp=len(e), edges_cp_dropped=int((~ok).sum()),
                     edges_cc=int(okc.sum()), new_known=int(known.sum()), new_other=int((~known).sum())))
ST = pd.DataFrame(STAT)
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


RELS = ["c2p_out", "c2p_in", "p2c_out", "p2c_in", "c2c_payer", "c2c_payee"]


class Layer(nn.Module):
    def __init__(s, H, De, heads, p):
        super().__init__()
        s.r = nn.ModuleDict({k: Rel(H, De, heads) for k in RELS})
        s.oc, s.op = nn.Linear(H, H), nn.Linear(H, H); s.lc, s.lp = nn.LayerNorm(H), nn.LayerNorm(H); s.dp = nn.Dropout(p)
    def forward(s, xc, xp, ea, eac, G, ckpt=False):
        """ckpt: each kind of edge is recomputed separately in the backward pass, so GPU memory holds one kind's edge
        tensors at a time (layer-level recomputation held all six: 31 GB on the v2 data)."""
        def r(k, *a):
            return checkpoint(s.r[k], *a, use_reentrant=False) if ckpt else s.r[k](*a)
        no, es, ed = G["no"], G["es"], G["ed"]              # edges [:no] customer pays counterparty · [no:] counterparty pays customer
        hp = r("c2p_out", xc, xp, es[:no], ed[:no], ea[:no]) + r("c2p_in", xc, xp, es[no:], ed[no:], ea[no:])
        hc = (r("p2c_out", xp, xc, ed[:no], es[:no], ea[:no]) + r("p2c_in", xp, xc, ed[no:], es[no:], ea[no:])
              + r("c2c_payer", xc, xc, G["cs"], G["cd"], eac) + r("c2c_payee", xc, xc, G["cd"], G["cs"], eac))
        return s.lc(xc + s.dp(s.oc(F.gelu(hc)))), s.lp(xp + s.dp(s.op(F.gelu(hp))))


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
        s.lc = nn.ModuleDict({"in": nn.Linear(E, 64), "out": nn.Linear(E, 64)})
        s.lp = nn.ModuleDict({"in": nn.Linear(H, 64), "out": nn.Linear(H, 64)})
        s.lb = nn.Parameter(torch.zeros(2))
    def forward(s, x, hprev, G, ckpt):
        xc = s.cln(s.cust(x) + s.mem_in(hprev))
        xp = s.cp(G["xp"], G["pc"])
        ea = s.ecp(G["ex"], G["ecat"]); eac = s.ecc(G["cx"], G["ccat"]) if len(G["cx"]) else G["cx"].new_zeros((0, ea.shape[1]))
        for lay in s.layers:
            xc, xp = lay(xc, xp, ea, eac, G, ckpt and s.training)
        h = s.gru(xc, hprev)
        z = s.emb(torch.cat([xc, h], 1))
        return z, s.heads(z), h, xp
    def link(s, z, xp, c, p, d_in):
        """Score of a new relationship customer c ↔ counterparty p next month (d_in: the counterparty pays the customer)."""
        sc = torch.empty(len(c), device=z.device)
        for k, msk in (("in", d_in), ("out", ~d_in)):
            if msk.any(): sc[msk] = (s.lc[k](z[c[msk]]) * s.lp[k](xp[p[msk]])).sum(1) / 8 + s.lb[int(k == "in")]
        return sc


model = M2(P.dim, PP.dim, EP.dim, CP_.dim if CP_ else 1, A.hidden, A.edge_dim, A.emb, A.heads, A.layers, A.dropout, len(HEADS)).to(DEV)
log(f"Model 2 parameters {sum(q.numel() for q in model.parameters()):,} · hidden {A.hidden} · heads {A.heads} · layers {A.layers}")
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A.epochs * A.steps_per_month * sum(mi_of(m) < TF for m in MONTHS), eta_min=A.lr / 20)

pos = torch.tensor([float(T.loc[M[h] & tr, h].mean()) if k == "bin" else 0.5 for h, k, _ in HEADS])
ISBIN = torch.tensor([k == "bin" for k in KIND], device=DEV)
POSW = torch.where(ISBIN.cpu(), ((1 - pos) / pos.clamp(min=1e-3)).sqrt(), torch.ones(len(KIND))).to(DEV)
for h, k, _ in HEADS:
    m_ = M[h] & tr
    log(f"  head {h:9s} {k}: {int(m_.sum()):,} training labels" + (f", positive {T.loc[m_, h].mean():.1%}" if k == "bin" else
                                                                      f", mean {T.loc[m_, h].mean():+.3f}"))


def head_loss(out, y, mk):
    bce = F.binary_cross_entropy_with_logits(out, y, pos_weight=POSW, reduction="none")
    hub = F.huber_loss(out, y, reduction="none", delta=1.0)
    l = torch.where(ISBIN, bce, hub) * mk
    return (l.sum(0) / mk.sum(0).clamp(min=1)).sum()


def to_dev(m):
    r0, r1 = D[m]["r0"], D[m]["r1"]
    G = {k: (v.to(DEV, non_blocking=True) if torch.is_tensor(v) else v) for k, v in D[m].items()}
    return G, torch.from_numpy(X[r0:r1]).to(DEV), torch.from_numpy(Y[r0:r1]).to(DEV), torch.from_numpy(MK[r0:r1]).to(DEV), \
        torch.from_numpy(NID[r0:r1]).to(DEV)


def negatives(G, d, gen):
    """Two kinds of negatives per positive (d: its direction): any counterparty PNC sees at t (uniform), and one drawn in
    proportion to how many customers it has (same direction), which removes the advantage of simply picking popular ones."""
    known = torch.unique(G["ed"])
    if len(known) == 0: return None, None
    n = len(d); uni = known[torch.randint(len(known), (n,), device=DEV, generator=gen)]
    pop = torch.empty(n, dtype=torch.long, device=DEV)
    for flag in (True, False):
        msk = d == flag; pool = G["ed"][G["din"] == flag]
        if msk.any(): pool = pool if len(pool) else known; pop[msk] = pool[torch.randint(len(pool), (int(msk.sum()),), device=DEV, generator=gen)]
    return uni, pop


def link_loss(z, xp, G, gen, sel):
    """New-relationship loss on the positives of the selected customers (training or validation customers)."""
    c, p, d = G["lc"][sel], G["lp"][sel], G["ldir"][sel]
    if len(c) == 0: return None
    uni, pop = negatives(G, d, gen)
    if uni is None: return None
    s_pos = model.link(z, xp, c, p, d); s_u = model.link(z, xp, c, uni, d); s_p = model.link(z, xp, c, pop, d)
    return (F.binary_cross_entropy_with_logits(s_pos, torch.ones_like(s_pos)) +
            0.5 * F.binary_cross_entropy_with_logits(s_u, torch.zeros_like(s_u)) +
            0.5 * F.binary_cross_entropy_with_logits(s_p, torch.zeros_like(s_p)))


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if DEV.type == "cuda" else 0.0


# ═════════════════════════ training ═════════════════════════
hist, best, bad = [], np.inf, 0
gen = torch.Generator(device=DEV); gen.manual_seed(A.seed)
for ep in range(1, A.epochs + 1):
    te_ = time.time(); mem = torch.zeros((N_NODE, A.hidden), device=DEV)
    ltr, lva, ntr, nva = 0.0, 0.0, 0, 0
    model.train()
    for m in MONTHS:
        t = mi_of(m)
        if t >= TF: break                                        # test months are not needed while training
        G, x, y, mk, ids = to_dev(m); hv = torch.from_numpy(HOLD[D[m]["r0"]:D[m]["r1"]]).to(DEV)
        for step in range(A.steps_per_month):
            z, o, h, xp = model(x, mem[ids], G, not A.no_ckpt)
            l = head_loss(o, y, mk * (~hv)[:, None].float())    # training customers
            with torch.no_grad(): lv = head_loss(o, y, mk * hv[:, None].float())   # validation customers, same pass
            if t + 1 < TF:                                       # the link label is next month's: never inside the test period
                hl = hv[G["lc"]] if len(G["lc"]) else hv[:0]
                ll = link_loss(z, xp, G, gen, ~hl)
                if ll is not None: l = l + A.link_w * ll
                with torch.no_grad():
                    llv = link_loss(z, xp, G, gen, hl)
                    if llv is not None: lv = lv + A.link_w * llv
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        ltr += l.item(); lva += lv.item(); ntr += 1; nva += 1
        mem[ids] = h.detach()
        del G, x, y, mk, z, o, xp, l, lv
        if DEV.type == "cuda": torch.cuda.empty_cache()
    ltr, lva = ltr / max(ntr, 1), lva / max(nva, 1)
    hist.append(dict(epoch=ep, train=ltr, val=lva, sec=time.time() - te_, gpu_peak_gb=peak_gb()))
    log(f"epoch {ep:3d} · train {ltr:.4f} · val {lva:.4f} · {time.time() - te_:.0f}s · GPU peak {peak_gb():.1f} GB")
    if lva < best - 1e-4: best, bad = lva, 0; torch.save(model.state_dict(), OUT / "model.pt")
    else:
        bad += 1
        if bad >= A.patience: log(f"early stop (best val {best:.4f})"); break
pd.DataFrame(hist).to_csv(OUT / "train_log.csv", index=False)
model.load_state_dict(torch.load(OUT / "model.pt", map_location=DEV)); model.eval()

# ═════════════════════════ embeddings for every month, heads, links ═════════════════════════
Z, O, LK = np.zeros((len(C), A.emb), "float32"), np.zeros((len(C), len(HEADS)), "float32"), []
mem = torch.zeros((N_NODE, A.hidden), device=DEV)
gen.manual_seed(A.seed + 1)
with torch.no_grad():
    for m in MONTHS:
        G, x, y, mk, ids = to_dev(m)
        z, o, h, xp = model(x, mem[ids], G, False); mem[ids] = h
        r0, r1 = D[m]["r0"], D[m]["r1"]; Z[r0:r1] = z.cpu().numpy(); O[r0:r1] = o.cpu().numpy()
        if mi_of(m) >= TF and len(G["lc"]) and len(G["ed"]):
            c, p, d = G["lc"], G["lp"], G["ldir"]; uni, pop = negatives(G, d, gen)
            deg = {f: torch.bincount(G["ed"][G["din"] == f], minlength=D[m]["ncp"]).float() for f in (True, False)}
            popu = lambda q: torch.where(d, deg[True][q], deg[False][q])
            LK.append(pd.DataFrame(dict(month=m, d_in=d.cpu().numpy(), s_pos=model.link(z, xp, c, p, d).cpu().numpy(),
                                        s_uni=model.link(z, xp, c, uni, d).cpu().numpy(), s_pop=model.link(z, xp, c, pop, d).cpu().numpy(),
                                        g_pos=popu(p).cpu().numpy(), g_uni=popu(uni).cpu().numpy(), g_pop=popu(pop).cpu().numpy())))
write_embeddings(OUT / "embeddings", NID, C.month.values, Z)
log(f"embeddings written: {Z.shape[0]:,} × {Z.shape[1]} → {OUT / 'embeddings'}")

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

# links: AUC of a real new relationship against the two kinds of negatives; popularity alone as the baseline
if LK:
    L = pd.concat(LK, ignore_index=True); lr = []
    for nm, sel in (("all", np.ones(len(L), bool)), ("counterparty pays customer (in)", L.d_in.values), ("customer pays counterparty (out)", ~L.d_in.values)):
        l_ = L[sel]
        if len(l_) == 0: continue
        for neg, lab in (("uni", "any counterparty PNC sees"), ("pop", "drawn by popularity")):
            y = np.r_[np.ones(len(l_)), np.zeros(len(l_))]
            lr.append(dict(relationships=nm, negatives=lab, positives=len(l_), model_auc=auc(y, np.r_[l_.s_pos, l_[f"s_{neg}"]]),
                           popularity_auc=auc(y, np.r_[l_.g_pos, l_[f"g_{neg}"]])))
    LR = pd.DataFrame(lr); LR.to_csv(OUT / "link_eval.csv", index=False)
    log("new relationships next month (test months; counterparties PNC already sees):\n" + LR.to_string(index=False) +
        "\n(popularity = number of PNC customers on that side of the counterparty at t)")
(OUT / "run.json").write_text(json.dumps({"args": vars(A), "features": len(FEATS), "input_width": P.dim, "val_first": VAL_FIRST,
                                          "test_first": TEST_FIRST, "best_val": best, "epochs": len(hist)}, indent=1))
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
