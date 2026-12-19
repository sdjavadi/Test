"""PKG embedding track · Model 1: multi-task network without the graph.

Customer-month features + aggregates of its own edges → shared body → embedding (EMB_DIM) → linear heads:
next-month change of outside inflow / outflow (log), sustained drop in / out, new relationships next month.
Trained on origins before VAL_FIRST, early stopping on VAL_FIRST … TEST_FIRST − 1; embeddings written for every month.

Run on the GPU server:  python gnn_m1.py [--data ../data/gnn_v2] [--out ../metrics/gnn/m1] [--emb 64]
Output: the job log, plus in --out: model.pt, prep.json, embeddings/month=…/part.parquet, train_log.csv, heads_eval.csv
"""
import argparse, json, pathlib, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from gnn_common import (size_band_eval, SIZE_NOTE, persist_idx, scenario_tables, SCENARIO_NOTE, log, manifest, customer_frame, Prep, head_targets, label_mask, split, HEADS, write_embeddings, auc,
                        VAL_FIRST, TEST_FIRST)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../data/gnn_v2"); ap.add_argument("--out", default="../metrics/gnn/m1")
ap.add_argument("--emb", type=int, default=64); ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--persist", action="store_true", help="heads also see this month's level directly");
ap.add_argument("--load", default="", help="folder with a trained model.pt (+ prep.json): skip training")
ap.add_argument("--scenario_rows", default="", help="with --load: scenario_rows.parquet from a Model 2 scenario run; Model 1's response to the same shocks");
ap.add_argument("--patience", type=int, default=5); ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--heads", default="", help="comma list of heads to train (single-task test, e.g. d_in); default all five")
A = ap.parse_args()
torch.manual_seed(A.seed); np.random.seed(A.seed)
OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Model 1 · torch {torch.__version__} · device {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else ""))

# ── data ──
t0 = time.time()
MAN = manifest(A.data)
C, FEATS, LABELS = customer_frame(A.data, MAN)
T = head_targets(C); M = label_mask(C, T)
tr, va, te = split(C)
log(f"customer-months {len(C):,} · features {len(FEATS)} · months {C.month.min()} … {C.month.max()} · "
    f"train {int(tr.sum()):,} / val {int(va.sum()):,} / test {int(te.sum()):,} · {time.time() - t0:.0f}s")
P = Prep.load(pathlib.Path(A.load) / "prep.json") if A.load else Prep().fit(C, FEATS, tr); P.save(OUT / "prep.json")
X = torch.from_numpy(P.transform(C))
PI = persist_idx(P)
if A.persist: log(f"persistence inputs to the heads: {[P.feats[i] for i in PI]}")
Y = torch.from_numpy(T[[h for h, _, _ in HEADS]].fillna(0.0).values.astype("float32"))
ALL_H = [h for h, _, _ in HEADS]
SEL = [h.strip() for h in A.heads.split(",") if h.strip()] or ALL_H
assert set(SEL) <= set(ALL_H), f"--heads must be among {ALL_H}"
MK = torch.from_numpy((M[ALL_H].values & np.isin(ALL_H, SEL)[None, :]).astype("float32"))   # heads not selected get no loss
log("heads trained: " + (", ".join(SEL) + " (single-task)" if len(SEL) < len(ALL_H) else "all five (multi-task)"))
KIND = [k for _, k, _ in HEADS]
log(f"input width {P.dim} ({len(P.flags)} missing flags, {len(P.logc)} signed-log columns)")
for h, k, _ in HEADS:
    if h not in SEL: continue
    m = M[h] & tr
    log(f"  head {h:9s} {k}: {int(m.sum()):,} training labels" + (f", positive {T.loc[m, h].mean():.1%}" if k == "bin" else
                                                                     f", mean {T.loc[m, h].mean():+.3f}"))

# ── model ──
class Body(nn.Module):
    def __init__(self, d, h, e, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(h // 2, e))
        self.norm = nn.LayerNorm(e)
    def forward(self, x): return self.norm(self.net(x))

class M1(nn.Module):
    def __init__(self, d, h, e, p, n_heads):
        super().__init__()
        self.body = Body(d, h, e, p); self.heads = nn.Linear(e, n_heads)     # linear heads: the embedding must carry the signal
        self.skip = nn.Linear(len(PI), n_heads) if A.persist else None      # --persist: this month's level straight to the heads
    def forward(self, x):
        z = self.body(x); o = self.heads(z)
        return z, (o + self.skip(x[:, PI]) if self.skip is not None else o)

pos = torch.tensor([float(T.loc[M[h] & tr, h].mean()) if k == "bin" else 0.5 for h, k, _ in HEADS])
POSW = torch.where(torch.tensor([k == "bin" for k in KIND]), ((1 - pos) / pos.clamp(min=1e-3)).sqrt(), torch.ones(len(KIND))).to(DEV)
ISBIN = torch.tensor([k == "bin" for k in KIND], device=DEV)
def loss_fn(out, y, mk):
    bce = nn.functional.binary_cross_entropy_with_logits(out, y, pos_weight=POSW, reduction="none")
    hub = nn.functional.huber_loss(out, y, reduction="none", delta=1.0)
    l = torch.where(ISBIN, bce, hub) * mk
    return (l.sum(0) / mk.sum(0).clamp(min=1)).sum()        # each head counts once, whatever its label count

model = M1(P.dim, A.hidden, A.emb, A.dropout, len(HEADS)).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
idx_tr, idx_va = np.where(tr)[0], np.where(va)[0]
def run(idx, train):
    model.train(train); tot, n = 0.0, 0
    order = np.random.permutation(idx) if train else idx
    with torch.set_grad_enabled(train):
        for i in range(0, len(order), A.batch):
            b = torch.from_numpy(order[i:i + A.batch])
            x, y, mk = X[b].to(DEV, non_blocking=True), Y[b].to(DEV), MK[b].to(DEV)
            _, o = model(x); l = loss_fn(o, y, mk)
            if train: opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += l.item() * len(b); n += len(b)
    return tot / max(n, 1)

hist, best, bad = [], np.inf, 0
if A.load:
    model.load_state_dict(torch.load(pathlib.Path(A.load) / "model.pt", map_location=DEV)); torch.save(model.state_dict(), OUT / "model.pt")
    log(f"loaded {A.load}/model.pt · no training"); A.epochs = 0
for ep in range(1, A.epochs + 1):
    te_ = time.time(); ltr = run(idx_tr, True); lva = run(idx_va, False)
    hist.append(dict(epoch=ep, train=ltr, val=lva, sec=time.time() - te_))
    log(f"epoch {ep:3d} · train {ltr:.4f} · val {lva:.4f} · {time.time() - te_:.0f}s")
    if lva < best - 1e-4: best, bad = lva, 0; torch.save(model.state_dict(), OUT / "model.pt")
    else:
        bad += 1
        if bad >= A.patience: log(f"early stop (best val {best:.4f})"); break
pd.DataFrame(hist).to_csv(OUT / "train_log.csv", index=False)
model.load_state_dict(torch.load(OUT / "model.pt", map_location=DEV)); model.eval()

if A.scenario_rows:      # Model 1's response to the payer shocks of a Model 2 scenario run (customer inputs only: no graph)
    sp = pathlib.Path(A.scenario_rows); F = pd.read_csv(sp.parent / "scenario_first_hop.csv"); XR = pd.read_parquet(sp)
    pos = pd.Series(np.arange(len(C)), index=pd.MultiIndex.from_arrays([C.node_id.values, C.month.astype(str).values]))
    rix = pos.reindex(pd.MultiIndex.from_arrays([XR.node_id.values, XR.month.astype(str).values])).values
    ok = ~np.isnan(rix); F, XR, rix = F[ok].reset_index(drop=True), XR[ok].reset_index(drop=True), rix[ok].astype(int)
    Cb = C.iloc[rix].reset_index(drop=True); C2 = Cb.copy()
    for c in XR.columns:
        if c in C2 and c not in ("node_id", "month"): C2[c] = XR[c].values
    with torch.no_grad():
        _, ob = model(torch.from_numpy(P.transform(Cb)).to(DEV)); _, op = model(torch.from_numpy(P.transform(C2)).to(DEV))
    ob, op = ob.cpu().numpy(), op.cpu().numpy(); HN = [h for h, _, _ in HEADS]
    fo, fi = Cb.flow_out_log.astype("float64").fillna(0).values, Cb.flow_in_log.astype("float64").fillna(0).values
    fi2 = C2.flow_in_log.astype("float64").fillna(0).values; sg = lambda v: 1 / (1 + np.exp(-v))
    j_in, j_out, j_d = HN.index("d_in"), HN.index("d_out"), HN.index("drop_out")
    F["d_out"] = np.expm1(fo + op[:, j_out]) - np.expm1(fo + ob[:, j_out])
    F["d_in"] = np.expm1(fi2 + op[:, j_in]) - np.expm1(fi + ob[:, j_in])
    F["dp_drop"] = sg(op[:, j_d]) - sg(ob[:, j_d])
    F.to_csv(OUT / "scenario_first_hop.csv", index=False)
    S = scenario_tables(F); S.to_csv(OUT / "scenario_summary.csv", index=False)
    log(f"Model 1 on the same {len(F):,} payees (customer inputs only):\n" + S.round(3).to_string(index=False) + "\n" + SCENARIO_NOTE)
    raise SystemExit(0)

# ── embeddings for every month, head predictions ──
Z, O = [], []
with torch.no_grad():
    for i in range(0, len(X), 65536):
        z, o = model(X[i:i + 65536].to(DEV)); Z.append(z.cpu().numpy()); O.append(o.cpu().numpy())
Z, O = np.vstack(Z), np.vstack(O)
write_embeddings(OUT / "embeddings", C.node_id.values, C.month.values, Z)
log(f"embeddings written: {Z.shape[0]:,} × {Z.shape[1]} → {OUT / 'embeddings'}")

# ── heads on the test months against simple baselines ──
rows = []
for j, (h, k, _) in enumerate(HEADS):
    if h not in SEL: continue
    m = te & T[h].notna()
    y = T.loc[m, h].values; p = O[m.values, j]
    if k == "reg":
        b0 = 0.0 if h != "n_new" else float(np.median(T.loc[tr & T[h].notna(), h]))
        rows.append(dict(head=h, rows=int(m.sum()), model_mae=float(np.mean(np.abs(y - p))),
                         baseline="no change" if h != "n_new" else "training median", baseline_mae=float(np.mean(np.abs(y - b0)))))
    else:
        d = "in" if h.endswith("in") else "out"
        base = 1 - np.expm1(C.loc[m, f"flow_{d}_log"]) / np.expm1(C.loc[m, f"flow_{d}_med3_log"]).replace(0, np.nan)
        rows.append(dict(head=h, rows=int(m.sum()), model_auc=auc(y, p), baseline="last month vs median", baseline_auc=auc(y, base),
                         positive=float(np.mean(y))))
H = pd.DataFrame(rows); H.to_csv(OUT / "heads_eval.csv", index=False)
(OUT / "run.json").write_text(json.dumps({"args": vars(A), "features": len(FEATS), "input_width": P.dim, "val_first": VAL_FIRST,
                                          "test_first": TEST_FIRST, "heads": SEL, "best_val": best, "epochs": len(hist)}, indent=1))
log("heads on the test months:\n" + H.to_string(index=False))
SB = size_band_eval(C, T, O, tr, te, SEL); SB.to_csv(OUT / "heads_by_size.csv", index=False)
log("heads by customer size (test months):\n" + "\n\n".join(g.dropna(axis=1, how="all").round(3).to_string(index=False) for _, g in SB.groupby(SB["auc"].notna() if "auc" in SB else pd.Series(False, index=SB.index))) + "\n" + SIZE_NOTE)
log(f"done in {(time.time() - t0) / 60:.1f} min → {OUT.resolve()}")
