"""PKG embedding track · item 35: did the new customer links help Model 2?

Puts the item 35 runs next to the reference (the averaged-weights Model 2 with several seeds) in one table. Reads what the
runs already wrote: heads_eval.csv, link_rank.csv, probes.csv, and prof_overall.csv from
`gnn_profiles.py --only_hidden --out ../metrics/gnn/profiles_35 --emb …`.
Rule, set before the runs: a change counts only if it is larger than the spread of the reference between seeds (max − min).
A run is worth keeping if at least one deciding measure is clearly better and none is clearly worse.

Run:  python gnn_item35.py [--ref m2_b1,m2_b1_s7,m2_b1_s29] [--runs m2_35a,m2_35b,m2_35c,m2_35d]
Several seeds of one run: join with +, e.g. --runs m2_35d+m2_35d_s7+m2_35d_s29 (their average is compared)
"""
import argparse, json, pathlib
import numpy as np, pandas as pd
from gnn_common import log

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="../metrics/gnn"); ap.add_argument("--ref", default="m2_b1,m2_b1_s7,m2_b1_s29"); ap.add_argument("--runs", default="m2_35a,m2_35b,m2_35c,m2_35d")
ap.add_argument("--profiles", default="profiles_35"); ap.add_argument("--out", default="../metrics/gnn/item35")
A = ap.parse_args(); ROOT = pathlib.Path(A.root); OUT = pathlib.Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
NAME = {"m2_35a": "A sisters", "m2_35b": "B peers", "m2_35c": "C sectors", "m2_35d": "D all"}
HEAD = {"d_in": "inflow next month, MAE", "d_out": "outflow next month, MAE", "drop_in": "drop in, AUC", "drop_out": "drop out, AUC", "n_new": "number of new relationships, MAE"}


def measures(run):
    """One run → {(kind, measure): value}; missing files are left out."""
    d, r = ROOT / run, {}
    if (d / "heads_eval.csv").exists():
        H = pd.read_csv(d / "heads_eval.csv")
        for g, kind in (("all", "decides"), ("with edges", "clients with links")):
            for _, x in H[H["group"] == g].iterrows():
                v = x.get("model_auc", np.nan); r[(kind, HEAD.get(x["head"], x["head"]))] = v if pd.notna(v) else x.get("model_mae", np.nan)
    if (d / "link_rank.csv").exists():
        L = pd.read_csv(d / "link_rank.csv").set_index("relationships")
        if "all" in L.index: r[("decides", "ranking new relationships, MRR")] = L.loc["all", "model_mrr"]; r[("also", "new relationships, right one in top 10")] = L.loc["all", "model_hits10"]
        for i in L.index:
            if i.startswith("no peer") or i.startswith("a peer"): r[("also", f"MRR, {i.replace(' (estimated)', '')}")] = L.loc[i, "model_mrr"]
    if (d / "probes.csv").exists():
        P = pd.read_csv(d / "probes.csv"); P = P[(P["group"] == "all") & ~P["probe"].str.startswith(("flows", "drift", "NAICS"))]
        for _, x in P.iterrows(): r[("also", f"probe: {x['probe']}, AUC")] = x["score"]
    f = ROOT / A.profiles / "prof_overall.csv"
    if f.exists():
        O = pd.read_csv(f, dtype={"month": str}); O = O[(O["month"] == O["month"].max()) & (O["mode"] == "no connection") & (O["method"] == f"embedding {run}")]
        if len(O): r[("also", "same-sector lift, no connection, hidden sectors")] = O["lift_same"].iloc[0]
    if not r: log(f"{run}: no results found in {d}")
    return r


ref = [x for x in A.ref.split(",") if x]; runs = [x for x in A.runs.split(",") if x]
ARGS = {x: json.loads((ROOT / x / "run.json").read_text())["args"] for r in ref + runs for x in r.split("+") if (ROOT / x / "run.json").exists()}
own = {"out", "seed", "split_sis", "peers", "sector", "load"}; base = ARGS.get(ref[0], {})
for x, g in ARGS.items():                                              # the runs may differ from the reference only in the item 35 options
    odd = {k: (base[k], v) for k, v in g.items() if k in base and k not in own and base[k] != v}
    log(f"{x}: seed {g.get('seed')} · peers {g.get('peers', 0)} · epochs asked {g.get('epochs')}" + (f" · WARNING, other settings differ from {ref[0]}: {odd}" if odd else ""))
R = pd.DataFrame({x: measures(x) for x in ref}).dropna(how="all", axis=1); V = pd.DataFrame({x: pd.DataFrame({y: measures(y) for y in x.split("+")}).mean(axis=1) for x in runs}).dropna(how="all", axis=1)
assert R.shape[1] and V.shape[1], "nothing to compare: check --root, --ref and --runs"
if R.shape[1] < 2: log("WARNING: one reference run only, so there is no seed spread: 'clear' below means nothing")
T = pd.DataFrame({"reference": R.mean(axis=1), "seed spread": R.max(axis=1) - R.min(axis=1)}).join(V, how="outer").reset_index(); T.columns = ["kind", "measure"] + list(T.columns[2:])
lower = T["measure"].str.endswith("MAE"); rank = {"decides": 0, "clients with links": 1, "also": 2}; rows, verdict = [], {}
for x in V.columns:
    g = (T[x] - T["reference"]) * np.where(lower, -1, 1); T[f"gain {x}"] = g; T[f"clear {x}"] = np.where(g > T["seed spread"], "better", np.where(g < -T["seed spread"], "worse", "")); T.loc[g.isna(), f"clear {x}"] = "—"
    d = T[T["kind"] == "decides"]; b, w = list(d.loc[d[f"clear {x}"] == "better", "measure"]), list(d.loc[d[f"clear {x}"] == "worse", "measure"]); verdict[x] = (b, w, int((d[f"clear {x}"] == "—").sum()))
T = T.assign(o=T["kind"].map(rank)).sort_values(["o", "measure"], kind="stable").drop(columns="o"); T.to_csv(OUT / "item35_compare.csv", index=False)
S = T[["kind", "measure", "reference", "seed spread"]].copy()
for c in ("reference", "seed spread"): S[c] = S[c].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
for x in V.columns: S[NAME.get(x.split("+")[0], x) + (f" ({len(x.split('+'))} seeds)" if "+" in x else "")] = [("—" if pd.isna(v) else f"{v:.4f} ({g:+.4f}){' ' + c if c in ('better', 'worse') else ''}") for v, g, c in zip(T[x], T[f"gain {x}"], T[f"clear {x}"])]
with pd.option_context("display.width", 260, "display.max_colwidth", 70, "display.max_columns", 20):
    log(f"item 35 against {', '.join(R.columns)} (average). In brackets the gain, positive = better; better / worse = more than the seed spread:\n" + S.to_string(index=False))
for x, (b, w, miss) in verdict.items():
    log(f"{NAME.get(x.split('+')[0], x)}: " + ("worth more seeds" if b and not w else "mixed" if b else "drop" if w else "no clear change") +
        f" · clearly better: {', '.join(b) or 'none'} · clearly worse: {', '.join(w) or 'none'}" + (f" · {miss} missing" if miss else ""))
log(f"saved {(OUT / 'item35_compare.csv').resolve()}")
