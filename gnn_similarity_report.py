"""PKG embedding track · report on item 34: are similar customers one step away or two?

Turns the CSVs written by gnn_similarity.py into one self-contained HTML report (figures embedded) and the same figures
as PNG files for slides. Every number in the text is read from the CSVs, so a rerun of gnn_similarity.py followed by a
rerun of this script gives a report that matches. Only sector-level counts, shares and lifts are shown: no customer,
account or power id is read or written.

Run:  python gnn_similarity_report.py                     (reads and writes ../metrics/gnn/similarity)
Output: similarity_report.html and fig_*.png in --out (default <in>/report).
"""
import argparse, base64, datetime, html, io, json, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

ap = argparse.ArgumentParser()
ap.add_argument("--inp", default="../metrics/gnn/similarity")
ap.add_argument("--out", default="")
ap.add_argument("--min_sector", type=int, default=200, help="smallest two-digit sector shown (customers)")
ap.add_argument("--min_sub", type=int, default=300, help="smallest three-digit subsector shown (customers)")
A = ap.parse_args()
INP = pathlib.Path(A.inp); OUT = pathlib.Path(A.out) if A.out else INP / "report"; OUT.mkdir(parents=True, exist_ok=True)

# ── style: reference palette (slots 1–3 validated for scatter and small multiples), recessive axes ──
C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # first, second, third order
CE = "#666666"                                         # embedding (a reference, not a series)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
                     "figure.dpi": 140, "savefig.dpi": 160, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
plain = FuncFormatter(lambda v, _: f"{v:g}")
from matplotlib.ticker import NullFormatter, FixedLocator
NICE = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]


def logaxis(axis, lo, hi):
    """Log axis with plain tick labels at 1-2-5 steps, no minor labels."""
    axis.set_major_locator(FixedLocator([v for v in NICE if lo <= v <= hi]))
    axis.set_major_formatter(plain); axis.set_minor_formatter(NullFormatter())


def repel(fig, anns, gap=1.5, max_shift=40):
    """Greedy label placement: labels sit right of their point; from the bottom up, a label that overlaps one already placed
    moves just above it (at most max_shift points), else flips to the left of its point."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); k = 72.0 / fig.dpi
    order_ = sorted(range(len(anns)), key=lambda i: anns[i].get_window_extent(r).y0)
    placed = []
    for i in order_:
        a_ = anns[i]
        for attempt in range(2):
            bb = a_.get_window_extent(r)
            hits = [p_ for p_ in placed if bb.overlaps(p_)]
            if not hits: break
            top = max(p_.y1 for p_ in hits)
            dy = (top - bb.y0) * k + gap
            x0, y0 = a_.xyann
            if dy <= max_shift:
                a_.xyann = (x0, y0 + dy)
            else:
                a_.set_ha("right"); a_.xyann = (-abs(x0), y0)
            fig.canvas.draw()
        placed.append(a_.get_window_extent(r))


SECTOR = {"11": "Agriculture", "21": "Mining, oil and gas", "22": "Utilities", "23": "Construction",
          "31-33": "Manufacturing", "42": "Wholesale", "44-45": "Retail", "48-49": "Transport and warehousing",
          "51": "Information", "52": "Finance and insurance", "53": "Real estate", "54": "Professional services",
          "55": "Holding companies", "56": "Admin and support", "61": "Education", "62": "Health care",
          "71": "Arts and recreation", "72": "Accommodation and food", "81": "Other services", "92": "Public administration"}
name = lambda lab: lab.split(" ", 1)[1] if " " in str(lab) else str(lab)
SUB = {"111": "Crop production", "112": "Animal production", "113": "Forestry and logging", "115": "Agriculture support",
       "211": "Oil and gas extraction", "212": "Mining (except oil and gas)", "213": "Mining support", "221": "Utilities",
       "236": "Building construction", "237": "Heavy and civil engineering", "238": "Specialty trade contractors",
       "311": "Food manufacturing", "312": "Beverage and tobacco", "321": "Wood products", "322": "Paper", "323": "Printing",
       "324": "Petroleum and coal products", "325": "Chemicals", "326": "Plastics and rubber", "327": "Nonmetallic minerals",
       "331": "Primary metals", "332": "Fabricated metal products", "333": "Machinery", "334": "Computer and electronic products",
       "335": "Electrical equipment", "336": "Transportation equipment", "337": "Furniture", "339": "Miscellaneous manufacturing",
       "423": "Durable goods wholesale", "424": "Nondurable goods wholesale", "425": "Wholesale trade agents",
       "441": "Motor vehicle dealers", "442": "Furniture stores", "443": "Electronics stores", "444": "Building material dealers",
       "445": "Food and beverage stores", "446": "Health and personal care stores", "447": "Gasoline stations",
       "448": "Clothing stores", "451": "Sporting goods, hobby, books", "452": "General merchandise stores", "453": "Miscellaneous stores",
       "454": "Nonstore retailers", "455": "General merchandise retailers", "456": "Health and personal care retailers",
       "457": "Gasoline stations and fuel dealers", "458": "Clothing and accessories retailers", "459": "Sporting goods, hobby, books, misc",
       "481": "Air transportation", "482": "Rail transportation", "483": "Water transportation", "484": "Truck transportation",
       "485": "Transit and ground passenger", "486": "Pipeline transportation", "488": "Transportation support",
       "492": "Couriers", "493": "Warehousing and storage", "511": "Publishing", "512": "Motion picture and sound",
       "513": "Publishing", "515": "Broadcasting", "516": "Broadcasting and content", "517": "Telecommunications",
       "518": "Data processing and hosting", "519": "Other information services", "521": "Central bank",
       "522": "Credit intermediation", "523": "Securities and investments", "524": "Insurance", "525": "Funds and trusts",
       "531": "Real estate", "532": "Rental and leasing", "533": "Lessors of intangible assets", "541": "Professional services",
       "551": "Holding companies", "561": "Administrative and support", "562": "Waste management", "611": "Educational services",
       "621": "Ambulatory health care", "622": "Hospitals", "623": "Nursing and residential care", "624": "Social assistance",
       "711": "Performing arts and sports", "712": "Museums and parks", "713": "Amusement and recreation", "721": "Accommodation",
       "722": "Food services and drinking places", "811": "Repair and maintenance", "812": "Personal and laundry services",
       "813": "Religious, civic and professional organisations", "814": "Private households", "921": "Executive and legislative",
       "922": "Justice and public safety", "923": "Human resource programmes", "924": "Environmental programmes",
       "925": "Housing and urban programmes", "926": "Economic programmes", "927": "Space research", "928": "National security"}

# ── data ──
RUN = json.loads((INP / "sim_run.json").read_text()) if (INP / "sim_run.json").exists() else {}
O = pd.read_csv(INP / "sim_overall.csv", dtype={"month": str})
S = pd.read_csv(INP / "sim_sector_l2.csv", dtype={"month": str})
S3 = pd.read_csv(INP / "sim_sector_l3.csv", dtype={"month": str, "sector": str})
DP = pd.read_csv(INP / "sim_naics_depth.csv", dtype={"month": str, "sector": str})
XF = pd.read_csv(INP / "sim_mix_full_l2.csv", dtype={"month": str, "from_code": str, "to_code": str}) if (INP / "sim_mix_full_l2.csv").exists() else None
months = sorted(O.month.unique()); LAST = months[-1]; PREV = months[0] if len(months) > 1 else None
o = O[O.month == LAST].iloc[0]
s = S[(S.month == LAST) & (S.customers >= A.min_sector)].copy()
s["name"] = s.sector.map(name)
emb = [c[len("lift: "):] for c in O.columns if c.startswith("lift: embedding")]
EMB = emb[0] if emb else None
HAS_OUT = "lift: second order, via PNC outside population" in O.columns
K_EQ = RUN.get("k_eq", 4)
get = lambda col, d=np.nan: o[col] if col in o and pd.notna(o[col]) else d
pc = lambda v: "—" if pd.isna(v) else f"{v:.0%}"
f1 = lambda v: "—" if pd.isna(v) else (f"{v:.1f}" if abs(v) < 100 else f"{v:,.0f}")

FIGS = {}


def save(fig, key, title, caption):
    p = OUT / f"fig_{key}.png"; fig.savefig(p); buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    FIGS[key] = dict(title=title, caption=caption, b64=base64.b64encode(buf.getvalue()).decode(), file=p.name)


# ── figure 1: reach and lift by kind of neighbour (two panels, one measure each) ──
rows = [("First order: direct PNC partners", "first order", C1),
        ("Second order: any common node", "second order, either", C2),
        ("  via a counterparty outside PNC", "second order, via counterparty", C2),
        ("  via a PNC customer", "second order, via PNC customer", C2)]
if HAS_OUT: rows.append(("  via a PNC power id outside the population", "second order, via PNC outside population", C2))
rows += [("  shared payees (both pay Z)", "second order, shared payees", C2), ("  shared payers (Z pays both)", "second order, shared payers", C2),
         ("Third order: two steps", "third order, any", C3)]
if EMB: rows.append(("Model 1 embedding, 20 nearest", EMB, CE))
R1 = pd.DataFrame([dict(label=l, reach=get(f"has: {k}"), lift=get(f"lift: {k}"), color=c) for l, k, c in rows]).dropna(subset=["lift"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 0.42 * len(R1) + 1.2), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(R1))[::-1]
for ax, col, fmt, xl in [(a1, "reach", lambda v: f"{v:.0%}", "customers with such neighbours"), (a2, "lift", lambda v: f"{v:.1f}", "lift over chance (1 = chance)")]:
    ax.barh(y, R1[col], color=R1.color, height=0.62, edgecolor="white", linewidth=2)
    for yi, v in zip(y, R1[col]): ax.text(v, yi, " " + fmt(v), va="center", fontsize=8, color=INK)
    ax.set_xlabel(xl); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, R1[col].max() * 1.18)
a1.xaxis.set_major_formatter(PercentFormatter(1.0)); a2.axvline(1, color=AXIS, lw=0.8, ls="--")
a1.set_yticks(y); a1.set_yticklabels(R1.label, color=INK)
a1.set_title("How many customers have such neighbours"); a2.set_title("How often they share the customer's sector")
save(fig, "reach_lift", "Reach and likeness by kind of neighbour",
     f"{LAST}. Second order (customers sharing a common node) reaches {pc(get('has: second order, either'))} of customers against "
     f"{pc(get('has: first order'))} for direct partners, at a lift of {f1(get('lift: second order, either'))} against "
     f"{f1(get('lift: first order'))}. Third order falls to {f1(get('lift: third order, any'))}"
     + (f"; the Model 1 embedding reaches {f1(get(f'lift: {EMB}'))}." if EMB else "."))

# ── figure 2: first- vs second-order lift per sector, customers with both ──
t = s.dropna(subset=["both: first lift", "both: second lift"]).copy()
fx, fy = t["both: first lift"].clip(lower=0.1), t["both: second lift"].clip(lower=0.1)
col = t.closer.map({"first order": C1, "second order": C2}).fillna("#9c9c9c")
fig, ax = plt.subplots(figsize=(7.6, 6.6))
lo, hi = min(fx.min(), fy.min()) * 0.75, max(fx.max(), fy.max()) * 1.35
ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
ax.scatter(fx, fy, s=np.sqrt(t["both: customers"]) * 3, color=col, alpha=0.9, edgecolor="white", linewidth=2, zorder=3)
anns = [ax.annotate(r["name"], (x_, y_), xytext=(6, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color="#c2c2c2", lw=0.5, shrinkA=0, shrinkB=4))
        for (_, r), x_, y_ in zip(t.iterrows(), fx, fy)]
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
logaxis(ax.xaxis, lo, hi); logaxis(ax.yaxis, lo, hi)
ax.text(0.97, 0.08, "gray: within 10%", transform=ax.transAxes, color=INK2, fontsize=7.5, ha="right")
repel(fig, anns)
ax.set_xlabel("first order: lift of direct partners in the same sector"); ax.set_ylabel("second order: lift of customers sharing a common node")
ax.text(0.03, 0.97, "second order closer", transform=ax.transAxes, color=C2, fontsize=8.5, va="top", fontweight="bold")
ax.text(0.97, 0.03, "first order closer", transform=ax.transAxes, color=C1, fontsize=8.5, ha="right", fontweight="bold")
ax.set_title("Which neighbours look alike, by sector")
nsec = int((t.closer == "second order").sum()); nfir = int((t.closer == "first order").sum())
save(fig, "sector_scatter", "First against second order, by sector",
     f"{LAST}, customers with both kinds of neighbour; dot size = customers; diagonal = equal. Second order is closer (by more than 10%) "
     f"in {nsec} of {len(t)} sectors ({', '.join(t[t.closer == 'second order'].sort_values('both: second lift', ascending=False).name)}), "
     f"first order in {nfir}.")

# ── figure 3: lift by order, small multiples (equal count, customers with all three orders) ──
t = s.dropna(subset=["all3: first lift", "all3: second lift", "all3: third lift"]).sort_values("customers", ascending=False)
nc = 5; nr = int(np.ceil(len(t) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(11, 2.0 * nr + 0.4), sharex=True)
axs = np.atleast_1d(axs).ravel()
for ax, (_, r) in zip(axs, t.iterrows()):
    yv = [r["all3: first lift"], r["all3: second lift"], r["all3: third lift"]]
    ax.plot([1, 2, 3], yv, color="#9c9c9c", lw=1.5, zorder=1)
    ax.scatter([1, 2, 3], yv, color=[C1, C2, C3], s=34, edgecolor="white", linewidth=1.5, zorder=2)
    ax.axhline(1, color=AXIS, lw=0.8, ls="--"); ax.set_ylim(0, max(yv) * 1.25)
    ax.set_title(r["name"], fontsize=8, fontweight="normal"); ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1st", "2nd", "3rd"])
    ax.tick_params(labelsize=7)
for ax in axs[len(t):]: ax.axis("off")
fig.suptitle(f"Lift by order ({K_EQ} strongest neighbours at each order; dashed = chance)", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout()
drop = (1 - get("all3: third lift (k_eq)") / get("all3: second lift (k_eq)"))
save(fig, "by_order", "Likeness by number of steps",
     f"{LAST}, customers with all three orders, the {K_EQ} strongest neighbours at each. Overall lift: first {f1(get('all3: first lift (k_eq)'))}, "
     f"second {f1(get('all3: second lift (k_eq)'))}, third {f1(get('all3: third lift (k_eq)'))} ({drop:.0%} lower than second).")

# ── figure 4: where neighbours come from (row-normalised sector mixing, first vs second order) ──
if XF is not None:
    order_codes = [c for c in SECTOR if c in set(s.sector.str.split(" ").str[0])]
    def mat(kind):
        q = XF[(XF.month == LAST) & (XF.kind == kind)].pivot_table(index="from_code", columns="to_code", values="share", fill_value=0)
        return q.reindex(index=order_codes, columns=order_codes, fill_value=0)
    M1, M2 = mat("first order"), mat("second order, either")
    vmax = max(np.nanmax(M1.values), np.nanmax(M2.values), 0.01)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.4), gridspec_kw={"wspace": 0.05})
    labels = [SECTOR[c] for c in order_codes]
    for ax, M, ttl in [(axs[0], M1, "First order: direct partners"), (axs[1], M2, "Second order: customers sharing a common node")]:
        im = ax.imshow(M.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels if ax is axs[0] else [], fontsize=7)
        for i in range(len(labels)):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, lw=0.6))
        ax.set_title(ttl); ax.tick_params(length=0)
        for sp_ in ax.spines.values(): sp_.set_visible(False)
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01); cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0)); cb.outline.set_visible(False)
    cb.set_label("share of the sector's neighbours (row sums to 100%)", color=INK2)
    d1, d2 = np.diag(M1.values), np.diag(M2.values)
    hc = order_codes.index("62") if "62" in order_codes else None
    save(fig, "mixing", "Where neighbours come from",
         f"{LAST}. Each row is a customer's sector; cells show the share of its neighbours in each sector (outlined: the same sector). "
         f"The diagonal averages {d1.mean():.0%} for direct partners and {d2.mean():.0%} for second order"
         + (f"; health care: {d1[hc]:.0%} → {d2[hc]:.0%}." if hc is not None else "."))

# ── figure 5: NAICS depth, all customers (one line per order) and by sector (first vs second) ──
d = DP[(DP.month == LAST) & (DP.sector == "all")].copy(); d["digits"] = d.level.str[1].astype(int)
ds = DP[(DP.month == LAST) & (DP.sector != "all")].copy(); ds["digits"] = ds.level.str[1].astype(int)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for o_, c_ in [("first", C1), ("second", C2), ("third", C3)]:
    q = d[d.order == o_].sort_values("digits")
    ax.plot(q.digits, q.same, color=c_, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate(f"{o_} order", (q.digits.iloc[-1], q.same.iloc[-1]), xytext=(8, 0), textcoords="offset points", fontsize=8.5, color=INK, va="center")
ax.set_xticks([2, 3, 4, 5, 6]); ax.set_xlim(1.8, 7.0); ax.set_ylim(0, None); ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("NAICS digits"); ax.set_ylabel("neighbours with the exact code"); ax.set_title("How fine the likeness goes")
ax.grid(axis="y", color=GRID, lw=0.6)
q6 = d[d.digits == 6].set_index("order").same
w6 = ds[ds.digits == 6].pivot_table(index="sector", columns="order", values="same")
w6 = w6[w6.index.isin(s.sector.str.split(" ").str[0])]
gain = (w6["second"] - w6["first"]).sort_values(ascending=False)
save(fig, "depth", "How fine the likeness goes",
     f"{LAST}, {K_EQ} strongest neighbours, customers with all three orders. Share with the exact code at 2 → 6 digits: first "
     f"{d[(d.order == 'first') & (d.digits == 2)].same.iloc[0]:.0%} → {q6.get('first', np.nan):.0%}, second "
     f"{d[(d.order == 'second') & (d.digits == 2)].same.iloc[0]:.0%} → {q6.get('second', np.nan):.0%}, third "
     f"{d[(d.order == 'third') & (d.digits == 2)].same.iloc[0]:.0%} → {q6.get('third', np.nan):.0%}.")

codes = s.sort_values("customers", ascending=False).sector.str.split(" ").str[0].tolist()
nc = 5; nr = int(np.ceil(len(codes) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(11, 1.95 * nr + 0.5), sharex=True, sharey=True)
axs = np.atleast_1d(axs).ravel()
for ax, code in zip(axs, codes):
    for o_, c_ in [("first", C1), ("second", C2)]:
        q = ds[(ds.sector == code) & (ds.order == o_)].sort_values("digits")
        ax.plot(q.digits, q.same, color=c_, lw=1.8, marker="o", ms=4, markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks([2, 3, 4, 5, 6]); ax.tick_params(labelsize=7); ax.grid(axis="y", color=GRID, lw=0.5)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0)); ax.set_title(SECTOR.get(code, code), fontsize=8, fontweight="normal")
for ax in axs[len(codes):]: ax.axis("off")
axs[0].set_ylim(0, min(1, ds[ds.order.isin(["first", "second"])].same.max() * 1.1))
fig.suptitle("Share of neighbours with the customer's exact NAICS code, by sector (blue first order, orange second; x = digits)",
             x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout()
save(fig, "depth_sector", "How fine the likeness goes, by sector",
     "Exact six-digit match, first → second order. Largest second-order gains: "
     + ", ".join(f"{SECTOR.get(k, k)} {w6.loc[k, 'first']:.0%} → {w6.loc[k, 'second']:.0%}" for k in gain.index[:4])
     + "; largest losses: " + ", ".join(f"{SECTOR.get(k, k)} {w6.loc[k, 'first']:.0%} → {w6.loc[k, 'second']:.0%}" for k in gain.index[-3:][::-1]) + ".")

# ── figure 6: what a customer pays vs who pays it (shared payees vs shared payers), by sector ──
t = s.dropna(subset=["lift: second order, shared payees", "lift: second order, shared payers"]).sort_values("lift: second order, shared payees")
fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(t) + 1.3))
yy = np.arange(len(t))
ax.hlines(yy, t["lift: second order, shared payers"], t["lift: second order, shared payees"], color="#c2c2c2", lw=2, zorder=1)
ax.scatter(t["lift: second order, shared payees"], yy, color=C2, s=40, edgecolor="white", linewidth=1.5, zorder=3, label="shared payees (both pay Z)")
ax.scatter(t["lift: second order, shared payers"], yy, facecolor="white", edgecolor=C2, s=40, linewidth=1.8, zorder=3, label="shared payers (Z pays both)")
ax.set_yticks(yy); ax.set_yticklabels(t.name, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xscale("log"); v_ = pd.concat([t["lift: second order, shared payees"], t["lift: second order, shared payers"]])
logaxis(ax.xaxis, v_.min() * 0.8, v_.max() * 1.2); ax.set_xlabel("lift over chance (log scale)"); ax.grid(axis="x", color=GRID, lw=0.6)
ax.legend(loc="lower right", fontsize=8); ax.set_title("What a customer pays says more than who pays it")
npay = int((t["lift: second order, shared payees"] > t["lift: second order, shared payers"]).sum())
save(fig, "payees_payers", "Shared payees against shared payers",
     f"{LAST}. Overall lift: shared payees {f1(get('lift: second order, shared payees'))}, shared payers "
     f"{f1(get('lift: second order, shared payers'))}; payees are higher in {npay} of {len(t)} sectors.")

# ── figure 7: structure against the Model 1 embedding, by sector ──
if EMB and f"lift: {EMB}" in s:
    t = s.dropna(subset=["lift: second order, either", f"lift: {EMB}"]).sort_values("lift: second order, either")
    fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(t) + 1.3))
    yy = np.arange(len(t))
    ax.hlines(yy, t[f"lift: {EMB}"], t["lift: second order, either"], color="#c2c2c2", lw=2, zorder=1)
    ax.scatter(t["lift: first order"], yy, color=C1, s=34, edgecolor="white", linewidth=1.5, zorder=3, label="first order")
    ax.scatter(t["lift: second order, either"], yy, color=C2, s=40, edgecolor="white", linewidth=1.5, zorder=3, label="second order")
    ax.scatter(t[f"lift: {EMB}"], yy, color=CE, marker="D", s=30, edgecolor="white", linewidth=1.2, zorder=3, label="Model 1 embedding")
    ax.set_yticks(yy); ax.set_yticklabels(t.name, color=INK); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xscale("log"); v_ = pd.concat([t["lift: first order"], t["lift: second order, either"], t[f"lift: {EMB}"]])
    logaxis(ax.xaxis, v_.min() * 0.8, v_.max() * 1.2); ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("lift over chance (log scale)"); ax.axvline(1, color=AXIS, lw=0.8, ls="--")
    ax.legend(loc="lower right", fontsize=8); ax.set_title("The embedding finds far less of this than the structure")
    save(fig, "embedding", "Structure against the Model 1 embedding",
         f"{LAST}. Overall lift: embedding {f1(get(f'lift: {EMB}'))} (reach {pc(get(f'has: {EMB}'))}) against "
         f"{f1(get('lift: second order, either'))} for second order. The embedding is trained on flows and drops, not on industry.")

# ── figure 8: stability, previous month against the last ──
if PREV:
    a = S[S.month == PREV].set_index("sector"); b = S[S.month == LAST].set_index("sector")
    keep = b.index[b.customers >= A.min_sector].intersection(a.index)
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    allv = []
    for c_, k_, lab in [(C1, "lift: first order", "first order"), (C2, "lift: second order, either", "second order")]:
        if k_ not in a or k_ not in b: continue
        xv, yv = a.loc[keep, k_].clip(lower=0.1), b.loc[keep, k_].clip(lower=0.1); allv += list(xv) + list(yv)
        ax.scatter(xv, yv, color=c_, s=34, edgecolor="white", linewidth=1.5, label=lab, zorder=3)
    lo, hi = min(allv) * 0.8, max(allv) * 1.25
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    logaxis(ax.xaxis, lo, hi); logaxis(ax.yaxis, lo, hi)
    ax.set_xlabel(f"lift, {PREV}"); ax.set_ylabel(f"lift, {LAST}"); ax.legend(loc="upper left", fontsize=8); ax.set_title("A year apart")
    r1 = np.corrcoef(np.log(a.loc[keep, "lift: second order, either"].clip(lower=0.1)), np.log(b.loc[keep, "lift: second order, either"].clip(lower=0.1)))[0, 1]
    save(fig, "stability", "Stability a year apart",
         f"Sector lifts in {PREV} against {LAST}; correlation of second-order log lift {r1:.2f}. Overall second-order lift "
         f"{f1(O[O.month == PREV].iloc[0]['lift: second order, either'])} → {f1(get('lift: second order, either'))}.")

# ── tables ──
tab = s.sort_values("customers", ascending=False)
T2 = pd.DataFrame({"Sector": tab.name, "Customers": tab.customers.map(lambda v: f"{int(v):,}"), "Share": tab.base.map(pc),
                   "Has 1st": tab["has: first order"].map(pc), "Has 2nd": tab["has: second order, either"].map(pc),
                   "Lift 1st": tab["lift: first order"].map(f1), "Lift 2nd": tab["lift: second order, either"].map(f1),
                   "Lift 3rd": tab.get("lift: third order, any", pd.Series(np.nan, index=tab.index)).map(f1),
                   "Payees": tab["lift: second order, shared payees"].map(f1), "Payers": tab["lift: second order, shared payers"].map(f1),
                   "Closer": tab.closer})
t3 = S3[(S3.month == LAST) & (S3.customers >= A.min_sub)].dropna(subset=["both: first lift", "both: second lift"]).copy()
t3["ratio"] = (t3["both: second lift"].astype(float) / t3["both: first lift"].astype(float).replace(0, np.nan)).astype(float)
t3 = pd.concat([t3.nlargest(8, "ratio"), t3.nsmallest(6, "ratio")]).drop_duplicates("sector").sort_values("ratio", ascending=False)
T3 = pd.DataFrame({"NAICS": t3.sector.map(lambda c: f"{c} {SUB.get(str(c), '')}".strip()), "Customers": t3.customers.map(lambda v: f"{int(v):,}"),
                   "Lift 1st (both)": t3["both: first lift"].map(f1), "Lift 2nd (both)": t3["both: second lift"].map(f1),
                   "2nd ÷ 1st": t3.ratio.map(lambda v: f"{v:.1f}×"), "Closer": t3.closer})
dd = d.pivot_table(index="digits", columns="order", values="same").reindex(columns=["first", "second", "third"])
TD = dd.map(pc) if hasattr(dd, "map") else dd.applymap(pc)
TD.index = [f"{i} digits" for i in TD.index]; TD.columns = ["First order", "Second order", "Third order"]

# ── text ──
win = w6[w6.index.isin(s[s.closer == "second order"].sector.str.split(" ").str[0])]
rr = (win["second"] / win["first"].replace(0, np.nan)).dropna()
gap_txt = (f"in the sectors where second order is closer, the exact-code share is {rr.min():.1f} to {rr.max():.1f} times that of direct partners"
           if len(rr) else "")
fin3 = (XF[(XF.month == LAST) & (XF.kind == "third order, any") & (XF.to_code == "52") & (XF.from_code != "52")].share.mean()
        if XF is not None else np.nan)
fin3_txt = f"; on average {fin3:.0%} of a sector's third-order neighbours are in finance and insurance" if pd.notna(fin3) else ""
more = get('lift: second order, either') >= get('lift: first order') * 0.97
summ = [
    f"<b>Second order reaches more customers.</b> {pc(get('has: second order, either'))} of active customers share a common node with another "
    f"customer; only {pc(get('has: first order'))} have a direct PNC partner.",
    (f"<b>It is as like-for-like or more.</b>" if more else "<b>It is somewhat less like-for-like.</b>") + f" Lift over chance {f1(get('lift: second order, either'))} against {f1(get('lift: first order'))}; "
    f"with the {K_EQ} strongest neighbours each, {f1(get('all3: second lift (k_eq)'))} against {f1(get('all3: first lift (k_eq)'))}.",
    f"<b>It depends on the sector.</b> Second order is closer in {nsec} sectors ("
    f"{', '.join(s[s.closer == 'second order'].sort_values('customers', ascending=False).name.head(5))}), first order in {nfir} "
    f"({', '.join(s[s.closer == 'first order'].sort_values('customers', ascending=False).name.head(5))}).",
    f"<b>It holds to the exact industry code.</b> {q6.get('second', np.nan):.0%} of second-order neighbours share the customer's six-digit "
    f"NAICS code ({q6.get('first', np.nan):.0%} for direct partners)" + (f"; {gap_txt}." if gap_txt else "."),
    f"<b>Two steps carry the signal.</b> Third order drops the lift by {drop:.0%}{fin3_txt}; it reaches "
    f"{pc(get('new: share reached at 3rd'))} of the {int(get('new: customers without 1st or 2nd', 0)):,} customers with no closer neighbour.",
    f"<b>What a customer pays matters more than who pays it.</b> Shared payees {f1(get('lift: second order, shared payees'))}, shared payers "
    f"{f1(get('lift: second order, shared payers'))}.",
]
if HAS_OUT:
    summ.append(f"<b>PNC power ids outside the population add reach.</b> Through them alone, {pc(get('has: second order, via PNC outside population'))} "
                f"of customers have a neighbour (lift {f1(get('lift: second order, via PNC outside population'))}); reach of the population's own "
                f"nodes {pc(get('has: second order, population only'))} → all nodes {pc(get('has: second order, either'))}.")
if EMB:
    summ.append(f"<b>The current embeddings capture little of it.</b> Model 1's nearest neighbours reach a lift of {f1(get(f'lift: {EMB}'))}.")

implications = [
    "<b>Model 2:</b> add customers sharing a common node as a relation of its own, next to direct links, with shared payees and shared payers "
    "as separate channels, so attention can choose per customer which to use (item 35). Keep two layers; a third adds mostly finance hubs.",
    "<b>Training objective:</b> the gap between the structure and the embedding is the case for a contrastive term that pulls together "
    "customers sharing specialist counterparties (item 37).",
    "<b>Peer lists without a model:</b> the strongest common-node neighbours are a ready list of industry peers for most customers, for "
    "benchmarking and prospecting (permissible-use review first).",
    "<b>Paper:</b> payment networks are neither homophilous nor heterophilous as a whole; which kind of link joins like to like depends on the "
    "sector, holds to the exact industry code and fades after two steps. A benchmark of LINE and node2vec settings by sector (item 36) would test it.",
]
method = [
    f"<b>Customers:</b> the GNN export's population (C&IB organisations with a deposit account, model 6's population), active in the month and "
    f"with a known NAICS code (placeholders removed). Months {', '.join(months)}.",
    "<b>First order:</b> customers it pays or is paid by directly (PNC-to-PNC edges, both directions; edge = at least $120,000 over 12 months).",
    "<b>Second order:</b> customers sharing a common node Z, which is a counterparty outside PNC, another PNC customer"
    + (", or a PNC power id outside the population" if HAS_OUT else "") + f". Each common node counts 1 / log(its number of customers) "
    f"(Adamic–Adar); nodes with more than {RUN.get('hub_max', 200)} customers are left out; direct partners are left out; the "
    f"{RUN.get('k', 20)} strongest per customer are kept.",
    "<b>Third order:</b> two steps over direct and common-node links as a random walk (direct then shared, shared then direct, shared then "
    "shared), anything closer left out.",
    "<b>Lift:</b> the share of a customer's neighbours in its own sector divided by that sector's share of customers, averaged over customers "
    f"(1 = chance). <b>Equal count:</b> the {K_EQ} strongest neighbours at each order, on customers that have all three. <b>Closer:</b> "
    "among customers with both kinds, the order whose lift is more than 10% higher.",
]
caveats = [
    "Lift grows as a sector gets smaller (chance is lower), so compare orders within a sector, not lifts across sectors; across NAICS depths, "
    "use the share.",
    "NAICS codes are the bank's, as recorded; a wrong or generic code counts as unlike.",
    "Only edges of at least $120,000 over 12 months; smaller relationships are not seen.",
    f"{int(get('new: customers without 1st or 2nd', 0)):,} active customers ({get('new: customers without 1st or 2nd', 0) / max(get('customers', 1), 1):.0%}) "
    "have no first- or second-order neighbour; this structure says nothing about them.",
]

# ── HTML ──
def ul(items): return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"
def fig_html(k, n):
    f = FIGS.get(k)
    if not f: return ""
    return (f"<figure><figcaption class='ft'>Figure {n} · {html.escape(f['title'])}</figcaption>"
            f"<img src='data:image/png;base64,{f['b64']}' alt='{html.escape(f['title'])}'>"
            f"<figcaption>{html.escape(f['caption'])}</figcaption></figure>")
def tbl(df, idx=False): return df.to_html(index=idx, border=0, classes="t", escape=True)

order = ["reach_lift", "sector_scatter", "mixing", "depth", "depth_sector", "by_order", "payees_payers", "embedding", "stability"]
num = {k: i + 1 for i, k in enumerate([k for k in order if k in FIGS])}
css = """body{font-family:-apple-system,Segoe UI,Arial,sans-serif;color:#191919;max-width:1040px;margin:32px auto;padding:0 20px;line-height:1.5}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 8px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}
.sub{color:#666;font-size:13px}li{margin:4px 0}figure{margin:18px 0 26px}figure img{max-width:100%;border:1px solid #f0f0f0}
figcaption{color:#666;font-size:12.5px;margin-top:4px}figcaption.ft{color:#191919;font-weight:600;font-size:13.5px;margin:0 0 6px}
table.t{border-collapse:collapse;font-size:12px;margin:8px 0 16px}table.t th{text-align:left;border-bottom:1px solid #c2c2c2;padding:4px 8px;color:#666;font-weight:600}
table.t td{border-bottom:1px solid #f0f0f0;padding:4px 8px}.note{background:#f9f9f9;border-left:3px solid #c2c2c2;padding:8px 12px;font-size:12.5px;color:#444}"""
doc = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>PKG · Similar customers: one step away or two?</title><style>{css}</style></head><body>
<h1>Similar customers: one step away or two?</h1>
<div class='sub'>PKG embedding track · item 34 · data {', '.join(months)} · generated {datetime.date.today().isoformat()} · Internal: sector-level counts only, no customer identifiers</div>
<h2>Summary</h2>{ul(summ)}
<h2>1 · Reach and likeness</h2>{fig_html('reach_lift', num.get('reach_lift'))}
<h2>2 · It depends on the sector</h2>{fig_html('sector_scatter', num.get('sector_scatter'))}{fig_html('mixing', num.get('mixing'))}
<h3>Two-digit sectors, {LAST}</h3>{tbl(T2)}
<h3>Three-digit subsectors where the gap is largest (customers with both kinds; at least {A.min_sub:,} customers)</h3>{tbl(T3)}
<h2>3 · How fine the likeness goes</h2>{fig_html('depth', num.get('depth'))}{tbl(TD, idx=True)}{fig_html('depth_sector', num.get('depth_sector'))}
<h2>4 · How far it reaches</h2>{fig_html('by_order', num.get('by_order'))}
<h2>5 · Which common nodes matter</h2>{fig_html('payees_payers', num.get('payees_payers'))}
<h2>6 · What the embeddings learn</h2>{fig_html('embedding', num.get('embedding'))}
<h2>7 · Stability</h2>{fig_html('stability', num.get('stability'))}
<h2>What it means</h2>{ul(implications)}
<h2>Method</h2>{ul(method)}
<h2>Caveats</h2>{ul(caveats)}
<p class='note'>Code: gnn_similarity.py (measures), gnn_similarity_report.py (this report){', pkg_gnn_common_nodes.ipynb (PNC power ids outside the population)' if HAS_OUT else ''}.
Figures are also saved as PNG files next to this report: {', '.join(FIGS[k]['file'] for k in order if k in FIGS)}.</p>
</body></html>"""
(OUT / "similarity_report.html").write_text(doc, encoding="utf-8")
print(f"report: {(OUT / 'similarity_report.html').resolve()} · {len(FIGS)} figures")
