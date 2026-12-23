"""All figures are drawn as vectors (PDF for LaTeX, SVG for editing; text stays text)."""
from __future__ import annotations
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from . import claims as C, concept, dsl, graph as G, missing as M

# Palette checked for colour-vision deficiency and for contrast on white. Every figure is drawn close to its printed width, so text prints at 7 pt or more.
BLUE, ORANGE, AQUA, INK, MUTE, GRID = "#1F6FB5", "#D9622B", "#0E9F86", "#1c2530", "#66717d", "#e6eaee"
LBLUE, LORANGE, LGREY, TRACK = "#a9cbe8", "#f3c3ab", "#c3cbd3", "#edf1f5"
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("forge", ["#f4f8fc", "#cfe2f2", "#8dbade", "#3f86c2", "#1b5a96", "#123f6d"])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.2, "ytick.labelsize": 7.5, "legend.fontsize": 7.2,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa5b0", "axes.labelcolor": INK, "text.color": INK, "xtick.color": "#9aa5b0", "ytick.color": "#9aa5b0", "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": .7,
                     "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": False, "legend.frameon": False, "legend.handletextpad": .35, "legend.columnspacing": 1.3, "savefig.bbox": "tight", "savefig.pad_inches": .02, "svg.hashsalt": "forge"})
SHORT = {"OMS": "Open metal sites", "metals": "Metal identity", "PLD": "Pore limiting\ndiameter", "ASA": "Surface area", "VF": "Void fraction"}


def save(o, fig, name):
    for e in ("pdf", "svg"): fig.savefig(o.d / "figures" / f"{name}.{e}", metadata={"CreationDate": None} if e == "pdf" else {"Date": None})
    plt.close(fig)


def letter(ax, s, title="", dx=0.):
    """Bold panel letter and title, left aligned; dx moves both by points."""
    a = ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, 8), textcoords="offset points", weight="bold", size=10, va="baseline", annotation_clip=False)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(dx + 11, 8), textcoords="offset points", size=8.2, va="baseline", annotation_clip=False); return a


def clean(ax, grid="x", left=False):
    """Recessive grid, no ticks; the value axis keeps its line."""
    getattr(ax, f"{grid}axis").grid(True, color=GRID, lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0)
    if not left: ax.spines["left"].set_visible(False)


def dot(ax, x, y, fc, ec="white", s=38, mk="o", z=4, **k): return ax.scatter(x, y, s=s, marker=mk, facecolor=fc, edgecolor=ec, lw=1.1 if ec != "white" else .8, zorder=z, **k)


def missing(o, d):
    c = o.x.c["missing"]; rate = .3 if .3 in c["rates"] else c["rates"][0]; m = d[(d.mechanism == "MCAR") & (d.rate == rate)]; Fs = [f for f in SHORT if f in set(m.field)]; a = .1
    S = [("tabular+provenance-permuted", "+ permuted codes (null)", "white", MUTE), ("tabular", "tabular model only", MUTE, "white"), ("tabular+similarity", "+ similarity graph", ORANGE, "white"), ("tabular+provenance", "+ provenance graph", BLUE, "white")]
    fig, A = plt.subplots(1, 3, figsize=(5.7, 2.75), gridspec_kw={"width_ratios": [1.05, 1.05, 1.1], "wspace": .16}); y = np.arange(len(Fs))[::-1]
    for ax, col, lab, k in ((A[0], "auroc", "AUROC, hidden entries", 1), (A[1], f"power@{a}", "Hidden matches found (%)", 100)):
        V = np.array([[k * m[(m.field == f) & (m.method == s)][col].mean() for f in Fs] for s, *_ in S])
        for r in y[::2]: ax.axhspan(r - .5, r + .5, color="#f6f8fa", zorder=0, lw=0)
        for i, (s, l, fc, ec) in enumerate(S): yy = y + .27 - .18 * i; dot(ax, V[i], yy, fc, ec, 34 if i == 3 else 24, z=5 if i == 3 else 4, label=l); ax.hlines(yy, V[1], V[i], color=fc if fc != "white" else LGREY, lw=1.6, alpha=.55, zorder=3)
        ax.set_yticks(y, [SHORT[f] for f in Fs] if ax is A[0] else []); ax.set_xlabel(lab); ax.set_ylim(-.5, len(Fs) - .5); clean(ax)
    A[0].set_xlim(.68, 1.02); A[0].set_xticks([.7, .8, .9, 1.]); A[1].set_xlim(-3, 103); letter(A[0], "a", "Prediction"); letter(A[1], "b", f"Recovery, {100*a:.0f}% FDR")
    q = d[d.method == "tabular+provenance"]; T = c["alphas"]; ax = A[2]; p = ax.get_position(); ax.set_position([p.x0 + .085, p.y0, p.width - .055, p.height])
    ax.fill_between([0, .33], [0, .33], .33, color="#f6f8fa", lw=0, zorder=0); ax.plot([0, .25], [0, .25], color=MUTE, lw=.9, ls=(0, (4, 3)), zorder=1); ax.text(.012, .165, "above target", size=6.8, color=MUTE)
    for me, col, l in (("MNAR", ORANGE, "by value (stress)"), ("MCAR", BLUE, "at random")):
        g = q[q.mechanism == me]; per = np.array([[g[g.field == f][f"fdp@{t}"].mean() for t in T] for f in Fs])
        for r in per: ax.plot(T, r, color=col, lw=.8, alpha=.4, zorder=2)
        ax.plot(T, per.mean(0), color=col, lw=2.2, zorder=4); dot(ax, T, per.mean(0), col, s=36, z=5, label=l)
    ax.set_xlabel("Target FDR"); ax.set_ylabel("Realised FDP", labelpad=2); ax.set_xlim(0, .23); ax.set_ylim(0, .33); ax.set_xticks([0, .1, .2]); ax.set_yticks([0, .1, .2, .3]); clean(ax, "y", True); letter(ax, "c", "Error control")
    h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(-.02, 1.02), title="Entries hidden", title_fontsize=7.2, alignment="left", borderaxespad=.2, labelspacing=.3)
    h, l = A[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="upper center", ncol=4, bbox_to_anchor=(.46, -.045), handletextpad=.1, columnspacing=1.); save(o, fig, "fig2_missing")


def case(o):
    """20% level; the seed is fixed in advance, not chosen by outcome. Real records: Zn + large pore + open metal sites, with 30% of the open-metal-site cells hidden."""
    df = o.x.df; f = "OMS"; atom = {"field": "OMS", "op": "==", "value": True}; ctx = [{"field": "metals", "op": "contains", "value": ["Zn"]}, {"field": "pore_class", "op": "in", "value": ["large"]}]
    rng = np.random.default_rng(10); n = len(df); hid = M.hide(df, f, .3, "MCAR", rng); half = rng.random(n) < .5; y = df["OMS"].to_numpy(bool); tr, cal = ~hid & half, ~hid & ~half; P = G.provenance(df)
    sc = M.scorers(G.descriptor_matrix(df, (f,)), {"provenance": P}, y, tr, 10, [("provenance",)]); mu = sc["tabular+provenance"]; base = dsl.execute({"and": ctx}, df)[0]; U = np.flatnonzero(base & hid); Cc = base & cal
    p = M.conformal_pvalues(mu[Cc], y[Cc], mu[U]); s = M.bh(p, .2); k = {"certain": int((base & ~hid & y).sum()), "unknown": len(U), "selected": int(s.sum()), "correct": int(y[U][s].sum()), "true_hidden": int(y[U].sum()), "context": int(base.sum()), "at_ten": int(M.bh(p, .1).sum())}
    lab = ~hid; cand = [i for i, z in zip(U, s) if (z or not s.any()) and 3 <= (P[i].indices[lab[P[i].indices]]).size <= 9]; cand.sort(key=lambda i: -mu[i]); k["example"] = None
    k["rows"] = [{"id": C._short(df["id"][i]), "PLD": float(df.PLD[i]), "ASA": float(df.ASA[i]), "VF": float(df.VF[i]), "mu": float(mu[i]), "p": float(q), "truth": bool(y[i]), "yes": int(y[[j for j in P[i].indices if lab[j]]].sum()), "no": int((~y[[j for j in P[i].indices if lab[j]]]).sum())} for i, q, z in sorted(zip(U, p, s), key=lambda t: -mu[t[0]]) if z][:10]
    fig = plt.figure(figsize=(6.3, 5.85)); O_ = fig.add_gridspec(2, 1, height_ratios=[3.5, 1.7], hspace=.36); G_ = O_[0].subgridspec(2, 2, width_ratios=[1, 1.22], height_ratios=[1, .13], wspace=.06, hspace=.08); A = [fig.add_subplot(G_[0, 0]), fig.add_subplot(G_[:, 1])]; R_ = fig.add_subplot(G_[1, 0]); ax = A[0]; o_ = np.argsort(-mu[U]); r = np.arange(len(U)); yy, ss = y[U][o_], s[o_]
    if s.any():
        for a_ in (ax, R_): a_.axvspan(-1.5, s.sum() - .5, color="#e8f1f9", zorder=0, lw=0)
        ax.axvline(s.sum() - .5, color=INK, lw=.9, ls=(0, (3, 2)), zorder=2); ax.text(5, .1, f"{s.sum()} admitted,\n{k['correct']} correct", size=8, weight="bold", color=BLUE, linespacing=1.25); ax.text(s.sum() + 5, .93, "left\nundecided", size=7.2, color=MUTE, linespacing=1.2, va="center")
    ax.plot(r, mu[U][o_], color=LGREY, lw=1, zorder=2)
    for mask, fc, ec, l in ((yy, BLUE, BLUE, "open metal sites"), (~yy, "white", ORANGE, "none")): ax.scatter(r[mask], mu[U][o_][mask], s=13, facecolor=fc, edgecolor=ec, lw=.9, label=l, zorder=3 + (ec == ORANGE)); R_.vlines(r[mask], 0, 1, color=ec, lw=1.05)
    ax.set_xlim(-1.5, len(U) + .5); R_.set_xlim(-1.5, len(U) + .5); ax.set_ylim(0, 1.03); ax.set_xticks([]); ax.set_ylabel("Estimated probability"); clean(ax, "y"); ax.spines["bottom"].set_visible(False); ax.legend(loc="lower left", bbox_to_anchor=(-.02, .26), title="Hidden truth", title_fontsize=7.2, alignment="left", handletextpad=.1, labelspacing=.3); letter(ax, "a", "Completing the answer set")
    R_.set_yticks([]); R_.set_ylim(0, 1); R_.spines[["left", "bottom"]].set_visible(False); R_.tick_params(length=0); R_.set_xticks([0, 50, 100, 150, 200]); R_.set_xlabel("Records with a hidden entry, ranked")
    ax = A[1]; ax.axis("off")
    if cand:
        i = cand[0]; k["example"] = C._short(df["id"][i]); k["tab_score"] = round(float(sc["tabular"][i]), 2); k["prov_score"] = round(float(mu[i]), 2); concept.ego(ax, df, i, [(j, float(P[i, j]), bool(y[j])) for j in P[i].indices if lab[j]], k["tab_score"], k["prov_score"], float(mu[U][s].min()) if s.any() else None)
    letter(ax, "b", "Provenance evidence for one " + ("added record" if s.any() else "record")); sel = np.zeros(n, bool); sel[U[s]] = True; i = cand[0] if cand else U[0]
    o.case = {"n": k, "rows": k["rows"], "example": k["example"], "i": i, "p": float(p[list(U).index(i)]), "mu": float(mu[i]), "base": base, "hid": hid, "sel": sel, "y": y, "zn": dsl.atom_truth(ctx[0], df), "nb": [(j, bool(y[j]), float(P[i, j])) for j in P[i].indices if lab[j]]}
    (o.d / "case.json").write_text(json.dumps(k)); o.mac.update({f"Case{a.replace('_', '').title()}": v for a, v in k.items() if v is not None}); b_ = fig.add_subplot(O_[1].subgridspec(1, 2, width_ratios=[3, 1])[0]); concept.domain(b_, o); letter(b_, "c", "Applicability domain"); save(o, fig, "fig3_case")


def parse(o, d):
    if d is None or not d.system.str.contains("consensus").any() or "paraphrase" not in set(d.surface): return
    from .run import tag
    from .benchmark import FAMILIES
    main = tag(o.x.c["llm"]["main"]); t = d[(d.split == "test") & (d.surface == "paraphrase")]; S = [s for s in ["released parser", "full rule parser"] + [f"{tag(m)} greedy" for m in o.x.c["llm"]["systems"]] + [f"{main} consensus", f"{main} FORGE"] if s in set(t.system)]
    H = np.array([[100 * t[(t.system == s) & (t.family == f)].exact.mean() for f in FAMILIES] for s in S]); fig, A = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"width_ratios": [2.75, 1], "wspace": .23})
    ax = A[0]; ax.pcolormesh(np.arange(H.shape[1] + 1) - .5, np.arange(H.shape[0] + 1) - .5, H, cmap=SEQ, vmin=0, vmax=100, rasterized=False); ax.invert_yaxis(); gap = [i for i in (2, 2 + len(o.x.c["llm"]["systems"])) if i < len(S)]
    ax.set_xticks(np.arange(1, len(FAMILIES)) - .5, minor=True); ax.set_yticks(np.arange(1, len(S)) - .5, minor=True); ax.grid(which="minor", color="white", lw=1.4); ax.tick_params(which="both", length=0); [ax.axhline(g - .5, color="white", lw=5) for g in gap]
    for i in range(H.shape[0]):
        for j in range(H.shape[1]): ax.text(j, i + .03, f"{H[i, j]:.0f}", ha="center", va="center", size=7, color="white" if H[i, j] > 52 else INK)
    ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=40, ha="right", rotation_mode="anchor"); ax.set_yticks(range(len(S)), [v.replace("-1124", "").replace("-Instruct", "").replace("-2-7B", " 2 7B") for v in S]); [v.set_visible(False) for v in ax.spines.values()]; ax.get_yticklabels()[-1].set_fontweight("bold"); letter(ax, "a", "Exact answers on paraphrased requests (%)")
    ax = A[1]
    for s, c, l, xy in ((f"{main} consensus", ORANGE, "consensus", (93, 19.6)), (f"{main} FORGE", BLUE, "FORGE", (72, 2.6))):
        g = t[t.system == s].sort_values("confidence", ascending=False); th = sorted(g.confidence.unique(), reverse=True); X = [100 * (g.confidence >= v).mean() for v in th]; Y = [100 * (1 - g[g.confidence >= v].exact.mean()) for v in th]; ax.plot(X, Y, color=c, lw=1.8, zorder=3); dot(ax, X, Y, c, s=26, z=4); ax.text(*xy, l, color=c, weight="bold", size=7.5, ha="right")
    ax.set_xlabel("Requests answered (%)"); ax.set_ylabel("Error among answered (%)", labelpad=2); ax.set_ylim(0, 24); ax.set_xlim(32, 104); ax.set_xticks([40, 60, 80, 100]); ax.set_yticks([0, 5, 10, 15, 20]); clean(ax, "y", True); letter(ax, "b", "Abstention"); save(o, fig, "fig4_parsing")


def claims(o, d, a):
    if a is None or not isinstance(d, pd.DataFrame): return
    from .run import tag
    main = tag(o.x.c["llm"]["main"]); h = d[d.surface == "paraphrase"]; S = [("keyword blocklist (released)", "Keyword blocklist"), ("executed check", "Executed check"), (f"{main} judge", "LLM judge"), (f"{main} FORGE", "Combined, as run"), (f"{main} veto", "Execution veto + judge")]; S = [s for s in S if s[0] in set(h.system)]
    K = [("external", "Unsupported\nclaim missed"), ("corrupted", "Wrong value\nmissed"), ("fact", "True statement\nblocked"), ("scope", "Honest disclaimer\nblocked")]; fig, A = plt.subplots(1, 2, figsize=(5.7, 2.6), gridspec_kw={"width_ratios": [1.3, 1], "wspace": .46}); ax = A[0]
    ok = {"external": "supported", "corrupted": "supported"}; y = np.arange(len(K))[::-1]; sty = {"Keyword blocklist": (LGREY, MUTE), "Executed check": (ORANGE, "white"), "LLM judge": (AQUA, "white"), "Combined, as run": ("white", BLUE), "Execution veto + judge": (BLUE, "white")}
    for r in y[::2]: ax.axhspan(r - .5, r + .5, color="#f6f8fa", zorder=0, lw=0)
    for i, (s, l) in enumerate(S):
        g = h[h.system == s]; v = np.array([100 * ((g[g.kind == k].pred == "supported") if k in ok else (g[g.kind == k].pred != "supported")).mean() for k, _ in K]); yy = y + .34 - .17 * i; fc, ec = sty[l]; ax.hlines(yy, 0, v, color=fc if fc != "white" else LBLUE, lw=1.6, alpha=.6, zorder=2); dot(ax, v, yy, fc, ec, 32, label=l)
    ax.set_yticks(y, [l for _, l in K]); ax.set_xlim(-3, 104); ax.set_ylim(-.5, len(K) - .5); ax.set_xlabel("Error rate (%)"); clean(ax); ax.legend(loc="upper center", bbox_to_anchor=(.22, -.2), ncol=2, columnspacing=.8, handletextpad=.1, labelspacing=.35); letter(ax, "a", "Checker errors")
    ax = A[1]; f = o.x.out / "confirm" / "summary.json"
    if not f.exists(): ax.axis("off"); save(o, fig, "fig5_claims"); return
    s = json.loads(f.read_text()); ms = [tag(m) for m in o.x.c["llm"]["systems"]][::-1]; ms = [m for m in ms if f"{m}|raw" in s]
    for i, m in enumerate(ms):
        if i % 2: ax.axhspan(i - .5, i + .5, color="#f6f8fa", zorder=0, lw=0)
        for k, c, lc, dy, l in (("same", BLUE, LBLUE, .19, "checker's definition"), ("new", ORANGE, LORANGE, -.19, "stricter instruction")):
            r, v = s[f"{m}|raw"][k][0], s[f"{m}|veto"][k][0]; ax.plot([v, r], [i + dy] * 2, color=lc, lw=3.2, solid_capstyle="round", zorder=1); dot(ax, r, i + dy, "white", c, 26, z=3, label=f"before, {l}" if i == 0 else None); dot(ax, v, i + dy, c, "white", 38, "D", z=4, label=f"after, {l}" if i == 0 else None)
    ax.set_yticks(range(len(ms)), [m.replace("-1124", "").replace("-Instruct", "").replace("-2-7B", " 2 7B") for m in ms]); ax.set_ylim(-.5, len(ms) - .5); clean(ax); ax.set_xlim(-3, 104); ax.set_xlabel("Faulty rationales (%)"); ax.legend(loc="upper center", bbox_to_anchor=(.38, -.2), ncol=1, handletextpad=.1, labelspacing=.35); letter(ax, "b", "Complete rationales"); ax = fig.add_axes([-.045, -.985, .95, .59]); concept.bundle(ax, o, .95 * 5.7 * 72, .59 * 2.6 * 72); letter(ax, "c", "Evidence bundle and executed check"); save(o, fig, "fig5_claims")


def make(x, o, miss, p, c):
    case(o); concept.draw(o, save)
    if miss is not None: missing(o, miss)
    parse(o, p)
    if c: claims(o, *c)
