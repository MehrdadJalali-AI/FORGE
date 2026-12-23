"""Descriptive tables and figures of the paper and its Supplementary Information: corpus, graphs, examples, case study, runtime."""
from __future__ import annotations
import json, re
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from . import claims as C, dsl, figures as F, graph as G, parsing as P
from .data import node_text, pore_class
from .benchmark import FAMILIES

EXAMPLES = ["Find copper-based MOFs with large pores and open metal sites suitable for CO2 capture screening.",
            "List frameworks based on zinc without open metal sites and with a void fraction above 0.6.",
            "Show me MOFs containing cobalt or nickel with medium pores.",
            "I need structures with zirconium nodes and with a pore limiting diameter of at least 0.8 nm.",
            "List frameworks containing cadmium and with large pores, ranked by void fraction, highest first.",
            "Find MOFs based on copper with open metal sites and with a CO2 uptake above 4 mmol/g.",
            "Find frameworks containing silver with small pores and with a pore limiting diameter of at least 9 angstrom."]
OP = {">=": r"$\ge$", "<=": r"$\le$", ">": "$>$", "<": "$<$"}
num = lambda v: f"{v:,}".replace(",", "{,}")


def tx(s):
    s = re.sub(r"([%&#_])", r"\\\1", s)
    for a, b in (("Å", r"\AA{}"), ("å", r"\aa{}"), ("CO2", "CO$_2$"), ("N2", "N$_2$"), ("cm3", "cm$^3$"), ("m2/g", "m$^2$/g")): s = s.replace(a, b)
    return s


def show(n):
    """Readable form of a program for tables."""
    if n is None: return "(all)"
    if "and" in n: return " $\\wedge$ ".join(f"({show(c)})" if "or" in c else show(c) for c in n["and"])
    if "or" in n: return " $\\vee$ ".join(f"({show(c)})" if "and" in c else show(c) for c in n["or"])
    if "not" in n: return f"$\\neg$({show(n['not'])})"
    f, op, v = n["field"], n["op"], n["value"]
    if f == "metals": return {"contains_any": " or ", "only": "+"}.get(op, "+").join(v) + (" only" if op == "only" else "")
    if f == "OMS": return "OMS" if v else "no OMS"
    if f == "pore_class": return " or ".join(v) + " pore"
    if op == "between": return f"{v[0]:g} $\\le$ {f} $\\le$ {v[1]:g}"
    if op.endswith("fraction"): return f"{f} in {'top' if op[0] == 't' else 'lowest'} {100*v:g}\\%"
    return f"{f} {OP[op]} {v:g}"


def dataset(o):
    df = o.x.df; pc = df.PLD.map(pore_class); q = lambda f, d: f"{df[f].median():,.{d}f} ({df[f].quantile(.05):,.{d}f}--{df[f].quantile(.95):,.{d}f})".replace(",", "{,}")
    rows = [["Structures (rows in source / rows kept)", f"{num(len(df))} / {num(len(df))}"], ["With a CSD reference code", num(int(df.refcode.notna().sum()))], ["Reference-code families", num(int(df.family.nunique()))],
            ["Distinct metals", len({m for t in df.metals for m in t})], ["More than one metal", f"{num(int((df.metals.map(len) > 1).sum()))} ({100*(df.metals.map(len) > 1).mean():.1f}\\%)"],
            ["Open metal sites recorded as present", f"{num(int(df.OMS.sum()))} ({100*df.OMS.mean():.1f}\\%)"]]
    rows += [[f"Pore class: {k}", f"{num(int((pc == k).sum()))} ({100*(pc == k).mean():.1f}\\%)"] for k in ("nonporous", "small", "medium", "large") if (pc == k).any()]
    rows += [[l, q(f, d)] for f, l, d in (("PLD", "Pore limiting diameter (\\AA)", 2), ("LCD", "Largest cavity diameter (\\AA)", 2), ("density", "Crystal density (g/cm$^3$)", 2), ("ASA", "Accessible surface area (m$^2$/g)", 0), ("VF", "Void fraction", 2))]
    o.tex("tab_dataset", ["Quantity", "Value"], rows, "lr"); o.mac.update(Nref=num(int(df.refcode.notna().sum())), Nmetals=len({m for t in df.metals for m in t}), LargePct=f"{100*(pc == 'large').mean():.1f}")
    fig = plt.figure(figsize=(5.7, 4.0)); gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1], hspace=.55); up = gs[0].subgridspec(1, 2, width_ratios=[1, 1.75], wspace=.3); lo = gs[1].subgridspec(1, 2, width_ratios=[1, 1.75], wspace=.3); A = [fig.add_subplot(g) for g in (up[0], up[1], lo[0], lo[1])]
    ct = pd.Series([m for t in df.metals for m in t]).value_counts().head(12); ax = A[0]; y = np.arange(len(ct))[::-1]; ax.barh(y, ct.values, color=[F.SEQ(.45 + .4 * v / ct.max()) for v in ct.values], height=.74); [ax.text(v + 45, b - .04, f"{v:,}", va="center", size=6.8, color=F.MUTE) for v, b in zip(ct.values, y)]
    ax.set_yticks(y, ct.index); ax.tick_params(length=0); ax.set_xticks([]); ax.spines[["left", "bottom"]].set_visible(False); ax.set_xlim(0, ct.max() * 1.2); ax.set_ylim(-.6, len(ct) - .4); ax.set_xlabel("Records containing the metal"); F.letter(ax, "a", "Most frequent metals", -14)
    K = ["small", "medium", "large"]; CL = dict(zip(K, ("#8dbade", "#3f86c2", "#174f86"))); ax = A[1]; ed = np.arange(2.4, 15.2, .25); n, _ = np.histogram(np.clip(df.PLD, 0, 15), ed); mid = ed[:-1] + .125; ax.bar(mid, n, width=.215, color=[CL[pore_class(v)] for v in mid]); top_ = n.max() * 1.1
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=CL[c]) for c in K], [f"{c}, {100*(pc == c).mean():.0f}% of records" for c in K], loc="upper right", handlelength=.9, handleheight=.9, labelspacing=.45, bbox_to_anchor=(1, .98))
    [ax.axvline(v, color="#9aa5b0", lw=.8, ls=(0, (3, 2)), zorder=0) for v in (2.4, 4.4, 5.9)]; ax.set_ylim(0, top_); ax.set_xlim(2.1, 15.3); ax.set_xticks([2.4, 4.4, 5.9, 8, 10, 12, 15], ["2.4", "4.4", "5.9", "8", "10", "12", "≥15"]); ax.set_xlabel("Pore limiting diameter (Å)"); ax.set_ylabel("Records"); F.clean(ax, "y"); F.letter(ax, "b", "Pore size")
    ax = A[2]; v = [100 * df.OMS[pc == k].mean() for k in K]; y = np.arange(3)[::-1]; ax.barh(y, 100, color=F.TRACK, height=.52); ax.barh(y, v, color=[CL[k] for k in K], height=.52); [ax.text(x - 3, b - .02, f"{x:.0f}%", ha="right", va="center", size=7.5, weight="bold", color="white" if i else F.INK) for i, (x, b) in enumerate(zip(v, y))]
    ax.set_yticks(y, K); ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xlabel("With open metal sites (%)"); ax.tick_params(length=0); ax.spines[["left", "bottom"]].set_visible(False); F.letter(ax, "c", "Open metal sites", -14)
    ax = A[3]; top = list(ct.index[:8]); v = np.array([100 * df.OMS[df.metals.map(lambda t: m in t)].mean() for m in top]); mean = 100 * df.OMS.mean(); x = np.arange(8); ax.axhline(mean, color=F.MUTE, lw=.9, ls=(0, (4, 3)), zorder=1); ax.text(7.5, mean + 1.6, f"all records {mean:.0f}%", ha="right", size=6.8, color=F.MUTE)
    for a, b in zip(x, v): c = F.BLUE if b > mean + 10 else "#7fa9cb"; ax.vlines(a, mean, b, color=c, lw=2.4, alpha=.65, zorder=2); F.dot(ax, a, b, c, s=62); ax.text(a, b + (4 if b > mean else -4), f"{b:.0f}", ha="center", va="bottom" if b > mean else "top", size=7.2)
    ax.set_xticks(x, top); ax.set_xlim(-.6, 7.6); ax.set_ylim(45, 103); ax.set_yticks([50, 75, 100]); ax.set_ylabel("With open\nmetal sites (%)"); F.clean(ax, "y"); F.letter(ax, "d", "Open metal sites by metal")
    F.save(o, fig, "fig_corpus")


def graphs(o):
    from scipy.sparse.csgraph import connected_components
    df = o.x.df; k = o.x.c["graph"]["k"]; Pv = G.provenance(df); pc = df.PLD.map(pore_class).to_numpy(); full = G.to_sparse(*G.knn(G.descriptor_matrix(df), k))
    L = [("provenance", Pv), ("nofamily", G.provenance(df, drop_family=True)), ("permuted", G.provenance(df, permute=99))]; T = [("OMS", "Open metal\nsites", df.OMS.to_numpy()), ("metals", "Metal set", np.array(["+".join(t) for t in df.metals], object)), ("PLD", "Pore class", pc)]
    def agree(A, y): B = A.tocoo(); m = B.row < B.col; return 100 * float((y[B.row[m]] == y[B.col[m]]).mean())
    ag = {n: [agree(A, y) for _, _, y in T] for n, A in L}; ag["similarity"] = [agree(G.to_sparse(*G.knn(G.descriptor_matrix(df, (f,)), k)), y) for f, _, y in T]
    for n, s in (("provenance", "Prov"), ("nofamily", "NoFam"), ("permuted", "Null"), ("similarity", "Sim")):
        for (f, _, _), v in zip(T, ag[n]): o.mac[f"Agree{s}{ {'OMS': 'OMS', 'metals': 'Metal', 'PLD': 'Pore'}[f]}"] = f"{v:.1f}"
    fig = plt.figure(figsize=(5.7, 3.75)); gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=.62); from . import concept; up = gs[0].subgridspec(1, 2, width_ratios=[1.35, 1], wspace=.3); A = [fig.add_subplot(up[0]), fig.add_subplot(up[1]), fig.add_subplot(gs[1])]
    b = [0, 1, 2, 4, 8, 16, 32, 100000]; lab = ["0", "1", "2–3", "4–7", "8–15", "16–31", "32+"]; x = np.arange(len(lab)); ax = A[0]; H = {n: 100 * np.histogram(np.diff(M.indptr), b)[0] / len(df) for n, M in (("s", full), ("p", Pv))}
    for n, c, w, off in (("p", F.BLUE, .4, -.21), ("s", F.ORANGE, .4, .21)):
        both = (H["s"] >= .5) & (H["p"] >= .5); xx = x + np.where(both, off, 0); ax.bar(xx, H[n], width=np.where(both, w, .62), color=c); [ax.text(p_, v + 1.6, f"{v:.0f}", ha="center", size=6.8, color=F.MUTE) for p_, v in zip(xx, H[n]) if v >= .5]
    ax.text(-.3, 55, "provenance\ngraph", color=F.BLUE, weight="bold", size=7.5, linespacing=1.2); ax.text(4.65, 60, "similarity\ngraph", color=F.ORANGE, weight="bold", size=7.5, linespacing=1.2); ax.set_xticks(x, lab); ax.tick_params(axis="x", labelsize=6.8); ax.set_ylim(0, 86); ax.set_yticks([0, 25, 50, 75]); ax.set_xlabel("Neighbours per record"); ax.set_ylabel("Records (%)"); F.clean(ax, "y"); F.letter(ax, "a", "Degree")
    s = np.sort(np.bincount(connected_components(Pv, directed=False)[1]))[::-1]; s = s[s > 1]; o.mac.update(ProvComp=num(len(s)), ProvCompMax=int(s[0])); ax = A[1]; sz, cn = np.unique(s, return_counts=True); ax.vlines(sz, .6, cn, color=F.LBLUE, lw=1.5, zorder=2); F.dot(ax, sz, cn, F.BLUE, s=26); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(.6, 4000); ax.set_xlim(1.7, 60)
    ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"]); ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"]); ax.minorticks_off(); ax.set_xlabel("Records in component"); ax.set_ylabel("Components"); F.clean(ax, "y"); ax.annotate(f"largest: {s[0]}", (s[0], 1), xytext=(s[0] * 1.25, 9), ha="right", size=7, color=F.MUTE, arrowprops=dict(arrowstyle="-", color=F.MUTE, lw=.7, shrinkB=4)); F.letter(ax, "b", "Provenance components")
    S = [("permuted", "permuted codes (null)", "white", F.MUTE), ("similarity", "similarity, field left out", F.ORANGE, "white"), ("nofamily", "provenance, no same-code edges", F.AQUA, "white"), ("provenance", "provenance", F.BLUE, "white")]; y = np.arange(3)[::-1]; ax = A[2]; Z = np.array([ag[n] for n, *_ in S])
    ax.hlines(y, 0, 100, color=F.TRACK, lw=8, zorder=1, capstyle="round"); ax.hlines(y, Z.min(0), Z.max(0), color="#c9d8e6", lw=8, zorder=2)
    for n, l, fc, ec in S: F.dot(ax, ag[n], y, fc, ec, s=70, label=l)
    for v, b in zip(ag["provenance"], y): ax.text(v, b + .27, f"{v:.0f}", ha="center", size=7.2, weight="bold", color=F.BLUE)
    for v, b in zip(ag["permuted"], y): ax.text(v, b + .27, f"{v:.0f}", ha="center", size=7.2, color=F.MUTE)
    ax.set_yticks(y, [t[1] for t in T]); ax.set_xlim(-2, 102); ax.set_ylim(-.5, 2.6); ax.tick_params(length=0); ax.spines[["left", "bottom"]].set_visible(False); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Linked pairs that agree (%)"); h_, l_ = ax.get_legend_handles_labels(); fig.legend(h_[::-1], l_[::-1], loc="upper center", bbox_to_anchor=(.49, .015), ncol=4, handletextpad=.1, columnspacing=.9, fontsize=7); F.letter(ax, "c", "Agreement along edges"); ax = fig.add_axes([-.02, -.59, .95, .45]); concept.network(ax, o, .95 * 5.7 * 72, .45 * 3.75 * 72); F.letter(ax, "d", "Large provenance components"); ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=.1); F.save(o, fig, "fig_graphs")


def contribution(o, d):
    m = d[(d.mechanism == "MCAR") & (d.rate == (.3 if .3 in set(d.rate) else d.rate.iloc[0]))]; w = m.pivot_table(index=["field", "qid"], columns="method", values="auroc"); fs = [f for f in F.SHORT if f in set(m.field)]
    ex = o.csv("external.csv"); X = [] if ex is None else [t for t in (("band gap", "mae", "Mean absolute error (eV)", "Band gap"), ("computation-ready", "auroc", "AUROC", "Computation-ready")) if ex.target.str.contains(t[0]).any()]
    fig, A = plt.subplots(1, 1 + len(X), figsize=(5.8, 2.7), gridspec_kw={"width_ratios": [1.95] + [.8] * len(X), "wspace": .62 if len(X) < 2 else .68}, squeeze=False); ax = A[0, 0]; rng = np.random.default_rng(0)
    for i, f in enumerate(fs[::-1]):
        if i % 2 == 0: ax.axhspan(i - .5, i + .5, color="#f6f8fa", zorder=0, lw=0)
        for k, c, off in (("tabular+similarity", F.ORANGE, -.21), ("tabular+provenance", F.BLUE, .21)):
            v = (w.loc[f, k] - w.loc[f, "tabular"]).to_numpy(); ax.scatter(v, i + off + rng.uniform(-.1, .1, len(v)), s=15, color=c, alpha=.6, edgecolor="white", lw=.4, zorder=3); ax.plot([v.mean()] * 2, [i + off - .18, i + off + .18], color=F.INK, lw=1.8, zorder=4, solid_capstyle="round")
            if k.endswith("provenance"): o.mac[f"{ {'metals': 'Metal'}.get(f, f)}Wins"] = f"{int((v > 0).sum())} of {len(v)}"
    ax.axvline(0, color=F.MUTE, lw=.9, zorder=2); ax.set_yticks(range(len(fs)), [F.SHORT[f] for f in fs[::-1]]); ax.set_ylim(-.5, len(fs) - .5); ax.set_xticks([0, .05, .1], ["0", "+0.05", "+0.10"]); F.clean(ax); ax.set_xlabel("Change in AUROC over the tabular model"); F.letter(ax, "a", "Contribution by query")
    h = [plt.Line2D([], [], color=c, marker="o", ls="", ms=5) for c in (F.BLUE, F.ORANGE)]; ax.legend(h, ["provenance graph", "similarity graph"], loc="lower right", bbox_to_anchor=(1.02, .02), handletextpad=.1, labelspacing=.3)
    S = [("tabular+provenance", "+ provenance", F.BLUE), ("tabular", "tabular only", F.MUTE), ("tabular+similarity", "+ similarity", F.ORANGE), ("tabular+provenance-permuted", "+ permuted", "#9aa5b0")][::-1]
    for n, (t, met, lab, ti) in enumerate(X):
        ax = A[0, n + 1]; e = ex[ex.target.str.contains(t) & (ex.subset == "with provenance neighbours")]; ax.axhspan(2.5, 3.5, color="#e8f1f9", zorder=0, lw=0)
        for i, (k, l, c) in enumerate(S): v = e[e.method == k][met].to_numpy(); ax.scatter(v, [i] * len(v), s=22, color=c, alpha=.6, edgecolor="white", lw=.4, zorder=3); ax.plot([v.mean()] * 2, [i - .26, i + .26], color=F.INK, lw=1.8, solid_capstyle="round", zorder=4)
        ax.set_yticks(range(4), [l for _, l, _ in S] if n == 0 else []); ax.set_ylim(-.5, 3.5); ax.margins(x=.12); F.clean(ax); ax.set_xticks([.5, .54] if n == 0 else [.78, .82]); ax.set_xlabel("Mean abs. error (eV)" if met == "mae" else lab); F.letter(ax, "bc"[n], ti)
    if len(X) == 2: p = A[0, 2].get_position(); A[0, 2].set_position([p.x0 - .06, p.y0, p.width + .02, p.height])
    F.save(o, fig, "fig_contribution")
    q = d[d.method == "tabular+provenance"]; rows = []
    for f in fs:
        for me in ("MCAR", "MNAR"):
            for ra, g in q[(q.field == f) & (q.mechanism == me)].groupby("rate"): rows.append([F.SHORT[f].replace("\n", " "), "at random" if me == "MCAR" else "by value", f"{ra:.1f}", *[f"{g[f'fdp@{a}'].mean():.3f}" for a in o.x.c["missing"]["alphas"]], *[f"{100*g[f'power@{a}'].mean():.1f}" for a in o.x.c["missing"]["alphas"]], f"{g.thr_fdp.mean():.3f}"])
    al = o.x.c["missing"]["alphas"]; o.tex("tab_fdr_field", ["Descriptor", "Hidden", "Rate", *[f"FDP@{a:g}" for a in al], *[f"Pow@{a:g}" for a in al], "$>0.5$"], rows, "lll" + "r" * (2 * len(al) + 1))
    p = o.d / "missing_paired.csv"
    if p.exists():
        N = {"tabular+provenance": "provenance", "tabular+similarity": "similarity", "tabular+provenance-nofamily": "provenance, no same-code edges", "tabular+provenance-permuted": "permuted codes (null)"}
        o.tex("tab_paired", ["Descriptor", "Added graph", "$\\Delta$AUROC [95\\% CI]", "$\\Delta$Power, points [95\\% CI]", "$p$ (Holm)"], [[F.SHORT[r.field].replace("\n", " "), N[r.method], f"${r.d_auroc:+.3f}$ [${r.lo:+.3f}$, ${r.hi:+.3f}$]", f"${100*r.d_power:+.1f}$ [${100*r.plo:+.1f}$, ${100*r.phi:+.1f}$]", f"{r.p_holm:.3f}"] for r in pd.read_csv(p).itertuples()], "lllll")


def examples(o):
    df = o.x.df; rows = []
    for q in EXAMPLES:
        p = P.rule_parse(q); L = P.legacy_parse(q); n0 = len(dsl.answer(L, df))
        if p["unsupported"]: r = "Refused: no column for " + p["unsupported"][0].replace("_", " ").replace("co2", "CO$_2$") + f". {num(len(dsl.answer(p, df)))} records match the rest."
        else:
            a = dsl.answer(p, df); r = f"{num(len(a))} records" + (f", first by {p['order_by']['field']}: {tx(C._short(df.id[a[0]]))}" if p["order_by"] else "") + "." if len(a) else "No record: the conditions contradict each other."
        rows.append([tx(q), show(p["where"]), r, num(n0)])
    o.tex("tab_examples", ["Request", "Program (filter)", "FORGE answer", "Earlier"], rows, "p{.33\\linewidth}p{.2\\linewidth}p{.24\\linewidth}r")
    c = P.rule_parse(EXAMPLES[0]); o.mac["CuCase"] = num(len(dsl.answer(c, df)))
    f = o.x.out / "queries_template.jsonl"
    if f.exists():
        Q = o.x.jsonl("queries_template.jsonl"); rows = []
        for fam in FAMILIES: g = [q for q in Q if q["family"] == fam]; e = min(g[:20], key=lambda q: len(q["query"])); rows.append([fam, tx(e["query"]), show(e["program"]["where"]), num(e["n_answers"]), num(int(np.median([q["n_answers"] for q in g])))])
        o.tex("tab_families", ["Family", "Example request", "Filter", "Matches", "Median"], rows, "lp{.38\\linewidth}p{.26\\linewidth}rr")
    r = df[df.refcode == "UYICIQ"]; r = next((r if len(r) else df.iloc[:1]).itertuples()); W = lambda n, s: (o.d / n).write_text(s, encoding="ascii", errors="replace")
    W("node_text.txt", re.sub(r"(?<=\.) (?=[A-Z])", "\n", node_text(r)) + "\n"); W("prompt_parser.txt", P.PROMPT.replace("{{", "{").replace("}}", "}").replace("{uns}", ", ".join(dsl.UNSUPPORTED))); W("prompt_judge.txt", C.JUDGE.replace("{{", "{").replace("}}", "}")); W("prompt_generate.txt", C.GEN); W("prompt_revise.txt", C.REV)
    o.tex("tab_asks", ["Question type", "Instruction given to the generator"], [[k, tx(v)] for k, v in C.ASKS.items()], "lp{.75\\linewidth}")
    o.tex("tab_claimtemplates", ["Type", "Sentence template (\\{n\\} is the material)"], [["disclaimer", tx(s).replace("{n}", "\\{n\\}")] for s in C._OK_SCOPE] + [[k, tx(s).replace("{n}", "\\{n\\}")] for k, L in C._UNSUP.items() for s in L], "lp{.75\\linewidth}")


def case_table(o):
    f = o.d / "case.json"
    if not f.exists(): return
    R = json.load(open(f)).get("rows") or []
    o.tex("tab_case", ["Rank", "MOF", "PLD (\\AA)", "ASA (m$^2$/g)", "VF", "Prob.", "$p$-value", "OMS yes / no", "Hidden"], [[i + 1, tx(r["id"]), f"{r['PLD']:.2f}", num(round(r["ASA"])), f"{r['VF']:.2f}", f"{r['mu']:.3f}", f"{r['p']:.3f}", f"{r['yes']} / {r['no']}", "yes" if r["truth"] else "\\textbf{no}"] for i, r in enumerate(R)], "rlrrrrrrl")


def runtime(o):
    rows = []; T = {"prepare": "Corpus, graphs and embeddings", "hnsw": "Approximate-index audit", "benchmark": "Request and sentence generation", "author": "Paraphrasing (LLM)", "missing": "Hidden-descriptor experiment", "external": "External properties", "parse-rules": "Rule parser",
                    "claims-rules": "Executed sentence check", "parse-llm": "Request parsing (LLM)", "claims-llm": "Sentence judging and rationales (LLM)", "audit": "Independent audit (LLM)", "retrieve": "Ranked retrieval"}
    for g in sorted([*o.x.out.glob("logs/*.log"), *o.x.out.glob("log_*.txt")]):
        m = re.findall(r"^\[([a-z-]+)\] (\d+) s", g.read_text(errors="ignore"), re.M)
        if m and m[-1][0] in T: rows.append((list(T).index(m[-1][0]), g.stem.replace("log_", ""), T[m[-1][0]], int(m[-1][1])))
    if not rows: return o.pend("tab_runtime", "runtime profile")
    o.tex("tab_runtime", ["Stage", "Run", "Wall time (s)"], [[b, esc_(a).replace("-1124", "").replace("-Instruct", ""), "$<$1" if s < 1 else num(s)] for _, a, b, s in sorted(rows)], "llr")


def esc_(s): return re.sub(r"([_%&#])", r"\\\1", s)


def build(o, miss):
    dataset(o); graphs(o); examples(o); case_table(o); runtime(o)
    if miss is not None: contribution(o, miss)
