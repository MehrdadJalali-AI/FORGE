"""Tables, macros and vector figures from the result files. Nothing in the paper is typed by hand.

Missing results become a visible 'pending' mark; results from the mock backend are never exported to manuscript/.
"""
from __future__ import annotations
import json, re, shutil
from pathlib import Path
import numpy as np, pandas as pd
from .stats import boot_ci, holm, sign_flip_p

ROOT = Path(__file__).resolve().parents[2]
PEND = r"\pending"
LAB = {"tabular": "Tabular model", "tabular+provenance": "Tabular + provenance graph", "tabular+similarity": "Tabular + similarity graph", "tabular+provenance+similarity": "Tabular + both graphs",
       "tabular+provenance-nofamily": "\\quad without same-refcode edges", "tabular+provenance-permuted": "\\quad permuted provenance (null)", "tabular+text:minilm": "Tabular + text graph (MiniLM)", "tabular+text:matscibert": "Tabular + text graph (MatSciBERT)", "tabular+text:bge": "Tabular + text graph (BGE)", "vote:provenance": "Provenance vote only", "vote:similarity": "Similarity vote only", "prior": "Base rate"}
FIELD = {"OMS": "Open metal sites", "metals": "Metal identity", "PLD": "Pore limiting diameter", "ASA": "Surface area", "VF": "Void fraction"}


class Out:
    def __init__(self, x):
        self.x, self.mac = x, {}; self.mock = any(str(m).startswith("mock") for m in x.c["llm"]["systems"]); self.d = x.out / "paper"; (self.d / "figures").mkdir(parents=True, exist_ok=True)
        self.B = x.c["bootstrap"]
    def csv(self, n): f = self.x.out / n; return pd.read_csv(f) if f.exists() else None
    def many(self, pat): L = [pd.read_csv(f) for f in sorted(self.x.out.glob(pat))]; return pd.concat(L, ignore_index=True) if L else None
    def tex(self, name, head, rows, spec):
        body = [" & ".join(head) + r" \\", r"\midrule"] + [r if isinstance(r, str) else " & ".join(map(str, r)) + r" \\" for r in rows]
        (self.d / f"{name}.tex").write_text("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    def pend(self, name, what): (self.d / f"{name}.tex").write_text(f"\\begin{{tabular}}{{c}}\\pendingbox{{{what}}}\\end{{tabular}}\n", encoding="utf-8")


def ci(t, nd=3): return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"
def sg(t, nd=3): return f"${t[0]:+.{nd}f}$ [${t[1]:+.{nd}f}$, ${t[2]:+.{nd}f}$]"
def num_(n): return f"{int(n):,}".replace(",", "{,}")
def esc(s): s = str(s).replace("-1124", "").replace("-Instruct", ""); return re.sub(r"([_%&#])", r"\\\1", str(s))


def corpus(o):
    f = o.x.out / "corpus.json"
    if not f.exists(): return
    c = json.load(open(f)); p, s = c["graphs"]["provenance"], c["graphs"]["similarity"]
    o.mac.update(Nmof=f"{c['n']:,}".replace(",", "{,}"), Nfam=f"{c['families']:,}".replace(",", "{,}"), OMSpct=f"{100*c['oms_yes']/c['n']:.1f}", MultiPct=f"{100*c['multi_metal']/c['n']:.1f}", ProvEdges=f"{p['edges']:,}".replace(",", "{,}"),
                 ProvCover=f"{100*p['covered']:.1f}", SimEdges=f"{s['edges']:,}".replace(",", "{,}"), EdgeOverlap=f"{100*c['graphs']['edge_overlap']:.1f}")
    rows = []
    for k, v in c["graphs"].items():
        if isinstance(v, dict): rows.append([esc(k), f"{v['edges']:,}", f"{v['density']:.5f}", f"{v['mean_degree']:.2f}", f"{v['median_degree']:.0f}", v["components"], f"{100*v['largest_component']:.1f}"])
    o.tex("tab_graphs", ["Graph", "Edges", "Density", "Mean degree", "Median degree", "Components", "Largest (\\%)"], rows, "lrrrrrr")
    f = o.x.out / "hnsw.json"
    if f.exists():
        h = [v["recall_at_k"] for v in json.load(open(f)).values() if v]
        if h: o.mac["HNSWrecall"] = f"{min(h):.3f}" if len(h) == 1 else f"{min(h):.3f}--{max(h):.3f}"


def missing(o):
    d = o.many("missing/*.csv")
    if d is None: return o.pend("tab_missing", "missing-descriptor retrieval"), None
    d["unit"] = d["field"] + d["qid"]; rate = .3 if .3 in set(d["rate"]) else d["rate"].iloc[0]; m = d[(d["mechanism"] == "MCAR") & (d["rate"] == rate)]; a = .1; rows, P = [], []
    main = "tabular+provenance"; key = ["qid", "seed"]
    o.mac.update(MissRate=f"{100*rate:.0f}", MissSeeds=d["seed"].nunique(), MissQueries=d["unit"].nunique())
    for f in [k for k in FIELD if k in set(m["field"])]:
        g = m[m["field"] == f]; base = g[g["method"] == "tabular"].set_index(key); rows.append(r"\multicolumn{5}{@{}l}{\textit{" + FIELD[f] + r"}} \\")
        for k in [k for k in LAB if k in set(g["method"])]:
            h = g[g["method"] == k].set_index(key); q = h.index.get_level_values(0); dl = (h["auroc"] - base["auroc"]).reindex(h.index)
            delta = "--" if k == "tabular" else sg(boot_ci(dl, o.B, groups=q)); rows.append([LAB[k], f"{h['auroc'].mean():.3f}", delta, f"{h[f'power@{a}'].mean():.3f}", f"{h[f'fdp@{a}'].mean():.3f}"])
            if k in (main, "tabular+similarity", "tabular+provenance-permuted", "tabular+provenance-nofamily"):
                t = boot_ci(dl, o.B, groups=q); pw = boot_ci((h[f"power@{a}"] - base[f"power@{a}"]), o.B, groups=q); p_ = sign_flip_p(dl.groupby(level=0).mean())
                P.append({"field": f, "method": k, "d_auroc": t[0], "lo": t[1], "hi": t[2], "d_power": pw[0], "plo": pw[1], "phi": pw[2], "p": p_})
        s = {"OMS": "OMS", "metals": "Metal", "PLD": "PLD", "ASA": "ASA", "VF": "VF"}[f]
        for nm, k in (("Tab", "tabular"), ("Prov", main), ("Sim", "tabular+similarity"), ("Null", "tabular+provenance-permuted"), ("NoFam", "tabular+provenance-nofamily")):
            h = g[g["method"] == k]
            if len(h): o.mac[f"{s}{nm}Auc"] = f"{h['auroc'].mean():.3f}"; o.mac[f"{s}{nm}Pow"] = f"{100*h[f'power@{a}'].mean():.1f}"; o.mac[f"{s}{nm}Fdp"] = f"{h[f'fdp@{a}'].mean():.3f}"
        h = g[g["method"] == main]; o.mac[f"{s}RecCert"] = f"{100*h['recall_certain'].mean():.1f}"; o.mac[f"{s}RecProv"] = f"{100*h[f'recall@{a}'].mean():.1f}"; o.mac[f"{s}PrecAll"] = f"{100*h['precision_all'].mean():.1f}"
    P = pd.DataFrame(P); P["p_holm"] = holm(P["p"]); P.to_csv(o.d / "missing_paired.csv", index=False)
    for r in P[P["method"] == main].itertuples():
        s = {"OMS": "OMS", "metals": "Metal"}.get(r.field, r.field); o.mac[f"{s}DAuc"] = sg((r.d_auroc, r.lo, r.hi)); o.mac[f"{s}DPow"] = sg((100 * r.d_power, 100 * r.plo, 100 * r.phi), 1); o.mac[f"{s}PHolm"] = "<0.001" if r.p_holm < .001 else f"={r.p_holm:.3f}"
    o.tex("tab_missing_full", ["Scorer", "AUROC", "$\\Delta$AUROC vs tabular [95\\% CI]", "Power", "FDP"], rows, "lrlrr")
    drop = {LAB[k] for k in ("tabular+provenance+similarity", "tabular+text:minilm", "tabular+text:matscibert", "tabular+text:bge", "vote:provenance", "vote:similarity", "prior")}
    o.tex("tab_missing", ["Scorer", "AUROC", "$\\Delta$AUROC vs tabular [95\\% CI]", "Power", "FDP"], [r for r in rows if isinstance(r, str) or r[0] not in drop], "lrlrr")
    q = d[d["method"] == main]; t = [r"\multicolumn{5}{@{}l}{\textit{%s}} \\" % "Scorer: tabular + provenance graph"]
    for (me, ra), g in q.groupby(["mechanism", "rate"]):
        for al in o.x.c["missing"]["alphas"]: t.append([me, f"{ra:.1f}", f"{al:.2f}", f"{g[f'fdp@{al}'].mean():.3f}", f"{g[f'power@{al}'].mean():.3f}"])
    o.tex("tab_fdr", ["Mechanism", "Hidden fraction", "Target FDR", "Realised FDP", "Power"], t, "lrrrr")
    for me in ("MCAR", "MNAR"):
        g = q[(q["mechanism"] == me) & (q["rate"] == rate)]
        if len(g): o.mac[f"Fdp{me}"] = f"{g[f'fdp@{a}'].mean():.3f}"; o.mac[f"FdpMax{me}"] = f"{g.groupby('field')[f'fdp@{a}'].mean().max():.3f}"; o.mac[f"ThrFdp{me}"] = f"{g['thr_fdp'].mean():.3f}"
    return d, P


def external(o):
    d = o.csv("external.csv")
    if d is None: return o.pend("tab_external", "held-out external properties")
    rows = []; short = {"PBE band gap (QMOF)": "Gap", "computation-ready flag (CoRE 2019 v2)": "Ready"}
    N = {"tabular": "Tabular", "tabular+similarity": "+ similarity graph", "tabular+provenance": "+ provenance graph", "tabular+provenance-permuted": "+ permuted provenance (null)", "vote:provenance": "Provenance vote only", "vote:similarity": "Similarity vote only"}
    for (t, sub), g in d.groupby(["target", "subset"], sort=False):
        met = "mae" if g["mae"].notna().any() else "auroc"; rows.append(r"\multicolumn{3}{@{}l}{\textit{%s, %s, $n=%s$}} \\" % (esc(t), sub, f"{int(g['n'].iloc[0]):,}"))
        for k, v in N.items():
            h = g[g["method"] == k]; rows.append([v, f"{h[met].mean():.3f} $\\pm$ {h[met].std():.3f}", f"{h['r2'].mean():.3f}" if met == "mae" else "--"])
            if k in ("tabular", "tabular+provenance", "tabular+similarity", "tabular+provenance-permuted"):
                o.mac[f"{short[t]}{'All' if sub == 'all' else 'Cov'}{ {'tabular': 'Tab', 'tabular+provenance': 'Prov', 'tabular+similarity': 'Sim', 'tabular+provenance-permuted': 'Null'}[k]}"] = f"{h[met].mean():.3f}"
        o.mac[f"{short[t]}N{'All' if sub == 'all' else 'Cov'}"] = f"{int(g['n'].iloc[0]):,}".replace(",", "{,}")
    o.tex("tab_external", ["Predictor", "MAE (eV) or AUROC", "$R^2$"], rows, "lrr")


def parsing(o):
    d = o.many("parse/*.csv")
    if d is None or not d["system"].str.contains("consensus").any():
        o.pend("tab_parse", "query-understanding results (LLM stage)"); o.pend("tab_risk", "risk-controlled answering (LLM stage)")
        if d is not None:
            for s, k in (("released parser", "Legacy"), ("full rule parser", "Rule")): o.mac[f"Parse{k}Tmpl"] = f"{100*d[(d.system == s) & (d.surface == 'template') & (d.split == 'test')]['exact'].mean():.1f}"
        return d
    from .run import risk_control, tag
    t = d[d["split"] == "test"]; rows, cmp_ = [], []; main = tag(o.x.c["llm"]["main"]); sysn = [s for s in ("released parser", "full rule parser") if s in set(t["system"])] + sorted(s for s in t["system"].unique() if "parser" not in s)
    for s in sysn:
        g = t[t["system"] == s]; r = [esc(s)]
        for su in ("template", "paraphrase"): h = g[g["surface"] == su]; r.append(ci(boot_ci(100 * h["exact"], o.B, groups=h["qid"]), 1))
        h = g[(g["surface"] == "paraphrase")]; v = h[h["verified"].astype(bool)]; r += [f"{100*v['exact'].mean():.1f}", f"{100*h[h['should_refuse'] == 1]['unsafe'].mean():.1f}", f"{100*h[h['should_refuse'] == 0]['over_refusal'].mean():.1f}"]; rows.append(r)
    o.tex("tab_parse", ["System", "Template (\\%)", "Paraphrase (\\%)", "Verified", "Unsafe", "Over-refusal"], rows, "lllrrr")
    P = t[t["surface"] == "paraphrase"].pivot_table(index="qid", columns="system", values="exact")
    for a_, b_, k in ((f"{main} FORGE", "full rule parser", "ForgeRule"), (f"{main} FORGE", f"{main} greedy", "ForgeGreedy"), (f"{main} consensus", f"{main} greedy", "ConsGreedy")):
        if a_ in P and b_ in P: dl = P[a_] - P[b_]; cmp_.append((k, 100 * dl, sign_flip_p(dl)))
    for (k, dl, _), ph in zip(cmp_, holm([c[2] for c in cmp_]) if cmp_ else []): o.mac[f"D{k}"] = sg(boot_ci(dl, o.B), 1); o.mac[f"P{k}"] = "<0.001" if ph < .001 else f"={ph:.3f}"
    for s, k in ((f"{main} FORGE", "Forge"), (f"{main} greedy", "Greedy"), ("full rule parser", "Rule"), ("released parser", "Legacy")):
        for su, z in (("template", "Tmpl"), ("paraphrase", "Para")):
            h = t[(t.system == s) & (t.surface == su)]
            if len(h): o.mac[f"Parse{k}{z}"] = f"{100*h['exact'].mean():.1f}"
        h = t[(t.system == s) & (t.surface == "paraphrase") & (t.should_refuse == 1)]
        if len(h): o.mac[f"Unsafe{k}"] = f"{100*h['unsafe'].mean():.1f}"
    for s, k in ((f"{main} FORGE", "Forge"), (f"{main} greedy", "Greedy"), ("full rule parser", "Rule"), ("Qwen3-8B FORGE", "Mid")):
        for fa in ("nested", "negation", "unanswerable", "quantile"):
            h = t[(t.system == s) & (t.surface == "paraphrase") & (t.family == fa)]
            if len(h): o.mac[f"Fam{k}{fa.title()}"] = f"{100*h['exact'].mean():.0f}"
    for s, k in (("Qwen3-1.7B", "Small"), ("Qwen3-8B", "Mid"), ("OLMo-2-1124-7B-Instruct", "Olmo")):
        h = t[(t.system == f"{s} FORGE") & (t.surface == "paraphrase")]
        if len(h): o.mac[f"ParsePara{k}"] = f"{100*h['exact'].mean():.1f}"
    v = d[(d.system == f"{main} FORGE") & (d.surface == "paraphrase")]
    if len(v): o.mac["ParaVerified"] = f"{100*v['verified'].astype(bool).mean():.1f}"
    f = o.x.out / "parse" / f"{main}.time.json"
    if f.exists(): tm = json.loads(f.read_text()); o.mac.update(TimeParse=f"{tm['greedy_s'] + tm['sampling_s']:.0f}", TimePerReq=f"{(tm['greedy_s'] + tm['sampling_s']) / tm['n']:.2f}")
    rows, none_ = [], True
    for s in [s for s in sysn if s.endswith(("consensus", "FORGE"))]:
        g = d[(d["system"] == s) & (d["surface"] == "paraphrase")]
        for al in o.x.c["llm"]["risk_levels"]:
            r = risk_control(g[g["split"] == "calib"], g[g["split"] == "test"], al); rows.append([esc(s), f"{al:.2f}", "none" if r["threshold"] is None else f"{r['threshold']:.2f}", f"{100*r['coverage']:.1f}", f"{100*r['error']:.1f}"])
            if s.endswith("consensus"): none_ = none_ and r["threshold"] is None; rows.pop()
            if s == f"{main} FORGE": k = {.02: "Two", .05: "Five", .1: "Ten"}.get(al); o.mac[f"Risk{k}Cov"] = f"{100*r['coverage']:.1f}"; o.mac[f"Risk{k}Err"] = f"{100*r['error']:.1f}"
    from .stats import cp_upper
    g = d[(d["system"] == f"{main} FORGE") & (d["surface"] == "paraphrase")]; c_, e_ = (g[(g["split"] == k) & (g["confidence"] >= g["confidence"].max())] for k in ("calib", "test"))
    if len(c_) and len(e_): o.mac.update(TopN=len(c_), TopErr=int((1 - c_["exact"]).sum()), TopUb=f"{100*cp_upper(int((1 - c_['exact']).sum()), len(c_), .1):.1f}", TopCov=f"{100*len(e_)/(g['split'] == 'test').sum():.1f}", TopTestErr=f"{100*(1 - e_['exact'].mean()):.1f}")
    rows.append(["All models, consensus only", "0.02--0.10", "none", "0.0", "0.0"] if none_ else r"\multicolumn{5}{@{}l}{Consensus systems: some thresholds were certified; see the result files.} \\")
    o.tex("tab_risk", ["System", "Risk level", "Threshold", "Answered (\\%)", "Error among answered (\\%)"], rows, "lrrrr"); return d


def retrieval(o):
    d = o.csv("retrieval.csv")
    if d is None or d["filter"].nunique() < 5 or "paraphrase" not in set(d["surface"]): return o.pend("tab_retrieval", "ranked retrieval (LLM and encoder stage)")
    d = d[d["surface"] == "paraphrase"]; rows, short = [], []; keep = {"random", "BM25", "dense:minilm", "dense:matscibert", "dense:bge", "hybrid:bge:0.7"}
    for f, g in d.groupby("filter", sort=False):
        rows.append(r"\multicolumn{5}{@{}l}{\textit{Filter: %s}} \\" % {"LLM consensus": "FORGE program", "gold program": "reference program"}.get(f, f))
        for r, h in g.groupby("ranker", sort=False):
            k = h.dropna(subset=["nDCG@10"]); rows.append([esc(r), ci(boot_ci(k["nDCG@10"], o.B)), f"{k['P@10'].mean():.3f}", f"{k['Hit@10'].mean():.3f}", f"{100*h['returned_on_empty'].mean():.0f}"])
            if r in keep and f != "gold program":
                if not short or short[-1][0] != f: short.append((f, rows[len(rows) - 2] if isinstance(rows[-2], str) else None))
                short.append((f, rows[-1]))
    H = ["Ranker", "nDCG@10 [95\\% CI]", "P@10", "Hit@10", "On empty (\\%)"]; o.tex("tab_retrieval_full", H, rows, "llrrr"); o.tex("tab_retrieval", H, [q for _, q in short if q is not None], "llrrr")
    for f, k in (("none", "None"), ("released parser", "Legacy"), ("LLM consensus", "Llm"), ("full rule parser", "Rule")):
        g = d[d["filter"] == f].groupby("ranker")["nDCG@10"].mean()
        if len(g): o.mac[f"Ret{k}Best"] = f"{g.max():.3f}"; o.mac[f"Ret{k}Random"] = f"{g.get('random', np.nan):.3f}"


def claims(o):
    d = o.many("claims/*.csv")
    if d is None or "paraphrase" not in set(d["surface"]) or not d["system"].str.contains("judge").any():
        o.pend("tab_claims", "claim-verification results (LLM stage)")
        if d is not None:
            for s, k in (("keyword blocklist (released)", "Block"), ("executed check", "Exec")): h = d[(d.system == s) & (d.surface == "template")]; o.mac[f"Claim{k}Tmpl"] = f"{100*(h.pred == h.label).mean():.1f}"; o.mac[f"Claim{k}Scope"] = f"{100*(h[h.kind == 'scope'].pred != 'supported').mean():.1f}"; o.mac[f"Claim{k}Miss"] = f"{100*(h[h.kind == 'external'].pred == 'supported').mean():.1f}"; o.mac[f"Claim{k}Corr"] = f"{100*(h[h.kind == 'corrupted'].pred == 'supported').mean():.1f}"
    else:
        from .run import tag; from .claims import combine_veto; main = tag(o.x.c["llm"]["main"]); key = ["cid", "surface"]
        ex = d[d.system == "executed check"].set_index(key)["pred"]; new = []
        for s in [s for s in d["system"].unique() if s.endswith(" judge")]:
            j = d[d.system == s]; e = ex.reindex(pd.MultiIndex.from_frame(j[key])).to_numpy(); new.append(j.assign(system=s.replace(" judge", " veto"), pred=[combine_veto(a_, b_) for a_, b_ in zip(e, j["pred"])]))
        d = pd.concat([d, *new], ignore_index=True); gain, acc = [], {}
        for s in d["system"].unique():
            for su, z in (("template", "T"), ("paraphrase", "P")): h = d[(d.system == s) & (d.surface == su)]; acc[s, z] = 100 * (h.pred == h.label).set_axis(h.cid).astype(float)
        for m_ in [s[:-6] for s in d["system"].unique() if s.endswith(" judge")]:
            for k, z in (("veto", "Veto"), ("FORGE", "Run")):
                t = boot_ci(acc[f"{m_} {k}", "P"] - acc[f"{m_} judge", "P"], o.B)
                if k == "veto": gain.append(t[0])
                if m_ == main: o.mac[f"D{z}Judge"] = sg(t, 1)
        o.mac["VetoGain"] = f"{min(gain):.1f} to {max(gain):.1f}"; o.mac["VetoAccT"] = f"{acc[f'{main} veto', 'T'].mean():.1f}"; o.mac["JudgeAccT"] = f"{acc[f'{main} judge', 'T'].mean():.1f}"; o.mac["ExecAccT"] = f"{acc['executed check', 'T'].mean():.1f}"
        rank = {"judge": 0, "FORGE": 1, "veto": 2}; ms = [tag(m) for m in o.x.c["llm"]["systems"]]; order = ["keyword blocklist (released)", "executed check"] + [f"{m} {k}" for m in ms for k in rank]
        rows = []; h0 = d[d["surface"] == "paraphrase"].copy(); h0["o"] = h0["system"].map({s: i for i, s in enumerate(order)}); h0 = h0.sort_values("o", kind="stable")
        for s, h in h0.groupby("system", sort=False):
            miss = 100 * (h[h.kind.isin(["external"])].pred == "supported").mean(); corr = 100 * (h[h.kind == "corrupted"].pred == "supported").mean(); over = 100 * (h[h.kind.isin(["fact"])].pred != "supported").mean(); sc = 100 * (h[h.kind == "scope"].pred != "supported").mean()
            nm = esc(s).replace(" judge", ", judge alone").replace(" FORGE", ", combined as run").replace(" veto", ", veto + judge$^a$"); rows.append([nm, f"{acc[s, 'T'].mean():.1f}", ci(boot_ci(100 * (h.pred == h.label), o.B), 1), f"{miss:.1f}", f"{corr:.1f}", f"{over:.1f}", f"{sc:.1f}"])
            k = {"keyword blocklist (released)": "Block", "executed check": "Exec", f"{main} judge": "Judge", f"{main} FORGE": "Forge", f"{main} veto": "Veto"}.get(s)
            if k: o.mac.update({f"Claim{k}Acc": f"{100*(h.pred == h.label).mean():.1f}", f"Claim{k}Miss": f"{miss:.1f}", f"Claim{k}Corr": f"{corr:.1f}", f"Claim{k}Fact": f"{over:.1f}", f"Claim{k}Scope": f"{sc:.1f}"})
        o.tex("tab_claims", ["Checker", "Template", "Paraphrase", "Unsupp.", "Wrong", "True", "Discl."], rows, "lrlrrrr")
    a, c = o.csv("audit.csv"), o.many("counterfactual/*.csv")
    if a is None: return d, None
    rows = []; from .run import tag; main = tag(o.x.c["llm"]["main"])
    a["o"] = 3 * a["model"].map({tag(m): i for i, m in enumerate(o.x.c["llm"]["systems"])}) + a["stage"].map({"raw": 0, "blocklist": 1, "final": 2}); a = a.sort_values("o", kind="stable"); BAD = ["unsupported", "contradicted"]
    r_ = a[a.stage == "raw"]; b_ = r_["judge"].isin(BAD); o.mac["AuditN"] = num_(len(r_)); o.mac["AuditCaught"] = f"{100*(r_['rule'] != 'supported')[b_].mean():.0f}"; o.mac["AuditOver"] = f"{100*(r_['rule'] != 'supported')[~b_].mean():.0f}"
    for m_, g_ in a[(a.stage == "final") & (a.judge != "empty")].groupby("model"): o.mac["RatFinal" + {"Qwen3-1.7B": "QS", "Qwen3-8B": "QM", "Qwen3-14B": "QL"}.get(m_, "Olmo")] = f"{100*g_['judge'].isin(BAD).groupby([g_.qid, g_.ask]).any().mean():.1f}"
    from .confirm import count_facts
    # correct values are counted in every sentence, also next to an unsupported claim; the counter stored with the audit skipped those sentences
    nf = {(j["model"], st): [] for m_ in a["model"].unique() for j in [{"model": m_}] for st in ("raw", "blocklist", "final")}
    for f_ in sorted((o.x.out / "rationales").glob("*.jsonl")):
        for l_ in open(f_, encoding="utf-8"):
            j_ = json.loads(l_)
            for st in ("raw", "blocklist", "final"): nf[j_["model"], st].append(count_facts(j_[st], j_["records"]))
    for (m, st), h in a.groupby(["model", "stage"], sort=False):
        s = h[h["judge"] != "empty"]; j = s.assign(bad=s["judge"].isin(["unsupported", "contradicted"])).groupby(["qid", "ask"])["bad"].any(); n = h.groupby(["qid", "ask"]).ngroups; fa = np.mean(nf[m, st])
        q = [i[0] for i in j.index]; t = boot_ci(100 * j.astype(float), o.B, groups=q); rows.append([esc(m), {"raw": "Draft", "blocklist": "Keyword blocklist", "final": "Verified and revised"}[st], ci(t, 1), f"{fa:.1f}", f"{100*(h['judge'] == 'empty').sum()/n:.1f}"])
        if m == main: k = {"raw": "Raw", "blocklist": "Block", "final": "Final"}[st]; o.mac[f"Rat{k}Bad"] = f"{t[0]:.1f}"; o.mac[f"Rat{k}Facts"] = f"{fa:.1f}"
    o.tex("tab_rationale", ["Model", "Stage", "With a bad claim (\\%)", "Correct values", "Empty (\\%)"], rows, "lllrr")
    if c is not None:
        g = c[c["mentions"]]; h = g[g["model"] == main]["follows"]
        if len(h): o.mac["CfFollow"] = f"{100*h.mean():.1f}"
        w = g[(g["model"] == main) & ~g["follows"]]; o.mac["CfFail"] = len(w); o.mac["CfUnit"] = int((w["field"].isin(["PLD", "LCD"]) & w["text"].str.contains(r"\d\s*(?:nm|mm)\b")).sum())
        o.tex("tab_counterfactual", ["Model", "States the value (\\%)", "Follows the altered record (\\%)"], [[esc(m), f"{100*k['mentions'].mean():.1f}", f"{100*k[k['mentions']]['follows'].mean():.1f}"] for m, k in c.groupby("model")], "lrr")
    return d, a


def confirm(o):
    """Confirmation run (confirm/PROTOCOL.md): macros and SI tables."""
    f = o.x.out / "confirm" / "summary.json"
    if not f.exists():
        for n in ("tab_confirm_sentences", "tab_confirm_rationales", "tab_confirm_auditor"): o.pend(n, "confirmation run")
        return
    from .run import tag
    s = json.loads(f.read_text()); ms = [tag(m) for m in o.x.c["llm"]["systems"]]; main = tag(o.x.c["llm"]["main"]); R1, R2, R3 = [], [], []; pt = lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"; arms = {"planned": "Planned", "judge": "Judge alone", "veto": "Veto"}
    for m in ms:
        for su, z in (("new wording", "New template"), ("paraphrase", "Paraphrase")):
            c = s[f"{m}|{su}"]; R1.append([esc(m), z] + [f"{c['accuracy'][k]:.1f}" for k in ("rules", "planned", "judge", "veto")] + [sg(c["veto-judge"], 1), sg(c["veto-planned"], 1)])
        for st, l in (("raw", "Draft"), *arms.items()): c = s[f"{m}|{st}"]; R2.append([esc(m), l, pt(c["same"]), pt(c["new"]), f"{c['facts']:.1f}", f"{c['empty']:.1f}"])
    for su, z in (("new wording", "New template"), ("paraphrase", "Paraphrase")):
        for k, l in (("same", "Definition of the checker"), ("new", "Stricter")): c = s[f"auditor|{su}|{k}"]; R3.append([z, l, f"{c['missed']:.1f}", f"{c['false alarm']:.1f}"])
    o.tex("tab_confirm_sentences", ["Model", "Wording", "Rules", "Planned", "Judge", "Veto", "Veto $-$ judge", "Veto $-$ planned"], R1, "llrrrrll"); o.tex("tab_confirm_rationales", ["Model", "Stage", "Faulty, checker definition (\\%)", "Faulty, stricter (\\%)", "Correct values", "Empty (\\%)"], R2, "llllrr"); o.tex("tab_confirm_auditor", ["Wording", "Audit instruction", "Faulty missed (\\%)", "Correct flagged (\\%)"], R3, "llrr")
    p = s[f"{main}|paraphrase"]; M = {"Judge": f"{p['accuracy']['judge']:.1f}", "Planned": f"{p['accuracy']['planned']:.1f}", "Veto": f"{p['accuracy']['veto']:.1f}", "DJudge": sg(p["veto-judge"], 1), "DPlanned": sg(p["veto-planned"], 1), "DRatSame": sg(s[f"{main}|same|veto-planned"], 1), "DRatStrict": sg(s[f"{main}|new|veto-planned"], 1)}
    g = [s[f"{m}|paraphrase"]["veto-judge"][0] for m in ms]; M["Gain"] = f"{min(g):.1f} to {max(g):.1f}"
    for st, n in (("raw", "Raw"), ("planned", "Plan"), ("veto", "Fin")): c = s[f"{main}|{st}"]; M.update({f"{n}Same": f"{c['same'][0]:.1f}", f"{n}Strict": f"{c['new'][0]:.1f}", f"{n}Facts": f"{c['facts']:.1f}"})
    for m, n in (("Qwen3-1.7B", "QS"), ("OLMo-2-1124-7B-Instruct", "Olmo")): M.update({f"Plan{n}": f"{s[f'{m}|planned']['same'][0]:.1f}", f"Fin{n}": f"{s[f'{m}|veto']['same'][0]:.1f}"})
    for k, n in (("same", "Same"), ("new", "Strict")): M.update({f"AudMiss{n}": f"{s[f'auditor|paraphrase|{k}']['missed']:.1f}", f"AudFalse{n}": f"{s[f'auditor|paraphrase|{k}']['false alarm']:.1f}"})
    o.mac.update({"Conf" + k: v for k, v in M.items()})


def reading(o):
    """Sentences labelled by Claude and reviewed by an expert (reading/PROTOCOL.md). Not an independent human reading."""
    from . import reading as Z
    f = Z.OUT / "llm_reader" / "answers_after_expert_review.csv"
    if not f.exists() or not (Z.R / "audit.csv").exists() or o.mock: o.pend("tab_reading", "reviewed sentence labels"); return
    k = pd.read_csv(Z.OUT / "key/key.csv").merge(pd.read_csv(f), on="n"); k = k[k.repeat == 0].reset_index(drop=True); a = Z.frame()
    E = [Z.estimate(k, a, k.answer.isin(s).to_numpy(int)) for s in (("wrong", "claim"), ("wrong", "claim", "hedged"))]; pt = lambda t: f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"
    N = [("faulty sentences", "Faulty sentences"), ("rationales with a faulty sentence (model-based)", "Rationales with a faulty sentence$^a$"), ("faulty sentences missed, checker's definition", "Faults missed by the audit, checker's definition"), ("faulty sentences missed, stricter instruction", "Faults missed by the audit, stricter"), ("correct sentences flagged, checker's definition", "Correct sentences flagged, checker's definition"), ("correct sentences flagged, stricter instruction", "Correct sentences flagged, stricter")]
    o.tex("tab_reading", ["Text", "Quantity (\\%)", "Clear faults", "Including hedged claims"], [[w.capitalize(), l, pt(E[0][f"{w}: {n}"]), pt(E[1][f"{w}: {n}"])] for w in ("draft", "checked") for n, l in N], "llll")
    for w, z in (("draft", "Raw"), ("checked", "Fin")):
        for e, y in zip(E, ("Clear", "Hedged")): t = e[f"{w}: faulty sentences"]; o.mac[f"Read{z}{y}"] = f"{t[0]:.0f}"; o.mac[f"Read{z}{y}CI"] = f"{t[1]:.0f}--{t[2]:.0f}"
    o.mac["ReadFinText"] = f"{E[0]['checked: rationales with a faulty sentence (model-based)'][0]:.0f}"; o.mac["ReadMissSame"], o.mac["ReadMissStrict"] = (f"{E[0]['checked: faulty sentences missed, ' + z][0]:.0f}" for z in ("checker's definition", "stricter instruction"))


def build(x):
    o = Out(x); corpus(o); m = missing(o); external(o); p = parsing(o); retrieval(o); c = claims(o); confirm(o); reading(o)
    for n, w in (("tab_rationale", "end-to-end rationale audit (LLM stage)"), ("tab_counterfactual", "counterfactual evidence test (LLM stage)"), ("tab_graphs", "graph statistics"), ("tab_fdr", "FDR calibration")):
        if not (o.d / f"{n}.tex").exists(): o.pend(n, w)
    from . import figures as F
    F.make(x, o, m[0] if isinstance(m, tuple) else None, p, c)
    from . import extras; extras.build(o, m[0] if isinstance(m, tuple) else None)
    names = {re.sub(r"[^A-Za-z]", "", k): v for k, v in o.mac.items()}; body = "% generated by forge3.report; do not edit\n" + "".join(f"\\expandafter\\def\\csname R@{k}\\endcsname{{{v}}}\n" for k, v in sorted(names.items()))
    (o.d / "results.tex").write_text(body, encoding="utf-8"); (o.d / "macros.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    if o.mock: print("mock results: manuscript/ left untouched"); return
    if not (ROOT / "manuscript").exists(): print("tables and figures are in", o.d); return
    g = ROOT / "manuscript" / "generated"; g.mkdir(exist_ok=True, parents=True)
    for f in [*o.d.glob("*.tex"), *o.d.glob("*.txt")]: shutil.copy(f, g / f.name)
    for f in [*(o.d / "figures").glob("*.pdf"), *(o.d / "figures").glob("*.svg")]: shutil.copy(f, ROOT / "manuscript" / "figures" / f.name)
    print("exported to", g)
