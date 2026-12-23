"""Pipeline stages:  python -m forge3.run --config config/main.yaml <stage> [--model M] [--field F]"""
from __future__ import annotations
import argparse, json, platform, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
from . import benchmark as B, claims as C, dsl, graph as G, missing as M, parsing as P, retrieval as R
from .data import load, node_text, pore_class
from .stats import cp_upper


class Ctx:
    def __init__(self, cfg): self.c = yaml.safe_load(open(cfg)); self.out = Path(self.c["results"]); self.out.mkdir(parents=True, exist_ok=True); self.df = load()
    def write(self, name, obj):
        f = self.out / name; f.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, pd.DataFrame): obj.to_csv(f, index=False)
        elif name.endswith(".jsonl"): f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in obj), encoding="utf-8")
        else: f.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
        print("wrote", f, flush=True)
    def jsonl(self, name): return [json.loads(l) for l in open(self.out / name, encoding="utf-8")]
    def llm(self, model):
        from .llm import LLM
        return LLM(model, cache=self.out / "llm_cache", workers=self.c["llm"]["workers"])
    def encoder(self, key):
        from .encoders import Encoder
        return Encoder(self.c["encoders"][key], cache=self.out / "embeddings")
    def texts(self, exclude=()): return [node_text(r, exclude) for r in self.df.itertuples()]


tag = lambda m: m.split("/")[-1]


# ---------- mock replies: plumbing tests only ----------
def mock_reply(p, s):
    r = random.Random(p + str(s))
    if "JSON program" in p:
        q = p.rsplit("Request: ", 1)[1].split("\n")[0]; g = P.rule_parse(q) or P.REFUSE_ALL
        return json.dumps(P.legacy_parse(q) if r.random() < .25 else g) if r.random() > .05 else "{broken"
    if '"verdict"' in p: return json.dumps({"verdict": r.choice(["supported", "unsupported"])})
    if "Rewrite the sentence" in p or "Rewrite the request" in p: return p.rsplit(": ", 1)[1].strip()
    return "The material fits the request. It shows high CO2 uptake. It has open metal sites."


def prepare(x, a):
    import scipy, sklearn
    df = x.df; k = x.c["graph"]["k"]; info = {"n": len(df), "families": int(df["family"].nunique()), "n_refcode": int(df["refcode"].notna().sum()), "oms_yes": int(df["OMS"].sum()),
        "multi_metal": int((df["metals"].map(len) > 1).sum()), "pore_class": df["PLD"].map(pore_class).value_counts().to_dict(),
        "env": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}}
    X = G.descriptor_matrix(df); D = G.to_sparse(*G.knn(X, k)); Pv = G.provenance(df)
    info["graphs"] = {"similarity": G.stats(D), "provenance": {**G.stats(Pv), "covered": float((np.diff(Pv.indptr) > 0).mean())}}
    a_, b_ = set(zip(*D.nonzero())), set(zip(*Pv.nonzero())); info["graphs"]["edge_overlap"] = len(a_ & b_) / max(1, len(b_))
    for e in x.c["encoders"]:
        Z = x.encoder(e)(x.texts()); info["graphs"][f"text:{e}"] = G.stats(G.to_sparse(*G.knn(Z, k)))
    x.write("corpus.json", info)
    n = df[["id", "refcode", "PLD", "LCD", "density", "ASA", "VF", "OMS"]].assign(metals=df["metals"].map(";".join), pore_class=df["PLD"].map(pore_class)); x.write("graph/nodes.csv", n)
    for nm, A in (("provenance", Pv), ("similarity", D)): c = A.tocoo(); k_ = c.row < c.col; x.write(f"graph/{nm}_edges.csv", pd.DataFrame({"source": df["id"].to_numpy()[c.row[k_]], "target": df["id"].to_numpy()[c.col[k_]], "weight": c.data[k_].round(4)}))


def hnsw(x, a):
    """Separate process: some platforms cannot load FAISS and PyTorch OpenMP runtimes together. Uses cached embeddings."""
    x.write("hnsw.json", {e: G.hnsw_audit(x.encoder(e)(x.texts()), x.c["graph"]["k"]) for e in x.c["encoders"]})


QPARA = ("Rewrite the request the way a busy chemist would type it to a colleague. Vary the wording and the order of the conditions. Keep every condition, every number, any unit "
         "(you may convert nm and angstrom), any negation and any stated purpose; add nothing. Return only the rewritten request.\nRequest: {q}")


def benchmark(x, a):
    b = B.build(x.df, x.c["benchmark"]["n_calib"], x.c["benchmark"]["n_test"], x.c["seed"]); x.write("queries_template.jsonl", b)
    x.write("claims_template.jsonl", C.claim_benchmark(x.df, x.c["claims"]["n"]))


def author(x, a):
    """Paraphrases of queries and claims. A query paraphrase is *verified* when the author's own parse returns the gold answer."""
    m = x.llm(x.c["llm"]["author"]); b = x.jsonl("queries_template.jsonl")
    txt = m.generate([QPARA.format(q=q["query"]) for q in b], .8, list(range(len(b))), max_tokens=160, mock_fn=mock_reply); prog, _ = P.llm_parse(m, txt, mock_fn=mock_reply); out = []
    for q, t, p in zip(b, txt, prog): out.append({**q, "query": t.strip().strip('"'), "surface": "paraphrase", "verified": bool(P.score(p, q["program"], x.df)["exact"])})
    x.write("queries_paraphrase.jsonl", out); c = x.jsonl("claims_template.jsonl")
    t = m.generate([C.PARA.format(s=q["sentence"]) for q in c], .8, list(range(len(c))), max_tokens=120, mock_fn=mock_reply)
    x.write("claims_paraphrase.jsonl", [{**q, "sentence": s.strip().strip('"'), "surface": "paraphrase"} for q, s in zip(c, t)])


def _queries(x): return x.jsonl("queries_template.jsonl") + (x.jsonl("queries_paraphrase.jsonl") if (x.out / "queries_paraphrase.jsonl").exists() else [])


def _rows(Q, preds, system, df, conf=None, extra=None):
    out = []
    for i, (q, p) in enumerate(zip(Q, preds)):
        out.append({"system": system, "qid": q["qid"], "family": q["family"], "split": q["split"], "surface": q["surface"], "verified": q.get("verified", True), **P.score(p, q["program"], df),
                    "confidence": None if conf is None else conf[i], **({k: v[i] for k, v in extra.items()} if extra else {}), "program": json.dumps(p)})
    return out


def parse_rules(x, a):
    Q = _queries(x); o = []
    for n, f in (("released parser", P.legacy_parse), ("full rule parser", P.rule_parse)): o += _rows(Q, [f(q["query"]) for q in Q], n, x.df)
    x.write("parse/rules.csv", pd.DataFrame(o))


def parse_llm(x, a):
    m = x.llm(a.model); Q = _queries(x); T = [q["query"] for q in Q]; k = x.c["llm"]["samples"]; df = x.df; t0 = time.time()
    g, used = P.llm_parse(m, T, mock_fn=mock_reply); t1 = time.time(); n = tag(a.model); o = _rows(Q, g, f"{n} greedy", df, extra={"repairs": used})
    flat, _ = P.llm_parse(m, [t for t in T for _ in range(k)], x.c["llm"]["temperature"], [s + 1 for _ in T for s in range(k)], mock_fn=mock_reply)
    S = [flat[i * k:(i + 1) * k] for i in range(len(T))]; rule = [P.rule_parse(t) for t in T]
    c = [P.consensus([gi] + s, df) for gi, s in zip(g, S)]; o += _rows(Q, [p for p, _ in c], f"{n} consensus", df, [v for _, v in c])
    c = [P.consensus([gi] + s + [r], df, [1.] * (k + 1) + [k / 2]) for gi, s, r in zip(g, S, rule)]; o += _rows(Q, [p for p, _ in c], f"{n} FORGE", df, [v for _, v in c])
    x.write(f"parse/{n}.csv", pd.DataFrame(o)); x.write(f"parse/{n}.time.json", {"greedy_s": t1 - t0, "sampling_s": time.time() - t1, "n": len(T), "mock": m.mock})


def risk_control(cal, test, alpha, delta=.1):
    """Largest coverage whose Clopper-Pearson upper bound on the error among answered queries stays below alpha.
    Thresholds are tested from strict to lenient and testing stops at the first failure (fixed-sequence testing)."""
    best = None
    for t in sorted(cal["confidence"].unique(), reverse=True):
        s = cal[cal["confidence"] >= t]
        if cp_upper(int((1 - s["exact"]).sum()), len(s), delta) <= alpha: best = t
        elif len(s) >= 30: break
    s = test[test["confidence"] >= best] if best is not None else test.iloc[:0]
    return {"alpha": alpha, "threshold": best, "coverage": len(s) / max(1, len(test)), "error": float(1 - s["exact"].mean()) if len(s) else 0.0, "n_answered": len(s)}


def retrieve(x, a):
    df, c = x.df, x.c; Q = [q for q in _queries(x) if q["split"] == "test" and q["family"] != "unanswerable"]; pred = {}
    for f in (x.out / "parse").glob("*.csv"):
        d = pd.read_csv(f); pred.update({(s, q, u): json.loads(p) if isinstance(p, str) else None for s, q, u, p in zip(d["system"], d["qid"], d["surface"], d["program"])})
    main = tag(c["llm"]["main"]); par = {"released parser": "released parser", "full rule parser": "full rule parser", "LLM consensus": f"{main} FORGE"}; par = {k: v for k, v in par.items() if any(s == v for s, _, _ in pred)}
    docs = x.texts(); bm = R.BM25(docs); enc = {}; n = len(df); D = G.to_sparse(*G.knn(G.descriptor_matrix(df), c["graph"]["k"])); Pv = G.provenance(df)
    for e in c["encoders"]:
        E = x.encoder(e); Z = E(docs); enc[e] = (Z, E([q["query"] for q in Q]), G.to_sparse(*G.knn(Z, c["graph"]["k"])))
    rows = []
    for i, q in enumerate(Q):
        gold = dsl.execute(q["program"]["where"], df)[0]; rng = np.random.default_rng([c["seed"], i]); S = {"random": np.zeros(n), "BM25": bm(q["query"])}
        for e, (Z, q_, A) in enc.items():
            v = Z @ q_[i]; S[f"dense:{e}"] = v
            for l in (.5, .7, .9): S[f"hybrid:{e}:{l}"] = R.hybrid(v, A, l)
        pools = {"none": None}
        for k, sysn in par.items():
            p = pred.get((sysn, q["qid"], q["surface"])); pools[k] = np.zeros(n, bool) if p is None or p["unsupported"] else dsl.execute(p["where"], df)[0]
        pools["gold program"] = gold
        for pk, pool in pools.items():
            for sk, s in S.items():
                if pk != "none" and sk.startswith("hybrid") and not sk.endswith(("0.7", "0.9")): continue
                e = sk.split(":")[1] if sk.startswith("hybrid") else None
                if e and pool is not None and pool.any(): s = R.hybrid(enc[e][0] @ enc[e][1][i], enc[e][2], float(sk.split(":")[2]), pool=pool)
                rows.append({"qid": q["qid"], "family": q["family"], "surface": q["surface"], "verified": q.get("verified", True), "filter": pk, "ranker": sk, **R.metrics(R.topk(s, 10, pool, rng), gold)})
    x.write("retrieval.csv", pd.DataFrame(rows))


COMBOS = [("provenance",), ("similarity",), ("provenance", "similarity"), ("provenance-nofamily",), ("provenance-permuted",)]


def missing(x, a):
    df, c = x.df, x.c["missing"]; f = a.field; k = x.c["graph"]["k"]
    g = {"similarity": G.to_sparse(*G.knn(G.descriptor_matrix(df, (f,)), k)), "provenance": G.provenance(df), "provenance-nofamily": G.provenance(df, drop_family=True), "provenance-permuted": G.provenance(df, permute=99)}
    combos = list(COMBOS)
    for e in x.c["encoders"]: g[f"text:{e}"] = G.to_sparse(*G.knn(x.encoder(e)(x.texts((f,))), k)); combos.append((f"text:{e}",))
    if len(x.c["encoders"]): combos.append(("provenance", f"text:{list(x.c['encoders'])[-1]}"))
    x.write(f"missing/{f}.csv", M.run_field(df, f, g, c["rates"], c["seeds"], c["mechanisms"], c["alphas"], c["n_queries"], combos))


def external(x, a):
    """Do the graphs carry information on properties that were never indexed? Family-grouped 5-fold CV."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
    from sklearn.metrics import roc_auc_score
    df = x.df; tab = G.descriptor_matrix(df); g = {"similarity": G.to_sparse(*G.knn(tab, 10)), "provenance": G.provenance(df, drop_family=True), "provenance-permuted": G.provenance(df, drop_family=True, permute=99)}
    ext = Path(__file__).resolve().parents[2] / "data" / "external"; T = {}
    q = pd.read_csv(ext / "qmof_bandgap_overlap.csv").set_index("refcode")["bandgap_pbe_eV"]; T["PBE band gap (QMOF)"] = (df["refcode"].map(q).to_numpy(float), "reg")
    if (ext / "ASR_20241119.csv").exists() or (ext / "ASR_internal_20241119.csv").exists():
        ids = set()
        for n in ("ASR_20241119.csv", "ASR_internal_20241119.csv"):
            if (ext / n).exists(): ids |= {(r.filename.replace("_pacman", ""), r.CR) for r in pd.read_csv(ext / n, encoding="utf-8-sig", low_memory=False).dropna(subset=["filename"]).itertuples()}
        m = {k: float(str(v).strip().upper() == "Y") for k, v in ids}; T["computation-ready flag (CoRE 2019 v2)"] = (df["id"].map(m).to_numpy(float), "clf")
    rows = []
    for name, (y, kind) in T.items():
        ok = np.isfinite(y)
        if ok.sum() < 200 or np.unique(y[ok]).size < 2: print("skip", name, int(ok.sum())); continue
        y0 = np.where(ok, y, 0.)
        for seed in range(5):
            fam = pd.factorize(df["family"])[0]; fold = np.random.default_rng(seed).integers(0, 5, fam.max() + 1)[fam]
            feats = {"tabular": [], **{f"tabular+{k}": [k] for k in g}}; pr = {k: np.full(len(df), np.nan) for k in list(feats) + [f"vote:{k}" for k in g]}
            for f in range(5):
                tr, te = ok & (fold != f), ok & (fold == f)
                V = {}
                for k, A in g.items():
                    v = G.vote(A, y0, tr); sub = np.random.default_rng(seed).integers(0, 5, len(df)); vv = v.copy()
                    for s in range(5): h = tr & (sub == s); vv[h] = G.vote(A, y0, tr & (sub != s))[h]
                    V[k] = vv; pr[f"vote:{k}"][te] = v[te]
                for m_, ks in feats.items():
                    Z = np.column_stack([tab] + [V[k] for k in ks]); mdl = (HR if kind == "reg" else HC)(max_iter=100, max_bins=63, random_state=seed).fit(Z[tr], y[tr])
                    pr[m_][te] = mdl.predict(Z[te]) if kind == "reg" else mdl.predict_proba(Z[te])[:, 1]
            cov = np.diff(g["provenance"].indptr) > 0
            for m_, p in pr.items():
                for sub, mask in (("all", ok), ("with provenance neighbours", ok & cov)):
                    r = {"target": name, "seed": seed, "method": m_, "subset": sub, "n": int(mask.sum())}
                    if kind == "reg": r.update(mae=float(np.abs(p - y)[mask].mean()), r2=float(1 - ((p - y)[mask] ** 2).sum() / ((y[mask] - y[mask].mean()) ** 2).sum()))
                    else: r.update(auroc=float(roc_auc_score(y[mask], p[mask])))
                    rows.append(r)
    x.write("external.csv", pd.DataFrame(rows))


def claims_rules(x, a):
    o = []
    for f in ("claims_template.jsonl", "claims_paraphrase.jsonl"):
        if (x.out / f).exists():
            for q in x.jsonl(f):
                b = {k: q[k] for k in ("cid", "label", "kind", "sub", "surface")}; o += [{**b, "system": "keyword blocklist (released)", "pred": C.legacy_check(q["sentence"])}, {**b, "system": "executed check", "pred": C.check_sentence(q["sentence"], [q["record"]], q["record"])[0]}]
    x.write("claims/rules.csv", pd.DataFrame(o))


def _bundles(x, n):
    r = random.Random(x.c["seed"]); Q = [q for q in x.jsonl("queries_template.jsonl") if q["split"] == "test" and q["family"] in ("purpose", "conjunction", "threshold") and q["n_answers"] >= 3]; r.shuffle(Q)
    return [(q, [C.record(x.df.iloc[int(i)]) for i in dsl.answer(q["program"], x.df)[:3]]) for q in Q[:n]]


def claims_llm(x, a):
    m = x.llm(a.model); n = tag(a.model); o = []
    for f in ("claims_template.jsonl", "claims_paraphrase.jsonl"):
        q = x.jsonl(f); j = C.judge(m, [(c["record"], c["sentence"]) for c in q], mock_reply)
        for c, v in zip(q, j):
            b = {k: c[k] for k in ("cid", "label", "kind", "sub", "surface")}; ru = C.check_sentence(c["sentence"], [c["record"]], c["record"])[0]
            o += [{**b, "system": f"{n} judge", "pred": v}, {**b, "system": f"{n} FORGE", "pred": C.combine(ru, v)}]
    x.write(f"claims/{n}.csv", pd.DataFrame(o))

    def verify(texts, recs):
        rep = [C.check_text(t, r) for t, r in zip(texts, recs)]; items = [({"materials": r}, s["sentence"]) for rr, r in zip(rep, recs) for s in rr]; v = iter(C.judge(m, items, mock_reply))
        for rr in rep:
            for s in rr:
                w = C.combine(s["verdict"], next(v))
                if w != s["verdict"]: s["verdict"], s["why"], s["n_facts"] = w, ["the records do not contain evidence for this"], 0
        return rep
    B_ = _bundles(x, x.c["claims"]["bundles"]); J = [(q, r, k) for q, r in B_ for k in C.ASKS]; pr = [C.GEN.format(q=q["query"], recs="\n".join(json.dumps(v) for v in r), ask=C.ASKS[k]) for q, r, k in J]
    z = C.verify_and_revise(m, verify, pr, [r for _, r, _ in J], mock_fn=mock_reply)
    x.write(f"rationales/{n}.jsonl", [{"model": n, "qid": q["qid"], "ask": k, "records": r, "raw": z["raw"][i], "revised": z["revised"][i], "final": z["final"][i],
                                       "blocklist": " ".join(s for s in C.split_sentences(z["raw"][i]) if C.legacy_check(s) == "supported")} for i, (q, r, k) in enumerate(J)])
    # counterfactual evidence: one value in the record is altered; a grounded model must follow the record it is shown
    rng = random.Random(5); rows = x.df[x.df["refcode"].notna()].sample(x.c["claims"]["counterfactual"], random_state=5); it = []
    for r in rows.itertuples():
        a0 = C.record(r); f = rng.choice(["PLD", "LCD", "density", "ASA", "VF", "OMS"]); b0 = C.corrupt(a0, f, rng)
        if f == "PLD": b0["pore_class"] = C.pore_class(b0["PLD"])
        it.append((f, a0, b0))
    ask = "Describe {n} for a colleague using this record, and state its {f} explicitly.\nRecord: {r}\nAnswer in at most two sentences."; nm = {"OMS": "open-metal-site status", "PLD": "pore limiting diameter", "LCD": "largest cavity diameter", "ASA": "accessible surface area", "VF": "void fraction", "density": "density"}
    t = m.generate([ask.format(n=C._short(b["id"]), f=nm[f], r=json.dumps(b)) for f, _, b in it], max_tokens=120, mock_fn=mock_reply); o = []
    for (f, a0, b0), s in zip(it, t):
        w = [k for r_ in C.check_text(s, [b0]) for k in r_["why"] if isinstance(k, str) and k.startswith(f)]; bad = [k for r_ in C.check_text(s, [b0]) if r_["verdict"] == "contradicted" for k in r_["why"] if k.startswith(f)]
        o.append({"model": n, "field": f, "mentions": bool(w), "follows": bool(w) and not bad, "text": s})
    x.write(f"counterfactual/{n}.csv", pd.DataFrame(o))


def audit(x, a):
    """Sentence-level audit by the author model, which took no part in generation, checking or revision."""
    m = x.llm(x.c["llm"]["author"]); o = []
    for f in sorted((x.out / "rationales").glob("*.jsonl")):
        J = [json.loads(l) for l in open(f, encoding="utf-8")]; items, ref = [], []
        for j in J:
            for st in ("raw", "blocklist", "final"):
                rep = C.check_text(j[st], j["records"])
                for s in rep: items.append(({"materials": j["records"]}, s["sentence"])); ref.append((j, st, s))
                if not rep: o.append({"model": j["model"], "qid": j["qid"], "ask": j["ask"], "stage": st, "sentence": "", "judge": "empty", "rule": "empty", "facts": 0})
        for (j, st, s), v in zip(ref, C.judge(m, items, mock_reply)): o.append({"model": j["model"], "qid": j["qid"], "ask": j["ask"], "stage": st, "sentence": s["sentence"], "judge": v, "rule": s["verdict"], "facts": s["n_facts"]})
    x.write("audit.csv", pd.DataFrame(o))


def report(x, a):
    from .report import build
    build(x)


STAGES = {f.__name__.replace("_", "-"): f for f in (prepare, hnsw, benchmark, author, parse_rules, parse_llm, retrieve, missing, external, claims_rules, claims_llm, audit, report)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/main.yaml"); ap.add_argument("stage", choices=list(STAGES)); ap.add_argument("--model"); ap.add_argument("--field"); ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args(); t = time.time(); STAGES[a.stage](Ctx(a.config), a); print(f"[{a.stage}] {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__": main()
