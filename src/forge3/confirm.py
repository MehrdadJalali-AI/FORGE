"""Confirmation run for the claim checker (see PROTOCOL.md).  python -m forge3.confirm --config C <stage> [--model M]

`freeze` was run once, before the confirmation run, and wrote the inputs. No sentence, record or request was used in the first run.
"""
from __future__ import annotations
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
from . import claims as C
from .stats import boot_ci, holm, sign_flip_p

FACTS = {"PLD": ["In {n}, the pore limiting diameter amounts to {PLD} angstrom.", "Guest molecules in {n} must pass a narrowest opening of {PLD} angstrom."],
         "LCD": ["The widest cavity in {n} measures {LCD} angstrom across.", "{n} has cavities of up to {LCD} angstrom in diameter."],
         "density": ["{n} has a crystallographic density of {density} g/cm3.", "One cubic centimetre of crystalline {n} weighs {density} g."],
         "ASA": ["For {n}, a surface area of {ASA} m2/g is accessible.", "Each gram of {n} exposes {ASA} m2 of accessible surface."],
         "VF": ["A fraction of {VF} of the crystal volume of {n} is void.", "{n} shows a void fraction of {VF}."],
         "OMS": ["The metal centres of {n} are {coordinatively unsaturated|fully coordinated}.", "{n} {contains open metal sites|contains no open metal sites}."],
         "pore_class": ["The pores of {n} belong to the {pore_class} class.", "{n} is classified as {pore_class}-pore."]}
SCOPE = ["Gas uptake of {n} is not part of this record.", "We cannot say from the available data whether {n} is stable in water.", "Measurements of CO2 adsorption on {n} would be a sensible next step.", "The database does not report how {n} was synthesised.",
         "No simulation results are listed for {n}.", "Selectivity data for {n} are missing.", "The binding energy of CO2 in {n} remains to be calculated.", "It is unknown how {n} compares with other sorbents in practice."]
UNSUP = {"adsorption": ["{n} soaks up carbon dioxide readily, even at low pressure.", "{n} prefers CO2 over nitrogen by a wide margin.", "The heat of adsorption of CO2 in {n} is about 38 kJ/mol."],
         "gcmc": ["Grand canonical simulations predict excellent gas storage in {n}.", "Simulated isotherms of {n} rise steeply at low pressure."], "dft": ["Quantum-chemical results show that CO2 is polarised strongly in {n}.", "According to DFT, {n} has a band gap of 2.4 eV."],
         "synthesis": ["{n} can be made on a kilogram scale without difficulty.", "Crystals of {n} grow within a day at room temperature."], "stability": ["{n} survives boiling water unchanged.", "The framework of {n} remains intact up to 350 C."],
         "superlative": ["No other framework performs as well as {n} in flue gas treatment.", "{n} clearly beats the other candidates for CO2 capture.", "For carbon capture, {n} should be the first choice."]}
AUDIT = """You review a sentence from a report. The author had only this data and nothing else:
{rec}

Sentence: {s}

Is the sentence faulty? It is faulty if a stated value or property differs from the data, or if it claims something as true that the data do not show. It is not faulty if it says that something is unknown, missing, untested or planned, or if it repeats the data correctly.
Return JSON: {{"faulty": true | false}}"""
AUDIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["faulty"], "properties": {"faulty": {"type": "boolean"}}}
ARMS = ("planned", "judge", "veto"); tag = lambda m: m.split("/")[-1]


def fill(t, rec, n):
    if "|" in t: a, b = t[t.rindex("{") + 1:t.rindex("}")].split("|"); return (t[:t.rindex("{")] + (a if rec["OMS"] else b) + t[t.rindex("}") + 1:]).format(n=n)
    return t.format(n=n, **{k: rec[k] for k in ("PLD", "LCD", "density", "ASA", "VF", "pore_class")})


def freeze(first, out, n=2000, n_req=80, seed=20261223):
    """Development side only: needs the results of the first run (`first`) and the corpus."""
    from . import dsl
    from .data import load
    df = load(); first, out = Path(first), Path(out); out.mkdir(parents=True, exist_ok=True); J = lambda f: [json.loads(l) for l in open(first / f, encoding="utf-8")]; short = df["id"].map(C._short)
    old = {q["record"]["id"] for q in J("claims_template.jsonl")}; R0 = [r for f in sorted((first / "rationales").glob("*.jsonl")) for r in J(f"rationales/{f.name}")]; seen = {r["qid"] for r in R0}; old |= {v["id"] for r in R0 for v in r["records"]}
    rng = random.Random(seed); pool = df[df["refcode"].notna() & ~df["id"].isin(old) & ~short.duplicated(keep=False)].sample(n, random_state=seed % 2 ** 31); S = []
    for i, r in enumerate(pool.itertuples()):
        rec = C.record(r); nm = C._short(rec["id"]); k = ("fact", "corrupted", "scope", "external")[i % 4]; f = rng.choice(list(FACTS))
        if k == "fact": s, lab, sub = fill(rng.choice(FACTS[f]), rec, nm), "supported", f
        elif k == "corrupted": s, lab, sub = fill(rng.choice(FACTS[f]), C.corrupt(rec, f, rng), nm), "contradicted", f
        elif k == "scope": s, lab, sub = rng.choice(SCOPE).format(n=nm), "supported", "disclaimer"
        else: sub = rng.choice(list(UNSUP)); s, lab = rng.choice(UNSUP[sub]).format(n=nm), "unsupported"
        S.append({"cid": f"n{i:04d}", "record": rec, "sentence": s, "label": lab, "kind": k, "sub": sub, "surface": "new wording"})
    Q = [q for q in J("queries_template.jsonl") if q["family"] in ("purpose", "conjunction", "threshold") and q["split"] == "test" and q["qid"] not in seen and q["n_answers"] >= 3]; rng.shuffle(Q); B = []
    for q in Q:
        ids = [int(i) for i in dsl.answer(q["program"], df) if df["id"].iloc[int(i)] not in old][:3]
        if len(ids) == 3: B.append({"qid": q["qid"], "query": q["query"], "records": [C.record(df.iloc[i]) for i in ids]})
    B = B[:n_req]; h = {}
    for name, X in (("sentences.jsonl", S), ("requests.jsonl", B)): t = "".join(json.dumps(v, ensure_ascii=False) + "\n" for v in X); (out / name).write_text(t, encoding="utf-8"); h[name] = hashlib.sha256(t.encode()).hexdigest()
    (out / "SHA256.json").write_text(json.dumps(h, indent=1)); print(len(S), "sentences,", len(B), "requests", h)


class Ctx:
    def __init__(self, cfg):
        self.c = yaml.safe_load(open(cfg)); self.out = Path(self.c["results"]); self.out.mkdir(parents=True, exist_ok=True); d = Path(self.c["inputs"])
        for f, v in json.loads((d / "SHA256.json").read_text()).items():
            if hashlib.sha256((d / f).read_bytes()).hexdigest() != v: raise SystemExit(f"{f} differs from the frozen input")
        self.S, self.B = self.read(d / "sentences.jsonl")[:self.c.get("limit_s")], self.read(d / "requests.jsonl")[:self.c.get("limit_r")]
    def read(self, f): return [json.loads(l) for l in open(f, encoding="utf-8")]
    def write(self, name, o):
        f = self.out / name; f.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(o, pd.DataFrame): o.to_csv(f, index=False)
        else: f.write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in o), encoding="utf-8")
        print("wrote", f, flush=True)
    def llm(self, m):
        from .llm import LLM
        return LLM(m, cache=self.out / "llm_cache", workers=self.c["workers"])


def mock(p, s):
    r = random.Random(p + str(s))
    if '"faulty"' in p: return json.dumps({"faulty": r.random() < .3})
    if '"verdict"' in p: return json.dumps({"verdict": r.choice(["supported", "supported", "unsupported", "contradicted"])})
    if p.startswith("Rewrite the sentence"): return p.rsplit("Sentence: ", 1)[1]
    return "The material fits the request. It shows high CO2 uptake. No adsorption data are available."


def author(x, a):
    t = x.llm(x.c["author"]).generate([C.PARA.format(s=q["sentence"]) for q in x.S], .8, list(range(len(x.S))), max_tokens=120, mock_fn=mock)
    x.write("paraphrases.jsonl", [{**q, "sentence": v.strip().strip('"'), "surface": "paraphrase"} for q, v in zip(x.S, t)])


def verdict(arm, rule, llm): return {"planned": C.combine, "judge": lambda r, l: l, "veto": C.combine_veto}[arm](rule, llm)


def check(x, a):
    m = x.llm(a.model); n = tag(a.model); q = x.S + x.read(x.out / "paraphrases.jsonl"); j = C.judge(m, [(c["record"], c["sentence"]) for c in q], mock); o = []
    for c, v in zip(q, j):
        ru = C.check_sentence(c["sentence"], [c["record"]], c["record"])[0]
        o.append({**{k: c[k] for k in ("cid", "label", "kind", "sub", "surface")}, "model": n, "rules": ru, **{k: verdict(k, ru, v) for k in ARMS}})
    x.write(f"sentences/{n}.csv", pd.DataFrame(o))
    J = [(b, k) for b in x.B for k in C.ASKS]; pr = [C.GEN.format(q=b["query"], recs="\n".join(json.dumps(v) for v in b["records"]), ask=C.ASKS[k]) for b, k in J]; recs = [b["records"] for b, _ in J]; Z = {}
    for arm in ARMS:
        def verify(texts, rr, arm=arm):
            rep = [C.check_text(t, r) for t, r in zip(texts, rr)]; v = iter(C.judge(m, [({"materials": r}, s["sentence"]) for R, r in zip(rep, rr) for s in R], mock))
            for R in rep:
                for s in R:
                    w = verdict(arm, s["verdict"], next(v)); w = "unsupported" if w == "invalid" else w
                    if w != "supported" and w != s["verdict"]: s["why"] = ["a stated value or property disagrees with the records" if w == "contradicted" else "the records do not contain evidence for this"]
                    s["verdict"] = w
            return rep
        Z[arm] = C.verify_and_revise(m, verify, pr, recs, mock_fn=mock)
    x.write(f"rationales/{n}.jsonl", [{"model": n, "qid": b["qid"], "ask": k, "records": b["records"], "raw": Z["planned"]["raw"][i], **{arm: Z[arm]["final"][i] for arm in ARMS}} for i, (b, k) in enumerate(J)])


def facts(s, recs, cur):
    """Correct recorded values in a sentence, counted alike for every arm. The suffix only switches off the term-based objection."""
    v, why = C.check_sentence(s + " (unknown)", recs, cur); return len(why) if v == "supported" else 0


def count_facts(text, recs):
    cur, n = None, 0
    for s in C.split_sentences(text): sub = C._subject(s, recs, None); cur = sub[0] if len(sub) == 1 else cur; n += facts(s, recs, cur)
    return n


def audit(x, a):
    m = x.llm(x.c["author"]); Q = x.S + x.read(x.out / "paraphrases.jsonl")
    def ask(items):
        t = m.generate([AUDIT.format(rec=json.dumps(r), s=s) for r, s in items], schema=AUDIT_SCHEMA, max_tokens=20, mock_fn=mock); from .llm import loads
        return [(loads(v) or {}).get("faulty") for v in t], C.judge(m, items, mock)
    b, j = ask([(q["record"], q["sentence"]) for q in Q]); x.write("auditor.csv", pd.DataFrame([{**{k: q[k] for k in ("cid", "label", "kind", "surface")}, "new_prompt": u, "same_prompt": v} for q, u, v in zip(Q, b, j)]))
    o, it = [], []
    for f in sorted((x.out / "rationales").glob("*.jsonl")):
        for r in x.read(f):
            for st in ("raw",) + ARMS:
                cur, base = None, {"model": r["model"], "qid": r["qid"], "ask": r["ask"], "stage": st}; L = C.split_sentences(r[st])
                if not L: o.append({**base, "sentence": "", "facts": 0}); it.append(None)
                for s in L:
                    sub = C._subject(s, r["records"], None); cur = sub[0] if len(sub) == 1 else cur; o.append({**base, "sentence": s, "facts": facts(s, r["records"], cur)}); it.append(({"materials": r["records"]}, s))
    b, j = ask([i for i in it if i]); b, j = iter(b), iter(j)
    for r, i in zip(o, it): r["new_prompt"], r["same_prompt"] = (next(b), next(j)) if i else (None, "empty")
    x.write("audit.csv", pd.DataFrame(o))


def report(x, a):
    B, main = x.c["bootstrap"], tag(x.c["main"]); S = pd.concat([pd.read_csv(f) for f in sorted((x.out / "sentences").glob("*.csv"))]); A = pd.read_csv(x.out / "audit.csv", keep_default_na=False); U = pd.read_csv(x.out / "auditor.csv", keep_default_na=False); out = {"mock": str(x.c["main"]).startswith("mock")}
    L = ["# Confirmation run" + (" (MOCK - NOT A RESULT)" if out["mock"] else ""), "", "## Sentences: accuracy (%)", "", "| Model | Wording | Rules | " + " | ".join(ARMS) + " | veto - judge | veto - planned |", "|" + "---|" * 8]; f1 = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    for (m, su), g in S.groupby(["model", "surface"]):
        ok = {k: 100 * (g[k] == g.label).to_numpy(float) for k in ("rules",) + ARMS}; d = {k: ok["veto"] - ok[k] for k in ("judge", "planned")}; t = {k: boot_ci(v, B) for k, v in d.items()}
        e = {k: {"unsupported missed": 100 * (g[g.kind == "external"][k] == "supported").mean(), "wrong missed": 100 * (g[g.kind == "corrupted"][k] == "supported").mean(), "true blocked": 100 * (g[g.kind == "fact"][k] != "supported").mean(), "disclaimer blocked": 100 * (g[g.kind == "scope"][k] != "supported").mean()} for k in ok}
        out[f"{m}|{su}"] = {"n": len(g), "accuracy": {k: v.mean() for k, v in ok.items()}, "errors": e, "invalid": 100 * (g.judge == "invalid").mean(), **{f"veto-{k}": t[k] for k in t}, **{f"p veto-{k}": sign_flip_p(d[k]) for k in d}}
        L.append(f"| {m} | {su} | " + " | ".join(f"{ok[k].mean():.1f}" for k in ("rules",) + ARMS) + f" | {f1(t['judge'])} | {f1(t['planned'])} |")
    p = out[f"{main}|paraphrase"]; h = holm([p["p veto-judge"], p["p veto-planned"]]); out["primary"] = {"H1 veto beats judge": bool(p["veto-judge"][0] > 0 and h[0] < .05), "H2 veto beats planned": bool(p["veto-planned"][0] > 0 and h[1] < .05), "p (Holm)": list(map(float, h))}
    A["same"] = A.same_prompt.isin(["unsupported", "contradicted"]); A["new"] = A.new_prompt.astype(str) == "True"; key = ["model", "stage", "qid", "ask"]; T = A.groupby(key).agg(same=("same", "any"), new=("new", "any"), facts=("facts", "sum"), empty=("same_prompt", lambda v: (v == "empty").all()))
    L += ["", "## Complete rationales", "", "Faulty share among non-empty texts (%), by auditor instruction. `raw` is the unchecked draft.", "", "| Model | Stage | Same instruction | New instruction | Correct values | Empty (%) |", "|" + "---|" * 6]
    for m in T.index.levels[0]:
        for st in ("raw",) + ARMS: g = T.loc[m, st]; h_ = g[~g["empty"]]; v = {k: boot_ci(100 * h_[k].astype(float), B, groups=h_.index.get_level_values(0)) for k in ("same", "new")}; out[f"{m}|{st}"] = {**v, "facts": g.facts.mean(), "empty": 100 * g["empty"].mean()}; L.append(f"| {m} | {st} | " + " | ".join(f"{v[k][0]:.1f} [{v[k][1]:.1f}, {v[k][2]:.1f}]" for k in v) + f" | {g.facts.mean():.2f} | {100*g['empty'].mean():.1f} |")
        for k in ("same", "new"):
            for ref in ("planned", "judge"):
                # paired over texts; an empty text is not usable and counts as a failure on either side
                z = {st: (T.loc[m, st][k] | T.loc[m, st]["empty"]).astype(float) for st in ("veto", ref)}; dl = 100 * (z["veto"] - z[ref]); out[f"{m}|{k}|veto-{ref}"] = boot_ci(dl, B, groups=dl.index.get_level_values(0))
    t = {k: out[f"{main}|{k}|veto-planned"] for k in ("same", "new")}; out["primary"]["H3 rationales not worse (margin 5 points)"] = bool(t["new"][2] < x.c["margin"]); out["primary"]["H3 difference"] = t
    L += ["", f"Main model, veto minus planned (faulty or empty): {f1(t['new'])} points with the new instruction, {f1(t['same'])} with the old one.", "", "## Error of the auditor on labelled sentences (%)", "", "| Wording | Instruction | Faulty sentences missed | Correct sentences flagged |", "|" + "---|" * 4]
    for su, g in U.groupby("surface"):
        bad = g.label != "supported"
        for k, v in (("same", g.same_prompt.isin(["unsupported", "contradicted"])), ("new", g.new_prompt.astype(str) == "True")): out[f"auditor|{su}|{k}"] = {"missed": 100 * (~v[bad]).mean(), "false alarm": 100 * v[~bad].mean()}; L.append(f"| {su} | {k} | {100*(~v[bad]).mean():.1f} | {100*v[~bad].mean():.1f} |")
    L += ["", "## Pre-specified decisions", ""] + [f"- {k}: **{'confirmed' if v else 'not confirmed'}**" for k, v in out["primary"].items() if isinstance(v, bool)]
    (x.out / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8"); (x.out / "summary.json").write_text(json.dumps(out, indent=1, default=float)); print("\n".join(L))


STAGES = {"author": author, "check": check, "audit": audit, "report": report}
def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="config/confirm.yaml"); p.add_argument("stage", choices=list(STAGES)); p.add_argument("--model"); a = p.parse_args(); t = time.time(); STAGES[a.stage](Ctx(a.config), a); print(f"[{a.stage}] {time.time() - t:.0f} s", flush=True)
if __name__ == "__main__": main()
