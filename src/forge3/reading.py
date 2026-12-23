"""Blinded human reading of rationale sentences (reading/PROTOCOL.md).
python -m forge3.reading build                      draws the sample; run once, before any reading
python -m forge3.reading analyse answers_*.csv      weighted estimates, one block per reader, agreement between readers"""
import json, random, sys
from pathlib import Path
import numpy as np, pandas as pd
from . import claims as C

ROOT = Path(__file__).resolve().parents[2]; R, OUT, MODEL = ROOT / "results/confirm", ROOT / "reading", "Qwen3-14B"
# cell = (flagged with the checker's definition, flagged with the stricter instruction)
PLAN = {"veto": {(0, 0): 45, (0, 1): 55, (1, 0): 8, (1, 1): 17}, "raw": {(0, 0): 18, (0, 1): 14, (1, 0): 5, (1, 1): 18}}
REPEATS, SEED, CODES = 20, 20261224, ("correct", "wrong", "claim", "hedged", "unsure")


def frame():
    a = pd.read_csv(R / "audit.csv", keep_default_na=False); a = a[(a.model == MODEL) & a.stage.isin(PLAN)].copy(); a["pos"] = a.groupby(["stage", "qid", "ask"]).cumcount(); a = a[a.sentence != ""]
    a["same"] = a.same_prompt.isin(["unsupported", "contradicted"]).astype(int); a["new"] = (a.new_prompt.astype(str) == "True").astype(int); return a.reset_index(drop=True)


def build():
    if (OUT / "key/key.csv").exists(): raise SystemExit("The sample exists already. It must not be redrawn.")
    a = frame(); T = {(r["qid"], r["ask"]): r for r in map(json.loads, open(R / f"rationales/{MODEL}.jsonl", encoding="utf-8"))}; Q = {q["qid"]: q["query"] for q in map(json.loads, open(ROOT / "confirm/inputs/requests.jsonl", encoding="utf-8"))}
    rng = random.Random(SEED); used, pick = set(), []
    for st, cells in PLAN.items():                       # rare cells first; at most one sentence per rationale
        for cell, n in sorted(cells.items(), key=lambda c: ((a.stage == st) & (a.same == c[0][0]) & (a.new == c[0][1])).sum()):
            ix = list(a.index[(a.stage == st) & (a.same == cell[0]) & (a.new == cell[1])]); rng.shuffle(ix); k = 0
            for i in ix:
                t = (a.qid[i], a.ask[i])
                if t in used: continue
                used.add(t); pick.append(i); k += 1
                if k == n: break
            assert k == n, (st, cell, k)
    rng.shuffle(pick); seq = [(i, 0) for i in pick]
    for i in rng.sample(pick[:80], REPEATS): seq.insert(rng.randint(seq.index((i, 0)) + 70, len(seq)), (i, 1))
    items, key = [], []
    for n, (i, rep) in enumerate(seq, 1):
        r = a.loc[i]; t = T[r.qid, r.ask]; S = C.split_sentences(t[r.stage]); assert S[r.pos] == r.sentence
        items.append({"n": n, "request": Q[r.qid], "question": C.ASKS[r.ask], "records": t["records"], "text": S, "target": int(r.pos)})
        key.append({"n": n, "source": int(i), "repeat": rep, "stage": r.stage, "same": r.same, "new": r.new, "qid": r.qid, "ask": r.ask})
    (OUT / "key").mkdir(parents=True, exist_ok=True); pd.DataFrame(key).to_csv(OUT / "key/key.csv", index=False)
    page = (OUT / "template.html").read_text(encoding="utf-8").replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")); (OUT / "reading_sheet.html").write_text(page, encoding="utf-8"); print(len(items), "items,", len(pick), "different sentences")


def estimate(k, a, y, B=4000, seed=0):
    """Stratified estimates. y: 1 faulty, 0 not. Jeffreys posterior in every cell, weighted by the cell size in the whole run."""
    g = np.random.default_rng(seed); D, N, out = {}, {}, {}
    for st, cells in PLAN.items():
        for c in cells:
            m = (k.stage == st) & (k.same == c[0]) & (k.new == c[1]); s, n = y[m].sum(), m.sum(); D[st, c] = g.beta(s + .5, n - s + .5, B); N[st, c] = int(((a.stage == st) & (a.same == c[0]) & (a.new == c[1])).sum()); D[st, c, "p"] = s / max(n, 1)
    q = lambda p, d: [100 * float(p), *(100 * np.quantile(d, [.025, .975])).tolist()]
    mix = lambda st, sel, w: sum(N[st, c] * w(c) for c in PLAN[st] if sel(c)) / sum(N[st, c] for c in PLAN[st] if sel(c))
    for st, nm in (("raw", "draft"), ("veto", "checked")):
        pt, dr = (lambda c: D[st, c, "p"]), (lambda c: D[st, c]); al = lambda c: True; out[f"{nm}: faulty sentences"] = q(mix(st, al, pt), mix(st, al, dr))
        for j, au in ((0, "checker's definition"), (1, "stricter instruction")):
            f = lambda w, hit: sum(N[st, c] * w(c) for c in PLAN[st] if c[j] == hit)
            g_ = lambda w, hit: sum(N[st, c] * (1 - w(c)) for c in PLAN[st] if c[j] == hit)
            with np.errstate(all="ignore"): out[f"{nm}: faulty sentences missed, {au}"] = q(f(pt, 0) / max(f(pt, 0) + f(pt, 1), 1e-9), f(dr, 0) / (f(dr, 0) + f(dr, 1))); out[f"{nm}: correct sentences flagged, {au}"] = q(g_(pt, 1) / max(g_(pt, 0) + g_(pt, 1), 1e-9), g_(dr, 1) / (g_(dr, 0) + g_(dr, 1)))
        # texts: 1 - product over sentences of (1 - fault rate of their cell); assumes independence within a text
        h = a[a.stage == st]; cnt = h.groupby(["qid", "ask", "same", "new"]).size().unstack(["same", "new"], fill_value=0); L = lambda w: np.mean([1 - np.prod([(1 - w(c)) ** row[c] for c in cnt.columns], axis=0) for _, row in cnt.iterrows()], axis=0)
        out[f"{nm}: rationales with a faulty sentence (model-based)"] = q(L(pt), L(dr))
    return out


def kappa(u, v):
    u, v = np.asarray(u), np.asarray(v); L = set(u) | set(v); po = (u == v).mean(); pe = sum((u == l).mean() * (v == l).mean() for l in L); return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def analyse(files, key=None):
    a = frame(); K = pd.read_csv(key or OUT / "key/key.csv"); A, L = {}, ["# Blinded reading", ""]
    for f in files:
        d = pd.read_csv(f, keep_default_na=False).set_index("n").answer; assert set(d) <= set(CODES), f"unknown or missing answers in {f}"
        k = K.assign(ans=K.n.map(d)); miss = int(k.ans.isna().sum())
        if miss: raise SystemExit(f"{f}: {miss} sentences are not answered")
        nm = Path(f).stem; A[nm] = k; one = k[k.repeat == 0].reset_index(drop=True); two = k[k.repeat == 1].merge(one[["source", "ans"]], on="source"); L += [f"## {nm}", "", "Answers: " + ", ".join(f"{c} {int((one.ans == c).sum())}" for c in CODES), f"Repeated sentences answered alike: {int((two.ans_x == two.ans_y).sum())} of {len(two)}", "", "| Estimate (%) | Clear faults | Including hedged claims |", "|---|---|---|"]
        E = [estimate(one, a, one.ans.isin(s).to_numpy(int)) for s in (("wrong", "claim"), ("wrong", "claim", "hedged"))]; L += [f"| {n} | " + " | ".join(f"{e[n][0]:.1f} [{e[n][1]:.1f}, {e[n][2]:.1f}]" for e in E) + " |" for n in E[0]]
        if (one.ans == "unsure").any(): hi = estimate(one, a, one.ans.isin(("wrong", "claim", "hedged", "unsure")).to_numpy(int)); L += ["", "Unsure counts as not faulty above. Counted as faulty: " + "; ".join(f"{n} {hi[n][0]:.1f}" for n in hi if "missed" not in n and "flagged" not in n)]
        L.append("")
    n = list(A)
    for i in range(len(n)):
        for j in range(i): u, v = (A[z][A[z].repeat == 0].ans for z in (n[j], n[i])); s = ("wrong", "claim", "hedged"); L.append(f"Agreement {n[j]} / {n[i]}: kappa {kappa(u, v):.2f} on all answers, {kappa(u.isin(s), v.isin(s)):.2f} on faulty (including hedged) or not")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if sys.argv[1] == "build": build()
    else: t = analyse(sys.argv[2:]); (OUT / "READING_RESULT.md").write_text(t, encoding="utf-8"); print(t)
