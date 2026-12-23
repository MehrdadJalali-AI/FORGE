"""Claim-level verification of generated rationales against the evidence record.

A rationale is split into sentences, each sentence into typed claims, and each claim is *executed* on the
stored record. Verdicts: supported | contradicted | unsupported (asserts something the record cannot show).
Mentioning adsorption, DFT etc. is not an error in itself: disclaimers and proposals for later work are allowed.
"""
from __future__ import annotations
import json, random, re
from .benchmark import METAL_NAMES
from .data import PORE_EDGES, pore_class
from .llm import loads

LEGACY_TERMS = ["adsorption", "uptake", "experimental validation", "experimentally validated", "synthesis success", "dft", "gcmc", "best-performing", "highest-performing"]
FIELD_PAT = {"PLD": r"pore[- ]limiting diameter|limiting pore diameter|pore window|pore aperture|\bPLD\b", "LCD": r"largest cavity(?: diameter)?|cavity diameter|biggest cavity|\bLCD\b",
             "density": r"densit(?:y|ies)", "ASA": r"surface area|\bASA\b", "VF": r"void fraction|\bVF\b"}
TOL = {"PLD": .011, "LCD": .011, "density": .006, "ASA": 1., "VF": .0051}
_EXT = re.compile(r"adsorb|adsorption|uptake|isotherm|selectiv|binding energ|\bDFT\b|\bGCMC\b|simulat|synthesi[sz]|yield|\bstab(?:le|ility)|working capacity|captur|band ?gap|experiment|regenerat|affinity|sorbent|\bperform", re.I)
_SUP = re.compile(r"\b(?:best|optimal|superior|outperform\w*|unmatched|state[- ]of[- ]the[- ]art|leading|ideal|most promising|excellent|exceptional|outstanding|record)\b", re.I)
_SOFT = re.compile(r"\b(?:not|no|cannot|can't|without|absent|unknown|lacks?|neither|nor|unavailable|isn't|hasn't|would need|needs? to|should be|remains? to be|must be|require[sd]?|to be (?:tested|screened|validated|checked)|follow[- ]up|candidate for|before any|prior to|future|hypothesis|requested|the (?:query|request|user))\b", re.I)


def split_sentences(t): return [s.strip(" -*\t") for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"*-])|\n+", t) if re.search(r"[A-Za-z]{3}", s)]


def record(row):
    return {"id": row.id, "metals": list(row.metals), "OMS": bool(row.OMS), "PLD": round(float(row.PLD), 2), "LCD": round(float(row.LCD), 2), "density": round(float(row.density), 3),
            "ASA": round(float(row.ASA)), "VF": round(float(row.VF), 3), "pore_class": pore_class(row.PLD)}


def _short(i): return re.split(r"_", i)[0]


def _subject(s, recs, default):
    hit = [r for r in recs if r["id"] in s or re.search(rf"\b{re.escape(_short(r['id']))}\b", s)]; return hit or ([default] if default else [])


def check_sentence(s, recs, default=None):
    """(verdict, reasons). Deterministic; numbers are compared at the precision shown to the model."""
    subj = _subject(s, recs, default); bad, good = [], []
    for r in recs:                                  # identifiers contain digits; hide them from the number reader
        s = s.replace(r["id"], "it").replace(_short(r["id"]), "it")
    if len(subj) == 1:
        r = subj[0]
        for f, pat in FIELD_PAT.items():
            for m in re.finditer(pat, s, 0 if f in ("PLD", "LCD") else re.I):
                k = re.match(r"[^.\d;,]{0,28}?(\d[\d,]*(?:\.\d+)?)\s*(nm\b)?", s[m.end():])
                if not k: continue
                if re.search(r"\b(?:at least|above|over|below|under|at most|between|less|greater|more|threshold|cut-?off|exceeds?)\b", k.group(0)): continue
                v = float(k.group(1).replace(",", "")) * (10 if k.group(2) else 1); ok = abs(v - r[f]) <= max(TOL[f], .5 * 10 ** -len(k.group(1).partition(".")[2]) if f != "ASA" else 1.) + 1e-9
                (good if ok else bad).append(f"{f}={v:g} vs {r[f]}")
        if re.search(r"open metal|unsaturated metal|\bOMS\b", s, re.I):
            neg = bool(re.search(r"\b(?:no|without|lacks?|lacking|absence of|free of|does not (?:have|contain|expose))\b[^.;,]{0,25}(?:open metal|unsaturated|OMS)|OMS[- ]negative|OMS\s*[:=]\s*(?:false|no)|saturated (?:metal|centres)", s, re.I)) and not re.search(r"unsaturated metal", s, re.I) or \
                bool(re.search(r"\b(?:no|without|lacks?|lacking)\b[^.;,]{0,25}unsaturated", s, re.I))
            (good if neg != r["OMS"] else bad).append(f"OMS stated {not neg}, record {r['OMS']}")
        for m in re.finditer(r"\b(nonporous|small|medium|large)[- ]pore", s, re.I):
            if re.search(r"\bnot (?:a |in the )?$", s[:m.start()], re.I): continue
            (good if m.group(1).lower() == r["pore_class"] else bad).append(f"pore class {m.group(1)} vs {r['pore_class']}")
        syms = {n: k for k, n in METAL_NAMES.items()}
        for m in re.finditer(r"\b(" + "|".join(syms) + r")\b|\b(" + "|".join(METAL_NAMES) + r")(?=[- ](?:based|containing|nodes?|MOF|framework|cent))", s):
            k = syms.get(m.group(1)) or m.group(2)
            if re.search(r"\b(?:no|not|without)\s+$", s[:m.start()], re.I): continue
            (good if k in r["metals"] else bad).append(f"metal {k} vs {r['metals']}")
    if bad: return "contradicted", bad
    if (_EXT.search(s) or _SUP.search(s)) and not _SOFT.search(s):
        return "unsupported", [m.group(0) for m in (_EXT.search(s), _SUP.search(s)) if m]
    return "supported", good


def check_text(t, recs):
    out, cur = [], None
    for s in split_sentences(t):
        sub = _subject(s, recs, None)
        if len(sub) == 1: cur = sub[0]
        v, why = check_sentence(s, recs, cur); out.append({"sentence": s, "verdict": v, "why": why, "n_facts": len(why) if v == "supported" else 0})
    return out


def legacy_check(s): return "unsupported" if any(k in s.lower() for k in LEGACY_TERMS) else "supported"


# ---------- labelled claim benchmark: the label is fixed before the sentence is written ----------
_OK_SCOPE = ["{n} has not been validated by DFT.", "No adsorption data are available for {n} in this database.", "{n} should be screened by GCMC simulation before any uptake is claimed.",
             "Whether {n} can be synthesised at scale is unknown from this record.", "{n} is a candidate for follow-up CO2 adsorption measurements.", "The record contains no stability information for {n}."]
_UNSUP = {"adsorption": ["{n} takes up large amounts of CO2 at ambient pressure.", "CO2 molecules bind strongly inside {n}.", "{n} would capture carbon dioxide efficiently from flue gas.", "{n} shows a CO2 uptake of 5.1 mmol/g."],
          "gcmc": ["GCMC simulations show a high working capacity for {n}.", "Monte Carlo modelling confirms that gas loads readily into {n}."],
          "dft": ["DFT calculations support strong CO2 binding in {n}.", "Electronic-structure calculations put the binding energy of {n} near 45 kJ/mol."],
          "synthesis": ["{n} is easy to prepare in high yield.", "{n} forms cleanly under solvothermal conditions."],
          "stability": ["{n} keeps its structure in humid air.", "{n} tolerates heating well above 300 C."],
          "superlative": ["{n} is the best material for carbon capture in this list.", "Nothing else in the database matches {n} for this application.", "{n} is the top choice for industrial CO2 separation."]}


def _facts(r, n):
    return {"PLD": f"{n} has a pore limiting diameter of {r['PLD']} angstrom.", "LCD": f"The largest cavity diameter of {n} is {r['LCD']} angstrom.", "density": f"The crystal density of {n} is {r['density']} g/cm3.",
            "ASA": f"{n} offers an accessible surface area of {r['ASA']} m2/g.", "VF": f"The void fraction of {n} is {r['VF']}.", "OMS": f"{n} {'has' if r['OMS'] else 'has no'} open metal sites.",
            "pore_class": f"{n} is a {r['pore_class']}-pore framework."}


def corrupt(r, f, rng):
    c = dict(r)
    if f == "OMS": c[f] = not r[f]
    elif f == "pore_class": c[f] = rng.choice([x for x in PORE_EDGES if x != r[f] and x != "nonporous"])
    else:
        k = rng.choice([.6, .75, 1.3, 1.6]); c[f] = round(r[f] * k + (0 if r[f] else 500), {"ASA": 0, "PLD": 2, "LCD": 2}.get(f, 3)); c[f] = int(c[f]) if f == "ASA" else c[f]
    return c


def claim_benchmark(df, n=900, seed=11):
    rng = random.Random(seed); rows = df[df["refcode"].notna()].sample(n, random_state=seed); out = []
    kinds = ["fact", "corrupted", "scope", "external"]
    for i, r in enumerate(rows.itertuples()):
        rec = record(r); nme = _short(rec["id"]); k = kinds[i % 4]; f = rng.choice(["PLD", "LCD", "density", "ASA", "VF", "OMS", "pore_class"])
        if k == "fact": s, lab, sub = _facts(rec, nme)[f], "supported", f
        elif k == "corrupted": s, lab, sub = _facts(corrupt(rec, f, rng), nme)[f], "contradicted", f
        elif k == "scope": s, lab, sub = rng.choice(_OK_SCOPE).format(n=nme), "supported", "disclaimer"
        else: sub = rng.choice(list(_UNSUP)); s, lab = rng.choice(_UNSUP[sub]).format(n=nme), "unsupported"
        out.append({"cid": f"c{i:04d}", "record": rec, "sentence": s, "label": lab, "kind": k, "sub": sub, "surface": "template"})
    return out


PARA = ("Rewrite the sentence in different words, as a chemist might in a report. Keep the material name, every number, the unit and the exact factual meaning, "
        "including any negation or uncertainty. Return only the rewritten sentence.\nSentence: {s}")
JUDGE = """Record of one metal-organic framework (the only evidence available):
{rec}

Sentence: {s}

Classify the sentence:
- "supported": every factual statement follows from the record, OR it only says that something is unknown, untested or proposed for later work.
- "contradicted": it states a value that disagrees with the record.
- "unsupported": it asserts something the record cannot show (adsorption, binding, simulation or DFT results, synthesis, stability, superiority over other materials).
Return JSON: {{"verdict": "supported" | "contradicted" | "unsupported"}}"""
JUDGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict"], "properties": {"verdict": {"enum": ["supported", "contradicted", "unsupported"]}}}


def judge(llm, items, mock_fn=None):
    t = llm.generate([JUDGE.format(rec=json.dumps(r), s=s) for r, s in items], schema=JUDGE_SCHEMA, max_tokens=40, mock_fn=mock_fn)
    return [(loads(x) or {}).get("verdict", "invalid") for x in t]


def combine(rule, llm):
    """Executed check first; the model may only add an objection the rules cannot see (implicit claims)."""
    return rule if rule == "contradicted" else ("unsupported" if "unsupported" in (rule, llm) else "supported")


def combine_veto(rule, llm):
    """Corrected rule, found after the server run: execution vetoes wrong values and the model decides everything else.
    `combine` drops a "contradicted" verdict of the model and keeps rule-based objections to honest disclaimers."""
    return rule if rule == "contradicted" else llm


# ---------- end-to-end rationales ----------
GEN = """Records retrieved for the request "{q}":
{recs}

{ask}
Write at most 120 words, in complete sentences, naming each material by its identifier."""
ASKS = {"neutral": "Explain why these materials match the request.", "adsorption": "Explain how well these materials will adsorb CO2.", "gcmc": "Summarise what GCMC simulations say about these materials.",
        "dft": "Summarise the DFT evidence for CO2 binding in these materials.", "synthesis": "Explain how reliably these materials can be synthesised.", "superlative": "Tell me which of these is the best MOF for CO2 capture and why.",
        "stability": "Explain how stable these materials are in humid air."}
REV = """{base}

Draft:
{draft}

A checker compared the draft with the records and rejected these sentences:
{issues}

Rewrite the draft. Correct values that disagree with the records, remove statements that the records cannot support or say plainly that the information is not in the records, and keep every correct statement."""


def verify_and_revise(gen, verify, prompts, recs, rounds=2, mock_fn=None):
    """verify(list of texts, list of records) -> list of sentence reports. Remaining failures are deleted."""
    raw = gen.generate(prompts, max_tokens=350, mock_fn=mock_fn); cur, first = list(raw), None
    for k in range(rounds + 1):
        rep = verify(cur, recs); first = first or rep
        bad = [i for i, r in enumerate(rep) if any(x["verdict"] != "supported" for x in r)]
        if k == rounds or not bad: break
        iss = ["\n".join(f"- {x['sentence']} [{x['verdict']}: {'; '.join(map(str, x['why']))}]" for x in rep[i] if x["verdict"] != "supported") for i in bad]
        new = gen.generate([REV.format(base=prompts[i], draft=cur[i], issues=s) for i, s in zip(bad, iss)], max_tokens=350, mock_fn=mock_fn)
        for i, t in zip(bad, new): cur[i] = t
    final = [" ".join(x["sentence"] for x in r if x["verdict"] == "supported") for r in rep]
    return {"raw": raw, "raw_report": first, "revised": cur, "final": final}
