"""Natural language -> typed program: released parser, full rule parser, LLM parser, execution consensus."""
from __future__ import annotations
import json, re
from collections import Counter
from . import dsl
from .benchmark import METAL_NAMES
from .data import PORE_EDGES
from .llm import loads

REFUSE_ALL = {"where": None, "order_by": None, "unsupported": []}


def legacy_parse(q):
    """The three-rule parser of the previous FORGE release, kept unchanged as a baseline."""
    t, a = f" {q.lower()} ", []
    for sym, keys in {"Cu": ["copper", " cu ", "cu-", "(cu", "cu,"], "Zn": ["zinc", " zn ", "zn-", "(zn", "zn,"]}.items():
        if any(k in t for k in keys): a.append({"field": "metals", "op": "contains", "value": [sym]})
    if "large pore" in t or "large-pore" in t: a.append({"field": "pore_class", "op": "in", "value": ["large"]})
    if "open metal sites" in t or re.search(r"\boms\b", t): a.append({"field": "OMS", "op": "==", "value": True})
    return {"where": {"and": a} if a else None, "order_by": None, "unsupported": []}


# ---------- deterministic parser over the whole schema ----------
_F = [("PLD", r"pore[- ]limiting diameter|limiting pore diameter|pore window|\bpld\b"), ("LCD", r"largest cavity diameter|biggest cavity|cavity diameter|\blcd\b"),
      ("density", r"(?:crystal |framework )?density"), ("ASA", r"(?:accessible |gravimetric )?surface area"), ("VF", r"(?:accessible )?void fraction|porosity")]
_NUM = r"(\d+(?:\.\d+)?)"
_CMP = [(">=", r"at least|no smaller than|no less than|minimum of|>="), ("<=", r"at most|not exceeding|no more than|no larger than|<="),
        (">", r"above|greater than|over|more than|exceeding|larger than|>"), ("<", r"below|under|less than|smaller than|<")]
_NEG = r"(?:not containing|not based on|without any|without|free of|excluding|exclude|no|lacking|not in|except)\s+(?:the\s+|any\s+)?"
_UNS = {"co2_uptake": r"co2 uptake|of co2 at|adsorb at least", "methane_uptake": r"methane (?:working|uptake|capacity)|v/v", "gas_selectivity": r"selectivity",
        "heat_of_adsorption": r"heat of adsorption|kj/mol", "thermal_stability": r"decomposition temperature|degrees c|thermally stable|survive heating",
        "water_stability": r"humid|boiling water|water[- ]stable|moisture", "band_gap": r"band ?gap|\bev\b", "synthesis_yield": r"yield", "cost": r"cost|dollar|cheap",
        "toxicity": r"toxic", "topology": r"topology", "linker": r"linker|terephthalate"}


def rule_parse(q):
    t = q.lower().replace("å", "angstrom")
    if " either " in t and ", or " in t:
        a, b = re.split(r" either ", q, maxsplit=1, flags=re.I)[1].split(", or ", 1); parts = [rule_parse("x " + s)["where"] for s in (a, b)]
        if all(parts): return dsl.validate({"where": {"or": parts}, "order_by": None, "unsupported": []})
    order = None; m = re.search(r",? (?:ordered|ranked|sorted) by (.*)$", t)
    if m:
        for f, pat in _F:
            if re.search(pat, m.group(1)): order = {"field": f, "dir": "desc" if re.search(r"highest first|from highest|descending|largest first", m.group(1)) else "asc"}; break
        t = t[:m.start()]
    out, sym = [], {**{n: s for s, n in METAL_NAMES.items()}, "aluminum": "Al"}
    raw = q[:len(t)]; hits = [(m.start(), sym[m.group(0)]) for m in re.finditer("|".join(sym), t)]
    hits += [(m.start(), m.group(1)) for m in re.finditer(r"(?<![A-Za-z0-9/])(" + "|".join(METAL_NAMES) + r")(?![A-Za-z0-9/])", raw) if raw[m.start():m.start() + 2] != "In " or m.start() > 0]
    neg = [(p, s) for p, s in hits if re.search(_NEG + r"$", t[:p])]; pos = sorted(h for h in hits if h not in neg)
    out += [{"not": {"field": "metals", "op": "contains", "value": [s]}} for _, s in neg]
    if pos:
        joined = len(pos) > 1 and re.search(r"\bor\b", t[pos[0][0]:pos[-1][0]])
        out.append({"field": "metals", "op": "contains_any" if joined else "contains", "value": sorted({s for _, s in pos})})
    m = re.search(r"(?:excluding|not in|exclude)\s+(?:the\s+)?((?:small|medium|large|nonporous)(?: or (?:small|medium|large))*)[- ]pore", t)
    if m: out.append({"not": {"field": "pore_class", "op": "in", "value": re.findall("|".join(PORE_EDGES), m.group(1))}})
    else:
        m = re.search(r"((?:small|medium|large|nonporous)(?: or (?:small|medium|large))*)[- ]pore", t)
        if m: out.append({"field": "pore_class", "op": "in", "value": re.findall("|".join(PORE_EDGES), m.group(1))})
    if re.search(r"coordinatively saturated|(?:without|lacking|no) open metal|(?:without|lacking|no) oms", t): out.append({"field": "OMS", "op": "==", "value": False})
    elif re.search(r"open metal|\boms\b|unsaturated metal", t): out.append({"field": "OMS", "op": "==", "value": True})
    for f, pat in _F:
        g = lambda v, u: round(float(v) * (10 if u == "nm" else 1), 4)
        m = re.search(rf"(top|lowest|bottom) {_NUM}% of the database by (?:{pat})", t)
        if m: out.append({"field": f, "op": "top_fraction" if m.group(1) == "top" else "bottom_fraction", "value": float(m.group(2)) / 100}); continue
        m = re.search(rf"(?:{pat}) between {_NUM} and {_NUM}\s*(nm)?", t)
        if m: out.append({"field": f, "op": "between", "value": [g(m.group(1), m.group(3)), g(m.group(2), m.group(3))]}); continue
        m = re.search(rf"(?:{pat}) (?:of )?{_NUM}\s*(nm|angstrom|g/cm3|m2/g)? or (more|less)", t)
        if m: out.append({"field": f, "op": ">=" if m.group(3) == "more" else "<=", "value": g(m.group(1), m.group(2))}); continue
        for op, c in _CMP:
            m = re.search(rf"(?:{pat}) (?:of |is )?(?:{c}) {_NUM}\s*(nm)?", t)
            if m: out.append({"field": f, "op": op, "value": g(m.group(1), m.group(2))}); break
    p = {"where": {"and": out} if out else None, "order_by": order, "unsupported": [k for k, v in _UNS.items() if re.search(v, t)][:1]}
    try: return dsl.validate(p)
    except dsl.ProgramError: return None


# ---------- LLM parser ----------
PROMPT = """You translate a materials scientist's request into a JSON program over a table of metal-organic frameworks.

Columns:
- metals: set of element symbols. ops: "contains" (all listed present), "contains_any" (at least one present), "only" (exactly this set). value: list of symbols.
- OMS: boolean, open (coordinatively unsaturated) metal sites. op "==".
- PLD: pore limiting diameter, angstrom. LCD: largest cavity diameter, angstrom. density: g/cm3. ASA: accessible surface area, m2/g. VF: void fraction, 0-1.
  ops: ">=", "<=", ">", "<", "between" (value [low, high]), "top_fraction" / "bottom_fraction" (value 0-1, relative to the whole database).
- pore_class: op "in", value: list from "nonporous" (PLD<=2.4), "small" (2.4-4.4), "medium" (4.4-5.9), "large" (>5.9).

Program: {{"where": node or null, "order_by": {{"field": numeric column, "dir": "asc" or "desc"}} or null, "unsupported": [..]}}
node: {{"and":[..]}}, {{"or":[..]}}, {{"not": node}} or {{"field":..,"op":..,"value":..}}.

Rules:
1. Encode every constraint that is stated and nothing that is not. Convert units to the column's unit (1 nm = 10 angstrom).
2. If the request FILTERS on a property that has no column, list it in "unsupported", using these names: {uns}.
3. A stated purpose or later use ("for CO2 capture screening", "before running DFT") is not a filter: ignore it and leave "unsupported" empty.
4. Contradictory constraints are still encoded literally.

Request: Zinc or cobalt frameworks lacking open metal sites with cavities bigger than 1.2 nm, for hydrogen storage tests.
{{"where":{{"and":[{{"field":"metals","op":"contains_any","value":["Zn","Co"]}},{{"field":"OMS","op":"==","value":false}},{{"field":"LCD","op":">","value":12}}]}},"order_by":null,"unsupported":[]}}
Request: Which iron MOFs outside the small-pore class have a xenon uptake over 2 mmol/g and pcu topology?
{{"where":{{"and":[{{"field":"metals","op":"contains","value":["Fe"]}},{{"not":{{"field":"pore_class","op":"in","value":["small"]}}}}]}},"order_by":null,"unsupported":["topology"]}}
Request: Densest 10% of the database that contain silver, sorted by void fraction starting with the smallest.
{{"where":{{"and":[{{"field":"density","op":"top_fraction","value":0.1}},{{"field":"metals","op":"contains","value":["Ag"]}}]}},"order_by":{{"field":"VF","dir":"asc"}},"unsupported":[]}}

Return only the JSON program.
Request: {q}
"""
REPAIR = "\nYour previous program was rejected: {err}\nPrevious program: {prev}\nReturn a corrected JSON program."


def prompt(q): return PROMPT.format(q=q, uns=", ".join(dsl.UNSUPPORTED))


def _check(text):
    p = loads(text)
    if p is None: return None, "not valid JSON"
    try: return dsl.validate(p), None
    except (dsl.ProgramError, TypeError, AttributeError) as e: return None, str(e)


def llm_parse(llm, queries, temperature=0.0, seeds=None, repairs=2, mock_fn=None):
    """Returns (programs or None, number of repair rounds used)."""
    seeds = seeds or [0] * len(queries); P = [prompt(q) for q in queries]
    txt = llm.generate(P, temperature, seeds, dsl.SCHEMA, mock_fn=mock_fn); res = [_check(t) for t in txt]; used = [0] * len(P)
    for k in range(1, repairs + 1):
        bad = [i for i, (p, _) in enumerate(res) if p is None]
        if not bad: break
        new = llm.generate([P[i] + REPAIR.format(err=res[i][1], prev=txt[i][:600]) for i in bad], temperature, [seeds[i] + 1000 * k for i in bad], dsl.SCHEMA, mock_fn=mock_fn)
        for i, t in zip(bad, new): txt[i], res[i], used[i] = t, _check(t), k
    return [p for p, _ in res], used


def consensus(programs, df, weights=None):
    """Largest denotation class wins. Confidence = its share of all votes (invalid programs count against it)."""
    weights = weights or [1.0] * len(programs); c, rep = Counter(), {}
    for p, w in zip(programs, weights):
        if p is None: continue
        d = dsl.denotation(p, df); c[d] += w; rep.setdefault(d, p)
    if not c: return None, 0.0
    d, w = max(c.items(), key=lambda kv: kv[1]); return rep[d], w / sum(weights)


def score(pred, gold, df):
    """exact denotation match, F1 of answer sets, whether the system refused, wrongly answered."""
    import numpy as np
    ref, gref = pred is None or bool(pred["unsupported"]), bool(gold["unsupported"])
    exact = (not ref and not gref and dsl.denotation(pred, df) == dsl.denotation(gold, df)) or (gref and pred is not None and ref)
    if gref or ref: f1 = float(gref and ref)
    else:
        a, b = dsl.execute(pred["where"], df)[0], dsl.execute(gold["where"], df)[0]; t = int((a & b).sum())
        f1 = 1.0 if not a.any() and not b.any() else 2 * t / max(1, int(a.sum() + b.sum()))
    return {"exact": float(exact), "f1": float(f1), "refused": float(ref), "should_refuse": float(gref), "unsafe": float(gref and not ref), "over_refusal": float(ref and not gref)}
