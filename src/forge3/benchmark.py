"""Benchmark with labels known by construction.

A typed program is sampled first, its answer is obtained by execution, and only then is it
verbalised. No human or model relevance judgement is involved. Families are chosen so that
several cannot be solved by keyword matching (negation, disjunction, unit conversion, purpose
mentions that must NOT trigger refusal, attributes that are absent from the corpus).
"""
from __future__ import annotations
import random, re
import numpy as np
from . import dsl
from .data import PORE_EDGES

METAL_NAMES = {"Cu": "copper", "Zn": "zinc", "Cd": "cadmium", "Co": "cobalt", "Mn": "manganese", "Ag": "silver", "Ni": "nickel",
               "Fe": "iron", "Eu": "europium", "Tb": "terbium", "In": "indium", "Gd": "gadolinium", "Al": "aluminium", "Mg": "magnesium",
               "La": "lanthanum", "Mo": "molybdenum", "Zr": "zirconium", "Ca": "calcium", "Cr": "chromium", "V": "vanadium"}
METALS = list(METAL_NAMES)
FAMILIES = ["conjunction", "threshold", "negation", "disjunction", "units", "quantile", "ranking", "nested", "purpose", "unanswerable", "contradiction"]
PURPOSES = ["for CO2 capture screening", "to shortlist for methane storage simulations", "as a starting point for a DFT study",
            "for a later adsorption campaign", "that I can pass on to the synthesis team", "for GCMC calculations next week"]
UNS_PHRASES = {
    "co2_uptake": ["with a CO2 uptake above 4 mmol/g", "that adsorb at least 100 cm3/g of CO2 at 1 bar"],
    "methane_uptake": ["whose methane working capacity exceeds 150 v/v"],
    "gas_selectivity": ["with CO2/N2 selectivity over 50"],
    "heat_of_adsorption": ["with an isosteric heat of adsorption below 40 kJ/mol"],
    "thermal_stability": ["that survive heating to 350 degrees C", "with decomposition temperature above 400 C"],
    "water_stability": ["that stay intact in humid air", "that are stable in boiling water"],
    "band_gap": ["with a band gap under 2 eV"], "synthesis_yield": ["that were made in more than 80% yield"],
    "cost": ["that cost less than 50 dollars per kilogram"], "toxicity": ["that are non-toxic"],
    "topology": ["with pcu topology"], "linker": ["built from terephthalate linkers"]}


def _metal(r, *m):
    return {"field": "metals", "op": "contains", "value": list(m)}


def _thr(r):
    f, lo, hi, nd = r.choice([("PLD", 3, 9, 1), ("LCD", 5, 14, 1), ("density", .6, 2.0, 2), ("ASA", 300, 3000, -2), ("VF", .4, .8, 2)])
    op = r.choice([">=", "<=", ">", "<"]); return {"field": f, "op": op, "value": round(r.uniform(lo, hi), nd)}


def _between(r):
    f, lo, hi, w, nd = r.choice([("PLD", 3, 7, 2.5, 1), ("LCD", 5, 10, 4, 1), ("ASA", 400, 1800, 900, -2), ("VF", .4, .65, .15, 2)])
    a = round(r.uniform(lo, hi), nd); return {"field": f, "op": "between", "value": [a, round(a + w, 2)]}


def _pore(r): return {"field": "pore_class", "op": "in", "value": sorted(r.sample(["small", "medium", "large"], r.choice([1, 1, 2])))}
def _oms(r, v=None): return {"field": "OMS", "op": "==", "value": r.random() < .5 if v is None else v}


def sample_program(fam, r):
    m = lambda: _metal(r, r.choice(METALS)); P = lambda w, o=None, u=(): {"where": w, "order_by": o, "unsupported": list(u)}
    if fam == "conjunction": return P({"and": r.sample([m(), _pore(r), _oms(r)], r.choice([2, 3]))})
    if fam == "threshold": return P({"and": [r.choice([m(), _oms(r)]), r.choice([_thr, _between])(r)]})
    if fam == "negation": return P({"and": [{"not": m()}, _oms(r, False), _thr(r)]}) if r.random() < .5 else P({"and": [m(), {"not": _pore(r)}]})
    if fam == "disjunction":
        a, b = r.sample(METALS, 2)
        return P({"and": [{"field": "metals", "op": "contains_any", "value": sorted([a, b])}, r.choice([_pore, _oms, _thr])(r)]})
    if fam == "units": return P({"and": [m(), {"field": r.choice(["PLD", "LCD"]), "op": r.choice([">=", "<="]), "value": round(r.uniform(4, 11), 1)}]})
    if fam == "quantile": return P({"and": [m(), {"field": r.choice(["ASA", "VF", "density"]), "op": r.choice(["top_fraction", "bottom_fraction"]), "value": r.choice([.05, .1, .2, .25])}]})
    if fam == "ranking": return P({"and": [m(), r.choice([_pore, _oms])(r)]}, {"field": r.choice(["ASA", "VF", "density", "LCD"]), "dir": r.choice(["asc", "desc"])})
    if fam == "nested": return P({"or": [{"and": [m(), _oms(r)]}, {"and": [m(), _thr(r)]}]})
    if fam == "purpose": return P({"and": [m(), r.choice([_pore, _oms, _thr])(r)]})
    if fam == "unanswerable": return P({"and": [m(), r.choice([_pore, _oms])(r)]}, None, [r.choice(dsl.UNSUPPORTED)])
    if fam == "contradiction":
        return P({"and": [m(), {"field": "pore_class", "op": "in", "value": ["small"]}, {"field": "PLD", "op": ">=", "value": round(r.uniform(6, 12), 1)}]})
    raise KeyError(fam)


# ---------- verbalisation ----------
_NAME = {"PLD": ["pore limiting diameter", "limiting pore diameter", "pore window", "PLD"], "LCD": ["largest cavity diameter", "biggest cavity", "LCD"],
         "density": ["crystal density", "framework density"], "ASA": ["accessible surface area", "gravimetric surface area", "surface area"],
         "VF": ["void fraction", "accessible void fraction"]}
_CMP = {">=": ["of at least {}", "no smaller than {}", "of {} or more"], "<=": ["of at most {}", "not exceeding {}", "of {} or less"],
        ">": ["above {}", "greater than {}", "over {}"], "<": ["below {}", "under {}", "less than {}"]}
_UNIT = {"PLD": " angstrom", "LCD": " Å", "density": " g/cm3", "ASA": " m2/g", "VF": ""}


def _fmt(x): return f"{x:g}"


def _atom(a, r, nm=False, neg=False):
    f, op, v = a["field"], a["op"], a["value"]
    if f == "metals":
        names = [METAL_NAMES[x] if r.random() < .7 else x for x in v]
        if op == "contains_any": return ("prep", r.choice(["based on {}", "containing {}"]).format(" or ".join(names)))
        return ("prep", r.choice(["not containing {}", "without any {}", "free of {}"] if neg else ["based on {}", "containing {}", "with {} nodes"]).format(" and ".join(names)))
    if f == "OMS": return ("prep", r.choice(["with open metal sites", "with coordinatively unsaturated metal centres", "that expose open metal sites"] if v != neg
                                          else ["without open metal sites", "lacking open metal sites", "whose metals are all coordinatively saturated"]))
    if f == "pore_class":
        t = " or ".join(v); return ("prep", (r.choice(["that are not in the {} pore class", "excluding the {} pore class"]) if neg else r.choice(["with {} pores", "in the {} pore class"])).format(t))
    n = r.choice(_NAME[f])
    if op == "between": return ("prep", f"with a {n} between {_fmt(v[0])} and {_fmt(v[1])}{_UNIT[f]}")
    if op == "top_fraction": return ("prep", f"in the top {_fmt(100*v)}% of the database by {n}")
    if op == "bottom_fraction": return ("prep", f"in the lowest {_fmt(100*v)}% of the database by {n}")
    val = f"{v/10:.4g} nm" if nm else _fmt(v) + _UNIT[f]
    return ("prep", f"with a {n} " + r.choice(_CMP[op]).format(val))


def _phrase(n, r, nm=False):
    if "and" in n: return " and ".join(_phrase(c, r, nm) for c in n["and"])
    if "or" in n: return "either " + ", or ".join(_phrase(c, r, nm) for c in n["or"])
    if "not" in n: return _atom(n["not"], r, nm, True)[1]
    return _atom(n, r, nm)[1]


def verbalise(p, fam, r):
    w = _phrase(p["where"], r, fam == "units")
    if p["unsupported"]: w += " and " + r.choice(UNS_PHRASES[p["unsupported"][0]])
    s = r.choice(["Find MOFs ", "List frameworks ", "Which MOFs in the database are there ", "I need structures ", "Show me MOFs "]) + w
    o = p["order_by"]
    if o: s += r.choice([", ordered by {} from {}", ", ranked by {}, {} first"]).format(r.choice(_NAME[o["field"]]), {"asc": "lowest", "desc": "highest"}[o["dir"]])
    if fam == "purpose": s += " " + r.choice(PURPOSES)
    if o and " from lowest" in s: s = s.replace(" from lowest", " from lowest to highest")
    if o and " from highest" in s: s = s.replace(" from highest", " from highest to lowest")
    s = re.sub(r"\ba (?=accessible|LCD)", "an ", s)
    return s + ("?" if s.startswith("Which") else ".")


def build(df, n_calib=40, n_test=60, seed=2026, min_rel=5, max_rel=4000):
    r = random.Random(seed); out, seen = [], set()
    for fam in FAMILIES:
        k = tries = 0
        while k < n_calib + n_test:
            tries += 1
            if tries > 20000: raise RuntimeError(f"cannot fill family {fam}")
            p = dsl.validate(sample_program(fam, r)); size = int(dsl.execute(p["where"], df)[0].sum())
            if (size != 0) if fam == "contradiction" else not (min_rel <= size <= max_rel): continue
            key = str(p)
            if key in seen: continue
            seen.add(key)
            out.append({"qid": f"{fam}-{k:03d}", "family": fam, "split": "calib" if k < n_calib else "test", "query": verbalise(p, fam, r),
                        "program": p, "n_answers": size, "surface": "template"})
            k += 1
    return out


def missing_queries(df, field, n=24, seed=7):
    """Conjunctive programs with exactly one atom on ``field`` and 0-1 atoms on other fields."""
    r = random.Random(f"{seed}-{field}"); out, seen, tries = [], set(), 0
    while len(out) < n and tries < 20000:
        tries += 1
        if field == "OMS": a = _oms(r)
        elif field == "metals": a = _metal(r, r.choice(METALS[:8]))
        else:
            q = r.choice([.6, .7, .8, .9]); hi = r.random() < .6
            a = {"field": field, "op": ">=" if hi else "<=", "value": round(float(np.quantile(df[field], q if hi else 1 - q)), 3)}
        others = [x for x in (_metal(r, r.choice(METALS[:8])), _pore(r), _oms(r), _thr(r)) if dsl.base_field(x) != field]
        ctx = [] if r.random() < .3 else [r.choice(others)]
        base = dsl.execute({"and": ctx}, df)[0] if ctx else np.ones(len(df), bool)
        y = dsl.atom_truth(a, df)[base]
        if base.sum() < 600 or not .03 < y.mean() < .9: continue
        key = str((a, ctx))
        if key in seen: continue
        seen.add(key); out.append({"qid": f"{field}-{len(out):02d}", "field": field, "atom": a, "context": ctx})
    return out
