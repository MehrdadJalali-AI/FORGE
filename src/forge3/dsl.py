"""Typed constraint programs with three-valued (Kleene) execution.

program = {"where": node | null, "order_by": {"field": f, "dir": "asc"|"desc"} | null,
           "unsupported": [attribute, ...]}
node    = {"and": [node..]} | {"or": [node..]} | {"not": node} | atom
atom    = {"field": f, "op": op, "value": v}
"""
from __future__ import annotations
import hashlib, json
import numpy as np
from .data import NUMERIC, PORE_EDGES

NUM_OPS = {">=", "<=", ">", "<", "between", "top_fraction", "bottom_fraction"}
MET_OPS = {"contains", "contains_all", "contains_any", "only"}
UNSUPPORTED = ["co2_uptake", "methane_uptake", "gas_selectivity", "heat_of_adsorption", "thermal_stability",
               "water_stability", "band_gap", "synthesis_yield", "cost", "toxicity", "topology", "linker"]
ELEMENTS = set("Li Be B Na Mg Al Si K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn "
               "Sb Te Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Th U Np Pu Am Cm".split())


class ProgramError(ValueError):
    pass


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)): raise ProgramError(f"numeric value expected, got {v!r}")
    return float(v)


def validate(p):
    if not isinstance(p, dict): raise ProgramError("program must be a JSON object")
    where, order, uns = p.get("where"), p.get("order_by"), p.get("unsupported") or []
    if not isinstance(uns, list) or any(u not in UNSUPPORTED for u in uns):
        raise ProgramError(f"unsupported must be a list drawn from {UNSUPPORTED}")
    if order is not None:
        if not isinstance(order, dict) or order.get("field") not in NUMERIC or order.get("dir") not in ("asc", "desc"):
            raise ProgramError(f"order_by needs field in {NUMERIC} and dir asc|desc")
        order = {"field": order["field"], "dir": order["dir"]}
    return {"where": _node(where) if where else None, "order_by": order, "unsupported": sorted(set(uns))}


def _node(n, depth=0):
    if depth > 6: raise ProgramError("nesting too deep")
    if not isinstance(n, dict): raise ProgramError(f"node must be an object, got {n!r}")
    for k in ("and", "or"):
        if k in n:
            if not isinstance(n[k], list) or not n[k]: raise ProgramError(f"'{k}' needs a non-empty list")
            return {k: [_node(c, depth + 1) for c in n[k]]}
    if "not" in n: return {"not": _node(n["not"], depth + 1)}
    f, op, v = n.get("field"), n.get("op"), n.get("value")
    if f in NUMERIC:
        if op not in NUM_OPS: raise ProgramError(f"op {op!r} invalid for {f}; use one of {sorted(NUM_OPS)}")
        if op == "between":
            if not isinstance(v, list) or len(v) != 2: raise ProgramError("between needs [low, high]")
            v = [_num(v[0]), _num(v[1])]
            if v[0] > v[1]: raise ProgramError("between needs low <= high")
        else: v = _num(v)
        if op.endswith("fraction") and not 0 < v < 1: raise ProgramError("fraction must be in (0,1)")
    elif f == "pore_class":
        v = v if isinstance(v, list) else [v]
        if op != "in" or not v or any(x not in PORE_EDGES for x in v):
            raise ProgramError(f"pore_class needs op 'in' and values from {list(PORE_EDGES)}")
        v = sorted(set(v))
    elif f == "OMS":
        if op != "==" or not isinstance(v, bool): raise ProgramError("OMS needs op '==' and a boolean")
    elif f == "metals":
        v = v if isinstance(v, list) else [v]
        if op not in MET_OPS or not v or any(x not in ELEMENTS for x in v):
            raise ProgramError(f"metals needs op in {sorted(MET_OPS)} and element symbols")
        v = sorted(set(v))
    else: raise ProgramError(f"unknown field {f!r}")
    return {"field": f, "op": op, "value": v}


def base_field(atom): return "PLD" if atom["field"] == "pore_class" else atom["field"]


def atoms(n):
    if n is None: return []
    for k in ("and", "or"):
        if k in n: return [a for c in n[k] for a in atoms(c)]
    return atoms(n["not"]) if "not" in n else [n]


def atom_truth(a, df):
    f, op, v = a["field"], a["op"], a["value"]
    if f == "metals":
        want = set(v)
        test = {"contains": lambda m: want <= m, "contains_all": lambda m: want <= m,
                "contains_any": lambda m: bool(want & m), "only": lambda m: m == want}[op]
        return np.fromiter((test(set(m)) for m in df["metals"]), bool, len(df))
    if f == "OMS": return df["OMS"].to_numpy(bool) == v
    if f == "pore_class":
        x = df["PLD"].to_numpy(float)
        return np.any([(x > PORE_EDGES[c][0]) & (x <= PORE_EDGES[c][1]) for c in v], axis=0)
    x = df[f].to_numpy(float)
    if op == "between": return (x >= v[0]) & (x <= v[1])
    if op == "top_fraction": return x >= np.quantile(x, 1 - v)
    if op == "bottom_fraction": return x <= np.quantile(x, v)
    return {">=": x >= v, "<=": x <= v, ">": x > v, "<": x < v}[op]


def execute(node, df, missing=None):
    """Return (certain, possible) boolean masks. ``missing``: {field: bool mask of hidden cells}."""
    n = len(df); missing = missing or {}
    if node is None: return np.ones(n, bool), np.ones(n, bool)
    if "and" in node or "or" in node:
        r = [execute(c, df, missing) for c in node.get("and", node.get("or"))]
        f = np.logical_and if "and" in node else np.logical_or
        return f.reduce([a for a, _ in r]), f.reduce([b for _, b in r])
    if "not" in node:
        c, p = execute(node["not"], df, missing); return ~p, ~c
    t = atom_truth(node, df); m = missing.get(base_field(node))
    return (t, t) if m is None else (t & ~m, t | m)


def answer(prog, df):
    """Row indices of the certain answer, ordered by order_by when given (ties: row order)."""
    idx = np.flatnonzero(execute(prog["where"], df)[0]); o = prog["order_by"]
    if o is None or not len(idx): return idx
    x = df[o["field"]].to_numpy(float)[idx]
    return idx[np.argsort(x if o["dir"] == "asc" else -x, kind="stable")]


def denotation(prog, df) -> str:
    """Programs with equal keys return the same answer (or refuse for the same reason)."""
    if prog["unsupported"]: return "REFUSE"
    h = hashlib.sha1(np.packbits(execute(prog["where"], df)[0]).tobytes())
    h.update(json.dumps(prog["order_by"], sort_keys=True).encode())
    return h.hexdigest()


SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["where", "order_by", "unsupported"],
    "$defs": {"node": {"anyOf": [
        {"type": "object", "additionalProperties": False, "required": ["and"], "properties": {"and": {"type": "array", "items": {"$ref": "#/$defs/node"}}}},
        {"type": "object", "additionalProperties": False, "required": ["or"], "properties": {"or": {"type": "array", "items": {"$ref": "#/$defs/node"}}}},
        {"type": "object", "additionalProperties": False, "required": ["not"], "properties": {"not": {"$ref": "#/$defs/node"}}},
        {"type": "object", "additionalProperties": False, "required": ["field", "op", "value"], "properties": {
            "field": {"enum": NUMERIC + ["pore_class", "OMS", "metals"]}, "op": {"type": "string"},
            "value": {"anyOf": [{"type": "number"}, {"type": "boolean"}, {"type": "string"},
                                {"type": "array", "items": {"anyOf": [{"type": "number"}, {"type": "string"}]}}]}}}]}},
    "properties": {"where": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]},
                   "order_by": {"anyOf": [{"type": "null"}, {"type": "object", "additionalProperties": False, "required": ["field", "dir"],
                                "properties": {"field": {"enum": NUMERIC}, "dir": {"enum": ["asc", "desc"]}}}]},
                   "unsupported": {"type": "array", "items": {"enum": UNSUPPORTED}}}}
