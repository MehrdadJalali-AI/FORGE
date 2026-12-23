"""Corpus loading. One row = one CoRE MOF 2019-ASR structure.

Notes on the raw file
* the column called ``cm3_g`` holds the crystal DENSITY (g/cm3): ASA_m2_cm3 / ASA_m2_g == cm3_g.
* ``All_Metals`` is a set; the order in which metals are listed has no meaning, so no
  "primary metal" is defined here. Metal constraints are set-membership constraints.
"""
from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["PLD", "LCD", "density", "ASA", "VF"]
FIELDS = NUMERIC + ["OMS", "metals"]
UNITS = {"PLD": "angstrom", "LCD": "angstrom", "density": "g/cm3", "ASA": "m2/g", "VF": "fraction"}
PORE_EDGES = {"nonporous": (-np.inf, 2.4), "small": (2.4, 4.4), "medium": (4.4, 5.9), "large": (5.9, np.inf)}
_REF = re.compile(r"(?:^|_)([A-Z]{6})(\d{0,2})(?=\d{6,8}|_|$)")


def refcode(filename: str):
    m = _REF.search(str(filename))
    return (m.group(1) + m.group(2)) if m else None


@lru_cache(maxsize=2)
def load(path: str = "") -> pd.DataFrame:
    path = path or str(ROOT / "data" / "2019-ASR.csv")
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw.apply(lambda s: s.str.strip())
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    df = pd.DataFrame({
        "id": raw["filename"], "PLD": num("PLD"), "LCD": num("LCD"), "density": num("cm3_g"),
        "ASA": num("ASA_m2_g"), "VF": num("AV_VF"), "OMS": raw["Has_OMS"].str.lower().eq("yes"),
    })
    df["metals"] = raw["All_Metals"].map(lambda s: tuple(sorted({m.strip() for m in str(s).split(",") if m.strip()})))
    df["refcode"] = df["id"].map(refcode)
    df["family"] = [r[:6] if isinstance(r, str) else i for r, i in zip(df["refcode"], df["id"])]
    if df["id"].duplicated().any():
        raise ValueError("duplicate structure ids")
    if df[NUMERIC].isna().any().any():
        raise ValueError("unexpected missing descriptor values in the source file")
    return df.reset_index(drop=True)


def pore_class(pld: float) -> str:
    return next(k for k, (lo, hi) in PORE_EDGES.items() if lo < pld <= hi)


def node_text(row, exclude=()) -> str:
    """Deterministic record text. Fields in ``exclude`` are omitted (field-ablated text)."""
    p = [f"MOF record {row.id}."]
    if "metals" not in exclude: p.append("Metals: " + ", ".join(row.metals) + ".")
    if "PLD" not in exclude: p.append(f"Pore limiting diameter {row.PLD:.2f} angstrom ({pore_class(row.PLD)} pore).")
    if "LCD" not in exclude: p.append(f"Largest cavity diameter {row.LCD:.2f} angstrom.")
    if "density" not in exclude: p.append(f"Crystal density {row.density:.3f} g/cm3.")
    if "ASA" not in exclude: p.append(f"Accessible surface area {row.ASA:.0f} m2/g.")
    if "VF" not in exclude: p.append(f"Void fraction {row.VF:.3f}.")
    if "OMS" not in exclude: p.append("Open metal sites present." if row.OMS else "No open metal sites.")
    return " ".join(p)
