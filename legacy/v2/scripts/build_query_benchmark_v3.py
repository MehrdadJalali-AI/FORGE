"""Generate benchmark-v3 query templates (~150-200 tasks).

Programmatically expands the descriptor benchmark by enumerating combinations
of metal identity, pore class, OMS status, AV_VF and ASA_m2_g quantile
thresholds, mixed constraints, contradictory/adversarial constraints, broad
semantic queries, and narrow descriptor queries. Relevance is defined
programmatically using the same rules as benchmark-v2 so the existing
benchmark runner can score the new task list without code changes.

The generator does **not** invent CO2 / adsorption / synthesis ground truth.
It only enumerates descriptor-grounded relevance specs over curated CoRE MOF
descriptor fields.

Tasks with zero descriptor-relevant items are kept in the task list (with an
``adversarial`` family) for completeness; the benchmark runner skips them
from average metric computation but they document corner cases of the
descriptor schema.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

METALS = ["Cu", "Zn", "Fe", "Co", "Ni", "Mn", "Cd", "Mg"]
PORES = ["large-pore", "medium-pore", "small-pore", "nonporous"]
QUANTILES = [0.50, 0.75, 0.90]


def _q_label(q: float) -> str:
    return {0.50: "median", 0.75: "high", 0.90: "veryhigh"}[q]


def _qword(q: float) -> str:
    return {0.50: "above-median", 0.75: "high", 0.90: "very high"}[q]


def _metal_word(m: str) -> str:
    return {"Cu": "copper", "Zn": "zinc", "Fe": "iron", "Co": "cobalt",
            "Ni": "nickel", "Mn": "manganese", "Cd": "cadmium",
            "Mg": "magnesium"}[m]


def _emit(tasks: list[dict], task: dict) -> None:
    tasks.append(task)


def _metal_pore(tasks: list[dict]) -> None:
    """Metal x pore-class queries."""
    for m in METALS:
        for p in PORES:
            _emit(tasks, {
                "id": f"mp_{m.lower()}_{p.replace('-', '_')}",
                "family": "metal_pore",
                "query": f"Find {_metal_word(m)}-based MOFs with {p.replace('-', ' ')}s",
                "relevance": {"primary_metal": m, "PLD_class": p},
            })


def _metal_oms(tasks: list[dict]) -> None:
    for m in METALS:
        for has_oms in (True, False):
            _emit(tasks, {
                "id": f"mo_{m.lower()}_{'oms' if has_oms else 'no_oms'}",
                "family": "metal_oms",
                "query": (f"Find {_metal_word(m)}-based MOFs "
                          + ("with open metal sites" if has_oms
                             else "without open metal sites")),
                "relevance": {"primary_metal": m, "has_OMS_bool": has_oms},
            })


def _pore_oms(tasks: list[dict]) -> None:
    for p in PORES:
        for has_oms in (True, False):
            _emit(tasks, {
                "id": f"po_{p.replace('-', '_')}_{'oms' if has_oms else 'no_oms'}",
                "family": "pore_oms",
                "query": (f"Find {p.replace('-', ' ')} MOFs "
                          + ("with open metal sites" if has_oms
                             else "without open metal sites")),
                "relevance": {"PLD_class": p, "has_OMS_bool": has_oms},
            })


def _surface_void(tasks: list[dict]) -> None:
    for p in ["large-pore", "medium-pore"]:
        for q in QUANTILES:
            _emit(tasks, {
                "id": f"sv_asa_{p.replace('-', '_')}_{_q_label(q)}",
                "family": "surface_void",
                "query": (f"Find {p.replace('-', ' ')} MOFs with "
                          f"{_qword(q)} accessible surface area"),
                "relevance": {"PLD_class": p, "ASA_m2_g_quantile_min": q},
            })
            _emit(tasks, {
                "id": f"sv_avvf_{p.replace('-', '_')}_{_q_label(q)}",
                "family": "surface_void",
                "query": (f"Find {p.replace('-', ' ')} MOFs with "
                          f"{_qword(q)} accessible void fraction"),
                "relevance": {"PLD_class": p, "AV_VF_quantile_min": q},
            })
    for m in METALS:
        for q in QUANTILES:
            _emit(tasks, {
                "id": f"sv_metal_avvf_{m.lower()}_{_q_label(q)}",
                "family": "surface_void",
                "query": (f"Find {_metal_word(m)} MOFs with "
                          f"{_qword(q)} accessible void fraction"),
                "relevance": {"primary_metal": m, "AV_VF_quantile_min": q},
            })


def _mixed(tasks: list[dict]) -> None:
    """Three- and four-descriptor combinations."""
    for m in METALS:
        for p in ["large-pore", "medium-pore"]:
            for has_oms in (True, False):
                _emit(tasks, {
                    "id": f"mix_{m.lower()}_{p.replace('-', '_')}_{'oms' if has_oms else 'no_oms'}",
                    "family": "mixed",
                    "query": (f"Find {_metal_word(m)}-based MOFs with "
                              f"{p.replace('-', ' ')}s "
                              + ("and open metal sites" if has_oms
                                 else "without open metal sites")),
                    "relevance": {
                        "primary_metal": m, "PLD_class": p,
                        "has_OMS_bool": has_oms,
                    },
                })
    for m in ["Cu", "Zn", "Fe", "Co", "Ni"]:
        for q in [0.75, 0.90]:
            _emit(tasks, {
                "id": f"mix4_{m.lower()}_large_void{_q_label(q)}_oms",
                "family": "mixed",
                "query": (f"Find {_metal_word(m)} MOFs with large pores, "
                          f"{_qword(q)} accessible void fraction, "
                          "and open metal sites"),
                "relevance": {
                    "primary_metal": m, "PLD_class": "large-pore",
                    "AV_VF_quantile_min": q, "has_OMS_bool": True,
                },
            })


def _pore_constrained(tasks: list[dict]) -> None:
    _emit(tasks, {
        "id": "pc_medium_large_oms",
        "family": "pore_constrained",
        "query": "Find MOFs with open metal sites and medium to large pores",
        "relevance": {"PLD_class_in": ["medium-pore", "large-pore"],
                      "has_OMS_bool": True},
    })
    _emit(tasks, {
        "id": "pc_medium_large_no_oms",
        "family": "pore_constrained",
        "query": "Find MOFs without open metal sites and medium to large pores",
        "relevance": {"PLD_class_in": ["medium-pore", "large-pore"],
                      "has_OMS_bool": False},
    })
    _emit(tasks, {
        "id": "pc_small_only",
        "family": "pore_constrained",
        "query": "Find small-pore MOFs without open metal sites",
        "relevance": {"PLD_class": "small-pore", "has_OMS_bool": False},
    })
    _emit(tasks, {
        "id": "pc_small_with_oms",
        "family": "pore_constrained",
        "query": "Find small-pore MOFs with open metal sites",
        "relevance": {"PLD_class": "small-pore", "has_OMS_bool": True},
    })


def _rare_metal(tasks: list[dict]) -> None:
    for p in ["large-pore", "medium-pore"]:
        _emit(tasks, {
            "id": f"rare_{p.replace('-', '_')}",
            "family": "mixed",
            "query": f"Find rare-metal MOFs with {p.replace('-', ' ')}s",
            "relevance": {"primary_metal_frequency_quantile_max": 0.25,
                          "PLD_class": p},
        })
    _emit(tasks, {
        "id": "rare_oms",
        "family": "mixed",
        "query": "Find rare-metal MOFs with open metal sites",
        "relevance": {"primary_metal_frequency_quantile_max": 0.25,
                      "has_OMS_bool": True},
    })


def _broad_semantic(tasks: list[dict]) -> None:
    """Broad semantic queries that map to a small set of explicit
    descriptor constraints. These probe semantic robustness to vague
    phrasing."""
    _emit(tasks, {
        "id": "broad_high_porosity_metal_cu",
        "family": "broad_semantic",
        "query": ("Find highly porous copper-based MOFs suitable for "
                  "high-throughput screening"),
        "relevance": {"primary_metal": "Cu", "AV_VF_quantile_min": 0.75},
    })
    _emit(tasks, {
        "id": "broad_high_porosity_metal_zn",
        "family": "broad_semantic",
        "query": ("Find highly porous zinc-based MOFs suitable for "
                  "high-throughput screening"),
        "relevance": {"primary_metal": "Zn", "AV_VF_quantile_min": 0.75},
    })
    _emit(tasks, {
        "id": "broad_oms_screening",
        "family": "broad_semantic",
        "query": ("Find MOFs with open metal sites for high-throughput "
                  "screening"),
        "relevance": {"has_OMS_bool": True},
    })
    _emit(tasks, {
        "id": "broad_largepore_screening",
        "family": "broad_semantic",
        "query": "Find large-pore MOFs suitable for triage screening",
        "relevance": {"PLD_class": "large-pore"},
    })


def _adversarial(tasks: list[dict]) -> None:
    """Contradictory or impossible constraints. These tasks have zero
    descriptor-relevant items in the curated corpus and are skipped from
    average metric computation; they are kept here as adversarial probes
    of the constrained-retrieval pipeline."""
    _emit(tasks, {
        "id": "adv_nonporous_oms",
        "family": "adversarial",
        "query": "Find nonporous MOFs with open metal sites and large pores",
        "relevance": {"PLD_class": "nonporous", "has_OMS_bool": True,
                      "AV_VF_quantile_min": 0.90},
    })
    _emit(tasks, {
        "id": "adv_high_asa_nonporous",
        "family": "adversarial",
        "query": "Find nonporous MOFs with very high accessible surface area",
        "relevance": {"PLD_class": "nonporous", "ASA_m2_g_quantile_min": 0.90},
    })
    _emit(tasks, {
        "id": "adv_rare_small_oms_highvoid",
        "family": "adversarial",
        "query": ("Find rare-metal small-pore MOFs with open metal sites "
                  "and very high accessible void fraction"),
        "relevance": {"primary_metal_frequency_quantile_max": 0.10,
                      "PLD_class": "small-pore",
                      "has_OMS_bool": True,
                      "AV_VF_quantile_min": 0.90},
    })


def make_tasks() -> dict:
    tasks: list[dict] = []
    _metal_pore(tasks)
    _metal_oms(tasks)
    _pore_oms(tasks)
    _surface_void(tasks)
    _mixed(tasks)
    _pore_constrained(tasks)
    _rare_metal(tasks)
    _broad_semantic(tasks)
    _adversarial(tasks)
    seen = set()
    unique = []
    for t in tasks:
        if t["id"] in seen:
            continue
        seen.add(t["id"])
        unique.append(t)
    return {"tasks": unique}


def main() -> None:
    out_json = Path("outputs/benchmarks/forge_query_benchmark_v3.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    data = make_tasks()
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out_yaml = Path("outputs/benchmarks/forge_query_benchmark_v3.yaml")
    lines = ["tasks:"]
    for t in data["tasks"]:
        lines.append(f"  - id: {t['id']}")
        lines.append(f"    family: {t['family']}")
        q = t["query"].replace('"', '\\"')
        lines.append(f"    query: \"{q}\"")
        lines.append("    relevance:")
        for k, v in t["relevance"].items():
            if isinstance(v, bool):
                lines.append(f"      {k}: {str(v).lower()}")
            elif isinstance(v, list):
                lines.append(f"      {k}: {json.dumps(v)}")
            else:
                lines.append(f"      {k}: {json.dumps(v)}")
    out_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} ({len(data['tasks'])} task definitions)")
    print(f"Wrote {out_yaml}")
    from collections import Counter
    fam = Counter(t["family"] for t in data["tasks"])
    for k, v in sorted(fam.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
