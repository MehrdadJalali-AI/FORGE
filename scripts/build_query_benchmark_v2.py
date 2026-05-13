import json
from pathlib import Path


def make_tasks():
    tasks = []

    metals = ["Cu", "Zn", "Fe", "Co", "Ni"]
    pore_classes = ["large-pore", "medium-pore", "small-pore", "nonporous"]

    for metal in metals:
        tasks.append(
            {
                "id": f"metal_pore_{metal.lower()}_large",
                "family": "metal_pore",
                "query": f"Find {metal}-based MOFs with large pores",
                "relevance": {"primary_metal": metal, "PLD_class": "large-pore"},
            }
        )
        tasks.append(
            {
                "id": f"metal_oms_{metal.lower()}",
                "family": "metal_oms",
                "query": f"Find {metal}-based MOFs with open metal sites",
                "relevance": {"primary_metal": metal, "has_OMS_bool": True},
            }
        )

    for pore in pore_classes:
        tasks.append(
            {
                "id": f"pore_oms_{pore.replace('-', '_')}",
                "family": "pore_oms",
                "query": f"Find {pore} MOFs with open metal sites",
                "relevance": {"PLD_class": pore, "has_OMS_bool": True},
            }
        )
        tasks.append(
            {
                "id": f"pore_no_oms_{pore.replace('-', '_')}",
                "family": "pore_oms",
                "query": f"Find {pore} MOFs without open metal sites",
                "relevance": {"PLD_class": pore, "has_OMS_bool": False},
            }
        )

    tasks.extend(
        [
            {
                "id": "asa_large_pore",
                "family": "surface_void",
                "query": "Find large-pore MOFs with high accessible surface area",
                "relevance": {"PLD_class": "large-pore", "ASA_m2_g_quantile_min": 0.75},
            },
            {
                "id": "asa_medium_pore",
                "family": "surface_void",
                "query": "Find medium-pore MOFs with high accessible surface area",
                "relevance": {"PLD_class": "medium-pore", "ASA_m2_g_quantile_min": 0.75},
            },
            {
                "id": "void_large_pore",
                "family": "surface_void",
                "query": "Find large-pore MOFs with high accessible void fraction",
                "relevance": {"PLD_class": "large-pore", "AV_VF_quantile_min": 0.75},
            },
            {
                "id": "void_cu",
                "family": "surface_void",
                "query": "Find copper MOFs with high accessible void fraction",
                "relevance": {"primary_metal": "Cu", "AV_VF_quantile_min": 0.75},
            },
            {
                "id": "void_zn",
                "family": "surface_void",
                "query": "Find zinc MOFs with high accessible void fraction",
                "relevance": {"primary_metal": "Zn", "AV_VF_quantile_min": 0.75},
            },
            {
                "id": "rare_large",
                "family": "mixed",
                "query": "Find rare-metal MOFs with large pores",
                "relevance": {
                    "primary_metal_frequency_quantile_max": 0.25,
                    "PLD_class": "large-pore",
                },
            },
            {
                "id": "rare_oms",
                "family": "mixed",
                "query": "Find rare-metal MOFs with open metal sites",
                "relevance": {
                    "primary_metal_frequency_quantile_max": 0.25,
                    "has_OMS_bool": True,
                },
            },
            {
                "id": "cu_large_oms",
                "family": "mixed",
                "query": "Find copper-based MOFs with large pores and open metal sites",
                "relevance": {
                    "primary_metal": "Cu",
                    "PLD_class": "large-pore",
                    "has_OMS_bool": True,
                },
            },
            {
                "id": "zn_medium_oms",
                "family": "mixed",
                "query": "Find zinc MOFs with medium pores and open metal sites",
                "relevance": {
                    "primary_metal": "Zn",
                    "PLD_class": "medium-pore",
                    "has_OMS_bool": True,
                },
            },
            {
                "id": "fe_large_asa",
                "family": "mixed",
                "query": "Find iron MOFs with large pores and high accessible surface area",
                "relevance": {
                    "primary_metal": "Fe",
                    "PLD_class": "large-pore",
                    "ASA_m2_g_quantile_min": 0.75,
                },
            },
            {
                "id": "co_large_void",
                "family": "mixed",
                "query": "Find cobalt MOFs with large pores and high accessible void fraction",
                "relevance": {
                    "primary_metal": "Co",
                    "PLD_class": "large-pore",
                    "AV_VF_quantile_min": 0.75,
                },
            },
            {
                "id": "ni_large_oms",
                "family": "mixed",
                "query": "Find nickel MOFs with large pores and open metal sites",
                "relevance": {
                    "primary_metal": "Ni",
                    "PLD_class": "large-pore",
                    "has_OMS_bool": True,
                },
            },
            {
                "id": "cu_large_asa",
                "family": "mixed",
                "query": "Find copper MOFs with large pores and high surface area",
                "relevance": {
                    "primary_metal": "Cu",
                    "PLD_class": "large-pore",
                    "ASA_m2_g_quantile_min": 0.75,
                },
            },
            {
                "id": "zn_large_void_oms",
                "family": "mixed",
                "query": "Find zinc MOFs with large pores, high void fraction, and open metal sites",
                "relevance": {
                    "primary_metal": "Zn",
                    "PLD_class": "large-pore",
                    "AV_VF_quantile_min": 0.75,
                    "has_OMS_bool": True,
                },
            },
            {
                "id": "multi_pore_oms",
                "family": "pore_constrained",
                "query": "Find MOFs with open metal sites and medium to large pores",
                "relevance": {
                    "PLD_class_in": ["medium-pore", "large-pore"],
                    "has_OMS_bool": True,
                },
            },
            {
                "id": "small_non_oms",
                "family": "pore_constrained",
                "query": "Find small-pore MOFs without open metal sites",
                "relevance": {"PLD_class": "small-pore", "has_OMS_bool": False},
            },
        ]
    )
    return {"tasks": tasks}


def main():
    out = Path("outputs/benchmarks/forge_query_benchmark_v2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(make_tasks(), indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
