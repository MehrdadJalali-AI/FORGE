import re
from pathlib import Path

import pandas as pd


def fail(msg):
    raise SystemExit(f"CONSISTENCY_CHECK_FAILED: {msg}")


def main():
    tex = Path("manuscript/main.tex")
    if not tex.exists():
        fail("manuscript/main.tex missing")
    text = tex.read_text(encoding="utf-8")

    forbidden_terms = [
        "FORGE-BH",
        "validated CO2 adsorbent",
        "best MOF",
        "experimentally validated candidates",
        "DFT validated",
        "GCMC validated",
    ]
    for t in forbidden_terms:
        if t.lower() in text.lower():
            fail(f"forbidden term found: {t}")

    # "Black Hole" is permitted only as the paper title in the Jalali2025
    # citation context; flag any other usage that could leak the former
    # project codename or claim language.
    lower = text.lower()
    bh_idx = 0
    while True:
        bh_idx = lower.find("black hole", bh_idx)
        if bh_idx == -1:
            break
        window = text[max(0, bh_idx - 5):bh_idx + 80]
        if "Black Hole Strategy" not in window:
            fail(f"unscoped 'Black Hole' usage found near: {window!r}")
        bh_idx += len("black hole")

    # old benchmark values must not remain in main text
    for old in ["0.647", "0.597"]:
        if old in text:
            fail(f"legacy benchmark value {old} remains in main.tex")

    # required benchmark-v2 values
    required = ["34-task", "0.381", "0.632", "104{,}746", "17.429", "0.828"]
    for r in required:
        if r not in text:
            fail(f"required value/token missing: {r}")

    # ensure renamed metric language
    if "ConstraintSatisfaction@10" in text:
        fail("ConstraintSatisfaction@10 appears in manuscript text")

    # figure and table file existence
    fig_paths = re.findall(r"\\includegraphics\[.*?\]\{([^}]+)\}", text)
    for p in fig_paths:
        path = (tex.parent / p).resolve()
        if not path.exists():
            fail(f"missing figure file: {p}")
    tbl_paths = re.findall(r"\\input\{([^}]+)\}", text)
    for p in tbl_paths:
        path = (tex.parent / p).resolve()
        if not path.exists():
            fail(f"missing table/input file: {p}")

    # check benchmark table is v2-consistent for headline values
    t3 = Path("outputs/tables/table_main_benchmark_v2_results.csv")
    if not t3.exists():
        fail("outputs/tables/table_main_benchmark_v2_results.csv missing")
    df = pd.read_csv(t3)
    if not ((df["Method"].astype(str).str.contains("constrained_hybrid_matbert_lambda_0.9")).any()):
        fail("expected benchmark-v2 best method row missing")

    if re.search(r"\bTODO\b|\bTBD\b|placeholder", text, flags=re.IGNORECASE):
        fail("TODO/TBD/placeholder text remains")

    print("CONSISTENCY_CHECK_OK")


if __name__ == "__main__":
    main()
