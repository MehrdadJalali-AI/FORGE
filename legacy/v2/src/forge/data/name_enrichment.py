import argparse
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from forge.utils.common import save_json

INPUT_CSV = "data/raw/2019-ASR.csv"
OUTPUT_CSV = "data/processed/2019-ASR_with_names.csv"


def load_coremof(path: str) -> pd.DataFrame:
    df = None
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        for sep in ("	", ","):
            try:
                candidate = pd.read_csv(path, sep=sep, dtype=str, encoding=enc)
                if len(candidate.columns) > 5:
                    df = candidate
                    break
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        if df is not None:
            break
    if df is None:
        df = pd.read_csv(path, sep="	", dtype=str, encoding="latin-1")
    df.columns = df.columns.str.strip()
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        df.drop(columns=unnamed, inplace=True)
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    df.replace("", np.nan, inplace=True)
    return df


CSD_PATTERN = re.compile(r"^[A-Z]{6}(\d{2})?$")


def is_csd_refcode(s: str) -> bool:
    return isinstance(s, str) and bool(CSD_PATTERN.match(s.strip()))


def extract_csd_from_matched(row) -> Optional[str]:
    val = row.get("Matched_CSD_of_CoRE", None)
    if pd.notna(val) and is_csd_refcode(val):
        return val.strip()
    return None


def extract_csd_from_overlap(row) -> Optional[str]:
    val = row.get("CSD_overlap_inCCDC", None)
    if pd.notna(val) and is_csd_refcode(val):
        return val.strip()
    return None


def parse_filename(filename: str) -> dict:
    fn = filename.strip()
    for suffix in ("_clean", "_ion_b", "_charged", "_relaxed", "_withsolvents", "_withoutfragments"):
        if fn.endswith(suffix):
            fn = fn[: -len(suffix)]
            break
    if re.match(r"^[A-Z]{6}\d*$", fn):
        return {"parsed_name": fn[:6], "pattern": "CSD_direct"}
    m = re.search(r"_([A-Z]{6})\d+", filename)
    if m:
        return {"parsed_name": m.group(1), "pattern": "DOI_embedded_CSD"}
    m = re.search(r"_(\d{6,})_", filename)
    if m:
        return {"parsed_name": f"ACC-{m.group(1)}", "pattern": "DOI_accession"}
    m = re.match(r"([a-z]+\.[a-z]+\.\d+[a-z]\d+)", filename)
    if m:
        si = re.search(r"_si_(\d+)", filename)
        label = m.group(1).replace(".", "-")
        if si:
            label += f"-SI{si.group(1)}"
        return {"parsed_name": label, "pattern": "DOI_SI"}
    return {"parsed_name": fn[:40], "pattern": "raw_filename"}


def pld_class(pld_val: str) -> str:
    try:
        v = float(pld_val)
    except (TypeError, ValueError):
        return "unknown-pore"
    if v <= 2.4:
        return "nonporous"
    if v <= 4.4:
        return "small-pore"
    if v <= 5.9:
        return "medium-pore"
    return "large-pore"


def descriptive_label(row) -> str:
    metals = str(row.get("All_Metals", "Unknown")).split(",")
    metals = [m.strip() for m in metals if m.strip()]
    metal_str = "-".join(metals[:2]) if metals else "Unknown"
    pld = pld_class(row.get("PLD", None))
    has_oms = str(row.get("Has_OMS", row.get("Open_Metal_Sites", "No"))).strip().lower() == "yes"
    oms = "-OMS" if has_oms else ""
    ext = str(row.get("Extension", "")).strip()
    ext_tag = f"-{ext}" if ext and ext not in ("clean", "") else ""
    return f"{metal_str}-{pld}{oms}{ext_tag}"


def add_graphrag_columns(df: pd.DataFrame) -> pd.DataFrame:
    matched_raw = df.get("Matched_CSD_of_CoRE", pd.Series(index=df.index, dtype=object))
    overlap_raw = df.get("CSD_overlap_inCCDC", pd.Series(index=df.index, dtype=object))
    filename_raw = df.get("filename", pd.Series(index=df.index, dtype=object))

    matched = matched_raw.astype(str).str.strip()
    overlap = overlap_raw.astype(str).str.strip()
    filename = filename_raw.astype(str).str.strip()

    cond1 = matched_raw.notna() & matched.apply(is_csd_refcode)
    cond2 = (~cond1) & overlap_raw.notna() & overlap.apply(is_csd_refcode)
    filename_valid = filename_raw.notna() & filename.ne("") & filename.ne("nan")
    parsed = filename.where(filename_valid, "").apply(lambda fn: parse_filename(fn) if fn else {"parsed_name": "", "pattern": ""})
    parsed_name = parsed.apply(lambda d: d.get("parsed_name", ""))
    parsed_pattern = parsed.apply(lambda d: d.get("pattern", ""))
    cond3 = (~cond1) & (~cond2) & filename_valid & parsed_name.ne("")
    cond4 = ~(cond1 | cond2 | cond3)

    fallback_names = df.apply(descriptive_label, axis=1)
    df["MOF_name"] = np.select([cond1, cond2, cond3, cond4], [matched, overlap, parsed_name, fallback_names], default=fallback_names)
    df["name_source"] = np.select([cond1, cond2, cond3, cond4], ["Matched_CSD", "CSD_CCDC", "filename_" + parsed_pattern, "descriptive_fallback"], default="descriptive_fallback")

    for col in ["PLD", "LCD", "LFPD", "AV_VF", "AV_cm3_g", "ASA_m2_g"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["PLD_class"] = df["PLD"].apply(pld_class)
    df["primary_metal"] = df["All_Metals"].apply(lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown")
    has_oms_col = "Has_OMS" if "Has_OMS" in df.columns else "Open_Metal_Sites"
    df["has_OMS_bool"] = df[has_oms_col].apply(lambda x: str(x).strip().lower() == "yes")

    def make_description(row):
        doi = row.get("DOI_public", "")
        doi_str = f" DOI: {doi}." if pd.notna(doi) and str(doi).strip() else ""
        oms = "with open metal sites" if row["has_OMS_bool"] else "no open metal sites"
        return (
            f"MOF identifier: {row['MOF_name']}. Metal nodes: {row.get('All_Metals', 'Unknown')}. "
            f"Pore-limiting diameter: {row.get('PLD', 'N/A')} Angstrom ({row['PLD_class']}). "
            f"Largest cavity diameter: {row.get('LCD', 'N/A')} Angstrom. "
            f"Accessible void fraction: {row.get('AV_VF', 'N/A')}. Open metal sites: {oms}." + doi_str
        )

    df["node_description"] = df.apply(make_description, axis=1)
    return df


def build_quality_report(df: pd.DataFrame, input_rows: int) -> dict:
    descriptors = ["PLD", "LCD", "LFPD", "AV_VF", "AV_cm3_g", "ASA_m2_g"]
    missing = {c: int(df[c].isna().sum()) for c in descriptors if c in df.columns}
    return {
        "total_rows": int(len(df)),
        "row_loss": int(input_rows - len(df)),
        "name_source_counts": df["name_source"].value_counts().to_dict(),
        "pld_class_counts": df["PLD_class"].value_counts().to_dict(),
        "primary_metal_counts": df["primary_metal"].value_counts().to_dict(),
        "oms_positive_count": int(df["has_OMS_bool"].sum()),
        "missing_descriptor_counts": missing,
    }


def export_graphrag_nodes(df: pd.DataFrame, out_path: str = "outputs/data/mof_graphrag_nodes.csv"):
    cols = [
        "filename", "MOF_name", "name_source", "PLD", "PLD_class", "LCD", "LFPD", "AV_VF", "AV_cm3_g", "ASA_m2_g",
        "All_Metals", "primary_metal", "has_OMS_bool", "DOI_public", "node_description"
    ]
    available = [c for c in cols if c in df.columns]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df[available].to_csv(out_path, index=False, encoding="utf-8-sig")


def export_name_mapping(df: pd.DataFrame, out_path: str = "outputs/data/mof_id_name_map.csv"):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df[["filename", "MOF_name", "name_source"]].to_csv(out_path, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description="Enrich CoRE MOF CSV with MOF names")
    parser.add_argument("--input", default=INPUT_CSV)
    parser.add_argument("--output", default=OUTPUT_CSV)
    args = parser.parse_args()

    if not Path(args.input).exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = load_coremof(args.input)
    n_in = len(df)
    df = add_graphrag_columns(df)

    Path("outputs/data").mkdir(parents=True, exist_ok=True)
    Path("outputs/tables").mkdir(parents=True, exist_ok=True)

    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    export_graphrag_nodes(df)
    export_name_mapping(df)

    report = build_quality_report(df, n_in)
    save_json("outputs/data/enrichment_quality_report.json", report)

    pd.DataFrame([
        {"metric": "total_rows", "value": report["total_rows"]},
        {"metric": "row_loss", "value": report["row_loss"]},
        {"metric": "oms_positive_count", "value": report["oms_positive_count"]},
        {"metric": "unique_primary_metals", "value": int(df["primary_metal"].nunique())},
    ]).to_csv("outputs/tables/table_dataset_statistics.csv", index=False)

    pd.DataFrame([
        {"name_source": k, "count": v} for k, v in report["name_source_counts"].items()
    ]).to_csv("outputs/tables/table_name_source_breakdown.csv", index=False)


# unit-style checks retained for pytest discovery

def test_is_csd_refcode():
    assert is_csd_refcode("FIQCEN") is True
    assert is_csd_refcode("UYICIQ01") is True
    assert is_csd_refcode("fiqcen") is False


def test_pld_class():
    assert pld_class("2.4") == "nonporous"
    assert pld_class("2.41") == "small-pore"
    assert pld_class("4.4") == "small-pore"
    assert pld_class("4.41") == "medium-pore"
    assert pld_class("5.9") == "medium-pore"
    assert pld_class("5.91") == "large-pore"


if __name__ == "__main__":
    main()
