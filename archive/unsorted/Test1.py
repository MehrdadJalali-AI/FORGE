"""
MOF Name Enrichment Pipeline for CoRE MOF 2019-ASR.csv
=======================================================
Adds a 'MOF_name' column by extracting the best available
human-readable identifier from the filename and metadata columns.

Strategy (priority cascade):
  1. Matched_CSD_of_CoRE  →  clean CSD refcode  (e.g. HKUST-1 = FIQCEN)
  2. CSD_overlap_inCCDC   →  direct CSD refcode in filename
  3. Parse filename itself →  clean / ion_b / doi-pattern extraction
  4. Construct descriptive label from metal + PLD class + community
     (fallback — always works, no external lookup needed)

Author: generated for Prof. Dr. Mehrdad Jalali
"""

import pandas as pd
import numpy as np
import re
from typing import Optional

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_CSV  = "2019-ASR.csv"          # your CoRE MOF file
OUTPUT_CSV = "2019-ASR_with_names.csv"
# ──────────────────────────────────────────────────────────────────────────────


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 0 — Load the CSV
# ═══════════════════════════════════════════════════════════════════════════════

def load_coremof(path: str) -> pd.DataFrame:
    """Load CoRE MOF CSV (comma-separated), stripping spaces in headers and cells."""
    df = pd.read_csv(path, sep=",", dtype=str)
    # strip leading/trailing whitespace from ALL column names
    df.columns = df.columns.str.strip()
    # strip whitespace from ALL string cells
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    # replace empty strings with NaN for easier logic
    df.replace("", np.nan, inplace=True)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}\n")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Extract MOF name: priority cascade
# ═══════════════════════════════════════════════════════════════════════════════

# --- 1a: CSD refcode patterns -------------------------------------------------
# CSD refcodes are exactly 6 uppercase letters, optionally followed by digits
CSD_PATTERN = re.compile(r'^[A-Z]{6}(\d{2})?$')

def is_csd_refcode(s: str) -> bool:
    if not isinstance(s, str):
        return False
    return bool(CSD_PATTERN.match(s.strip()))


def extract_csd_from_matched(row) -> Optional[str]:
    """
    Matched_CSD_of_CoRE column: e.g. 'UYICIQ', 'TAKKIC', 'ZADRII'
    This is the most authoritative mapping.
    """
    val = row.get("Matched_CSD_of_CoRE", None)
    if pd.notna(val) and is_csd_refcode(val):
        return val.strip()
    return None


def extract_csd_from_overlap(row) -> Optional[str]:
    """
    CSD_overlap_inCCDC column: e.g. 'UKEBOD', 'EKEXUP'
    Second-best: direct CSD refcode assigned during CoRE curation.
    """
    val = row.get("CSD_overlap_inCCDC", None)
    if pd.notna(val) and is_csd_refcode(val):
        return val.strip()
    return None


# --- 1b: Filename parsing -----------------------------------------------------

def parse_filename(filename: str) -> dict:
    """
    Dissect a CoRE MOF filename into its components.

    CoRE MOF filenames follow several patterns:
      Pattern A: REFCODE_clean            e.g.  HKUST-1_clean → HKUST-1
      Pattern B: REFCODE_ion_b            e.g.  ACECIV_ion_b
      Pattern C: doi_REFCODE_digits_clean e.g.  acs.cgd.6b01265_1499490_clean
      Pattern D: doi_REFCODEdigits_clean  e.g.  acs.cgd.5b01554_VAGNUP1452791_clean
      Pattern E: journal_si_NNN_clean     e.g.  acs.chemmater.5b03723_cm5b03723_si_004_clean
    """
    fn = filename.strip()

    # remove known suffixes
    for suffix in ("_clean", "_ion_b", "_charged", "_relaxed",
                   "_withsolvents", "_withoutfragments"):
        if fn.endswith(suffix):
            fn = fn[: -len(suffix)]
            break

    # Pattern A/B: plain CSD refcode (6 uppercase letters, optional digits)
    if re.match(r'^[A-Z]{6}\d*$', fn):
        return {"parsed_name": fn[:6], "pattern": "CSD_direct"}

    # Pattern D: doi_REFCODE+digits_clean  → extract embedded REFCODE
    # e.g. VAGNUP1452791 → VAGNUP
    m = re.search(r'_([A-Z]{6})\d+', filename)
    if m:
        return {"parsed_name": m.group(1), "pattern": "DOI_embedded_CSD"}

    # Pattern C: doi_pure-digits → use the digits as an accession label
    m = re.search(r'_(\d{6,})_', filename)
    if m:
        return {"parsed_name": f"ACC-{m.group(1)}", "pattern": "DOI_accession"}

    # Pattern E: SI number pattern → use journal stub + SI index
    m = re.match(r'([a-z]+\.[a-z]+\.\d+[a-z]\d+)', filename)
    if m:
        # grab the last _si_NNN part if present
        si = re.search(r'_si_(\d+)', filename)
        label = m.group(1).replace(".", "-")
        if si:
            label += f"-SI{si.group(1)}"
        return {"parsed_name": label, "pattern": "DOI_SI"}

    # Fallback: just use the raw (cleaned) filename
    return {"parsed_name": fn[:40], "pattern": "raw_filename"}


# --- 1c: Descriptive label from properties ------------------------------------

PLD_BINS = [
    (0,   2.4,  "nonporous"),
    (2.4, 4.4,  "small-pore"),
    (4.4, 5.9,  "medium-pore"),
    (5.9, 999,  "large-pore"),
]

def pld_class(pld_val: str) -> str:
    try:
        v = float(pld_val)
    except (TypeError, ValueError):
        return "unknown-pore"
    for lo, hi, label in PLD_BINS:
        if lo <= v < hi:
            return label
    return "large-pore"


def descriptive_label(row) -> str:
    """
    Build a human-readable label purely from structural columns.
    Used as a final fallback or to supplement every row.
    e.g.  'Cu-large-pore-OMS'  or  'Zn-Co-small-pore'
    """
    metals = str(row.get("All_Metals", "Unknown")).split(",")
    metals = [m.strip() for m in metals if m.strip()]
    metal_str = "-".join(metals[:2]) if metals else "Unknown"   # max 2 metals

    pld  = pld_class(row.get("PLD", None))
    oms  = "-OMS" if str(row.get("Has_OMS", "No")).strip() == "Yes" else ""
    ext  = str(row.get("Extension", "")).strip()
    ext_tag = f"-{ext}" if ext and ext not in ("clean", "") else ""

    return f"{metal_str}-{pld}{oms}{ext_tag}"


# --- Master function ----------------------------------------------------------

def assign_mof_name(row) -> str:
    """
    Priority cascade for a single row.
    Returns the best available MOF name/identifier.
    """
    # Priority 1: Matched_CSD_of_CoRE
    name = extract_csd_from_matched(row)
    if name:
        return name

    # Priority 2: CSD_overlap_inCCDC
    name = extract_csd_from_overlap(row)
    if name:
        return name

    # Priority 3: Parse the filename
    filename = str(row.get("filename", "")).strip()
    if filename and filename != "nan":
        parsed = parse_filename(filename)
        name = parsed["parsed_name"]
        # if it looks like a CSD refcode, use it directly
        if is_csd_refcode(name):
            return name
        # otherwise return the parsed form
        if name:
            return name

    # Priority 4: Descriptive label
    return descriptive_label(row)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Add supplementary columns useful for GraphRAG
# ═══════════════════════════════════════════════════════════════════════════════

def add_graphrag_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add columns that directly feed the GraphRAG node enrichment pipeline:
      - MOF_name          : best human-readable identifier
      - PLD_class         : categorical bin (Nonporous/Small/Medium/Large)
      - has_OMS_bool      : boolean version of Has_OMS
      - primary_metal     : first metal listed in All_Metals
      - node_description  : one-line text description for LLM embedding
      - name_source       : which priority level was used
    """

    # --- MOF_name + name_source ---
    names, sources = [], []
    for _, row in df.iterrows():
        # re-run cascade tracking source
        if pd.notna(row.get("Matched_CSD_of_CoRE")) and \
           is_csd_refcode(str(row.get("Matched_CSD_of_CoRE", ""))):
            names.append(str(row["Matched_CSD_of_CoRE"]).strip())
            sources.append("Matched_CSD")

        elif pd.notna(row.get("CSD_overlap_inCCDC")) and \
             is_csd_refcode(str(row.get("CSD_overlap_inCCDC", ""))):
            names.append(str(row["CSD_overlap_inCCDC"]).strip())
            sources.append("CSD_CCDC")

        else:
            fn = str(row.get("filename", "")).strip()
            parsed = parse_filename(fn) if fn and fn != "nan" else {}
            pname  = parsed.get("parsed_name", "")
            pat    = parsed.get("pattern", "")
            if pname:
                names.append(pname)
                sources.append(f"filename_{pat}")
            else:
                names.append(descriptive_label(row))
                sources.append("descriptive_fallback")

    df["MOF_name"]    = names
    df["name_source"] = sources

    # --- PLD_class ---
    df["PLD_class"] = df["PLD"].apply(pld_class)

    # --- Primary metal ---
    df["primary_metal"] = df["All_Metals"].apply(
        lambda x: str(x).split(",")[0].strip() if pd.notna(x) else "Unknown"
    )

    # --- has_OMS_bool ---
    df["has_OMS_bool"] = df["Has_OMS"].apply(
        lambda x: True if str(x).strip().lower() == "yes" else False
    )

    # --- node_description (ready for LLM embedding) ---
    def make_description(row):
        name    = row["MOF_name"]
        metal   = row.get("All_Metals", "Unknown")
        pld_v   = row.get("PLD", "N/A")
        pld_c   = row["PLD_class"]
        lcd_v   = row.get("LCD", "N/A")
        oms     = "with open metal sites" if row["has_OMS_bool"] else "no open metal sites"
        av_vf   = row.get("AV_VF", "N/A")
        doi     = row.get("DOI_public", "")
        doi_str = f" DOI: {doi}." if pd.notna(doi) else ""

        return (
            f"MOF identifier: {name}. "
            f"Metal nodes: {metal}. "
            f"Pore-limiting diameter: {pld_v} Å ({pld_c}). "
            f"Largest cavity diameter: {lcd_v} Å. "
            f"Accessible void fraction: {av_vf}. "
            f"Open metal sites: {oms}."
            f"{doi_str}"
        )

    df["node_description"] = df.apply(make_description, axis=1)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Quality report
# ═══════════════════════════════════════════════════════════════════════════════

def quality_report(df: pd.DataFrame):
    print("\n" + "═" * 60)
    print("  MOF NAME ENRICHMENT — QUALITY REPORT")
    print("═" * 60)
    print(f"  Total MOFs            : {len(df):,}")

    src_counts = df["name_source"].value_counts()
    print("\n  Name source breakdown:")
    for src, cnt in src_counts.items():
        pct = 100 * cnt / len(df)
        bar = "█" * int(pct / 2)
        print(f"    {src:<35} {cnt:>5}  ({pct:5.1f}%)  {bar}")

    csd_sources = [s for s in src_counts.index
                   if "CSD" in s or "Matched" in s]
    csd_total = src_counts[csd_sources].sum() if csd_sources else 0
    print(f"\n  CSD-backed names      : {csd_total:,} "
          f"({100*csd_total/len(df):.1f}%)")

    print(f"\n  PLD class distribution:")
    for cls, cnt in df["PLD_class"].value_counts().items():
        print(f"    {cls:<20} {cnt:>5}")

    print(f"\n  Has OMS               : {df['has_OMS_bool'].sum():,}")
    print(f"  Unique primary metals : {df['primary_metal'].nunique()}")
    print(f"  Top 5 metals          : "
          f"{', '.join(df['primary_metal'].value_counts().head(5).index.tolist())}")

    print("\n  Sample rows:")
    sample_cols = ["filename", "MOF_name", "name_source",
                   "PLD_class", "All_Metals", "has_OMS_bool"]
    available   = [c for c in sample_cols if c in df.columns]
    print(df[available].head(10).to_string(index=False))
    print("═" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Export helpers
# ═══════════════════════════════════════════════════════════════════════════════

def export_graphrag_nodes(df: pd.DataFrame, out_path: str = "mof_graphrag_nodes.csv"):
    """
    Export a lean CSV with only the columns needed for GraphRAG node ingestion.
    """
    cols = [
        "filename", "MOF_name", "name_source",
        "PLD", "PLD_class", "LCD", "LFPD",
        "All_Metals", "primary_metal", "has_OMS_bool", "Open_Metal_Sites",
        "AV_VF", "AV_cm3_g", "ASA_m2_g",
        "from_CSD", "CSD_overlap_inCCDC", "Matched_CSD_of_CoRE",
        "DOI_public", "date_CSD",
        "node_description"
    ]
    available = [c for c in cols if c in df.columns]
    df[available].to_csv(out_path, index=False)
    print(f"GraphRAG node table saved → {out_path}  ({len(df):,} rows)")


def export_name_mapping(df: pd.DataFrame, out_path: str = "mof_id_name_map.csv"):
    """
    Export a minimal filename → MOF_name mapping for joining with
    your existing MOFGalaxyNet / BlackHole node tables.
    """
    df[["filename", "MOF_name", "name_source"]].to_csv(out_path, index=False)
    print(f"ID→Name mapping saved  → {out_path}  ({len(df):,} rows)")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # 0. Load
    df = load_coremof(INPUT_CSV)

    # 1 & 2. Add name + GraphRAG columns
    df = add_graphrag_columns(df)

    # 3. Report
    quality_report(df)

    # 4. Save
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Full enriched CSV saved → {OUTPUT_CSV}")

    export_graphrag_nodes(df)
    export_name_mapping(df)

    # 5. Show a few node_descriptions so you can verify quality
    print("\nSample node_description strings (for LLM embedding):")
    print("-" * 60)
    for desc in df["node_description"].head(5):
        print(f"  • {desc}\n")


if __name__ == "__main__":
    main()