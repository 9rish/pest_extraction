"""
Complete Pipeline Runner
=========================
Fixes from previous version:
  - pests_stage2 captured BEFORE stage3 overwrites the pest column
  - pests_stage3 captured correctly (only what LLM added, not stage2 repeats)
  - pest_final column added — clean output for mam to read directly
  - Column order: enriched cols first, then original cols
  - Batch run skips already-processed files safely
"""

import os
import glob
import json,re
import pandas as pd
from collections import Counter
from datetime import datetime
from pathlib import Path

from ingest            import load, save_output
from stage2_extraction import run_stage2
from stage3_llm        import run_stage3

# ── Final output column order ─────────────────────────────────────────────────
# These appear first in the Excel so mam sees them immediately
ENRICHED_COLS = [
    "pest_final",          # clean canonical pest — what mam reads
    "lang_detected",       # hi / en / pa etc
    "evidence",            # phrase that triggered detection
    "detection_method",    # keyword:hindi_devanagari | llm:symptom → ...
    "pesticide",           # detected from text or "LLM suggested: X"
    "confidence",          # 0.0 – 1.0
    "extraction_source",   # keyword | fuzzy | llm
    "processing_status",   # processed | skipped | llm_no_match | error
    "pesticide_detail",
]

MASTER_PATH = "master_pest_list.parquet"


def run_pipeline(input_path: str, output_dir: str = "outputs",
                 use_llm: bool = True) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    basename = Path(input_path).stem

    print(f"\n{'='*55}\nProcessing: {basename}\n{'='*55}")

    # ── Stage 1: Load ─────────────────────────────────────────────────────────
    df = load(input_path)

    # ── Stage 2: Keyword extraction ───────────────────────────────────────────
    print("\n[Stage 2] Keyword extraction...")
    df = run_stage2(df)

    # Capture stage2 results NOW before stage3 can overwrite pest column
    df["pests_stage2"] = df["pest"].apply(
        lambda x: [p.strip() for p in x.split("|") if p.strip()]
                  if isinstance(x, str) and x.strip() and x.lower() != "nan"
                  else []
    )

    # ── Stage 3: LLM ─────────────────────────────────────────────────────────
    if use_llm:
        print("\n[Stage 3] LLM extraction...")
        df = run_stage3(df)
        # pests_stage3 = what LLM added (only rows where source is llm)
        df["pests_stage3"] = df.apply(
            lambda r: [p.strip() for p in str(r["pest"]).split("|")
                       if p.strip() and p.lower() != "nan"]
            if r.get("extraction_source") == "llm"
            else [],
            axis=1
        )
    else:
        df["pests_stage3"] = [[] for _ in range(len(df))]

    

    # ── Build pest_final ──────────────────────────────────────────────────────
    # Use pests_normalised (JSON string from stage4) as the clean final output
    def _pest_final(row):
        status = str(row.get("processing_status", ""))
        if status != "processed":
            return ""
        pest = str(row.get("pest", ""))
        return pest if pest.lower() not in ("", "nan") else ""

    df["pest_final"] = df.apply(_pest_final, axis=1)

    # ── Reorder columns: enriched first, then original ────────────────────────
    existing_enriched = [c for c in ENRICHED_COLS if c in df.columns]
    original_cols     = [c for c in df.columns if c not in ENRICHED_COLS
                         and c not in ("pests_combined",)]  # drop temp col
    df = df[existing_enriched + original_cols]

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(output_dir, f"{basename}_enriched.xlsx")
    df.to_excel(out_path, index=False, engine="openpyxl")
    print(f"\n[Pipeline] Saved → {out_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*55}\nSUMMARY: {basename}")
    print(df["processing_status"].value_counts().to_string())
    print(f"\nRows with pest_final:     {(df['pest_final'] != '').sum()}")
    print(f"Rows with pesticide:      {df['pesticide'].apply(lambda x: bool(str(x).strip() and str(x).lower() != 'nan')).sum()}")

    return {"enriched_file": out_path, "rows": len(df)}


# ── Pest frequency summary ────────────────────────────────────────────────────

def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    records      = []
    pest_counter = Counter()

    for _, row in df.iterrows():
        pest_str = str(row.get("pest_final", ""))
        if not pest_str or pest_str.lower() == "nan":
            continue
        for pest in pest_str.split("|"):
            p = pest.strip()
            if p:
                pest_counter[p] += 1

    total_rows = len(df)
    for pest, count in pest_counter.most_common():
        pest_rows = df[df["pest_final"].str.contains(
            re.escape(pest), na=False, case=False
        )]
        crops     = [str(c) for c in pest_rows["Crop"].dropna().unique()
                     if str(c) != "nan"] if "Crop" in pest_rows else []
        districts = [str(d) for d in pest_rows["DistrictName"].dropna().unique()
                     if str(d) != "nan"] if "DistrictName" in pest_rows else []
        records.append({
            "pest":               pest,
            "count":              count,
            "pct_of_rows":        round(count / total_rows * 100, 2),
            "crops_affected":     ", ".join(crops[:5]),
            "districts_affected": ", ".join(districts[:5]),
        })

    return pd.DataFrame(records)


# ── Master list ───────────────────────────────────────────────────────────────

def update_master(summary: pd.DataFrame, source_file: str):
    import re as _re
    summary              = summary.copy()
    summary["source_file"]  = source_file
    summary["processed_at"] = datetime.now().isoformat()

    if os.path.exists(MASTER_PATH):
        existing = pd.read_parquet(MASTER_PATH)
        existing = existing[existing["source_file"] != source_file]
        master   = pd.concat([existing, summary], ignore_index=True)
    else:
        master = summary

    master.to_parquet(MASTER_PATH, index=False)
    print(f"[master] Updated: {len(master)} records → {MASTER_PATH}")
    return master


def get_master_summary() -> pd.DataFrame:
    if not os.path.exists(MASTER_PATH):
        print("No master list yet.")
        return pd.DataFrame()
    master = pd.read_parquet(MASTER_PATH)
    return (
        master.groupby("pest")
        .agg(
            total_count   =("count", "sum"),
            files_seen_in =("source_file", "nunique"),
            crops_affected=("crops_affected", lambda x: ", ".join(
                sorted(set(", ".join(x.dropna()).split(", ")))[:10]
            )),
        )
        .sort_values("total_count", ascending=False)
        .reset_index()
    )


# ── Batch run ─────────────────────────────────────────────────────────────────

def run_batch(file_list: list[str], output_dir: str = "outputs",
              use_llm: bool = True):
    for path in file_list:
        basename  = Path(path).stem
        done_flag = os.path.join(output_dir, f"{basename}_enriched.xlsx")
        if os.path.exists(done_flag):
            print(f"Skipping (already done): {basename}")
            continue
        try:
            run_pipeline(path, output_dir=output_dir, use_llm=use_llm)
        except Exception as e:
            print(f"ERROR on {path}: {e}")
            continue

    print("\n── Master pest list ──")
    master = get_master_summary()
    if not master.empty:
        print(master.to_string(index=False))
        master.to_csv("master_summary.csv", index=False)
        print("\nSaved → master_summary.csv")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Single file
    run_pipeline(
        input_path="MADHYA PRADESH_2025_07_0038.xlsx",
        output_dir="outputs",
        use_llm=True,
    )

    # Multi-file batch
    # files = glob.glob("data/*.xlsx")
    # run_batch(files, output_dir="outputs", use_llm=True)