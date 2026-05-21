"""
Pipeline B — Extraction on Translated English Text
====================================================
This is the parallel pipeline that:
  1. Runs stage0 (MIRA lang detection + IndicTrans2 translation)
  2. Runs stage2 extraction on text_en (translated English)
  3. Runs stage3 LLM on text_en
  4. Saves results to a separate _translated_enriched.xlsx

Then compare_pipelines.py compares Pipeline A vs Pipeline B.

Usage:
  python pipeline_translated.py "MADHYA PRADESH_2025_07_0038.xlsx"
"""

import os
import sys
import json
import re
import pandas as pd
from pathlib import Path

from ingest            import load, OUTPUT_COLS
from stage2_extraction import run_stage2
from stage3_llm        import run_stage3


def run_pipeline_translated(
    input_path: str,
    output_dir: str          = "outputs",
    mira_model_path: str     = "LID_model\\mira_indic_lid.ftz",
    indictrans2_dir: str     = None,
    use_llm: bool            = True,
) -> dict:
    """
    Pipeline B: translate first, then extract.

    Returns path to the output file.
    """
    os.makedirs(output_dir, exist_ok=True)
    basename = Path(input_path).stem

    print(f"\n{'='*55}")
    print(f"Pipeline B (Translated): {basename}")
    print(f"{'='*55}")

    # ── Stage 1: Load ─────────────────────────────────────────────────────────
    df = load(input_path)
    # Make translated English the ONLY source text
    df["text"] = df["text_english"]

    # Optional: remove original language columns
    for col in ["QueryText", "KccAns"]:
        if col in df.columns:
            df[col] = ""
    # Save lang_detected_mira separately so we don't lose it when stage2
    # overwrites lang_detected
    df["lang_detected_original"] = df["lang_detected_mira"]

    # ── Stage 2: Extract from translated text ─────────────────────────────────
    # Temporarily replace 'text' column with 'text_en' so stage2 runs on translation
    print("\n[Stage 2] Keyword extraction on translated text...")
    df_for_extraction = df.copy()
    df_for_extraction["text"] = df_for_extraction["text_english"]

    df_for_extraction = run_stage2(df_for_extraction)

    df["pests_stage2_translated"] = df_for_extraction["pest"].apply(
        lambda x: [p.strip() for p in x.split("|") if p.strip()]
                  if isinstance(x, str) and x.strip() and x.lower() != "nan"
                  else []
    )

    # Copy extraction results back
    for col in ["pest", "evidence", "lang_detected", "confidence",
                "extraction_source", "detection_method", "pesticide",
                "symptoms", "processing_status"]:
        if col in df_for_extraction.columns:
            df[col] = df_for_extraction[col]

    # ── Stage 3: LLM on translated text ──────────────────────────────────────
    if use_llm:
        print("\n[Stage 3] LLM extraction on translated text...")
        df_for_llm       = df.copy()
        df_for_llm["text"] = df_for_llm["text_english"]
        df_for_llm       = run_stage3(df_for_llm)

        # Copy LLM results back
        for col in ["pest", "evidence", "lang_detected", "confidence",
                    "extraction_source", "detection_method", "pesticide",
                    "pesticide_detail", "symptoms", "processing_status"]:
            if col in df_for_llm.columns:
                df[col] = df_for_llm[col]

        df["pests_stage3_translated"] = df.apply(
            lambda r: [p.strip() for p in str(r["pest"]).split("|")
                       if p.strip() and p.lower() != "nan"]
            if r.get("extraction_source") == "llm" else [],
            axis=1
        )

    # ── Build pest_final_translated ───────────────────────────────────────────
    def _pest_final(row):
        if str(row.get("processing_status", "")) != "processed":
            return ""
        pest = str(row.get("pest", ""))
        return pest if pest.lower() not in ("", "nan") else ""

    df["pest_final_translated"] = df.apply(_pest_final, axis=1)

    # Rename lang_detected to reflect it's from translated pipeline
    df["lang_detected_translated"] = df["lang_detected"]

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(output_dir, f"{basename}_translated_enriched.xlsx")

    # Column order for this output
    front_cols = [
        "pest_final_translated",
        "lang_detected_original",   # what MIRA detected
        "lang_detected_mira",
        "lang_confidence_mira",
        "text_english",             # the translated text
        "translation_source",
        "evidence",
        "symptoms",
        "detection_method",
        "pesticide",
        "pesticide_detail",
        "confidence",
        "extraction_source",
        "processing_status",
    ]
    existing_front = [c for c in front_cols if c in df.columns]
    rest_cols      = [c for c in df.columns if c not in front_cols]
    df = df[existing_front + rest_cols]

    df.to_excel(out_path, index=False, engine="openpyxl")
    print(f"\n[Pipeline B] Saved → {out_path}")

    print(f"\n{'='*55}\nSUMMARY (Pipeline B - Translated)")
    print(df["processing_status"].value_counts().to_string())
    print(f"\nRows with pest_final_translated: "
          f"{(df['pest_final_translated'] != '').sum()}")

    return {"enriched_file": out_path, "df": df}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 \
           else "stage0_output.csv"
    run_pipeline_translated(
        input_path=path,
        output_dir="outputs",
        mira_model_path="LID_model\mira_indic_lid.ftz",
        use_llm=True,
    )