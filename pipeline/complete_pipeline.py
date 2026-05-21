"""
Complete Pipeline Runner (v9)
==============================
Stage order:
  1. ingest  — load, drop non-pest rows, deduplicate on (QueryText, KccAns)
  2. stage0  — translate KccAns → KccAns_text_english_indicTrans + KccAns_text_english_google
  3. stage2  — keyword/regex/fuzzy extraction on 3 source columns
  4. stage3  — Gemma (Ollama) + Qwen3 (Ollama) [LLaMA commented out until limit resets]

CHECKPOINTS:
  After each stage, df is saved to outputs/checkpoints/<basename>_stage{N}.pkl
  On re-run, completed stages are skipped automatically.
  force_rerun=True → delete all checkpoints and run from scratch.

BATCH:
  Pass a folder path to run_batch() — it finds all CSV/XLSX files and processes them.
  Already-completed files (final .xlsx exists) are skipped unless force_rerun=True.

Column → source mapping:
  pest_QueryText                : keyword/regex on QueryText only
  pest_KccAns                   : keyword/regex on KccAns (raw regional)
  pest_text_english_google      : keyword/regex on Google-translated KccAns
  pesticide_KccAns              : regex on KccAns
  pesticide_text_english_google : regex on Google-translated KccAns
  keyword_match                 : all evidence from all 3 sources merged
  symptoms                      : keyword on `text` col (bilingual)
  KccAns_pest_gemma             : Gemma2 9B on KccAns
  KccAns_pesticide_gemma        : Gemma2 9B pesticide from KccAns
  KccAns_pesticide_detail_gemma : Gemma2 9B structured JSON from KccAns
  KccAns_pest_qwen3             : Qwen3 on KccAns
  KccAns_pesticide_qwen3        : Qwen3 pesticide from KccAns
  KccAns_pesticide_detail_qwen3 : Qwen3 structured JSON from KccAns
  QueryText_pest_gemma          : Gemma2 9B on QueryText
  QueryText_pesticide_gemma     : Gemma2 9B pesticide from QueryText
  QueryText_pesticide_detail_gemma : Gemma2 9B JSON from QueryText
  QueryText_pest_qwen3          : Qwen3 on QueryText
  QueryText_pesticide_qwen3     : Qwen3 pesticide from QueryText
  QueryText_pesticide_detail_qwen3 : Qwen3 JSON from QueryText
  symptoms_gemma                : Gemma2 9B symptoms from combined text
  symptoms_qwen3                : Qwen3 symptoms from combined text
"""

import os
import re
import glob
import time
import pandas as pd
from collections import Counter
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import random
from ingest                import load
from stage0_language_trans import (load_mira, load_indictrans2, detect_language,
                                    translate_indicTrans, translate_google, GOOGLE_BATCH_PAUSE)
from stage2_extraction     import run_stage2
from stage3_llm            import run_stage3


# ── Output column order ───────────────────────────────────────────────────────
ENRICHED_COLS = [
    # Stage2 keyword results
    "pest_QueryText",
    "pest_KccAns",
    "pest_text_english_google",
    "pesticide_KccAns",
    "pesticide_text_english_google",
    "keyword_match",
    "symptoms",
    # Stage3 Gemma (KccAns)
    "KccAns_pest_gemma",
    "KccAns_pesticide_gemma",
    # Stage3 Qwen3 (KccAns)
    "KccAns_pest_qwen3",
    "KccAns_pesticide_qwen3",
    # Stage3 Gemma (QueryText)
    "QueryText_pest_gemma",
    "QueryText_pesticide_gemma",
    # Stage3 Qwen3 (QueryText)
    "QueryText_pest_qwen3",
    "QueryText_pesticide_qwen3",
    # Stage3 symptoms
    "symptoms_gemma",
    "symptoms_qwen3",
    "pesticide_detail",
    # LLaMA cols — uncomment when Groq limit resets
    # "KccAns_pest_llama", "KccAns_pesticide_llama", "KccAns_pesticide_detail_llama",
    # "QueryText_pest_llama", "QueryText_pesticide_llama", "QueryText_pesticide_detail_llama",
    # "symptoms_llama",
    # Translation
    "KccAns_lang_detected_mira",
    "KccAns_lang_confidence_mira",
    "KccAns_text_english_indicTrans",
    "KccAns_text_english_google",
    # Meta
    "evidence",
    "confidence",
    "extraction_source",
    "detection_method",
    "processing_status",
]

# Drop these — redundant / internal / old flat names
COLS_TO_DROP = [
    "text_english_google",
    "pesticide",
    "pest",
    "is_pest_relevant",
    "lang_detected",
    "pest_final",
    # old flat names from previous pipeline versions
    "pest_llama", "pest_gemma",
    "pesticide_llama", "pesticide_gemma",
    "pesticide_detail_llama", "pesticide_detail_gemma",
    "symptoms_llama",
]

MASTER_PATH = "master_pest_list.parquet"


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _ckpt_path(output_dir: str, basename: str, stage: int) -> Path:
    ckpt_dir = Path(output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / f"{basename}_stage{stage}.pkl"


def _save_checkpoint(df: pd.DataFrame, output_dir: str, basename: str, stage: int):
    path = _ckpt_path(output_dir, basename, stage)
    df.to_pickle(str(path))
    print(f"[checkpoint] Stage {stage} saved → {path.name}")


def _load_checkpoint(output_dir: str, basename: str, stage: int) -> pd.DataFrame | None:
    path = _ckpt_path(output_dir, basename, stage)
    if path.exists():
        df = pd.read_pickle(str(path))
        print(f"[checkpoint] Stage {stage} loaded from {path.name} ({len(df)} rows)")
        return df
    return None


def _delete_checkpoints(output_dir: str, basename: str):
    ckpt_dir = Path(output_dir) / "checkpoints"
    deleted = list(ckpt_dir.glob(f"{basename}_stage*.pkl")) if ckpt_dir.exists() else []
    for f in deleted:
        f.unlink()
    if deleted:
        print(f"[checkpoint] Deleted {len(deleted)} checkpoint(s) for {basename}")


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 0 RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_stage0(df: pd.DataFrame) -> pd.DataFrame:
    load_mira()
    load_indictrans2()
    langs, confs, it2_results, google_results = [], [], [], []
    for text in tqdm(df["KccAns"], desc="[Stage 0] Translating"):
        lang, conf    = detect_language(text)
        it2_result    = translate_indicTrans(text, lang)
        google_result = translate_google(text, lang)
        time.sleep(GOOGLE_BATCH_PAUSE + random.uniform(0.3, 1.0))
        langs.append(lang)
        confs.append(conf)
        it2_results.append(it2_result)
        google_results.append(google_result)
    df["KccAns_lang_detected_mira"]      = langs
    df["KccAns_lang_confidence_mira"]    = confs
    df["KccAns_text_english_indicTrans"] = it2_results
    df["KccAns_text_english_google"]     = google_results
    print(f"[Stage 0] Done. {len(df)} rows translated.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE FILE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(input_path: str, output_dir: str = "outputs",
                 use_llm: bool = True, force_rerun: bool = False) -> dict:
    """
    Process one file through the full pipeline.

    Args:
        input_path  : path to raw .csv or .xlsx file
        output_dir  : folder where output + checkpoints are saved
        use_llm     : whether to run stage3 LLM extraction
        force_rerun : if True, delete checkpoints and re-run everything
    """
    os.makedirs(output_dir, exist_ok=True)
    basename = Path(input_path).stem
    print(f"\n{'='*55}\nProcessing: {basename}\n{'='*55}")

    if force_rerun:
        _delete_checkpoints(output_dir, basename)

    # ── Stage 1: Ingest ───────────────────────────────────────────────────────
    df = _load_checkpoint(output_dir, basename, stage=1)
    if df is None:
        print("\n===== STAGE 1: INGEST =====")
        df = load(input_path)
        _save_checkpoint(df, output_dir, basename, stage=1)
    else:
        print(f"[Stage 1] Skipped — checkpoint found.")

    # ── Stage 0: Translation ──────────────────────────────────────────────────
    df0 = _load_checkpoint(output_dir, basename, stage=0)
    if df0 is None:
        print("\n===== STAGE 0: TRANSLATION =====")
        df = run_stage0(df)
        _save_checkpoint(df, output_dir, basename, stage=0)
    else:
        print(f"[Stage 0] Skipped — checkpoint found.")
        df = df0

    # Stage 2: Keyword extraction 
    df2 = _load_checkpoint(output_dir, basename, stage=2)
    if df2 is None:
        print("\n===== STAGE 2: KEYWORD EXTRACTION =====")
        df = run_stage2(df)
        _save_checkpoint(df, output_dir, basename, stage=2)
    else:
        print(f"[Stage 2] Skipped — checkpoint found.")
        df = df2

    # Stage 3: LLM extraction 
    if use_llm:
        df3 = _load_checkpoint(output_dir, basename, stage=3)
        if df3 is None:
            print("\n===== STAGE 3: LLM EXTRACTION =====")
            df = run_stage3(df)
            _save_checkpoint(df, output_dir, basename, stage=3)
        else:
            print(f"[Stage 3] Skipped — checkpoint found.")
            df = df3
    else:
        print("\n[Stage 3] Skipped (use_llm=False)")
        for col in [
            "KccAns_pest_gemma",    "KccAns_pesticide_gemma",    
            "KccAns_pest_qwen3",    "KccAns_pesticide_qwen3",    
            "QueryText_pest_gemma", "QueryText_pesticide_gemma", 
            "QueryText_pest_qwen3", "QueryText_pesticide_qwen3", "pesticide_detail",
            "symptoms_gemma", "symptoms_qwen3",
        ]:
            if col not in df.columns:
                df[col] = ""

    # ── Drop redundant columns ────────────────────────────────────────────────
    for col in COLS_TO_DROP:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # ── Reorder columns ───────────────────────────────────────────────────────
    existing_enriched = [c for c in ENRICHED_COLS if c in df.columns]
    original_cols     = [c for c in df.columns if c not in ENRICHED_COLS]
    df = df[existing_enriched + original_cols]

    # ── Save final output ─────────────────────────────────────────────────────
    out_path = os.path.join(output_dir, f"{basename}_enriched.xlsx")
    df.to_excel(out_path, index=False, engine="openpyxl")
    print(f"\n[Pipeline] Saved → {out_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*55}\nSUMMARY: {basename}")
    print(df["processing_status"].value_counts().to_string())
    print(f"\nRows with pest found:")
    for col in ["pest_KccAns", "pest_QueryText", "pest_text_english_google",
                "KccAns_pest_gemma", "KccAns_pest_qwen3",
                "QueryText_pest_gemma", "QueryText_pest_qwen3"]:
        if col in df.columns:
            n = df[col].apply(lambda x: bool(str(x).strip() and str(x).lower() not in ("nan",""))).sum()
            print(f"  {col:<45} {n}")
    print(f"\nRows with pesticide_detail:")
    for col in ["KccAns_pesticide_detail_gemma", "KccAns_pesticide_detail_qwen3",
                "QueryText_pesticide_detail_gemma", "QueryText_pesticide_detail_qwen3"]:
        if col in df.columns:
            n = df[col].apply(lambda x: bool(str(x).strip() and str(x).lower() not in ("nan",""))).sum()
            print(f"  {col:<45} {n}")
    if "KccAns_lang_detected_mira" in df.columns:
        print(f"\nLanguage breakdown (MIRA):")
        print(df["KccAns_lang_detected_mira"].value_counts().to_string())

    return {"enriched_file": out_path, "rows": len(df)}


# ─────────────────────────────────────────────────────────────────────────────
# BATCH RUN — folder-based, loops over all CSV/XLSX files
# ─────────────────────────────────────────────────────────────────────────────
from ingest import reset_dedup_cache
reset_dedup_cache()   # clear seen-set so each batch run starts fresh

def run_batch(folder_path: str, output_dir: str = "outputs",
              use_llm: bool = True, force_rerun: bool = False):
    """
    Process all CSV and XLSX files in a folder.

    Args:
        folder_path : path to folder containing input files
                      e.g. "Punjab_2024/" → processes 1.csv, 2.csv, ... 12.csv
        output_dir  : where enriched outputs + checkpoints are saved
        use_llm     : whether to run LLM stage
        force_rerun : if True, ignore checkpoints and re-run everything

    Models (MIRA, IndicTrans2, Gemma, Qwen3) are loaded ONCE and reused
    across all files — no redundant loading between files.

    Example:
        run_batch("Punjab_2024/", output_dir="outputs/Punjab_2024")
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    # Collect all CSV and XLSX files, sorted by name
    files = sorted(
        list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")),
        key=lambda p: p.name
    )

    if not files:
        print(f"[batch] No CSV/XLSX files found in {folder_path}")
        return

    print(f"\n[batch] Found {len(files)} file(s) in {folder_path}")
    for i, f in enumerate(files, 1):
        print(f"  {i:>3}. {f.name}")

    os.makedirs(output_dir, exist_ok=True)
    results = []

    for i, file_path in enumerate(files, 1):
        basename  = file_path.stem
        done_flag = Path(output_dir) / f"{basename}_enriched.xlsx"

        print(f"\n{'─'*55}")
        print(f"[batch] File {i}/{len(files)}: {file_path.name}")

        # Skip if already done (unless force_rerun)
        if done_flag.exists() and not force_rerun:
            print(f"[batch] Already done — skipping. (Delete {done_flag.name} to re-run)")
            results.append({"file": file_path.name, "status": "skipped", "rows": "—"})
            continue

        try:
            result = run_pipeline(
                input_path  = str(file_path),
                output_dir  = output_dir,
                use_llm     = use_llm,
                force_rerun = force_rerun,
            )
            results.append({
                "file":   file_path.name,
                "status": "done",
                "rows":   result["rows"],
                "output": result["enriched_file"],
            })
        except Exception as e:
            print(f"[batch] ERROR on {file_path.name}: {e}")
            results.append({"file": file_path.name, "status": f"ERROR: {e}", "rows": "—"})
            continue  # don't stop — move to next file

    # ── Batch summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"[batch] COMPLETE — {len(files)} files processed")
    print(f"{'─'*55}")
    for r in results:
        status = r["status"]
        print(f"  {r['file']:<40} {status:<10} rows={r.get('rows','—')}")

    # ── Master pest list ───────────────────────────────────────────────────────
    print(f"\n── Master pest list (Qwen3) ──")
    master = get_master_summary()
    if not master.empty:
        print(master.head(20).to_string(index=False))
        master.to_csv(Path(output_dir) / "master_summary.csv", index=False)
        print(f"\nSaved → {output_dir}/master_summary.csv")


# ─────────────────────────────────────────────────────────────────────────────
# FREQUENCY SUMMARY + MASTER LIST
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(df: pd.DataFrame,
                  pest_col: str = "KccAns_pest_qwen3") -> pd.DataFrame:
    records, pest_counter = [], Counter()
    for _, row in df.iterrows():
        pest_str = str(row.get(pest_col, ""))
        if not pest_str or pest_str.lower() == "nan":
            continue
        for pest in pest_str.split("|"):
            p = pest.strip()
            if p:
                pest_counter[p] += 1
    total_rows = len(df)
    for pest, count in pest_counter.most_common():
        pest_rows = df[df[pest_col].str.contains(re.escape(pest), na=False, case=False)]
        crops     = [str(c) for c in pest_rows["Crop"].dropna().unique()
                     if str(c) != "nan"] if "Crop" in df.columns else []
        districts = [str(d) for d in pest_rows["DistrictName"].dropna().unique()
                     if str(d) != "nan"] if "DistrictName" in df.columns else []
        records.append({
            "pest":               pest,
            "count":              count,
            "pct_of_rows":        round(count / total_rows * 100, 2),
            "crops_affected":     ", ".join(crops[:5]),
            "districts_affected": ", ".join(districts[:5]),
        })
    return pd.DataFrame(records)


def update_master(summary: pd.DataFrame, source_file: str):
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


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # # ── Option A: Single file ─────────────────────────────────────────────────
    run_pipeline(
        input_path  = "MADHYA PRADESH_2025_07_0038.xlsx",
        output_dir  = "outputs",
        use_llm     = True,
        force_rerun = False,  # True = ignore checkpoints, re-run from scratch
    )

    # ── Option B: Full folder batch ───────────────────────────────────────────
    # Processes all CSV/XLSX files in the folder.
    # Each file gets its own checkpoint — crashes mid-file resume automatically.
    #
    # run_batch(
    #     folder_path = "Punjab_2024/",
    #     output_dir  = "outputs/Punjab_2024",
    #     use_llm     = True,
    #     force_rerun = False,
    # )

    # ── Option C: Specific list of files ─────────────────────────────────────
    # If you only want to run certain files in a folder:
    #
    # import glob
    # files = sorted(glob.glob("Punjab_2024/*.csv"))[:6]  # first 6 files
    # for f in files:
    #     run_pipeline(f, output_dir="outputs/Punjab_2024", use_llm=True)