"""
Stage 1 — Ingestion
====================
Loads a raw KCC CSV file and prepares it for downstream stages.

What this module does:
  1. Loads the CSV into a DataFrame
  2. Assigns a stable row_id (file_name + row index) for traceability
  3. Concatenates QueryText + KccAns into a single `text` field
     The pest name often appears only in the answer, not the question
  4. Flags rows that are almost certainly NOT pest-related (weather, 
     fertilizer, scheme queries) so we can skip expensive LLM calls on them
  5. Returns a clean DataFrame ready for Stage 2

Output columns added:
  - row_id          : unique identifier  e.g. "kcc_data_row42"
  - text            : QueryText + " " + KccAns (NaN-safe)
  - is_pest_relevant: True/False flag — False rows skip Stage 4
"""

from email.mime import text

import pandas as pd
import re
from pathlib import Path

# These query types almost never mention a pest.
# Rows matching these will be flagged is_pest_relevant=False.
# You can extend this list as you explore more files.

NON_PEST_QUERY_TYPES = {
    "government schemes",
    "weather",
    "sowing time and weather",
    "crop insurance",
    "credit",
    "market information",
    "training and exposure visits",
    "water management",
    "water management, micro irrigation",
    "field preparation",
    "fish fingerling production",
    "na (not applicable)",
}
 
#  Tier 3: GRAY ZONE — only process if pest keyword found 
GRAY_ZONE_QUERY_TYPES = {
    "nutrient management",
    "cultural practices",
    "varieties",
    "seeds and planting material",
    "nutrient deficiency/excessiveness management",
    "water management",
    "field preparation",
    "soil testing",
    "seed availability",
}
# WEED_ONLY_QUERY_TYPES = {
#     "weed management",
# }
# Tier 1: ALWAYS process
ALWAYS_PEST_QUERY_TYPES = {
    "fertilizer use and availability",
    "plant protection",
    "insect management",
    "weed management",
}

PEST_HINT_KEYWORDS = [
    # English
    r"\bpest\b", r"\binsect\b", r"\bdisease\b", r"\bfungus\b", r"\bfungal\b",
    r"\bblight\b", r"\bwilt\b", r"\baphid\b", r"\barmyworm\b", r"\bborer\b",
    r"\blarva\b", r"\blarv", r"\bweevil\b", r"\bwhitefly\b", r"\bnematode\b",
    r"\brust\b", r"\bmite\b", r"\bthrips?\b", r"\brot\b", r"\bscab\b",
    r"\bleaf\s*(spot|curl|miner|hopper)", r"\bstem\s*borer\b",

    # Hindi
    r"इल्ली", r"कीट", r"रोग", r"फफूंद", r"माहू", r"एफिड",
    r"झुलसा", r"उकठा", r"चेपा", r"तना\s*छेदक",r"सैनिक\s*कीट",   # armyworm (Hindi)
    r"फॉल\s*आर्मीवर्म", 

    # Punjabi (Gurmukhi)
    r"ਕੀੜਾ", r"ਕੀੜੇ", r"ਕੀਟ",              # pest/insect
    r"ਬਿਮਾਰੀ", r"ਰੋਗ",                    # disease
    r"ਫਫੂੰਦ", r"ਫੰਗਸ",                    # fungus
    r"ਸੁੰਡ",                              # larva/caterpillar (very common)
    r"ਮਾਹੂ", r"ਚੇਪਾ",                     # aphid (shared with Hindi)
    r"ਤਨਾ\s*ਛੇਦਕ",                       # stem borer
    r"ਪੱਤਾ\s*(ਦਾਗ|ਮੁੜਨਾ|ਖਾਣ ਵਾਲਾ)",     # leaf spot / curl / miner
    r"ਝੁਲਸਾ",                            # blight
    r"ਸੜਨ",                              # rot
    r"ਕਾਲਾ\s*ਜ਼ੰਗ",                      # rust (literal: black rust)
    
    # Punjabi (Romanized / informal typing)
    r"keeda", r"keere", r"keet",
    r"bimari", r"rog",
    r"fungus", r"fafund",
    r"sund", r"mahun?", r"chepa",
    r"tana\s*chedak",
    
    r"root\s*(insect|grub|worm|pest)",   # root grub queries
    r"सफेद\s*गिडार",                    # white grub (Hindi)
    r"गिडार",
]

HARD_SKIP_PATTERNS = re.compile(
    r"(मौसम\s*विभाग|weather\s*forecast|भारतीय\s*मौसम"
    r"|INCOMPLETE\s+CALL|Remote\s+Disconnected"
    r"|PM\s+Kisan\s+Samman|पीएम\s*किसान\s*सम्मान"
    r"|slot\s+booking|mandi\s+rate|market\s+price)",
    flags=re.IGNORECASE
)

# Pre-compile for speed
_PEST_PATTERN = re.compile("|".join(PEST_HINT_KEYWORDS),flags=re.IGNORECASE)

OUTPUT_COLS = {
    "lang_detected":     "",        # "hi", "en", "pa" etc
    "evidence":          "",        # exact phrase that triggered detection
    "pest":              "",        # canonical pest name(s), pipe-separated if multiple
    "pesticide":         "",        # detected from text, or "LLM suggested: X"
    "pesticide_detail":  "",   
    "symptoms":          "",
    "confidence":        0.0,       # 0.0 – 1.0
    "extraction_source": "",        # keyword | fuzzy | llm
    "detection_method":  "",        # keyword:hindi_devanagari | llm:symptom → ... | etc
    "processing_status": "pending", # pending | processed | skipped | error
}

def load(file_path: str | Path) -> pd.DataFrame:
    file_path = Path(file_path)
 
    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path, low_memory=False)
    elif file_path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(file_path, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file type: {file_path.suffix}")
 
    print(f"[ingest] Loaded {len(df)} rows from {file_path.name}")
 
    stem         = file_path.stem
    df["row_id"] = [f"{stem}_row{i}" for i in df.index]
 
    query_text  = df["QueryText"].fillna("").astype(str).str.strip()
    kcc_ans     = df["KccAns"].fillna("").astype(str).str.strip()
    df["text"]  = query_text + " [ANS] " + kcc_ans
 
    df["is_pest_relevant"] = df.apply(_is_pest_relevant, axis=1)
 
    for col, default in OUTPUT_COLS.items():
        if col not in df.columns:
            df[col] = default
 
    df.loc[~df["is_pest_relevant"], "processing_status"] = "skipped"
 
    n_relevant = int(df["is_pest_relevant"].sum())
    n_total    = len(df)
    print(f"[ingest] {n_relevant}/{n_total} rows pest-relevant "
          f"({100*n_relevant/n_total:.1f}%)")
    print(f"[ingest] {n_total - n_relevant} rows marked 'skipped'")
    return df

def _is_pest_relevant(row: pd.Series) -> bool:
    qt   = str(row.get("QueryType", "")).strip().lower()
    text = str(row.get("text", ""))
    
    has_hint = bool(_PEST_PATTERN.search(text))
 
    # Tier 1: always process
    if qt in ALWAYS_PEST_QUERY_TYPES:
        return True
 
    # Tier 2: skip entirely unless hint found
    if qt in NON_PEST_QUERY_TYPES:
        return has_hint
 
    # Tier 3: gray zone — only if pest hint found in text
    if qt in GRAY_ZONE_QUERY_TYPES:
        return has_hint
    
    if HARD_SKIP_PATTERNS.search(text) and not _PEST_PATTERN.search(text):
        return False
    
    # if qt in WEED_ONLY_QUERY_TYPES:
    #     return False   # skip entirely — weeds aren't pests in your schema
    # Everything else (unknown QueryTypes): process
    return True

def save_output(df: pd.DataFrame, original_path: str | Path,
                out_dir: str | Path = "outputs") -> Path:
    original_path = Path(original_path)
    out_dir       = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{original_path.stem}_enriched.xlsx"
    df.to_excel(out_path, index=False, engine="openpyxl")
    print(f"[ingest] Saved → {out_path}")
    return out_path

if __name__ == "__main__":
    import sys
    path = 'MADHYA PRADESH_2025_07_0038.xlsx'
    df = load(path)

    print("\n── Sample of processed rows ──")
    print(df[["row_id", "QueryType", "is_pest_relevant", "text"]].head(10).to_string(max_colwidth=80))

    print("\n── is_pest_relevant breakdown ──")
    print(df["is_pest_relevant"].value_counts())

    print("\n── QueryType distribution (relevant rows only) ──")
    print(df[df["is_pest_relevant"]]["QueryType"].value_counts())