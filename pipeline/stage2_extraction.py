"""
STAGE 2 — Keyword / Regex / Fuzzy Extraction  (v6)
====================================================
Changes v6:
  - Extended _PEST_REGEX: girdle beetle, lepidopteran, rats/rodents, चूहे, 
    गर्डल बीटल, रस चूसक, semi-looper, thrips, jassid added
  - pest_text_english_google: added Google-translate variant patterns
    (e.g. "white mosquito"→whitefly, "army worm"→armyworm, "caterpillar"→इल्ली)
  - symptoms: runs ONLY on combined `text` column (QueryText + [ANS] + KccAns)
    output is bilingual — if pattern is Hindi→Hindi, English→English
  - Dropped: text_english_google, pesticide_detail, pesticide, pest, 
    is_pest_relevant, lang_detected columns

Column → source mapping (printed at end):
  pest_QueryText                : keyword/regex/fuzzy on QueryText only
  pest_KccAns                   : keyword/regex/fuzzy on KccAns only (raw Hindi/regional)
  pest_text_english_google      : keyword/regex/fuzzy on KccAns_text_english_google
  pesticide_KccAns              : regex on KccAns only
  pesticide_text_english_google : regex on KccAns_text_english_google only
  keyword_match                 : all evidence phrases from all 3 sources merged
  symptoms                      : keyword patterns on `text` column ONLY (bilingual)
"""

import re
import json
import pandas as pd
from rapidfuzz import fuzz
from pathlib import Path

LANG_KEYS = {
    "english":          "en",
    "scientific":       "scientific",
    "hindi_devanagari": "hi",
    "hindi_roman":      "hi_roman",
    "punjabi_gurmukhi": "pa",
    "punjabi_roman":    "pa_roman",
    "marathi":          "mr",
    "telugu":           "te",
    "bengali":          "bn",
}

PEST_DICT_PATH = Path("pests.json")

def _load_and_flatten(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        pest_dict = json.load(f)
    print(f"[extract] Loaded {len(pest_dict)} pest groups from {path.name}")
    entries = []
    for group_name, group_data in pest_dict.items():
        aliases = {
            k: v for k, v in group_data.items()
            if isinstance(v, list)
        }
        verified = aliases.get("verified", {})
        for lang_key, terms in aliases.items():
            if lang_key == "verified" or not isinstance(terms, list):
                continue
            lang_tag = LANG_KEYS.get(lang_key, lang_key)
            v_status = verified.get(lang_key, "unverified")
            for term in terms:
                if term and isinstance(term, str):
                    entries.append({
                        "variant":    term.lower().strip(),
                        "lang_key":   lang_key,
                        "lang_tag":   lang_tag,
                        "group":      group_name,
                        "species":    None,
                        "scientific": None,
                        "verified":   v_status,
                    })
        for species_name, sp_data in group_data.get("species", {}).items():
            sci    = sp_data.get("scientific", "")
            sp_ver = sp_data.get("verified", {})
            for lang_key, terms in sp_data.items():
                if lang_key in ("scientific", "verified") or not isinstance(terms, list):
                    continue
                lang_tag = LANG_KEYS.get(lang_key, lang_key)
                v_status = sp_ver.get(lang_key, "unverified")
                for term in terms:
                    if term and isinstance(term, str):
                        entries.append({
                            "variant":    term.lower().strip(),
                            "lang_key":   lang_key,
                            "lang_tag":   lang_tag,
                            "group":      group_name,
                            "species":    species_name,
                            "scientific": sci,
                            "verified":   v_status,
                        })
    entries.sort(key=lambda x: len(x["variant"]), reverse=True)
    print(f"[extract] Built lookup with {len(entries)} total variants")
    return entries

INDEX = _load_and_flatten(PEST_DICT_PATH)

FUZZ_THRESHOLD = 93
MIN_WORD_LEN   = 5

# ── Pest regex ────────────────────────────────────────────────────────────────
# Each pattern covers spacing/spelling/script/transliteration variants.
# Google-translate artifact patterns included for pest_text_english_google column.
_PEST_REGEX = {
    # ── Common insects ──
    "leaf miner":         re.compile(r"leaf[\s\-]*miner", re.IGNORECASE),
    "stem borer":         re.compile(r"stem[\s\-]*borer|तना\s*छेदक", re.IGNORECASE),
    "whitefly":           re.compile(r"white[\s\-]*fl(?:y|ies)|white\s*mosqu?i?t?o?s?|सफेद\s*मक्खी|सफेद\s*मच्छर", re.IGNORECASE),
    "pod borer":          re.compile(r"pod[\s\-]*borer|फली\s*छेदक", re.IGNORECASE),
    "shoot fly":          re.compile(r"shoot[\s\-]*fly", re.IGNORECASE),
    "fruit fly":          re.compile(r"fruit[\s\-]*fly", re.IGNORECASE),
    "mealy bug":          re.compile(r"mealy[\s\-]*bug", re.IGNORECASE),
    "brown plant hopper": re.compile(r"brown[\s\-]*plant[\s\-]*hopper", re.IGNORECASE),
    "stem fly":           re.compile(r"tana[\s\-]*makkhi|तना[\s/]*मक्खी", re.IGNORECASE),

    # ── Sucking pests — all variants ──
    "sucking pest":       re.compile(
        r"sucking[\s\-]*(?:pest|insect|bug)s?"
        r"|सकिंग\s*पेस्ट"
        r"|रस[\s]*चूस(?:ने|क|क)\s*(?:वाले?\s*)?कीट"
        r"|रसचूसने\s*वाले\s*कीट"
        r"|रस\s*चूसक\s*कीट",
        re.IGNORECASE),

    # ── Caterpillar / larva / इल्ली — many variants ──
    "caterpillar":        re.compile(
        r"caterpill?ar[s]?"
        r"|larva[e]?|larvae"
        r"|इल्ल[ीि][यं]?ों?"
        r"|इल्ल[ीि]"
        r"|हरि?\s*इल्ली"
        r"|सुंड[ी]?"
        r"|ਸੁੰਡ",
        re.IGNORECASE),

    # ── Lepidopteran ──
    "lepidopteran":       re.compile(
        r"lepidopter[ae]n?\s*(?:insect)?"
        r"|lapi[dt]opter"
        r"|लैपिडोप्टेरन"
        r"|लेपिडॉप्टेरन"
        r"|लेपिडोप्टेरन",
        re.IGNORECASE),

    # ── Semi-looper ──
    "semi looper":        re.compile(r"semi[\s\-]*looper", re.IGNORECASE),

    # ── Thrips ──
    "thrips":             re.compile(r"\bthrips?\b|थ्रिप्स", re.IGNORECASE),

    # ── Jassid / leaf hopper ──
    "jassid":             re.compile(r"\bjassid[s]?\b|जैसिड|जसीद|jas[s]?id", re.IGNORECASE),

    # ── Root related ──
    "root insect":        re.compile(r"root[\s\-]*insect|जड़[\s]*(?:कीट|कीड़े?|से\s*सम्बंधित\s*कीट)", re.IGNORECASE),
    "root rot":           re.compile(r"root[\s\-]*rot|जड़\s*सड़न|जड़\s*गलन", re.IGNORECASE),
    "white grub":         re.compile(r"white[\s\-]*grub|सफेद[\s]*गिडार|गिडार", re.IGNORECASE),

    # ── Girdle beetle ──
    "girdle beetle":      re.compile(r"girdle[\s\-]*beetle|गर्डल\s*बीटल|गिर्डल\s*बीटल", re.IGNORECASE),

    # ── Rats / rodents ──
    "rat":                re.compile(
        r"\brats?\b|rodents?\s*(?:attack)?"
        r"|चूह[ेोों]"
        r"|मूषक",
        re.IGNORECASE),

    # ── Fall armyworm ──
    "fall armyworm":      re.compile(
        r"fall[\s\-]*army[\s\-]*worm"
        r"|फाल[\s]*आर्मी[\s]*वर्म"
        r"|फॉल[\s]*आर्मी"
        r"|सैनिक\s*कीट",
        re.IGNORECASE),

    # ── Fungal attack — treated as pest per user request ──
    "fungal attack":      re.compile(
        r"fungal[\s\-]*attack"
        r"|फफूंद[\s]*जनित[\s]*रोग"
        r"|फफूंदी\s*(?:रोग|का\s*प्रकोप)?",
        re.IGNORECASE),

    # ── Wild animals ──
    "wild animal":        re.compile(r"wild[\s\-]*animal|जंगली[\s]*जानवर", re.IGNORECASE),
    "nilgai":             re.compile(r"नीलगाय|nilgai|neel\s*gai", re.IGNORECASE),

    # ── Weeds ──
    "broad leaf weed":    re.compile(
        r"broad[\s\-]*leaf[\s\-]*weed"
        r"|चौड़ी[\s]*पत्ती[\s]*(?:के\s*)?(?:वाले\s*)?खरपतवार?"
        r"|चौड़ी\s*पत्ती\s*वाले"
        r"|चौड़े[\s]*(?:और[\s]*संकरे\s*)?खरपतवार",
        re.IGNORECASE),
    "narrow leaf weed":   re.compile(
        r"narrow[\s\-]*(?:leaf[\s\-]*)?weed"
        r"|grassy[\s\-]*weed"
        r"|सकरी[\s]*पत्ती[\s]*(?:के\s*)?खरपतवार?"
        r"|घांस?\s*कुल[\s]*(?:के\s*)?खरपतवार?"
        r"|संकरी[\s]*(?:एवं\s*)?(?:पत्ती)?",
        re.IGNORECASE),

    # ── Mildew / blight / wilt ──
    "powdery mildew":     re.compile(r"powdery[\s\-]*mildew", re.IGNORECASE),
    "yellow mosaic":      re.compile(r"yellow[\s\-]*mosaic", re.IGNORECASE),
}

# ── Symptom patterns — bilingual, run on `text` column only ──────────────────
# Each tuple: (pattern, english_label, hindi_label)
# If both scripts present, both labels returned.
_SYMPTOM_PATTERNS = [
    (re.compile(r"yellow(?:ing|ish)?\s+(?:of\s+)?(?:leaves?|leaf|foliage|plant|crop)|leaves?\s+(?:turn(?:ing)?\s+)?yellow|\byellowing\b", re.IGNORECASE),
     "yellowing of leaves", "पत्तियां पीली होना"),
    (re.compile(r"leaf\s+curl(?:ing)?", re.IGNORECASE),
     "leaf curling", "पत्ती मुड़ना"),
    (re.compile(r"dead\s+heart", re.IGNORECASE),
     "dead heart", None),
    (re.compile(r"holes?\s+in\s+(?:stem|stalk|leaf|leaves?)", re.IGNORECASE),
     "holes in stem/leaf", None),
    (re.compile(r"stunted\s+growth", re.IGNORECASE),
     "stunted growth", None),
    (re.compile(r"wilting?", re.IGNORECASE),
     "wilting", "मुरझाना"),
    (re.compile(r"white\s+powder(?:y)?", re.IGNORECASE),
     "white powdery growth", "सफेद चूर्ण"),
    (re.compile(r"brown(?:ing)?\s+(?:of\s+)?(?:tips?|leaves?|edges?)", re.IGNORECASE),
     "browning of leaves", None),
    # Hindi-only patterns
    (re.compile(r"पत्त[ियों]+\s*पील[ीिा]|पत्त[ियों]+\s*का\s*(?:पीला|मुड़)", re.IGNORECASE),
     None, "पत्तियां पीली होना"),
    (re.compile(r"\bपीलापन\b", re.IGNORECASE),
     None, "पीलापन"),
    (re.compile(r"पत्त[ियों]+\s*मुड़", re.IGNORECASE),
     None, "पत्ती मुड़ना"),
    (re.compile(r"सफेद\s*चूर्ण", re.IGNORECASE),
     None, "सफेद चूर्ण"),
    (re.compile(r"तना\s*सड़|तना\s*गलन", re.IGNORECASE),
     None, "तना सड़न"),
    (re.compile(r"पत्त[ियों]+\s*(?:पर\s*)?(?:दाग|धब्बे)", re.IGNORECASE),
     None, "पत्तियों पर दाग/धब्बे"),
    (re.compile(r"झुलस", re.IGNORECASE),
     None, "झुलसा"),
    (re.compile(r"उकठ", re.IGNORECASE),
     None, "उकठा"),
    (re.compile(r"जड़\s*(?:गलन|सड़न)", re.IGNORECASE),
     None, "जड़ गलन"),
]

def _contains_hindi(text: str) -> bool:
    return bool(re.search(r'[\u0900-\u097F]', text))

def _contains_english(text: str) -> bool:
    return bool(re.search(r'[A-Za-z]', text))

def extract_symptoms(text: str) -> str:
    """
    Run symptom patterns on the `text` column (QueryText + [ANS] + KccAns).
    Output is bilingual:
      - If text has Hindi and pattern has Hindi label → include Hindi
      - If text has English and pattern has English label → include English
      - If both → include both (deduped)
    """
    if not isinstance(text, str):
        return ""

    has_hindi   = _contains_hindi(text)
    has_english = _contains_english(text)
    found, seen = [], set()

    for pattern, en_label, hi_label in _SYMPTOM_PATTERNS:
        if not pattern.search(text):
            continue
        # Add English label if text has English and label exists
        if has_english and en_label:
            norm = en_label.strip().lower()
            if norm not in seen:
                seen.add(norm)
                found.append(en_label)
        # Add Hindi label if text has Hindi and label exists
        if has_hindi and hi_label:
            norm = hi_label.strip().lower()
            if norm not in seen:
                seen.add(norm)
                found.append(hi_label)

    return " | ".join(found) if found else ""


# ── Pesticide extraction ──────────────────────────────────────────────────────

_PESTICIDE_NAMED = re.compile(
    r"""
    (?:[\u0900-\u097F\u0A00-\u0A7F][^\u0000-\u0040\u005B-\u0060\u007B-\u00BF]{1,40}?)
    (?:
        (?:\s+\d+(?:\.\d+)?(?:\s*%|w/w|w/v)?\s*
           (?:EC|WP|SC|SL|SG|WG|FS|WDG|WS|ई\.सी\.|एससी|डब्ल्यूपी|एसजी|डब्ल्यूडीजी|डब्ल्यूजी|एसएल|WP))
        |(?:\s*\([^)]{2,80}\))
    )
    (?:\s+\d+(?:[,\-]\d+)?\s*(?:ml|g|kg|liter|litre|ली|मिली|ग्राम|किलो|एमएल|मिलीलीटर|किलोग्राम|ltr|gram)
       (?:\s*(?:per|प्रति)\s*\w+)?)?
    """,
    re.VERBOSE | re.IGNORECASE
)

_PESTICIDE_LATIN = re.compile(
    r"""
    [A-Za-z][A-Za-z\s\-\.]{3,40}?
    (?:
        (?:\s+\d+(?:\.\d+)?(?:\s*%|w/w|w/v)?\s*
           (?:EC|WP|SC|SL|SG|WG|FS|WDG|WS))
        |(?:\s*\([^)]{2,80}\))
    )
    (?:\s+\d+(?:[,\-]\d+)?\s*(?:ml|g|kg|liter|litre|gram)
       (?:\s*(?:per|प्रति)\s*\w+)?)?
    """,
    re.VERBOSE | re.IGNORECASE
)

_FERTILIZER = re.compile(
    r"(?:नैनो\s*(?:डी\s*ए\s*पी|यूरिया|DAP|dap)"
    r"|N\s*P\s*K\s*\d+:\d+:\d+|NPK\s*\d+:\d+:\d+"
    r"|DAP|यूरिया|Urea|MOP|म्यूरेट\s*ऑफ\s*पोटाश"
    r"|[Zz]inc\s*[Ss]ulphate|जिंक\s*सल्फेट"
    r"|बोरॉन|Boron|[Ss]ulfur\b|सल्फर"
    r"|ह्यूमिक\s*एसिड|humic\s*acid"
    r"|सुपर\s*फासफेट|super\s*phosphate|SSP"
    r"|गोबर\s*की\s*खाद|FYM|vermicompost)"
    r"(?:\s+\d+(?:\.\d+)?(?:\s*%|w/w)?(?:\s*\w+)?)?"
    r"(?:\s+\d+(?:[,\-]\d+)?\s*(?:kg|g|किलो|ग्राम|ml|एमएल|टन|liter|litre|ली)"
    r"(?:\s*(?:per|प्रति)\s*\w+)?)?",
    re.IGNORECASE
)

_PESTICIDE_BLACKLIST = re.compile(
    r"^(farmer|किसान|crop|फसल|plant|पौधा|leaf|पत्त|control|नियंत्रण"
    r"|spray|छिड़काव|water|पानी|soil|मिट्टी|growth|बढ़वार|management"
    r"|मक्का|मक्के|सोयाबीन|बैंगन|धान|गेहूं|फसल में|किसान भाई)$",
    re.IGNORECASE
)

def _is_latin(text: str) -> bool:
    return sum(1 for c in text if ord(c) < 591) / max(len(text), 1) > 0.8

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s\u0900-\u097F\u0A00-\u0A7F]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

HINDI_SUFFIXES  = re.compile(
    r"(ों|ओं|ियों|ियाँ|िया|ियां|ें|एं|ाएं|ाओं|वाला|वाली|वाले|कर|ने|में|का|की|के|को|से|पर|ना|नी|नें)$"
)
PUNJABI_SUFFIXES = re.compile(r"(ਾਂ|ੀਆਂ|ੇ|ਵਾਲਾ|ਵਾਲੀ|ਵਾਲੇ|ਦਾ|ਦੀ|ਦੇ|ਨੂੰ|ਤੋਂ|ਵਿੱਚ)$")

def _stem(word: str) -> str:
    w = HINDI_SUFFIXES.sub("", word.strip())
    w = PUNJABI_SUFFIXES.sub("", w.strip())
    return w

def extract_pesticide(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    found, seen = [], set()
    for pattern in (_PESTICIDE_NAMED, _PESTICIDE_LATIN):
        for m in pattern.finditer(text):
            span = m.group(0).strip()
            if len(span) < 5:
                continue
            core = span.split()[0] if span.split() else span
            if _PESTICIDE_BLACKLIST.match(core):
                continue
            norm = re.sub(r"\s+", " ", span.lower())
            if norm not in seen:
                seen.add(norm)
                found.append(span)
    for m in _FERTILIZER.finditer(text):
        span = m.group(0).strip()
        norm = re.sub(r"\s+", " ", span.lower())
        if norm not in seen and len(span) >= 2:
            seen.add(norm)
            found.append(span)
    return " | ".join(found) if found else ""


# ── Core match function ───────────────────────────────────────────────────────

def _match_part(text: str, source: str = "") -> list[dict]:
    if not text or not text.strip():
        return []
    text_orig = text
    text_norm = normalize(text)
    found = {}

    # Layer A: Exact match
    for entry in INDEX:
        variant  = entry["variant"]
        lang_key = entry["lang_key"]
        key      = (variant, lang_key)
        if key in found:
            continue
        if _is_latin(variant):
            m = re.search(r"\b" + re.escape(variant) + r"\b", text_norm)
            if m:
                orig = re.search(r"\b" + re.escape(variant) + r"\b", text_orig, re.IGNORECASE)
                found[key] = {**entry, "matched_original": orig.group(0) if orig else m.group(0),
                               "confidence": 1.0, "method": "keyword", "source": source}
        else:
            text_lower = text_orig.lower()
            if variant in text_lower:
                idx_pos = text_lower.find(variant)
                found[key] = {**entry,
                               "matched_original": text_orig[idx_pos: idx_pos + len(variant)],
                               "confidence": 1.0, "method": "keyword", "source": source}

    # Layer B: Regex
    for pest_name, pattern in _PEST_REGEX.items():
        m = pattern.search(text_orig)
        if m:
            key = (pest_name.lower(), "regex")
            if key not in found:
                found[key] = {
                    "variant": pest_name.lower(), "lang_key": "regex",
                    "lang_tag": "en", "group": pest_name, "species": None,
                    "scientific": None, "verified": "regex",
                    "matched_original": m.group(0),
                    "confidence": 1.0, "method": "regex", "source": source,
                }

    # Layer C: Indic stem match
    tokens = text_orig.split()
    for token in tokens:
        if len(token) < 3:
            continue
        token_stem = _stem(token.lower())
        if len(token_stem) < 3:
            continue
        for entry in INDEX:
            variant  = entry["variant"]
            lang_key = entry["lang_key"]
            key      = (variant, lang_key)
            if key in found or _is_latin(variant):
                continue
            variant_stem = _stem(variant)
            if len(variant_stem) < 3:
                continue
            if token_stem == variant_stem:
                found[key] = {**entry, "matched_original": token,
                               "confidence": 0.95, "method": "keyword_stem", "source": source}

    # Layer D: Fuzzy (Latin only)
    words = text_norm.split()
    for word in words:
        if word.isnumeric() or len(word) < MIN_WORD_LEN:
            continue
        for entry in INDEX:
            variant  = entry["variant"]
            lang_key = entry["lang_key"]
            key      = (variant, lang_key)
            if key in found or len(variant) < MIN_WORD_LEN or not _is_latin(variant):
                continue
            score = fuzz.ratio(word, variant)
            if score >= FUZZ_THRESHOLD:
                orig = re.search(r"\b" + re.escape(word) + r"\b", text_orig, re.IGNORECASE)
                found[key] = {**entry,
                               "matched_original": orig.group(0) if orig else word,
                               "confidence": round(score / 100, 2),
                               "method": "fuzzy", "source": source}

    return list(found.values())


def _extract_pests_from_text(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {"pest": "", "evidence": "", "lang_detected": "",
                "confidence": 0.0, "extraction_source": "", "detection_method": ""}
    matches = _match_part(text, source="input")
    if not matches:
        return {"pest": "", "evidence": "", "lang_detected": "",
                "confidence": 0.0, "extraction_source": "", "detection_method": ""}
    matches_sorted = sorted(matches, key=lambda x: x["confidence"], reverse=True)
    seen_words, pest_parts = set(), []
    for m in matches_sorted:
        word = m["matched_original"]
        if word.lower() not in seen_words:
            seen_words.add(word.lower())
            pest_parts.append(word)
    best     = matches_sorted[0]
    evidence = " | ".join(dict.fromkeys(m["matched_original"] for m in matches_sorted))
    return {
        "pest":              " | ".join(pest_parts),
        "evidence":          evidence,
        "lang_detected":     best["lang_tag"],
        "confidence":        best["confidence"],
        "extraction_source": best["method"],
        "detection_method":  f"{best['method']}:{best['lang_key']}",
    }


# ── Columns to drop (redundant) ───────────────────────────────────────────────
COLS_TO_DROP = [
    "text_english_google",
    "pesticide_detail",
    "pesticide",
    "pest",
    "is_pest_relevant",
    "lang_detected",
    "pest_final",
]


# ── Main stage 2 runner ───────────────────────────────────────────────────────

def run_stage2(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    new_cols = [
        "pest_QueryText", "pest_KccAns", "pest_text_english_google",
        "pesticide_KccAns", "pesticide_text_english_google",
        "keyword_match", "symptoms",
        "evidence", "confidence", "extraction_source", "detection_method",
        "processing_status",
    ]
    for col in new_cols:
        if col not in df.columns:
            df[col] = ""

    # Drop redundant columns
    for col in COLS_TO_DROP:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    for idx, row in df.iterrows():
        if not row.get("is_pest_relevant", True):
            df.at[idx, "processing_status"] = "skipped"
            continue
        try:
            query_text  = str(row.get("QueryText", "") or "")
            kcc_ans     = str(row.get("KccAns", "") or "")
            google_text = str(row.get("KccAns_text_english_google", "") or "")
            # text column = QueryText + [ANS] + KccAns (built in ingest)
            text_col    = str(row.get("text", "") or f"{query_text} [ANS] {kcc_ans}")

            # ── Pest per source ───────────────────────────────────────────────
            res_query  = _extract_pests_from_text(query_text)
            res_kcc    = _extract_pests_from_text(kcc_ans)
            res_google = _extract_pests_from_text(google_text)

            df.at[idx, "pest_QueryText"]           = res_query["pest"]
            df.at[idx, "pest_KccAns"]              = res_kcc["pest"]
            df.at[idx, "pest_text_english_google"] = res_google["pest"]

            # ── Pesticide per source ──────────────────────────────────────────
            df.at[idx, "pesticide_KccAns"]              = extract_pesticide(kcc_ans)
            df.at[idx, "pesticide_text_english_google"] = extract_pesticide(google_text)

            # ── keyword_match: all evidence merged ────────────────────────────
            all_ev, seen_ev, unique_ev = [], set(), []
            for res in (res_query, res_kcc, res_google):
                if res["evidence"]:
                    for phrase in res["evidence"].split("|"):
                        phrase = phrase.strip()
                        if phrase:
                            all_ev.append(phrase)
            for ev in all_ev:
                if ev.lower() not in seen_ev:
                    seen_ev.add(ev.lower())
                    unique_ev.append(ev)
            df.at[idx, "keyword_match"] = " | ".join(unique_ev)

            # ── Symptoms: ONLY from text column, bilingual ────────────────────
            df.at[idx, "symptoms"] = extract_symptoms(text_col)

            # ── Metadata: best across sources ─────────────────────────────────
            best_res = max([res_query, res_kcc, res_google], key=lambda r: r["confidence"])
            if best_res["pest"]:
                df.at[idx, "evidence"]          = best_res["evidence"]
                df.at[idx, "confidence"]        = best_res["confidence"]
                df.at[idx, "extraction_source"] = best_res["extraction_source"]
                df.at[idx, "detection_method"]  = best_res["detection_method"]
                df.at[idx, "processing_status"] = "partial"
            else:
                df.at[idx, "processing_status"] = "no_match"

        except Exception as e:
            df.at[idx, "processing_status"] = f"error: {e}"

    vc = df["processing_status"].value_counts()
    print(f"\n[stage2] Status breakdown:")
    for s, c in vc.items():
        print(f"  {s:<30} {c}")
    print(f"[stage2] Rows going to LLM: "
          f"{(df['processing_status'].isin(['no_match', 'partial'])).sum()}")
    return df

if __name__ == "__main__":
    from ingest import load
    df = load("Punjab_2024/1.csv")
    df = run_stage2(df)
    cols = ["pest_QueryText", "pest_KccAns", "pest_text_english_google",
            "pesticide_KccAns", "pesticide_text_english_google", "keyword_match"]
    print(df[cols].head(15).to_string(max_colwidth=50))
    print(f"\nTotal rows:                  {len(df)}")
    print(f"Rows with any pest found:    {(df['pest_KccAns'] != '').sum()}")
    print(f"Rows with any pesticide found: {(df['pesticide_KccAns'] != '').sum()}")