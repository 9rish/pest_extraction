"""
STAGE 2 — Keyword / Regex / Fuzzy Extraction
What this does:
  Fast, zero-cost extraction using three layers:
    A. Exact match against a multilingual pest dictionary
    B. Regex for multi-word patterns (handles spacing variants)
    C. Fuzzy match (catches typos and transliteration variants)

  Three-layer keyword extraction that handles the nested JSON pest dict format:
  group → group_aliases → {english, hindi_devanagari, hindi_roman,
                            punjabi_gurmukhi, punjabi_roman}
       → species → {scientific, english, hindi_devanagari, ...}
 
Output columns filled here:
  lang_detected      — which script/language the match came from
  evidence           — exact phrase that matched
  pest               — "group | species" or just "group" if only group matched
  pesticide          — extracted from KccAns text
  confidence         — 1.0 keyword / 0.85 fuzzy
  extraction_source  — keyword | fuzzy
  detection_method   — keyword:english | keyword:hindi_devanagari | fuzzy:english | etc.
  processing_status  — processed | no_match | skipped | error

FIX NOTES (v3):
  - Stage2-matched rows now go to LLM too (status = "partial") so LLM can:
      * find additional pests missed by keyword (e.g. तना मक्खी after सफेद मक्खी)
      * fill pesticide_detail with structured JSON
  - extract_pesticide() now only runs on answer part (not full text) and
    uses tighter regex to avoid grabbing entire sentences as pesticide names
  - Symptoms dedup: pipe-join deduplicates on normalised label
  - फफूंद जनित रोग / fungal attack → SYMPTOM, not pest (moved to symptom patterns)
  - Wild animals (नीलगाय, जंगली जानवर etc.) flagged as pest_relevant in ingest
"""

import re
import pandas as pd
from rapidfuzz import fuzz
import json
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
        aliases  = group_data.get("group_aliases", {})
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
 
    # Longest variants first so "stem borer" matches before "borer"
    entries.sort(key=lambda x: len(x["variant"]), reverse=True)
    print(f"[extract] Built lookup with {len(entries)} total variants")
    return entries
 
INDEX = _load_and_flatten(PEST_DICT_PATH)
 
FUZZ_THRESHOLD = 93
MIN_WORD_LEN   = 5
 
 
#REGEX PATTERNS for multi-word pests (e.g. "stem borer" vs "stemborer")
_PEST_REGEX = {
    "leaf miner":           re.compile(r"leaf[\s\-]*miner", re.IGNORECASE),
    "stem borer":           re.compile(r"stem[\s\-]*borer", re.IGNORECASE),
    "whitefly":             re.compile(r"white[\s\-]*fly", re.IGNORECASE),
    "pod borer":            re.compile(r"pod[\s\-]*borer", re.IGNORECASE),
    "shoot fly":            re.compile(r"shoot[\s\-]*fly", re.IGNORECASE),
    "fruit fly":            re.compile(r"fruit[\s\-]*fly", re.IGNORECASE),
    "mealy bug":            re.compile(r"mealy[\s\-]*bug", re.IGNORECASE),
    "brown plant hopper":   re.compile(r"brown[\s\-]*plant[\s\-]*hopper", re.IGNORECASE),
    "root rot":             re.compile(r"root[\s\-]*rot", re.IGNORECASE),
    "powdery mildew":       re.compile(r"powdery[\s\-]*mildew", re.IGNORECASE),
    "yellow mosaic":        re.compile(r"yellow[\s\-]*mosaic", re.IGNORECASE),
    # FIX: tana makkhi (stem fly) — slash/space separated in text
    "stem fly":             re.compile(r"tana[\s\-]*makkhi|तना[\s/]*मक्खी", re.IGNORECASE),
    "sucking pest":         re.compile(r"sucking[\s\-]*pest", re.IGNORECASE),
    "root insect":          re.compile(r"root[\s\-]*insect", re.IGNORECASE),
    "wild animal":          re.compile(r"wild[\s\-]*animal|जंगली[\s]*जानवर", re.IGNORECASE),
    "nilgai":               re.compile(r"नीलगाय|nilgai|neel\s*gai", re.IGNORECASE),
}

# ── Symptom patterns ──────────────────────────────────────────────────────────
# NOTE: फफूंद जनित रोग / fungal attack are SYMPTOMS, not pests.
# They go in the symptoms column only.
_SYMPTOM_PATTERNS = [
    # English
    (r"yellow(?:ing|ish)?\s+(?:of\s+)?(?:leaves?|leaf|foliage|plant|crop)", "yellowing of leaves"),
    (r"leaves?\s+(?:turn(?:ing)?\s+)?yellow",          "yellowing of leaves"),
    (r"leaf\s+curl(?:ing)?",                            "leaf curling"),
    (r"dead\s+heart",                                   "dead heart"),
    (r"holes?\s+in\s+(?:stem|stalk|leaf|leaves?)",     "holes in stem/leaf"),
    (r"stunted\s+growth",                               "stunted growth"),
    (r"wilting?",                                       "wilting"),
    (r"white\s+powder(?:y)?",                           "white powdery growth"),
    (r"brown(?:ing)?\s+(?:of\s+)?(?:tips?|leaves?|edges?)", "browning of leaves"),
    (r"\bfungal\s+attack\b",                            "fungal attack"),          # symptom
    (r"fungal\s+(?:disease|infection|effect)",          "fungal disease"),         # symptom
    (r"\byellowing\b",                                  "yellowing"),
    # Hindi
    (r"पत्त[ियों]+\s*पील[ीिा]",                        "पत्तियां पीली होना"),
    (r"\bपीलापन\b",                                     "पीलापन"),
    (r"पत्त[ियों]+\s*मुड़",                            "पत्ती मुड़ना"),
    (r"सफेद\s*चूर्ण",                                  "सफेद चूर्ण"),
    (r"तना\s*सड़",                                     "तना सड़न"),
    (r"मुरझा",                                          "मुरझाना"),
    (r"पत्त[ियों]+\s*(?:पर\s*)?(?:दाग|धब्बे)",        "पत्तियों पर दाग/धब्बे"),
    (r"झुलस",                                           "झुलसा"),
    (r"उकठ",                                            "उकठा"),
    (r"फफूंद\s*जनित\s*रोग",                           "फफूंद जनित रोग"),        # symptom/disease
    (r"जड़\s*(?:गलन|सड़न)",                            "जड़ गलन"),
    (r"पत्त[ियों]+\s*का\s*(?:पीला|मुड़)",             "पत्ती पीली/मुड़ना"),
]
 
_SYMPTOM_COMPILED = [
    (re.compile(p, re.IGNORECASE), label) for p, label in _SYMPTOM_PATTERNS
]

HINDI_SUFFIXES = re.compile(
    r"(ों|ओं|ियों|ियाँ|िया|ियां|ें|एं|ाएं|ाओं|वाला|वाली|वाले|कर|ने|में|का|की|के|को|से|पर|ना|नी|नें)$"
)
PUNJABI_SUFFIXES = re.compile(
    r"(ਾਂ|ਾਂ|ੀਆਂ|ੇ|ਾਂ|ਵਾਲਾ|ਵਾਲੀ|ਵਾਲੇ|ਦਾ|ਦੀ|ਦੇ|ਨੂੰ|ਤੋਂ|ਵਿੱਚ)$"
)

def _stem(word: str) -> str:
    w = HINDI_SUFFIXES.sub("", word.strip())
    w = PUNJABI_SUFFIXES.sub("", w.strip())
    return w

def extract_symptoms(text: str) -> str:
    """Return pipe-separated UNIQUE symptom phrases found in text."""
    if not isinstance(text, str):
        return ""
    found = []
    seen  = set()
    for pattern, label in _SYMPTOM_COMPILED:
        # Normalise label for dedup (strip whitespace, lowercase)
        norm = label.strip().lower()
        if pattern.search(text) and norm not in seen:
            seen.add(norm)
            found.append(label)
    return " | ".join(found) if found else ""
 

PESTICIDE_DICT = {
    "imidacloprid": {
        "aliases": ["imidacloprid", "इमिडाक्लोप्रिड", "imidakloprid",
                    "confidor", "admire", "gaucho", "imidacloprid 17.8 sl",
                    "imidacloprid 70 ws"],
        "for_pests": ["aphid", "whitefly", "jassid", "thrips",
                      "brown plant hopper", "mealy bug"],
    },
    "thiamethoxam": {
        "aliases": ["thiamethoxam", "थायामेथोक्सम", "actara", "cruiser",
                    "thiamethoxam 25 wg"],
        "for_pests": ["aphid", "whitefly", "jassid", "thrips"],
    },
    "dimethoate": {
        "aliases": ["dimethoate", "डाइमेथोएट", "rogor", "रोगर",
                    "dimethoate 30 ec"],
        "for_pests": ["aphid", "jassid", "mite", "thrips"],
    },
    "chlorpyrifos": {
        "aliases": ["chlorpyrifos", "क्लोरपायरीफॉस", "क्लोरपाइरीफॉस",
                    "क्लोरोपाइरीफास",
                    "dursban", "coroban", "chlorpyrifos 20 ec"],
        "for_pests": ["stem borer", "fall armyworm", "pink bollworm",
                      "shoot fly", "white grub"],
    },
    "emamectin benzoate": {
        "aliases": ["emamectin benzoate", "इमामेक्टिन बेंजोएट",
                    "proclaim", "emaben", "emamectin 5 sg"],
        "for_pests": ["fall armyworm", "stem borer", "fruit borer"],
    },
    "cartap hydrochloride": {
        "aliases": ["cartap hydrochloride", "cartap", "कार्टेप",
                    "caldan", "padan", "cartap 4g"],
        "for_pests": ["stem borer", "leaf folder"],
    },
    "mancozeb": {
        "aliases": ["mancozeb", "मैनकोजेब", "dithane m-45",
                    "indofil m-45", "mancozeb 75 wp"],
        "for_pests": ["early blight", "late blight", "downy mildew", "rust"],
    },
    "carbendazim": {
        "aliases": ["carbendazim", "कार्बेन्डाज़िम", "bavistin",
                    "carbendazim 50 wp"],
        "for_pests": ["powdery mildew", "wilt", "sheath blight"],
    },
    "propiconazole": {
        "aliases": ["propiconazole", "प्रोपिकोनाज़ोल", "tilt",
                    "propiconazole 25 ec"],
        "for_pests": ["rust", "sheath blight", "powdery mildew"],
    },
    "glyphosate": {
        "aliases": ["glyphosate", "ग्लाइफोसेट", "roundup",
                    "glyphosate 41 sl"],
        "for_pests": ["weed"],
    },
    "pendimethalin": {
        "aliases": ["pendimethalin", "पेन्डीमेथालिन", "stomp",
                    "pendimethalin 30 ec"],
        "for_pests": ["weed"],
    },
    "abamectin": {
        "aliases": ["abamectin", "अबामेक्टिन", "vertimec",
                    "abamectin 1.8 ec"],
        "for_pests": ["mite", "thrips"],
    },
    "fipronil": {
        "aliases": ["fipronil", "फिप्रोनिल", "regent", "fipronil 5 sc"],
        "for_pests": ["stem borer", "termite", "white grub"],
    },
}


def _stem_indic(word: str) -> str:
    w = HINDI_SUFFIXES.sub("", word)
    w = PUNJABI_SUFFIXES.sub("", w)
    return w.strip()


def _build_pesticide_lookup(d: dict) -> list[tuple]:
    rows = []
    for ai, data in d.items():
        for alias in data["aliases"]:
            rows.append((alias.lower().strip(), ai))
    return sorted(rows, key=lambda x: len(x[0]), reverse=True)
 
PESTICIDE_INDEX = _build_pesticide_lookup(PESTICIDE_DICT)

def _is_latin(text: str) -> bool:
    return sum(1 for c in text if ord(c) < 591) / max(len(text), 1) > 0.8
 
def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s\u0900-\u097F\u0A00-\u0A7F]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
 
def _dedup_pest_field(pest_str: str) -> str:
    if not isinstance(pest_str, str) or not pest_str.strip():
        return pest_str
    parts = [p.strip() for p in pest_str.split("|") if p.strip()]
    seen, unique = set(), []
    for p in parts:
        if p.lower() not in seen:
            seen.add(p.lower())
            unique.append(p)
    return " | ".join(unique)
 
def _format_pest_field(group: str, species: str | None) -> str:
    return f"{group} | {species}" if species else group

# ─────────────────────────────────────────────────────────────────────────────
# PEST EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
 
def _match_part(text: str, source: str = "") -> list[dict]:
    if not text or not text.strip():
        return []
 
    text_orig = text
    text_norm = normalize(text)
    found = {}
 
    # ── Layer A: Exact match ─────────────────────────────────────────────────
    for entry in INDEX:
        variant  = entry["variant"]
        lang_key = entry["lang_key"]
        key      = (variant, lang_key)
        if key in found:
            continue
 
        if _is_latin(variant):
            m = re.search(r"\b" + re.escape(variant) + r"\b", text_norm)
            if m:
                orig = re.search(r"\b" + re.escape(variant) + r"\b",
                                  text_orig, re.IGNORECASE)
                matched_original = orig.group(0) if orig else m.group(0)
                found[key] = {**entry,
                               "matched_original": matched_original,
                               "confidence": 1.0, "method": "keyword",
                               "source": source}
        else:
            text_lower = text_orig.lower()
            if variant in text_lower:
                idx_pos = text_lower.find(variant)
                matched_original = text_orig[idx_pos: idx_pos + len(variant)]
                found[key] = {**entry,
                               "matched_original": matched_original,
                               "confidence": 1.0, "method": "keyword",
                               "source": source}
 
    # ── Layer B: Regex patterns for slash/space variants ─────────────────────
    for pest_name, pattern in _PEST_REGEX.items():
        m = pattern.search(text_orig)
        if m:
            key = (pest_name.lower(), "regex")
            if key not in found:
                found[key] = {
                    "variant":    pest_name.lower(),
                    "lang_key":   "regex",
                    "lang_tag":   "en",
                    "group":      pest_name,
                    "species":    None,
                    "scientific": None,
                    "verified":   "regex",
                    "matched_original": m.group(0),
                    "confidence": 1.0,
                    "method":     "regex",
                    "source":     source,
                }

    # ── Layer C: Stem match for Indic (plurals, inflections) ─────────────────
    already_matched_variants = {k[0] for k in found}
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
                found[key] = {**entry,
                               "matched_original": token,
                               "confidence": 0.95,
                               "method": "keyword_stem",
                               "source": source}
 
    # ── Layer D: Fuzzy (Latin only, for typos) ───────────────────────────────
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
                orig = re.search(r"\b" + re.escape(word) + r"\b",
                                  text_orig, re.IGNORECASE)
                matched_original = orig.group(0) if orig else word
                found[key] = {**entry,
                               "matched_original": matched_original,
                               "confidence": round(score / 100, 2),
                               "method": "fuzzy",
                               "source": source}
 
    return list(found.values())

def extract_pests(text: str) -> dict:
    """
    Split text on [ANS] marker, match each part separately, merge results.
    Dedup key = (variant, lang_key) — preserves same pest in multiple languages.
    pest field = pipe-separated ORIGINAL WORDS from text.
    """
    if not isinstance(text, str) or not text.strip():
        return _empty_result()
 
    if "[ANS]" in text:
        query_part, ans_part = text.split("[ANS]", 1)
    else:
        query_part, ans_part = "", text
 
    matches_q   = _match_part(query_part, source="query")
    matches_ans = _match_part(ans_part,   source="answer")
 
    # Merge — deduplicate by (variant, lang_key)
    all_matches = {}
    for m in matches_q + matches_ans:
        key = (m["variant"], m["lang_key"])
        if key not in all_matches:
            all_matches[key] = m
 
    if not all_matches:
        return _empty_result()
 
    matches_list = sorted(all_matches.values(),
                          key=lambda x: x["confidence"], reverse=True)
 
    # Build pest field from original words — preserve order, deduplicate by word
    seen_words = set()
    pest_parts = []
    for m in matches_list:
        word = m["matched_original"]
        if word.lower() not in seen_words:
            seen_words.add(word.lower())
            pest_parts.append(word)
 
    pest_field = " | ".join(pest_parts)
    best       = matches_list[0]
 
    evidence = " | ".join(
        dict.fromkeys(m["matched_original"] for m in matches_list)
    )
 
    return {
        "pest":              pest_field,
        "lang_detected":     best["lang_tag"],
        "lang_key":          best["lang_key"],
        "evidence":          evidence,
        "confidence":        best["confidence"],
        "extraction_source": best["method"],
        "detection_method":  f"{best['method']}:{best['lang_key']}",
        "all_matches":       matches_list,
    }
 
  
def _empty_result() -> dict:
    return {
        "pest": "", "lang_detected": "", "lang_key": "",
        "evidence": "", "confidence": 0.0,
        "extraction_source": "", "detection_method": "",
        "all_pests": [],
    }
 
# ─────────────────────────────────────────────────────────────────────────────
# PESTICIDE EXTRACTION
# FIX: Only run on the ANSWER part (after [ANS]).
#      Use tighter regex — require formulation or dose marker to anchor matches,
#      preventing entire sentences being captured as pesticide names.
# ─────────────────────────────────────────────────────────────────────────────

# Named agrochemicals anchor — catches brand/generic names even without formulation
_PESTICIDE_NAMED = re.compile(
    r"""
    # Indic active ingredient (2+ chars) optionally followed by formulation/dose
    (?:[\u0900-\u097F\u0A00-\u0A7F][^\u0000-\u0040\u005B-\u0060\u007B-\u00BF]{1,40}?)
    (?:
        # formulation code
        (?:\s+\d+(?:\.\d+)?(?:\s*%|w/w|w/v)?\s*
           (?:EC|WP|SC|SL|SG|WG|FS|WDG|WS|ई\.सी\.|एससी|डब्ल्यूपी|एसजी|डब्ल्यूडीजी|डब्ल्यूजी|एसएल|WP))
        |
        # OR brand name in parens
        (?:\s*\([^)]{2,80}\))
    )
    # Optional dose after formulation/brand
    (?:\s+\d+(?:[,\-]\d+)?\s*(?:ml|g|kg|liter|litre|ली|मिली|ग्राम|किलो|एमएल|मिलीलीटर|किलोग्राम|ltr|gram)
       (?:\s*(?:per|प्रति)\s*\w+)?)?
    """,
    re.VERBOSE | re.IGNORECASE
)

_PESTICIDE_LATIN = re.compile(
    r"""
    # Latin active ingredient
    [A-Za-z][A-Za-z\s\-\.]{3,40}?
    (?:
        (?:\s+\d+(?:\.\d+)?(?:\s*%|w/w|w/v)?\s*
           (?:EC|WP|SC|SL|SG|WG|FS|WDG|WS))
        |
        (?:\s*\([^)]{2,80}\))
    )
    (?:\s+\d+(?:[,\-]\d+)?\s*(?:ml|g|kg|liter|litre|gram)
       (?:\s*(?:per|प्रति)\s*\w+)?)?
    """,
    re.VERBOSE | re.IGNORECASE
)

# Fertilizer pattern — these are always recognisable by name
_FERTILIZER = re.compile(
    r"(?:नैनो\s*(?:डी\s*ए\s*पी|यूरिया|DAP|dap)"   # ← ADD at start
    r"|N\s*P\s*K\s*\d+:\d+:\d+|NPK\s*\d+:\d+:\d+"
    r"|एन\.पी\.के\.\s*\d+:\d+:\d+"                  # ← ADD dotted form
    r"|DAP|यूरिया|Urea|MOP|म्यूरेट\s*ऑफ\s*पोटाश"
    r"|[Zz]inc\s*[Ss]ulphate|जिंक\s*सल्फेट"
    r"|[Ff]errous\s*[Ss]ulphate|फेरस\s*सल्फेट"
    r"|बोरॉन|Boron|[Ss]ulfur\b|सल्फर"
    r"|ह्यूमिक\s*एसिड|humic\s*acid"                 # ← ADD
    r"|सुपर\s*फासफेट|super\s*phosphate|SSP"         # ← ADD
    r"|गोबर\s*की\s*खाद|FYM|vermicompost)"           # ← ADD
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

def extract_pesticide(kcc_ans: str) -> str:
    """
    Extract pesticide/agrochemical mentions from KccAns (answer) text only.
    Uses tighter regex requiring formulation or brand anchor to avoid 
    capturing whole sentences.
    """
    if not isinstance(kcc_ans, str) or not kcc_ans.strip():
        return ""

    # Only process the answer part
    if "[ANS]" in kcc_ans:
        _, text = kcc_ans.split("[ANS]", 1)
    else:
        text = kcc_ans

    found = []
    seen  = set()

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

def suggest_pesticide(pest_names: list[str]) -> str:
    return ""

def run_stage2(df: pd.DataFrame) -> pd.DataFrame:
    """
    FIX: Rows where stage2 found at least one pest get status = "partial"
    so that stage3 (LLM) can:
      1. Find additional pests missed by keyword (e.g. तना मक्खी after सफेद मक्खी)
      2. Fill pesticide_detail with structured JSON
      3. Enrich symptoms

    Only rows where NOTHING at all was found go to "no_match" for full LLM extraction.
    Rows with no pest AND no pesticide AND no symptom → "no_match".
    """
    df = df.copy()
    if "detection_method" not in df.columns:
        df["detection_method"] = ""
    if "symptoms" not in df.columns:
        df["symptoms"] = ""

    kcc_ans_col = df["KccAns"].fillna("").astype(str)

    for idx, row in df.iterrows():
        if not row.get("is_pest_relevant", False):
            continue
        try:
            text      = str(row.get("text", ""))
            kcc_ans   = kcc_ans_col.loc[idx]
            result    = extract_pests(text)
            # Extract pesticide from ANSWER only (pass kcc_ans directly — it has no [ANS] tag)
            pesticide = extract_pesticide(kcc_ans)
            symptoms  = extract_symptoms(text)

            if pesticide:
                df.at[idx, "pesticide"] = pesticide
                df.at[idx, "pesticide_detail"] = json.dumps(
                    [{"full_text": p.strip(), "active_ingredient": p.strip().split()[0],
                    "formulation": "", "brand_names": [], "dose": ""}
                    for p in pesticide.split("|") if p.strip()],
                    ensure_ascii=False
                )
            if symptoms:
                df.at[idx, "symptoms"] = symptoms

            if result["pest"]:
                df.at[idx, "pest"]              = result["pest"]
                df.at[idx, "evidence"]          = result["evidence"]
                df.at[idx, "lang_detected"]     = result["lang_detected"]
                df.at[idx, "confidence"]        = result["confidence"]
                df.at[idx, "extraction_source"] = result["extraction_source"]
                df.at[idx, "detection_method"]  = result["detection_method"]
                # FIX: "partial" not "processed" — let LLM enrich
                df.at[idx, "processing_status"] = "partial"
            else:
                df.at[idx, "processing_status"] = "no_match"

        except Exception as e:
            df.at[idx, "processing_status"] = f"error: {e}"

    vc = df["processing_status"].value_counts()
    print(f"\n[extract] Status:")
    for s, c in vc.items():
        print(f"  {s:<25} {c}")
    print(f"[extract] Rows going to LLM (no_match + partial): "
          f"{(df['processing_status'].isin(['no_match','partial'])).sum()}")
    return df
 
 
if __name__ == "__main__":
    from ingest import load
    df = load("MADHYA PRADESH_2025_07_0038.xlsx")
    df = run_stage2(df)
    hits = df[df["pest"] != ""][
        ["pest","evidence","lang_detected","detection_method",
         "pesticide","confidence"]
    ]
    print(hits.head(15).to_string(max_colwidth=45))
    print(f"\nTotal rows: {len(df)}")
    print(f"Rows with pests found (stage2): {(df['pest'] != '').sum()}")
    print(f"Rows flagged for LLM (stage3):  {df['is_pest_relevant'].sum()}")