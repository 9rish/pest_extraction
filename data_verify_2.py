import re
import ast
import time
import json
import textwrap
import requests
import pandas as pd
from pathlib import Path
from rapidfuzz import fuzz
from bs4 import BeautifulSoup

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Paste your full PEST_DICT string here — exactly as you have it
# ─────────────────────────────────────────────────────────────────────────────
GBIF_API   = "https://api.gbif.org/v1"
FUZZY_THR  = 80
HEADERS    = {"User-Agent": "Mozilla/5.0 (academic research)"}

RAW_PEST_DICT_STRING = Path("pests.json")

with open(RAW_PEST_DICT_STRING, "r", encoding="utf-8") as f:
    parsed = json.load(f)

print(f"[loader] Loaded {len(parsed)} pests from JSON")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Parser — reads the flat list + comment markers into a structured dict
# ─────────────────────────────────────────────────────────────────────────────

# Maps comment marker text → internal key
# Add more mappings here if your dict has other section names
SECTION_MAP = {
    "english":         "english",
    "scientific":      "scientific",
    "hindi devanagari":"hindi_devanagari",
    "hindi roman":     "hindi_roman",
    "punjabi gurmukhi":"punjabi_gurmukhi",
    "punjabi roman":   "punjabi_roman",
    # handle variations
    "hindi":           "hindi_devanagari",
    "punjabi":         "punjabi_gurmukhi",
    "marathi":         "marathi",
    "telugu":          "telugu",
    "bengali":         "bengali",
}


def parse_pest_dict(raw: str) -> dict:
    result = {}
    for match in re.finditer(r'"([\w\s/()-]+)"\s*:\s*\[(.*?)\]', raw, re.DOTALL):
        pest_name       = match.group(1).strip()
        body            = match.group(2)
        sections        = {}
        current_section = "english"
 
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            cm = re.match(r'#\s*(.+)', line)
            if cm:
                marker = cm.group(1).strip().lower()
                for k, v in SECTION_MAP.items():
                    if k in marker:
                        current_section = v
                        break
                continue
            for s in re.findall(r'"([^"]+)"', line):
                sections.setdefault(current_section, []).append(s)
 
        result[pest_name] = sections
 
    print(f"[parser] {len(result)} pests found")
    for p, s in result.items():
        print(f"  {p}: { {k:len(v) for k,v in s.items()} }")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# GBIF — scientific name verification + missing synonyms
# ─────────────────────────────────────────────────────────────────────────────
 
def gbif_synonyms(usage_key: int) -> list:
    try:
        r = requests.get(f"{GBIF_API}/species/{usage_key}/synonyms",
                         params={"limit": 100}, timeout=10)
        return [s["canonicalName"].lower()
                for s in r.json().get("results", []) if s.get("canonicalName")]
    except:
        return []
 
def verify_scientific(pest_name: str, sci_names: list) -> dict:
    print(f"  [GBIF] {pest_name}")
    gbif_names, keys = [], []
 
    for name in sci_names:
        try:
            r    = requests.get(f"{GBIF_API}/species/match",
                                params={"name": name}, timeout=10)
            data = r.json()
            mt   = data.get("matchType", "")
            if mt in ("EXACT", "FUZZY"):
                cn  = data.get("canonicalName", "").lower()
                key = data.get("usageKey")
                print(f"    {name} → {cn} [{data.get('status')}]")
                if cn:  gbif_names.append(cn)
                if key: keys.append(key)
            else:
                print(f"    {name} → NO MATCH")
            time.sleep(0.3)
        except Exception as e:
            print(f"    {name} → error: {e}")
 
    # Fetch synonyms for all found species
    for key in keys:
        gbif_names.extend(gbif_synonyms(key))
        time.sleep(0.3)
    gbif_names = list(set(filter(None, gbif_names)))
 
    your_lower = {n.lower() for n in sci_names}
 
    confirmed, not_found, missing = [], [], []
 
    # Check YOUR names against GBIF
    for name in sci_names:
        n = name.lower()
        if n in gbif_names:
            confirmed.append({"term": name, "status": "✅ exact match in GBIF"})
        else:
            best  = max(gbif_names, key=lambda g: fuzz.token_sort_ratio(n,g), default="")
            score = fuzz.token_sort_ratio(n, best) if best else 0
            if score >= FUZZY_THR:
                confirmed.append({"term": name,
                                   "status": f"✅ fuzzy {score}%",
                                   "gbif_name": best})
            else:
                not_found.append({"term": name,
                                   "status": "⚠️ not found in GBIF",
                                   "closest": f"{best} ({score}%)"})
 
    # What GBIF has that YOU don't
    for gname in gbif_names:
        best_score = max(
            (fuzz.token_sort_ratio(gname, y) for y in your_lower), default=0
        )
        if best_score < FUZZY_THR:
            missing.append(gname)
 
    return {
        "confirmed":  confirmed,
        "not_found":  not_found,
        "missing":    sorted(missing)[:20],   # top 20 GBIF suggestions
    }


# ─────────────────────────────────────────────────────────────────────────────
# EPPO common names — English verification + missing
# Download once from: https://gd.eppo.int/taxon/download
# OR the script fetches a cached subset automatically
# ─────────────────────────────────────────────────────────────────────────────
 
# Fallback: hardcoded common English names from EPPO for the most common pests
# This is used if eppo_common_names.csv is not present
EPPO_FALLBACK = {
    "aphid": ["aphid", "aphids", "greenfly", "black bean aphid", "cabbage aphid",
              "cotton aphid", "melon aphid", "peach-potato aphid", "rose aphid",
              "grain aphid", "bird cherry-oat aphid", "corn leaf aphid"],
    "whitefly": ["whitefly", "tobacco whitefly", "cotton whitefly",
                 "silverleaf whitefly", "glasshouse whitefly", "sweet potato whitefly"],
    "jassid": ["cotton jassid", "leafhopper", "cotton leafhopper",
               "small green leafhopper"],
    "thrips": ["thrips", "onion thrips", "western flower thrips",
               "chilli thrips", "melon thrips", "tobacco thrips"],
    "mite": ["spider mite", "two-spotted spider mite", "red spider mite",
             "broad mite", "yellow mite", "cyclamen mite", "russet mite"],
    "stem borer": ["stem borer", "spotted stem borer", "striped stem borer",
                   "pink stem borer", "maize stalk borer"],
    "fall armyworm": ["fall armyworm", "FAW"],
    "mealy bug": ["mealybug", "cotton mealybug", "solenopsis mealybug",
                  "papaya mealybug", "hibiscus mealybug"],
    "brown plant hopper": ["brown planthopper", "BPH", "rice brown planthopper"],
}
 
def load_eppo_names(pest_name: str, eppo_csv_path: Path = None) -> list:
    """
    Load EPPO common names for a pest.
    Uses CSV if available, otherwise falls back to hardcoded list.
    """
    if eppo_csv_path and eppo_csv_path.exists():
        try:
            df   = pd.read_csv(eppo_csv_path, encoding="utf-8")
            # EPPO CSV has columns: eppocode, fullname, langiso
            # Filter for English (langiso == 'en') and match pest name
            en   = df[df["langiso"] == "en"]["fullname"].str.lower().tolist()
            pest = pest_name.lower()
            # Return names that fuzzy-match the pest name
            return [n for n in en
                    if fuzz.partial_ratio(pest, n) >= 60]
        except Exception as e:
            print(f"  [EPPO CSV error: {e}] — using fallback")
 
    # Use hardcoded fallback
    return EPPO_FALLBACK.get(pest_name.lower(), [])
 
def verify_english(pest_name: str, english_names: list,
                   eppo_csv: Path = None) -> dict:
    print(f"  [EPPO] {pest_name}")
    eppo_names = load_eppo_names(pest_name, eppo_csv)
    your_lower = {n.lower() for n in english_names}
 
    confirmed, not_found, missing = [], [], []
 
    # Check YOUR names
    for name in english_names:
        n = name.lower()
        if n in eppo_names:
            confirmed.append({"term": name, "status": "✅ exact match in EPPO"})
        else:
            best  = max(eppo_names, key=lambda e: fuzz.token_sort_ratio(n,e), default="")
            score = fuzz.token_sort_ratio(n, best) if best else 0
            if score >= FUZZY_THR:
                confirmed.append({"term": name,
                                   "status": f"✅ fuzzy {score}%",
                                   "eppo_name": best})
            else:
                not_found.append({"term": name,
                                   "status": "⚠️ not in EPPO common names",
                                   "note": "may be valid colloquial term"})
 
    # What EPPO has that YOU don't
    for ename in eppo_names:
        best_score = max(
            (fuzz.token_sort_ratio(ename, y) for y in your_lower), default=0
        )
        if best_score < FUZZY_THR:
            missing.append(ename)
 
    return {
        "confirmed": confirmed,
        "not_found": not_found,
        "missing":   sorted(missing),
    }
 
 # ─────────────────────────────────────────────────────────────────────────────
# Manual checklist URLs for Hindi / Punjabi
# ─────────────────────────────────────────────────────────────────────────────
 
def build_manual_urls(pest_name: str, scientific: str) -> dict:
    enc = requests.utils.quote
    return {
        "NCIPM (Hindi)": f"https://ncipm.icar.gov.in/?s={enc(pest_name)}",
        "ICAR Google":   f"https://www.google.com/search?q=site:icar.org.in+{enc(pest_name)}+Hindi+%E0%A4%B9%E0%A4%BF%E0%A4%82%E0%A4%A6%E0%A5%80",
        "PAU (Punjabi)": f"https://www.pau.edu/index.php?_act=loadPage&frmName=search&search={enc(pest_name)}",
        "PAU Google":    f"https://www.google.com/search?q=site:pau.edu+{enc(pest_name)}",
        "GBIF":          f"https://www.gbif.org/species/search?q={enc(scientific)}",
    }
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Reports
# ─────────────────────────────────────────────────────────────────────────────
 
def save_reports(all_results: list, out_dir: Path):
    out_dir.mkdir(exist_ok=True)
 
    # ── Full CSV ──────────────────────────────────────────────────────────────
    rows = []
    for r in all_results:
        pest = r["pest"]
        for section, key in [("scientific", "sci"), ("english", "eng")]:
            data = r.get(key, {})
            for item in data.get("confirmed", []):
                rows.append({"pest": pest, "section": section, "term": item["term"],
                             "status": item["status"],
                             "note":   item.get("gbif_name", item.get("eppo_name",""))})
            for item in data.get("not_found", []):
                rows.append({"pest": pest, "section": section, "term": item["term"],
                             "status": item["status"],
                             "note":   item.get("closest", item.get("note",""))})
            for term in data.get("missing", []):
                rows.append({"pest": pest, "section": section,
                             "term": f"[ADD?] {term}",
                             "status": "➕ in source, not in your dict", "note": ""})
        # Hindi / Punjabi — just list them as needs-manual
        for lang, skey in [("hindi_devanagari","hindi_dev"),
                            ("hindi_roman","hindi_rom"),
                            ("punjabi_gurmukhi","pun_gur"),
                            ("punjabi_roman","pun_rom")]:
            for term in r.get("vernacular", {}).get(lang, []):
                rows.append({"pest": pest, "section": lang, "term": term,
                             "status": "⚠️ manual check needed", "note": ""})
 
    pd.DataFrame(rows).to_csv(
        out_dir / "verification_full.csv", index=False, encoding="utf-8-sig"
    )
 
    # ── Manual checklist ──────────────────────────────────────────────────────
    with open(out_dir / "MANUAL_CHECKLIST.txt", "w", encoding="utf-8") as f:
        f.write("PEST DICT MANUAL VERIFICATION CHECKLIST\n")
        f.write("="*60 + "\n")
        f.write("Auto-verified: Scientific (GBIF) + English (EPPO)\n")
        f.write("Manual needed: Hindi (NCIPM/ICAR) + Punjabi (PAU)\n")
        f.write("="*60 + "\n\n")
 
        for r in all_results:
            f.write(f"{'─'*50}\n{r['pest'].upper()}\n")
            f.write(f"Scientific: {r.get('first_sci','')}\n\n")
 
            # Scientific issues
            sci_bad = r["sci"].get("not_found", [])
            sci_add = r["sci"].get("missing", [])
            if sci_bad:
                f.write("  ⚠️  Scientific — not found in GBIF (check spelling):\n")
                for i in sci_bad:
                    f.write(f"    [ ] {i['term']}   closest: {i.get('closest','')}\n")
                f.write(f"  → {r['urls']['GBIF']}\n\n")
            if sci_add:
                f.write("  ➕ Scientific — GBIF suggests adding:\n")
                for n in sci_add[:8]:
                    f.write(f"    [ ] {n}\n")
                f.write("\n")
 
            # English issues
            eng_bad = r["eng"].get("not_found", [])
            eng_add = r["eng"].get("missing", [])
            if eng_bad:
                f.write("  ⚠️  English — not in EPPO common names:\n")
                for i in eng_bad:
                    f.write(f"    [ ] {i['term']}   ({i.get('note','')})\n")
                f.write("\n")
            if eng_add:
                f.write("  ➕ English — EPPO suggests adding:\n")
                for n in eng_add:
                    f.write(f"    [ ] {n}\n")
                f.write("\n")
 
            # Hindi manual
            hi_terms = (r["vernacular"].get("hindi_devanagari",[]) +
                        r["vernacular"].get("hindi_roman",[]))
            if hi_terms:
                f.write("  📋 Hindi — verify manually on NCIPM/ICAR:\n")
                for t in hi_terms:
                    f.write(f"    [ ] {t}\n")
                f.write(f"  → {r['urls']['NCIPM (Hindi)']}\n")
                f.write(f"  → {r['urls']['ICAR Google']}\n\n")
 
            # Punjabi manual
            pu_terms = (r["vernacular"].get("punjabi_gurmukhi",[]) +
                        r["vernacular"].get("punjabi_roman",[]))
            if pu_terms:
                f.write("  📋 Punjabi — verify manually on PAU:\n")
                for t in pu_terms:
                    f.write(f"    [ ] {t}\n")
                f.write(f"  → {r['urls']['PAU (Punjabi)']}\n")
                f.write(f"  → {r['urls']['PAU Google']}\n\n")
 
    # ── Terminal summary ───────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"{'PEST':<22} {'SCI':>10} {'ENG':>10} {'MANUAL'}")
    print(f"{'─'*55}")
    for r in all_results:
        s_ok  = len(r["sci"].get("confirmed",[]))
        s_bad = len(r["sci"].get("not_found",[]))
        s_add = len(r["sci"].get("missing",[]))
        e_ok  = len(r["eng"].get("confirmed",[]))
        e_bad = len(r["eng"].get("not_found",[]))
        e_add = len(r["eng"].get("missing",[]))
        hi_n  = len(r["vernacular"].get("hindi_devanagari",[]) +
                    r["vernacular"].get("hindi_roman",[]))
        pu_n  = len(r["vernacular"].get("punjabi_gurmukhi",[]) +
                    r["vernacular"].get("punjabi_roman",[]))
        print(f"  {r['pest']:<20} "
              f"✅{s_ok}/⚠️{s_bad}/➕{s_add}  "
              f"✅{e_ok}/⚠️{e_bad}/➕{e_add}  "
              f"hi:{hi_n} pu:{pu_n}")
 
    print(f"\n✅ Saved to {out_dir}/")
    print("   verification_full.csv   — every term with status")
    print("   MANUAL_CHECKLIST.txt    — open this for Hindi/Punjabi + flagged items")
 
 

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Parse your flat-list dict
    EPPO_CSV = Path("eppo_common_names.csv")

    RAW_PEST_DICT_STRING = Path("pests.json")
    with open(RAW_PEST_DICT_STRING, "r", encoding="utf-8") as f:
        parsed = json.load(f)
    # parsed = parse_pest_dict(RAW_PEST_DICT_STRING)
    print(f"[loader] Loaded {len(parsed)} pests")

    all_results = []

    for pest_name, sections in parsed.items():
        print(f"\n{'='*50}\n{pest_name}")
        first_sci = (sections.get("scientific") or [pest_name])[0]
 
        result = {
            "pest":      pest_name,
            "first_sci": first_sci,
            "sci":       verify_scientific(pest_name, sections.get("scientific", [])),
            "eng":       verify_english(pest_name, sections.get("english", []), EPPO_CSV),
            "vernacular": {
                "hindi_devanagari": sections.get("hindi_devanagari", []),
                "hindi_roman":      sections.get("hindi_roman", []),
                "punjabi_gurmukhi": sections.get("punjabi_gurmukhi", []),
                "punjabi_roman":    sections.get("punjabi_roman", []),
            },
            "urls": build_manual_urls(pest_name, first_sci),
        }
        all_results.append(result)
        time.sleep(0.5)
 
    save_reports(all_results, Path("verification_output"))
 