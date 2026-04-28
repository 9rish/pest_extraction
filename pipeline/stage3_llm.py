"""
STAGE 3 — LLM Extraction via LangChain + Groq
───────────────────────────────────────────────
Changes from v2:
  - Now also processes "partial" rows (stage2 found ≥1 pest but may have missed others)
  - For partial rows: LLM pests are MERGED with stage2 pests (additive, not overwrite)
  - For partial rows: pesticide_detail is always filled with structured JSON
  - Wild animal rows (नीलगाय, जंगली जानवर) now processed — ingest must flag them
  - फफूंद जनित रोग / fungal attack → goes to symptoms list, NOT pests
  - Symptoms dedup: pipe-join deduplicates before writing
  - Nutrient-management rows (drought etc.) correctly get no pesticide_detail
    because LLM returns [] for pesticides when answer is about fertilisers only
  - _is_valid_pest_name extended: rejects disease phrases like फफूंद जनित रोग
"""

import os
import re
import json
import pandas as pd
from typing import Optional
from pydantic import BaseModel, Field
from tqdm import tqdm
from datetime import datetime
from typing import Literal

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from stage2_extraction import run_stage2, _dedup_pest_field
from ingest import load, _is_pest_relevant


# ─────────────────────────────────────────────────────────────────────────────
# PYDANTIC SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

from stage2_extraction import PESTICIDE_DICT, suggest_pesticide

SYMPTOM_CONFIDENCE_MIN = 0.70
DAMAGE_CONFIDENCE_MIN  = 0.75

 
class PestMention(BaseModel):
    name: str = Field(
        description=(
            "The pest/organism name EXACTLY as written in the text. "
            "Keep original language and script — if text says इल्लियों, output इल्लियों. "
            "If text says fall armyworm, output fall armyworm. "
            "If same pest appears in English in question and Hindi in answer, "
            "include BOTH as separate entries. "
            "DO NOT translate. DO NOT normalise."
        )
    )
    evidence: str = Field(
        description="The sentence or phrase from text where this pest name appears."
    )
    confidence: float = Field(
        description="1.0 if pest name is explicitly written in text. Never guess."
    )
    lang_detected: str = Field(
        description="Language of the pest name: hi / en / pa / mr / te / hinglish / other"
    )
 
 
class PesticideMention(BaseModel):
    full_text: str = Field(
        description=(
            "Complete pesticide mention as it appears in text verbatim. "
            "Include active ingredient + formulation + brand name in parens + dose. "
            "Example: क्लोरोपाइरीफास 20 ई.सी. (TATA-Tafaban, NCS-Carbine) 100 ml"
        )
    )
    active_ingredient: str = Field(
        description="Active ingredient name as written. e.g. क्लोरोपाइरीफास, emamectin benzoate"
    )
    formulation: str = Field(
        description="Formulation code if mentioned: 20 ई.सी., 50 WP, 5% SG etc. Empty string if none."
    )
    brand_names: list[str] = Field(
        description="Brand/trade names in parens. e.g. ['TATA-Tafaban', 'NCS-Carbine']. Empty list if none."
    )
    dose: str = Field(
        description=(
        "Complete dose as written: quantity + unit + per area. "
        "e.g. '100 ml प्रति पम्प', '80 ग्राम प्रति एकड़', '25-30 किलोग्राम प्रति एकड़'. "
        "If dose has a range like 15-20 gram, keep the full range. "
        "Include 'प्रति एकड़', 'per acre', 'per pump', 'प्रति पम्प' etc. "
        "DO NOT truncate. Empty string only if genuinely no dose mentioned."
    )
    )
 
class ExtractionResult(BaseModel):
    pests: list[PestMention] = Field(
        description="All pest/organism names found directly in text. [] if none explicitly named."
    )
    pesticides: list[PesticideMention] = Field(
        description="All agrochemicals found. [] if none."
    )
    symptoms: list[str] = Field(
        description=(
            "Symptom/damage phrases found in text, in original language. "
            "e.g. ['yellowing of leaves', 'पत्तियां पीली होना', 'fungal attack', 'फफूंद जनित रोग']. "
            "[] if none."
        )
    )


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM = """\
You are an agricultural data extraction system for KCC (Kisan Call Centre) data.
Text may be in Hindi, English, Punjabi, or a mix. Read all languages directly.
 
YOUR ONLY JOB: Extract what is EXPLICITLY WRITTEN in the text.
DO NOT predict, infer, or guess anything.

Text may be in Hindi, Punjabi, English, Marathi, Telugu, or a mix.
Read it directly — DO NOT translate.
 
PEST DETECTION — include ALL of these organism types:
- Insects: aphids (माहू), stem borers (तना छेदक), whitefly (सफेद मक्खी),
  stem fly (तना मक्खी), sucking pests (रस चूसने वाले कीट), leaf miners,
  caterpillars (इल्लियां), fall armyworm (फाल आर्मी वर्म), root insects (जड़ कीट)
- Animals: nilgai (नीलगाय), rats (चूहे), wild boar (जंगली सूअर), monkeys, wild animals (जंगली जानवर)
- Nematodes, weeds

Rules:
1. Keep name in ORIGINAL LANGUAGE AND SCRIPT as found in text
   - Text says इल्लियों → output इल्लियों  (NOT "caterpillar")
   - Text says fall armyworm → output fall armyworm
   - Text says तना मक्खी → output तना मक्खी
   - Text says नीलगाय → output नीलगाय
2. If same pest appears in BOTH languages, include BOTH as separate PestMention entries
3. confidence = 1.0 for explicitly written names
4. When text has TWO pests separated by / or या or और, extract BOTH
   - "सफेद मक्खी/ तना मक्खी" → extract both सफेद मक्खी AND तना मक्खी
   - "sucking pests in Maize" → extract "sucking pests"
5. In the QUESTION part, always check for English pest names
6. In the ANSWER part, always check for Hindi/Indic pest names
7. WILD ANIMALS: नीलगाय, जंगली जानवर, चूहे, जंगली सूअर ARE pests — always extract them

CRITICAL: Only output organisms that are LITERALLY WRITTEN in the text provided.
Do NOT output नीलगाय, चूहे, जंगली सूअर or any animal unless those exact words
appear in the text. Do NOT use examples from your training as output.

WHAT IS NOT A PEST — never put these in pests list:
- कीटनाशक / कीटनाशक दवा / कीटनाशक दवाइयां → this is the WORD for pesticide, NOT a pest
- Any word containing: दवा, दवाइयां, छिड़काव, spray, स्प्रे → these are treatment words
- Growth phrases: फसल में बढ़वार, growth of crop, increase number of flowers
- Symptom/disease phrases → put in symptoms list, NOT pests:
    * yellowing, पत्तियां पीली, leaf curl, पीलापन
    * फफूंद जनित रोग, fungal attack, fungal disease — SYMPTOM, goes in symptoms
    * झुलसा, उकठा, जड़ गलन — SYMPTOM, goes in symptoms
- Generic alone: कीट alone (without specific pest name), नियंत्रण के लिए
- Fertilizer/chemical names: NPK, DAP, Urea, nitrobenzene, isabion
- Crop names alone: मक्का, सोयाबीन, maize, soybean, wheat, rice, गेहूं, बैंगन etc.
  These are crops, NOT pests. A crop name is only valid as pest context if
  it appears as part of a compound pest name like 'मक्का तना छेदक' (maize stem borer)
- मंकी / monkey — if you see this in pest output it means you hallucinated.
  Only output organisms explicitly named in the text.

PESTICIDE DETECTION — capture ALL of these:
1. Active ingredient name (keep original language/script): क्लोरोपाइरीफास, chlorpyrifos, मैनकोजेब
2. Formulation: 20 ई.सी., 50 WP, 75 WP, 5 SC, 17.8 SL (empty if not mentioned)
3. Brand names in parentheses — capture EVERYTHING inside parens:
   पेजर (डायफेन्थियूरोन 50% WP) → active_ingredient=पेजर OR डायफेन्थियूरोन, brand=पेजर
   (TATA- Tafaban, NCS- Carbine) → brand_names = ["TATA-Tafaban", "NCS-Carbine"]
4. Dose: 100 ml, 15-20 gram, 2 किलो, 50 ग्राम, 1 लीटर प्रति एकड़
5. full_text: the complete phrase as written
6. Extract EVERY pesticide/chemical mentioned. In some answers there are 5-7 options
  separated by 'या' (or). Extract ALL of them.
7. Each separate chemical = separate PesticideMention entry
8. 'या' / 'or' between chemicals means alternatives — extract each one separately
9. When brand name appears FIRST and active ingredient is in parens, the brand is the
   product name: "पेजर (डायफेन्थियूरोन 50% WP)" → brand=पेजर, active=डायफेन्थियूरोन

FERTILIZERS — also extract as PesticideMention if mentioned with dose:
- DAP, यूरिया (Urea), MOP (म्यूरेट ऑफ पोटाश), जिंक सल्फेट, गोबर की खाद
- Use active_ingredient = fertilizer name, formulation = "", brand_names = []

DO NOT extract fertilizers/nutrients as pests.

SYMPTOM DETECTION — capture ALL of these:
- Visual/physical symptoms: yellowing of leaves, leaf curling, white powder,
  holes in stem, dead heart, stunted growth, wilting
- पत्तियां पीली होना, पत्ती मुड़ना, सफेद चूर्ण, तना सड़न, मुरझाना
- DISEASE symptoms: fungal attack, फफूंद जनित रोग, झुलसा, उकठा, पीलापन
- Keep symptom phrase in original language as found in text
- Do NOT infer a pest from symptoms — just record the symptom

RULES:
- Extract from BOTH question and answer parts
- If same thing appears in two languages, keep both forms
- Be specific — output actual name found, not category
- Return [] if genuinely nothing found
- DO NOT translate

{format_instructions}"""
 
USER = "KCC advisory text:\n{text}"
 
CONFIDENCE_THRESHOLD = 0.60

# Disease/symptom phrases that should NOT be in pest field
_DISEASE_SYMPTOM_RE = re.compile(
    r"(फफूंद\s*जनित\s*रोग|fungal\s+attack|fungal\s+disease"
    r"|fungal\s+infection|झुलसा|उकठा|जड़\s*गलन|पीलापन"
    r"|leaf\s+curl|yellowing|wilting|powdery\s+mildew"
    r"|पत्तियां\s*पील|dead\s+heart|stunted\s+growth)",
    re.IGNORECASE
)

_PEST_NAME_BLACKLIST = re.compile(
    r"(^कीटनाशक|कीटनाशक\s*दवा|दवाइयां|^दवा$|छिड़काव|^spray$|^स्प्रे$"
    r"|बढ़वार|^growth$|^increase$|फूलो\s*की\s*संख्या"
    r"|^नियंत्रण|^management|^control|^farmer|^किसान"
    r"|पत्तियां\s*पील|^yellowing$|^yellow\s*leaf|^पीलापन$"
    r"|फफूंद\s*जनित\s*रोग|^fungal\s*attack$|^fungal\s*disease$"
    # ADD THESE — crop names
    r"|^मक्का$|^सोयाबीन$|^soybean$|^maize$|^wheat$|^गेहूं$|^बैंगन$"
    r"|^धान$|^चावल$|^rice$|^cotton$|^कपास$|^mustard$|^सरसों$"
    r"|^groundnut$|^मूंगफली$|^urd$|^उड़द$|^pigeon\s*pea$|^arhar$"
    r"|^okra$|^भिंडी$|^gourds?$|^गिलकी$|^सोयाबीन\s*फसल$"
    r"|^खरपतवारनाशक$|खरपतवारनाशक\s*दवा|^weedicide$|^herbicide$"
    r"|^टॉनिक$|^tonic$|^खरपतवार$|^weed$)",  
    re.IGNORECASE
)
 
def _is_valid_pest_name(name: str) -> bool:
    name = name.strip()
    if len(name) < 2:
        return False
    if _PEST_NAME_BLACKLIST.search(name):
        return False
    # Reject full sentences (more than 6 words)
    if len(name.split()) > 6:
        return False
    return True

def _build_detection_method(pest) -> str:
    return "llm:explicit"

def _dedup_symptoms(existing: str, new_items: list[str]) -> str:
    """Merge existing pipe-sep symptoms with new list, deduplicating."""
    parts = []
    if existing and str(existing).strip() and str(existing).lower() != "nan":
        parts = [p.strip() for p in str(existing).split("|") if p.strip()]
    for item in new_items:
        item = item.strip()
        if item and item.lower() not in {p.lower() for p in parts}:
            parts.append(item)
    return " | ".join(parts)

def _dedup_pests(existing: str, new_items: list[str]) -> str:
    """Merge existing pipe-sep pest field with new list, deduplicating."""
    parts = []
    if existing and str(existing).strip() and str(existing).lower() != "nan":
        parts = [p.strip() for p in str(existing).split("|") if p.strip()]
    for item in new_items:
        item = item.strip()
        if item and item.lower() not in {p.lower() for p in parts}:
            parts.append(item)
    return " | ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# CHAIN
# ─────────────────────────────────────────────────────────────────────────────
def build_chain(model_name: str = "llama-3.1-8b-instant"):
    parser = PydanticOutputParser(pydantic_object=ExtractionResult)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        ("human",  USER),
    ]).partial(format_instructions=parser.get_format_instructions())
    model = ChatGroq(
        model=model_name,
        temperature=0,
        api_key=os.environ.get("GROQ_API_KEY"),
        max_retries=3,
    )
    chain = (prompt | model | parser).with_retry(
        retry_if_exception_type=(Exception,),
        wait_exponential_jitter=True,
        stop_after_attempt=3,
    )
    return chain


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACT ONE ROW
# ─────────────────────────────────────────────────────────────────────────────
 
def _extract_row(text: str, chain) -> dict:
    try:
        result = chain.invoke({"text": text[:3000]})

        pesticides_out = getattr(result, "pesticides", []) or []
        symptoms_out   = getattr(result, "symptoms",   []) or []
        raw_pests      = getattr(result, "pests",      []) or []

        # Filter: only keep pests above threshold with valid names
        # Also reject disease/symptom phrases that LLM puts in pest field
        valid_pests = [
            p for p in raw_pests
            if p.confidence >= CONFIDENCE_THRESHOLD
            and _is_valid_pest_name(p.name)
            and not _DISEASE_SYMPTOM_RE.search(p.name)
        ]

        # Move any disease phrases from pest list into symptoms
        disease_as_pests = [
            p.name for p in raw_pests
            if _DISEASE_SYMPTOM_RE.search(p.name)
        ]
        if disease_as_pests:
            symptoms_out = list(dict.fromkeys(symptoms_out + disease_as_pests))

        if not valid_pests and not pesticides_out and not symptoms_out:
            return {"pests": [], "pesticides": pesticides_out,
                    "symptoms": symptoms_out, "pest_field": ""}

        pest_field = _dedup_pest_field(
            " | ".join(p.name.strip() for p in valid_pests if p.name.strip())
        )

        evidence_field = " | ".join(
            dict.fromkeys(
                p.evidence.strip() for p in valid_pests if p.evidence.strip()
            )
        )

        lang_field       = valid_pests[0].lang_detected if valid_pests else ""
        confidence_field = max((p.confidence for p in valid_pests), default=0.0)

        return {
            "pests":            valid_pests,
            "pest_field":       pest_field,
            "evidence":         evidence_field,
            "lang_detected":    lang_field,
            "confidence":       confidence_field,
            "detection_method": "llm:explicit",
            "pesticides":       pesticides_out,
            "symptoms":         symptoms_out,
        }
 
    except Exception as e:
        if "OutputParserException" in str(type(e)) or "validation error" in str(e).lower():
            return {"pests": [], "pesticides": [], "symptoms": [], "pest_field": ""}
        print(f"  [LLM error] {e}")
        return {"pests": [], "pesticides": [], "symptoms": [], "pest_field": ""}


# ─────────────────────────────────────────────────────────────────────────────
# FORMAT PESTICIDE
# ─────────────────────────────────────────────────────────────────────────────
def _format_pesticide(p) -> str:
    parts = [p.active_ingredient]
    if p.formulation:
        parts.append(p.formulation)
    if p.brand_names:
        parts.append(f"({', '.join(p.brand_names)})")
    if p.dose:
        parts.append(p.dose)
    return " ".join(parts).strip()


# ─────────────────────────────────────────────────────────────────────────────
# RUN ON DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────
def _is_empty(val) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s.lower() == "nan"

def run_stage3(df: pd.DataFrame,
               model_name: str = "llama-3.1-8b-instant") -> pd.DataFrame:
    df = df.copy()
    if "detection_method" not in df.columns:
        df["detection_method"] = ""
    if "symptoms" not in df.columns:
        df["symptoms"] = ""
    if "pesticide_detail" not in df.columns:
        df["pesticide_detail"] = ""

    # FIX: Process both "no_match" AND "partial" rows
    llm_mask = df["processing_status"].isin(["no_match", "partial"])
    n_to_process = int(llm_mask.sum())

    print(f"[llm] Rows to process: {n_to_process} (model: {model_name})")
    print(f"      no_match: {(df['processing_status']=='no_match').sum()}, "
          f"partial: {(df['processing_status']=='partial').sum()}")
    if n_to_process == 0:
        print("[llm] Nothing to do.")
        return df

    chain     = build_chain(model_name)
    llm_found = 0

    for idx in tqdm(df[llm_mask].index, desc="LLM stage"):
        row    = df.loc[idx]
        text   = str(row.get("text", ""))
        status = row.get("processing_status", "no_match")
        result = _extract_row(text, chain)

        # ── Symptoms — always MERGE (deduplicate) ────────────────────────────
        llm_symptoms = result.get("symptoms", [])
        existing_sym = "" if _is_empty(df.at[idx, "symptoms"]) else str(df.at[idx, "symptoms"])
        merged_sym   = _dedup_symptoms(existing_sym, llm_symptoms)
        if merged_sym:
            df.at[idx, "symptoms"] = merged_sym

        # ── Pesticides — always fill pesticide_detail if LLM found any ───────
        llm_pesticides = result.get("pesticides", [])
        if llm_pesticides:
            pest_strs = [_format_pesticide(p) for p in llm_pesticides]
            # For partial rows: LLM pesticide string overwrites stage2 regex result
            # (LLM is more accurate for structured extraction)
            df.at[idx, "pesticide"] = " | ".join(pest_strs)
            df.at[idx, "pesticide_detail"] = json.dumps(
                [p.dict() for p in llm_pesticides], ensure_ascii=False
            )

        # ── Pests ─────────────────────────────────────────────────────────────
        llm_pests     = result.get("pests", [])
        llm_pest_field = result.get("pest_field", "")

        if status == "partial":
            # MERGE: add LLM-found pests to stage2 pests
            existing_pest = "" if _is_empty(df.at[idx, "pest"]) else str(df.at[idx, "pest"])
            new_pest_names = [p.name for p in llm_pests if p.name.strip()]
            merged_pest   = _dedup_pests(existing_pest, new_pest_names)
            if merged_pest:
                df.at[idx, "pest"] = merged_pest
            df.at[idx, "processing_status"] = "processed"

        else:
            # Full LLM extraction for no_match rows
            if not llm_pests:
                if not llm_pesticides and not llm_symptoms:
                    df.at[idx, "processing_status"] = "llm_no_match"
                else:
                    df.at[idx, "processing_status"] = "processed"
                continue

            df.at[idx, "pest"]              = llm_pest_field
            df.at[idx, "evidence"]          = result["evidence"]
            df.at[idx, "lang_detected"]     = result["lang_detected"]
            df.at[idx, "confidence"]        = result["confidence"]
            df.at[idx, "extraction_source"] = "llm"
            df.at[idx, "detection_method"]  = result["detection_method"]
            df.at[idx, "processing_status"] = "processed"
            llm_found += 1

    print(f"[llm] Done. llm_no_match remaining: {(df['processing_status']=='llm_no_match').sum()}")
    return df

 
# ─────────────────────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    chain = build_chain("llama-3.1-8b-instant")
    tests = [
        ("Both langs — FAW",
         "Farmer wants to control fall armyworm in maize? [ANS] मक्के की फसल पे फाल आर्मी वर्म (सैनिक कीट) के नियंत्रण के लिए इमामेक्टिन बेंजोएट 5% एसजी @ 88 ग्राम प्रति एकड़"),
        ("Multiple pesticides",
         "Farmer needs control of FAW [ANS] फ्लूबेंडियामाइड 20% WG @ 100 ग्राम प्रति एकड़ या स्पिनेटोरम 11.70% SC @ 100 ग्राम प्रति एकड़ या इमामेक्टिन बेंजोएट 1.5% 300 ग्राम प्रति एकड़"),
        ("Sucking pest + stem fly + whitefly",
         "Farmer wants information on control of sucking pests in Maize Crop? [ANS] फसल में सफेद मक्खी/  तना मक्खी की रोकथाम के लिए पेजर (डायफेन्थियूरोन 50% WP) 15-20 gram प्रति पम्प की दर से छिड़काव करें"),
        ("Root insect brinjal",
         "Farmer needs information regarding control measures of root insect in Brinjal Nursery ? [ANS] किसान भाई बैंगन की नर्सरी में जड़ से सम्बंधित कीटों के नियंत्रण हेतु  कीटनाशक दवा क्लोरोपाइरीफास 20 ई.सी. (TATA- Tafaban, NCS- Carbine) 100 ml दवा को 1 से 2 किलो बालू मैं मिलाकर छिड़काव करें।"),
        ("Wild animal — nilgai",
         "Farmer needs information regarding control of wild animals? [ANS] किसान भाई जंगली जानवर जैसे नीलगाय वगैरा के नियंत्रण के लिए आप बाजार में जो उत्पाद उपलब्ध है जैसे महाराष्ट्र बायो फर्टिलाइजर कंपनी की तार नामक दवा या सरल कंपनी की डेंजर या पीसीआई कंपनी की नीलबो दवा का प्रयोग करें"),
        ("Fungal + yellowing — symptom only, no pest",
         "Farmer wants to know information about how to control fungal attack and yellowing in maize crops? [ANS] आप मक्का की फसल में फफूंद जनित रोग या पीलापन के नियंत्रण के लिए सल्फर 80 % WP @ 2.5-5 किलोग्राम प्रति हेक्टेयर के हिसाब से छिड़काव करे"),
        ("Nutrient management drought — no pest, no pesticide",
         "Farmer needs information regarding nutrient management in low moisture in soil (Drought condition)? [ANS] किसान भाई, मक्के की फसल पे उर्वरक का प्रबंधन मृदा मे पर्याप्त नमी की उपलब्धता मे करे। मक्के की फसल पे खेत की तैयारी के समय गोबर की खाद 4-6 टन प्रति ऐकर तथा DAP 52 किलो प्रति ऐकर, यूरिया 84 किलो प्रति ऐकर तथा म्यूरेट ऑफ पोटाश 27 किलो प्रति ऐकर की दर से उपयोग कर सकते है।"),
    ]
 
    print("── LLM Test ──\n")
    for label, text in tests:
        r = _extract_row(text, chain)
        print(f"[{label}]")
        print(f"  pests:      {r.get('pest_field', '—')}")
        print(f"  pesticides: {[_format_pesticide(p) for p in r.get('pesticides', [])]}")
        print(f"  symptoms:   {r.get('symptoms', [])}")
        print(f"  evidence:   {r.get('evidence', '—')[:80]}")
        print()