"""
STAGE 3 — LLM Extraction (v11 — HuggingFace Transformers, GPU)
===============================================================
Replaces Ollama with direct HuggingFace transformers inference.
Runs on GPU (supercomputer). No API calls. No rate limits.

Models:
  Gemma : google/gemma-2-9b-it   (pest + pesticide extraction, no JSON detail)
  Qwen3 : Qwen/Qwen3-14B         (pest + pesticide + pesticide_detail JSON)
  LLaMA : llama-3.1-8b (Groq)    (commented out, uncomment when limit resets)

Input columns per row:
  QueryText  → pest + pesticide extraction (both models)
  KccAns     → pest + pesticide extraction (both models)
  text       → symptoms (both models) + pesticide_detail JSON (Qwen3 ONLY)

Output columns:
  KccAns_pest_gemma,        KccAns_pesticide_gemma
  KccAns_pest_qwen3,        KccAns_pesticide_qwen3
  QueryText_pest_gemma,     QueryText_pesticide_gemma
  QueryText_pest_qwen3,     QueryText_pesticide_qwen3
  symptoms_gemma,           symptoms_qwen3
  pesticide_detail          <- Qwen3 on `text` col ONLY (single unified JSON col)

Why one pesticide_detail col?
  - Gemma doesn't reliably return structured JSON -> excluded
  - Qwen3 on the full `text` (query + answer combined) gives the most complete
    pesticide picture in one place, no need to merge KccAns + QueryText separately

Calls per row:
  1 x Gemma  (query+answer together -> pest+pesticide+symptoms)
  1 x Qwen3  (query+answer together -> pest+pesticide+symptoms)
  1 x Qwen3  (full text            -> pesticide_detail JSON)
  Total: 3 inference calls per row

Setup:
  pip install transformers torch accelerate sentencepiece protobuf
  huggingface-cli login   (for Gemma gated model access)

Model size options:
  QWEN3_MODEL_ID = "Qwen/Qwen3-8B"      # faster, less accurate
  QWEN3_MODEL_ID = "Qwen/Qwen3-14B"     # recommended
  QWEN3_MODEL_ID = "Qwen/Qwen3-32B"     # best, if VRAM allows
  GEMMA_MODEL_ID = "google/gemma-2-27b-it"  # larger Gemma if needed
"""

import re
import json
import time
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

QWEN3_MODEL_ID        = "Qwen/Qwen3-14B"       # change to 8B / 32B as needed
GEMMA_MODEL_ID        = "google/gemma-3-12b-it"
CONFIDENCE_THRESHOLD  = 0.60
RETRY_ATTEMPTS        = 3
RETRY_DELAY           = 1.0
MAX_NEW_TOKENS        = 1024   # enough for multi-pesticide responses
MAX_INPUT_CHARS       = 1500   # per field (query / answer)

# Qwen3 thinking mode: False = fast (recommended), True = slower but more accurate
QWEN3_ENABLE_THINKING = False

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING  (lazy, cached as globals)
# ─────────────────────────────────────────────────────────────────────────────

_qwen3_tokenizer = None
_qwen3_model     = None
_gemma_tokenizer = None
_gemma_model     = None

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16
)

def load_qwen3():
    global _qwen3_tokenizer, _qwen3_model
    if _qwen3_model is not None:
        return
    print(f"[stage3] Loading Qwen3 ({QWEN3_MODEL_ID}) ...")
    _qwen3_tokenizer = AutoTokenizer.from_pretrained(QWEN3_MODEL_ID)
    _qwen3_model = AutoModelForCausalLM.from_pretrained(
        QWEN3_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
        trust_remote_code=True,
    )
    print(_qwen3_model.hf_device_map)
    _qwen3_model.eval()
    print(f"[stage3] Qwen3 loaded on: {next(_qwen3_model.parameters()).device}")


def load_gemma():
    global _gemma_tokenizer, _gemma_model
    if _gemma_model is not None:
        return
    print(f"[stage3] Loading Gemma ({GEMMA_MODEL_ID}) ...")
    _gemma_tokenizer = AutoTokenizer.from_pretrained(GEMMA_MODEL_ID)
    _gemma_model = AutoModelForCausalLM.from_pretrained(
        GEMMA_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
        trust_remote_code=True,
    )
    print(_gemma_model.hf_device_map)
    _gemma_model.eval()
    print(f"[stage3] Gemma loaded on: {next(_gemma_model.parameters()).device}")


# ─────────────────────────────────────────────────────────────────────────────
# PROMPTS
# ─────────────────────────────────────────────────────────────────────────────

_EXTRACTION_SYSTEM = """\
You are an agricultural data extraction system for KCC (Kisan Call Centre) data.
Text may be in Hindi, English, Punjabi, or a mix. Read all languages directly.
 
YOUR ONLY JOB: Extract what is EXPLICITLY WRITTEN in the text.
DO NOT predict, infer, or guess anything.

Text may be in Hindi, Punjabi, English, Marathi, Telugu, or a mix.
Read it directly — DO NOT translate.
 
PEST DETECTION — include ALL of these organism types:
irdle beetle     = गर्डल बीटल / गिर्डल बीटल / ਗਰਡਲ ਬੀਟਲ
  fall armyworm     = फाल आर्मी वर्म / सैनिक कीट / फॉल आर्मीवर्म / ਫਾਲ ਆਰਮੀਵਰਮ
  caterpillar       = इल्लियां / इल्ली / हरि इल्ली / सुंड / larva / ਸੁੰਡੀ / ਇਲੀ
  stem borer        = तना छेदक / ਤਣਾ ਛੇਦਕ
  stem fly          = तना मक्खी / ਤਣਾ ਮੱਖੀ
  whitefly          = सफेद मक्खी / ਚਿੱਟੀ ਮੱਖੀ
  sucking pest      = रस चूसक कीट / रसचूसने वाले कीट / सकिंग पेस्ट / ਰਸ ਚੂਸਣ ਵਾਲੇ ਕੀੜੇ
  aphid             = माहू / चेपा / ਮਾਹੂ / ਚੇਪਾ
  pod borer         = फली छेदक / ਫਲੀ ਛੇਦਕ
  shoot fly         = प्ररोह मक्खी
  thrips            = थ्रिप्स / ਥ੍ਰਿਪਸ
  jassid            = जैसिड / ਜੈਸਿਡ
  leaf hopper       = पत्ती फुदका / ਪੱਤਾ ਟੱਪਾ
  mite              = माइट / ਮਾਈਟ
  root insect       = जड़ कीट / ਜੜ੍ਹ ਕੀੜਾ
  semi looper       = सेमी लूपर
  lepidopteran      = लैपिडोप्टेरन कीट
  white grub        = सफेद गिडार / गिडार / ਚਿੱਟਾ ਗਿਡਾਰ
  mealy bug         = मिली बग / ਮਿਲੀ ਬੱਗ
  termite           = दीमक / ਦੀਮਕ
  nilgai            = नीलगाय / ਨੀਲਗਾਂ
  rat               = चूहे / मूषक / ਚੂਹੇ
  wild animal       = जंगली जानवर / ਜੰਗਲੀ ਜਾਨਵਰ
  wild boar         = जंगली सूअर / ਜੰਗਲੀ ਸੂਰ
  broad leaf weed   = चौड़ी पत्ती खरपतवार / ਚੌੜੀ ਪੱਤੀ ਨਦੀਨ
  grassy weed       = घास कुल खरपतवार / ਘਾਹ ਕੁਲ ਨਦੀਨ
  fungal attack     = फफूंद जनित रोग / फफूंदी / ਫਫੂੰਦ ਰੋਗ

Rules:
1. Keep name in ORIGINAL LANGUAGE AND SCRIPT as found in text
   - Text says इल्लियों = output इल्लियों  (NOT "caterpillar")
   - Text says fall armyworm = output fall armyworm
   - Text says तना मक्खी = output तना मक्खी
   - Text says नीलगाय = output नीलगा
   - T`ext says ਮਾਹੂ = output ਮਾਹੂ (NOT "aphid")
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
- Partial weed phrases: सकरी alone, सँकरी alone, घास alone, खरपतवार alone
  ONLY valid if full compound written: "चौड़ी पत्ती खरपतवार", "घास कुल खरपतवार"
- पीलापन, पत्ती alone : these are symptoms, NEVER pests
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
- IMPORTANT: Extract symptoms even when no pest is present. If the text mentions
  पीलापन, फफूंद जनित रोग, झुलसा, leaf curl, fruit fall — ALWAYS put them in symptoms[].
  These are frequently missed. Be aggressive about symptom extraction.
- Do NOT infer a pest from symptoms — just record the symptom

RULES:
- Extract from BOTH question and answer parts
- If same thing appears in two languages, keep both forms
- Be specific — output actual name found, not category
- Return [] if genuinely nothing found
- DO NOT translate


=== OUTPUT FORMAT ===
Return ONLY valid JSON. No markdown. No explanation. No <think> blocks.

{
  "from_query": {
    "pests": [{"name": "...", "confidence": 1.0}],
    "pesticides": [{"active_ingredient": "...", "formulation": "...", "brand_names": [], "dose": "...", "full_text": "..."}]
  },
  "from_answer": {
    "pests": [{"name": "...", "confidence": 1.0}],
    "pesticides": [{"active_ingredient": "...", "formulation": "...", "brand_names": [], "dose": "...", "full_text": "..."}]
  },
  "symptoms": ["symptom in original language"]
}

If nothing found in a section → empty list []. DO NOT invent."""


# Separate focused prompt for pesticide_detail — Qwen3 on full `text` only
_PESTICIDE_DETAIL_SYSTEM = """\
You are an agricultural pesticide extraction system for KCC (Kisan Call Centre) data.

Extract ALL pesticides/agrochemicals from the text below.
Text may be in Hindi, English, or mixed. Keep all names in ORIGINAL script.
DO NOT translate. DO NOT guess. Only what is literally written.

Return ONLY a valid JSON array. No markdown. No explanation. No preamble.
[
  {
    "active_ingredient": "name exactly as written in original script",
    "formulation": "20 EC",
    "brand_names": ["brand if mentioned in parentheses"],
    "dose": "full dose phrase in original language",
    "full_text": "complete phrase verbatim from text"
  }
]

Empty array [] if no pesticides found.
Chemicals separated by या/or -> separate array entries."""


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPER
# ─────────────────────────────────────────────────────────────────────────────

def _infer(tokenizer, model, messages: list[dict],
           enable_thinking: bool = False) -> str:
    """
    Run one inference call. Returns decoded response string (new tokens only).
    enable_thinking is a Qwen3-specific kwarg; Gemma tokenizer ignores it silently.
    """
    try:
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,  # Qwen3 only, ignored by Gemma
        ).to(model.device)
    except TypeError:
        # Gemma tokenizer doesn't accept enable_thinking — fall back
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,           # greedy decoding — deterministic
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(
        outputs[0][input_len:], skip_special_tokens=True
    ).strip()


def _clean_json(raw: str) -> str:
    """Strip <think> blocks and markdown fences, return outermost JSON object or array."""
    raw = _THINK_BLOCK.sub("", raw).strip()
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    raw = re.sub(r"```", "", raw).strip()
    # Try object first, then array
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = raw.find(open_ch)
        end   = raw.rfind(close_ch)
        if start != -1 and end != -1:
            return raw[start:end + 1]
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

_PEST_BLACKLIST = re.compile(
    r"(^कीटनाशक|कीटनाशक\s*दवा|^दवा$|छिड़काव|^spray$|^स्प्रे$"
    r"|बढ़वार|^growth$|^नियंत्रण$|^management$|^control$"
    r"|^मक्का$|^सोयाबीन$|^soybean$|^maize$|^wheat$|^गेहूं$|^बैंगन$"
    r"|^धान$|^चावल$|^rice$|^cotton$|^कपास$"
    r"|^DAP$|^Urea$|^यूरिया$|^NPK$|ह्यूमिक|humic"
    r"|^सकरी$|^सँकरी$|^संकरी$" 
    r"|^घास$|^घांस$"
    r"|^पीलापन$|^पीला$"
    r"|^खरपतवार$"
    r"|^weeds?$|^nematodes?$|^खरपतवारनाशक$|^herbicide$)",
    re.IGNORECASE,
)

_GROWTH_ONLY = re.compile(
    r"(बढ़वार|good\s*growth|enhance\s*growth|NPK\s*19:19:19"
    r"|ह्यूमिक\s*एसिड|humic\s*acid)",
    re.IGNORECASE,
)

_ANY_PEST_SIGNAL = re.compile(
    r"(इल्ल|कीट|माहू|छेदक|मक्खी|आर्मी|रोग|फफूंद|चूह|गर्डल|थ्रिप्स"
    r"|aphid|borer|armyworm|whitefly|fungal|caterpill|pest|insect|disease"
    r"|rat|grub|girdle|semi.looper|jassid|thrips|nilgai|नीलगाय|दीमक|termite"
    r"|ਕੀੜਾ|ਮਾਹੂ|ਸੁੰਡੀ|ਰੋਗ|ਚੂਹੇ|ਗਰਡਲ|ਤਣਾ|ਛੇਦਕ)",
    re.IGNORECASE,
)


def _is_growth_only(query: str, answer: str) -> bool:
    combined = f"{query} {answer}"
    return (
        bool(_GROWTH_ONLY.search(combined))
        and not bool(_ANY_PEST_SIGNAL.search(combined))
    )


def _is_valid_pest(name: str) -> bool:
    name = name.strip()
    if len(name) < 2 or len(name.split()) > 7:
        return False
    return not bool(_PEST_BLACKLIST.search(name))


def _dedup_pipe(existing: str, new_items: list[str]) -> str:
    parts = []
    if existing and str(existing).strip() and str(existing).lower() != "nan":
        parts = [p.strip() for p in str(existing).split("|") if p.strip()]
    seen = {p.lower() for p in parts}
    for item in new_items:
        item = item.strip()
        if item and item.lower() not in seen:
            parts.append(item)
            seen.add(item.lower())
    return " | ".join(parts)


def _fmt_pesticide_dict(p: dict) -> str:
    parts = [str(p.get("active_ingredient", "")).strip()]
    if p.get("formulation"):
        parts.append(str(p["formulation"]).strip())
    bn = p.get("brand_names", [])
    if bn and isinstance(bn, list):
        bn_str = ", ".join(str(b) for b in bn if b)
        if bn_str:
            parts.append(f"({bn_str})")
    if p.get("dose"):
        parts.append(str(p["dose"]).strip())
    return " ".join(x for x in parts if x).strip()


# ─────────────────────────────────────────────────────────────────────────────
# PARSE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

_EMPTY_EXTRACTION = {
    "QueryText_pest": "", "QueryText_pesticide": "",
    "KccAns_pest":    "", "KccAns_pesticide":    "",
    "symptoms":       "",
}


def _parse_section(section: dict) -> tuple[str, str]:
    """Parse one from_query / from_answer section. Returns (pest_field, pesticide_field)."""
    if not isinstance(section, dict):
        return "", ""

    raw_pests   = section.get("pests", []) or []
    valid_pests = [
        p for p in raw_pests
        if isinstance(p, dict)
        and float(p.get("confidence", 0)) >= CONFIDENCE_THRESHOLD
        and _is_valid_pest(str(p.get("name", "")))
    ]
    pest_field = " | ".join(
        dict.fromkeys(str(p["name"]).strip() for p in valid_pests if p.get("name"))
    )

    raw_pcs   = section.get("pesticides", []) or []
    valid_pcs = [
        p for p in raw_pcs
        if isinstance(p, dict) and str(p.get("active_ingredient", "")).strip()
    ]
    pesticide_field = " | ".join(
        x for x in (_fmt_pesticide_dict(p) for p in valid_pcs) if x
    )
    return pest_field, pesticide_field


def _parse_full_response(data: dict) -> dict:
    qt_pest, qt_pc = _parse_section(data.get("from_query",  {}))
    kc_pest, kc_pc = _parse_section(data.get("from_answer", {}))
    sym_list       = data.get("symptoms", []) or []
    symptoms_field = " | ".join(str(s).strip() for s in sym_list if str(s).strip())
    return {
        "QueryText_pest":      qt_pest,
        "QueryText_pesticide": qt_pc,
        "KccAns_pest":         kc_pest,
        "KccAns_pesticide":    kc_pc,
        "symptoms":            symptoms_field,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CORE EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────

def _run_extraction(query: str, answer: str,
                    tokenizer, model,
                    enable_thinking: bool = False) -> dict:
    """
    ONE inference call: sends query + answer together in structured prompt.
    Returns parsed extraction dict with pest/pesticide/symptoms fields.
    """
    if _is_growth_only(query, answer):
        return _EMPTY_EXTRACTION.copy()

    messages = [{"role": "user", "content": (
        _EXTRACTION_SYSTEM
        + f"\n\nQUERY:\n{query[:MAX_INPUT_CHARS]}"
        + f"\n\nANSWER:\n{answer[:MAX_INPUT_CHARS]}"
    )}]

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            raw     = _infer(tokenizer, model, messages, enable_thinking)
            cleaned = _clean_json(raw)
            data    = json.loads(cleaned)
            return _parse_full_response(data)
        except json.JSONDecodeError as e:
            if attempt == RETRY_ATTEMPTS:
                print(f"  [extraction JSON error] {e} | raw[:200]: {raw[:200]}")
            else:
                time.sleep(RETRY_DELAY)
        except Exception as e:
            print(f"  [extraction error attempt {attempt}] {e}")
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_DELAY)

    return _EMPTY_EXTRACTION.copy()


def _run_pesticide_detail(text: str, tokenizer, model,
                          enable_thinking: bool = False) -> str:
    """
    ONE inference call on full `text` (query + answer combined).
    Returns pesticide_detail as a JSON string, or "" if nothing found.
    Called with Qwen3 ONLY — Gemma excluded (unreliable JSON output).
    """
    if not text or text.strip().lower() == "nan":
        return ""

    messages = [{"role": "user", "content": (
        _PESTICIDE_DETAIL_SYSTEM
        + f"\n\nText:\n{text[:MAX_INPUT_CHARS * 2]}"
    )}]

    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            raw     = _infer(tokenizer, model, messages, enable_thinking)
            cleaned = _clean_json(raw)
            data    = json.loads(cleaned)
            if not isinstance(data, list):
                return ""
            valid = [
                p for p in data
                if isinstance(p, dict) and str(p.get("active_ingredient", "")).strip()
            ]
            return json.dumps(valid, ensure_ascii=False) if valid else ""
        except json.JSONDecodeError as e:
            if attempt == RETRY_ATTEMPTS:
                print(f"  [pesticide_detail JSON error] {e}")
            else:
                time.sleep(RETRY_DELAY)
        except Exception as e:
            print(f"  [pesticide_detail error attempt {attempt}] {e}")
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_DELAY)

    return ""


# ─────────────────────────────────────────────────────────────────────────────
# LLAMA (Groq) — kept for when rate limit resets, commented out for now
# ─────────────────────────────────────────────────────────────────────────────

# import os
# from langchain_groq import ChatGroq
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import PydanticOutputParser
# from pydantic import BaseModel, Field
#
# LLAMA_MODEL = "llama-3.1-8b-instant"
#
# class PestMention(BaseModel):
#     name: str; confidence: float
# class PesticideMention(BaseModel):
#     active_ingredient: str; formulation: str = ""; brand_names: list[str] = []
#     dose: str = ""; full_text: str = ""
# class SectionResult(BaseModel):
#     pests: list[PestMention] = []; pesticides: list[PesticideMention] = []
# class ExtractionResult(BaseModel):
#     from_query: SectionResult; from_answer: SectionResult; symptoms: list[str] = []
#
# def build_llama_chain():
#     parser = PydanticOutputParser(pydantic_object=ExtractionResult)
#     prompt = ChatPromptTemplate.from_messages([
#         ("system", _EXTRACTION_SYSTEM + "\n\n{format_instructions}"),
#         ("human", "QUERY:\n{query}\n\nANSWER:\n{answer}"),
#     ]).partial(format_instructions=parser.get_format_instructions())
#     model = ChatGroq(model=LLAMA_MODEL, temperature=0,
#                      api_key=os.environ.get("GROQ_API_KEY"), max_retries=3)
#     return (prompt | model | parser).with_retry(stop_after_attempt=3)
#
# # To re-enable LLaMA, add in run_stage3 loop:
# # r_llama = _run_extraction_llama(chain_llama, query_text, kcc_ans)
# # df.at[idx, "KccAns_pest_llama"]    = r_llama["KccAns_pest"]
# # df.at[idx, "KccAns_pesticide_llama"] = r_llama["KccAns_pesticide"]
# # df.at[idx, "QueryText_pest_llama"] = r_llama["QueryText_pest"]
# # df.at[idx, "QueryText_pesticide_llama"] = r_llama["QueryText_pesticide"]
# # df.at[idx, "symptoms_llama"] = _dedup_pipe(existing_sym, r_llama["symptoms"].split("|"))


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT COLUMNS
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_COLS = [
    "KccAns_pest_gemma",       "KccAns_pesticide_gemma",
    "KccAns_pest_qwen3",       "KccAns_pesticide_qwen3",
    "QueryText_pest_gemma",    "QueryText_pesticide_gemma",
    "QueryText_pest_qwen3",    "QueryText_pesticide_qwen3",
    "symptoms_gemma",          "symptoms_qwen3",
    "pesticide_detail",        # Qwen3 on full `text` — single unified JSON col
]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN STAGE 3 RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_stage3(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per row (3 inference calls total):
      Call 1: Gemma  on (QueryText, KccAns) -> pest + pesticide + symptoms
      Call 2: Qwen3  on (QueryText, KccAns) -> pest + pesticide + symptoms
      Call 3: Qwen3  on full text           -> pesticide_detail JSON
    """
    df = df.copy()

    for col in OUTPUT_COLS:
        if col not in df.columns:
            df[col] = ""

    llm_mask     = df["processing_status"].isin(["no_match", "partial"])
    n_to_process = int(llm_mask.sum())

    print(f"\n[stage3] Rows to process: {n_to_process}")
    print(f"         no_match: {(df['processing_status'] == 'no_match').sum()}, "
          f"partial: {(df['processing_status'] == 'partial').sum()}")
    print(f"         Total inference calls: ~{n_to_process * 3} "
          f"(1 Gemma + 2 Qwen3 per row)")

    if n_to_process == 0:
        print("[stage3] Nothing to do.")
        return df

    load_gemma()
    load_qwen3()

    for idx in tqdm(df[llm_mask].index, desc="[Stage 3] LLM extraction"):
        row        = df.loc[idx]
        status     = str(row.get("processing_status", "no_match"))
        query_text = str(row.get("QueryText", "") or "").strip()
        kcc_ans    = str(row.get("KccAns",    "") or "").strip()
        text_full  = str(row.get("text",      "") or "").strip()

        if not text_full or text_full.lower() == "nan":
            text_full = f"{query_text} [ANS] {kcc_ans}"

        existing_sym = str(row.get("symptoms", "") or "")

        # ── Call 1: Gemma — pest + pesticide + symptoms ───────────────────────
        r_gemma = _run_extraction(
            query_text, kcc_ans,
            _gemma_tokenizer, _gemma_model,
            enable_thinking=False,      # Gemma has no thinking mode
        )
        df.at[idx, "KccAns_pest_gemma"]         = r_gemma["KccAns_pest"]
        df.at[idx, "KccAns_pesticide_gemma"]     = r_gemma["KccAns_pesticide"]
        df.at[idx, "QueryText_pest_gemma"]       = r_gemma["QueryText_pest"]
        df.at[idx, "QueryText_pesticide_gemma"]  = r_gemma["QueryText_pesticide"]
        df.at[idx, "symptoms_gemma"]             = _dedup_pipe(
            existing_sym,
            [s for s in r_gemma["symptoms"].split("|") if s.strip()],
        )

        # ── Call 2: Qwen3 — pest + pesticide + symptoms ───────────────────────
        r_qwen3 = _run_extraction(
            query_text, kcc_ans,
            _qwen3_tokenizer, _qwen3_model,
            enable_thinking=QWEN3_ENABLE_THINKING,
        )
        df.at[idx, "KccAns_pest_qwen3"]         = r_qwen3["KccAns_pest"]
        df.at[idx, "KccAns_pesticide_qwen3"]     = r_qwen3["KccAns_pesticide"]
        df.at[idx, "QueryText_pest_qwen3"]       = r_qwen3["QueryText_pest"]
        df.at[idx, "QueryText_pesticide_qwen3"]  = r_qwen3["QueryText_pesticide"]
        df.at[idx, "symptoms_qwen3"]             = _dedup_pipe(
            existing_sym,
            [s for s in r_qwen3["symptoms"].split("|") if s.strip()],
        )

        # ── Call 3: Qwen3 — pesticide_detail JSON from full text ──────────────
        df.at[idx, "pesticide_detail"] = _run_pesticide_detail(
            text_full,
            _qwen3_tokenizer, _qwen3_model,
            enable_thinking=QWEN3_ENABLE_THINKING,
        )

        # ── processing_status ─────────────────────────────────────────────────
        anything_found = any([
            r_gemma["KccAns_pest"],    r_gemma["KccAns_pesticide"],
            r_gemma["QueryText_pest"], r_gemma["QueryText_pesticide"],
            r_gemma["symptoms"],
            r_qwen3["KccAns_pest"],    r_qwen3["KccAns_pesticide"],
            r_qwen3["QueryText_pest"], r_qwen3["QueryText_pesticide"],
            r_qwen3["symptoms"],
            df.at[idx, "pesticide_detail"],
        ])
        df.at[idx, "processing_status"] = (
            "processed" if (status == "partial" or anything_found)
            else "llm_no_match"
        )

    print(f"\n[stage3] Done.")
    print(f"  processed:    {(df['processing_status'] == 'processed').sum()}")
    print(f"  llm_no_match: {(df['processing_status'] == 'llm_no_match').sum()}")
    for col in ["KccAns_pest_gemma", "KccAns_pest_qwen3",
                "QueryText_pest_gemma", "QueryText_pest_qwen3",
                "pesticide_detail"]:
        if col in df.columns:
            n = df[col].apply(
                lambda x: bool(str(x).strip() and str(x).lower() not in ("nan", ""))
            ).sum()
            print(f"  {col:<42}: {n} rows")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# QUICK TEST  (python stage3_llm.py)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_gemma()
    load_qwen3()

    tests = [
        (
            "Fertilizer only — ALL cols must be empty",
            "Farmer needs info on good growth of maize?",
            "100g NPK 19:19:19 और 30g ह्यूमिक एसिड 15L पानी में मिलाकर स्प्रे करें बढ़वार के लिए।",
        ),
        (
            "FAW in both languages",
            "Farmer wants to control fall armyworm in maize?",
            "मक्के में फाल आर्मी वर्म (सैनिक कीट) के लिए इमामेक्टिन बेंजोएट 5% एसजी @ 88 ग्राम प्रति एकड़।",
        ),
        (
            "Girdle beetle + multiple pesticides",
            "Control girdle beetle in soybean field?",
            "सोयाबीन में गर्डल बीटल के नियंत्रण के लिए बीटा-साइफ्लुथ्रिन 8.49% + इमिडाक्लोप्रिड 19.81% 15 ml प्रति पम्प।",
        ),
        (
            "Rats + yellowing symptom",
            "Farmer wants info on controlling rats?",
            "मक्का में चूहों की रोकथाम के लिए जिंक फास्फाइड 20 ग्राम। पत्तियां पीली पड़ रही हैं।",
        ),
        (
            "Symptoms only — no pest name written",
            "Farmer asks why leaves are yellowing?",
            "फसल में पत्तियां पीली पड़ रही हैं और फल गिर रहे हैं। leaf curl भी दिख रहा है।",
        ),
    ]

    print("─" * 65)
    print("Stage 3 v11 — HuggingFace Transformers GPU test")
    print("─" * 65)

    for label, query, answer in tests:
        text_full = f"{query} [ANS] {answer}"

        r_g    = _run_extraction(query, answer, _gemma_tokenizer, _gemma_model)
        r_q    = _run_extraction(query, answer, _qwen3_tokenizer, _qwen3_model,
                                 QWEN3_ENABLE_THINKING)
        detail = _run_pesticide_detail(text_full, _qwen3_tokenizer, _qwen3_model,
                                       QWEN3_ENABLE_THINKING)

        print(f"\n[{label}]")
        print(f"  Gemma  KccAns_pest:     {r_g['KccAns_pest']      or '—'}")
        print(f"  Qwen3  KccAns_pest:     {r_q['KccAns_pest']      or '—'}")
        print(f"  Gemma  KccAns_pestic:   {r_g['KccAns_pesticide'] or '—'}")
        print(f"  Qwen3  KccAns_pestic:   {r_q['KccAns_pesticide'] or '—'}")
        print(f"  Gemma  QT_pest:         {r_g['QueryText_pest']   or '—'}")
        print(f"  Qwen3  QT_pest:         {r_q['QueryText_pest']   or '—'}")
        print(f"  Gemma  symptoms:        {r_g['symptoms']         or '—'}")
        print(f"  Qwen3  symptoms:        {r_q['symptoms']         or '—'}")
        print(f"  pesticide_detail:       {detail[:100] if detail else '—'}")
        
        