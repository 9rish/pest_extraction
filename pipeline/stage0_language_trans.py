
"""
Stage 0 — Language Detection + Translation
===========================================
This module is imported by complete_pipeline.py.
It does NOT load files or save outputs — that is handled by the pipeline.

Exposes:
  - load_mira()               : load MIRA language detection model (cached)
  - load_indictrans2()        : load IndicTrans2 model (cached)
  - detect_language(text)     : returns (lang_code, confidence)
  - translate_indicTrans(...) : IndicTrans2 translation
  - translate_google(...)     : Google Translate via deep-translator
  - GOOGLE_BATCH_PAUSE        : imported by complete_pipeline for pacing

Install:
  pip install pandas tqdm fasttext-wheel transformers torch sentencepiece sacremoses deep-translator
"""

import re
import time
from pathlib import Path

import fasttext
from deep_translator import GoogleTranslator
import os
import certifi
import random
import requests

os.environ["SSL_CERT_FILE"] = certifi.where()
# -------------------- CONFIG --------------------

MIRA_MODEL_PATH = "LID_model/mira_indic_lid.ftz"
INDICTRANS2_DIR = "./indictrans2_model"

GOOGLE_RETRY_ATTEMPTS = 3
GOOGLE_RETRY_DELAY    = 5      # seconds between retries
GOOGLE_BATCH_PAUSE    = 1.5    # gentle pacing between rows (used by pipeline)

# -------------------- LABEL MAPS --------------------

LANG_MAP = {
    "__label__hi":  "hi",  "__label__pa":  "pa",  "__label__mr":  "mr",
    "__label__bn":  "bn",  "__label__gu":  "gu",  "__label__te":  "te",
    "__label__ta":  "ta",  "__label__kn":  "kn",  "__label__ml":  "ml",
    "__label__ur":  "ur",  "__label__or":  "or",  "__label__as":  "as",
    "__label__mai": "mai", "__label__ne":  "ne",  "__label__sa":  "sa",
    "__label__sd":  "sd",  "__label__ks":  "ks",  "__label__kok": "kok",
    "__label__brx": "brx", "__label__mni": "mni", "__label__sat": "sat",
    "__label__doi": "doi",
}

IT2_LANG_MAP = {
    "hi":  "hin_Deva", "pa":  "pan_Guru", "mr":  "mar_Deva",
    "bn":  "ben_Beng", "gu":  "guj_Gujr", "te":  "tel_Telu",
    "ta":  "tam_Taml", "kn":  "kan_Knda", "ml":  "mal_Mlym",
    "ur":  "urd_Arab", "or":  "ory_Orya", "as":  "asm_Beng",
    "mai": "mai_Deva", "ne":  "npi_Deva", "sa":  "san_Deva",
}

IT2_TGT = "eng_Latn"

GOOGLE_LANG_MAP = {
    "hi": "hi", "pa": "pa", "mr": "mr", "bn": "bn", "gu": "gu",
    "te": "te", "ta": "ta", "kn": "kn", "ml": "ml", "ur": "ur",
    "or": "or", "as": "as", "mai": "mai", "ne": "ne", "sa": "sa",
    "kok": "gom", "mni": "mni-Mtei", "doi": "doi",
}

# -------------------- GLOBAL CACHE --------------------

_mira_model              = None
_tokenizer               = None
_model                   = None
_device                  = None
# _google_translator_cache: dict = {}   # src_lang → GoogleTranslator instance

# -------------------- LOADERS --------------------

def load_mira():
    global _mira_model
    if _mira_model is not None:
        return
    if not Path(MIRA_MODEL_PATH).exists():
        raise FileNotFoundError(f"MIRA model not found: {MIRA_MODEL_PATH}")
    fasttext.FastText.eprint = lambda x: None
    print("[stage0] Loading MIRA model...")
    _mira_model = fasttext.load_model(MIRA_MODEL_PATH)
    print("[stage0] MIRA loaded.")


def load_indictrans2():
    global _tokenizer, _model, _device
    if _model is not None:
        return
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    if not Path(INDICTRANS2_DIR).exists():
        raise FileNotFoundError(f"IndicTrans2 model folder not found: {INDICTRANS2_DIR}")
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[stage0] Loading IndicTrans2 on {_device}...")
    _tokenizer = AutoTokenizer.from_pretrained(INDICTRANS2_DIR, trust_remote_code=True)
    _model = (
        AutoModelForSeq2SeqLM
        .from_pretrained(INDICTRANS2_DIR, trust_remote_code=True)
        .to(_device)
    )
    _model.eval()
    print("[stage0] IndicTrans2 loaded.")


# def _get_google_translator(src_lang: str) -> GoogleTranslator:
#     """Returns a cached GoogleTranslator instance for the given source language."""
#     if src_lang not in _google_translator_cache:
#         _google_translator_cache[src_lang] = GoogleTranslator(source=src_lang, target="en")
#     return _google_translator_cache[src_lang]


# -------------------- LANGUAGE DETECTION --------------------

def detect_language(text: str) -> tuple[str, float]:
    if not isinstance(text, str) or not text.strip():
        return "en", 0.0
    clean = re.sub(r"\[ANS\]", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()[:300]
    try:
        labels, probs = _mira_model.predict(clean, k=1)
        lang = LANG_MAP.get(labels[0], "en")
        return lang, round(float(probs[0]), 4)
    except Exception:
        return "en", 0.0


# -------------------- TRANSLATION: INDICTRANS2 --------------------

def translate_indicTrans(text: str, src_lang: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return text
    if src_lang == "en":
        return text
    src_code = IT2_LANG_MAP.get(src_lang)
    if not src_code:
        return text
    try:
        tagged  = f"{src_code} {IT2_TGT} {text}"
        inputs  = _tokenizer(tagged, return_tensors="pt", truncation=True, padding=True)
        inputs  = {k: v.to(_device) for k, v in inputs.items()}
        outputs = _model.generate(**inputs, max_length=128, num_beams=1)
        return _tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip()
    except Exception as e:
        print(f"[stage0] indicTrans error: {e}")
        return text


# -------------------- TRANSLATION: GOOGLE --------------------

# def translate_google(text: str, src_lang: str) -> str:
#     if not isinstance(text, str) or not text.strip():
#         return text
#     if src_lang == "en":
#         return text
#     google_code = GOOGLE_LANG_MAP.get(src_lang)
#     if not google_code:
#         return text
#     text_trunc = text[:4500] if len(text) > 4500 else text
#     for attempt in range(1, GOOGLE_RETRY_ATTEMPTS + 1):
#         try:
#             result = _get_google_translator(google_code).translate(text_trunc)
#             return result.strip() if result else text
#         except Exception as e:
#             if attempt < GOOGLE_RETRY_ATTEMPTS:
#                 time.sleep(GOOGLE_RETRY_DELAY)
#             else:
#                 print(f"[stage0] Google translate error | lang={src_lang}, attempt={attempt}: {e}")
#                 return text
#     return text

def translate_google(text: str, src_lang: str) -> str:

    if not isinstance(text, str) or not text.strip():
        return text

    if src_lang == "en":
        return text

    google_code = GOOGLE_LANG_MAP.get(src_lang)

    if not google_code:
        return text

    # shorter requests are MUCH safer
    text_trunc = text[:2000]

    for attempt in range(1, GOOGLE_RETRY_ATTEMPTS + 1):

        try:

            translator = GoogleTranslator(
                source=google_code,
                target="en"
            )
            translator._session = requests.Session()
            translator._session.verify = certifi.where()
            result = translator.translate(text_trunc)

            return result.strip() if result else text

        except Exception as e:

            err = str(e)

            # some Punjabi rows fail intermittently
            if "No translation was found" in err:
                return text

            print(
                f"[stage0] Google translate error | "
                f"lang={src_lang}, attempt={attempt}: {e}"
            )

            if attempt < GOOGLE_RETRY_ATTEMPTS:
                time.sleep(GOOGLE_RETRY_DELAY * attempt)
    return text