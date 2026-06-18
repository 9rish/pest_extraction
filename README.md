# KCC Multilingual Pest & Pesticide Extraction Pipeline

## Overview

This project is a large-scale Natural Language Processing (NLP) pipeline developed during an internship at **CSIR-CSIO, Chandigarh** for processing data from the **Kisan Call Centre (KCC)**.

The goal of the pipeline is to automatically extract:

- Pest and organism names
- Pesticide and agrochemical recommendations
- Disease and crop symptoms
- Structured pesticide details (active ingredient, formulation, dosage, brand names)

from multilingual agricultural conversations between farmers and agricultural experts.

The pipeline is designed to process large volumes of KCC records while preserving the original language and script in which information appears.

---

## Problem Statement

KCC records contain farmer queries and expert responses written in multiple Indian languages and scripts.

Key challenges include:

- Hindi + English mixed text
- Punjabi (Gurmukhi) text
- Romanized Hindi/Punjabi (Hinglish)
- Inflected pest names
- Multiple pests written in a single phrase
- Pesticide recommendations embedded in free-form text
- Lack of labeled training data

Traditional keyword matching alone fails to capture the complexity of these records, while pure LLM-based extraction often produces hallucinations and false positives.

To address this, a hybrid architecture combining:

- Rule-based NLP
- Multilingual dictionaries
- Regex extraction
- Fuzzy matching
- Large Language Models (LLMs)

was developed.

---

# Features

## Multilingual Processing

Supports:

- English
- Hindi (Devanagari)
- Punjabi (Gurmukhi)
- Romanized Hindi
- Romanized Punjabi

with extensible support for additional Indian languages.

---

## Pest Extraction

Detects:

- Insects
- Weeds
- Rodents
- Wild animals
- Nematodes
- Fungal attacks

while preserving the exact wording from the source text.

---

## Pesticide Extraction

Extracts:

- Chemical names
- Formulation codes
- Trade/brand names
- Dosage recommendations

Example:

Input:

```text
क्लोरोपाइरीफास 20 ई.सी. (TATA-Tafaban) 100 ml
```

Output:

```json
{
  "active_ingredient": "क्लोरोपाइरीफास",
  "formulation": "20 ई.सी.",
  "brand_names": ["TATA-Tafaban"],
  "dose": "100 ml"
}
```

---

## Symptom Detection

Recognizes agricultural symptoms such as:

- Yellowing
- Wilting
- Leaf curl
- Dead heart
- Root rot
- Stem rot
- Fungal infection

---

## Language Detection

Automatic language identification using MIRA Indic LID.

---

## Translation Support

Dual translation pipeline:

- IndicTrans2
- Google Translate

---

## Checkpoint Recovery

Automatically saves intermediate results and resumes processing after crashes.

---

# Pipeline Architecture

```text
Raw KCC File
      │
      ▼
Stage 1: Data Ingestion
      │
      ▼
Stage 2: Language Detection + Translation
      │
      ▼
Stage 3: Keyword / Regex / Fuzzy Extraction
      │
      ▼
Stage 4: LLM Extraction
      │
      ▼
Enriched Output File
```

---

# Stage 1: Data Ingestion

### Functions

- Load XLSX/CSV files
- Query filtering
- Pest relevance classification
- Cross-file deduplication

### Optimization

Only rows likely to contain pest-related information are sent downstream.

This significantly reduces LLM costs and processing time.

---

# Stage 2: Language Detection & Translation

## Language Identification

Model:

```text
MIRA Indic LID
```

Outputs:

```text
KccAns_lang_detected_mira
KccAns_lang_confidence_mira
```

---

## Translation

### IndicTrans2

Local translation model.

Output:

```text
KccAns_text_english_indicTrans
```

### Google Translate

Secondary translation layer.

Output:

```text
KccAns_text_english_google
```

---

# Stage 3: Rule-Based Extraction

This stage performs extraction without using LLMs.

## Pest Extraction Layers

### Layer A – Exact Matching

Dictionary-based matching.

### Layer B – Regex Matching

Handles:

- Whitefly variants
- Caterpillar variants
- Fall armyworm variants
- Multi-word pest names

### Layer C – Indic Stemming

Handles inflected Hindi and Punjabi forms.

Example:

```text
इल्लियों
```

→

```text
इल्ली
```

while preserving the original text.

### Layer D – Fuzzy Matching

Uses RapidFuzz to recover spelling variations.

---

## Pest Dictionary

### Coverage

- 35 pest groups
- 1,000+ multilingual variants
- Scientific names
- English names
- Hindi names
- Punjabi names
- Romanized variants

Categories include:

- Aphids
- Whitefly
- Bollworms
- Stem Borers
- Thrips
- Mealybugs
- Mites
- Termites
- Nematodes
- Storage pests

and many more.

---

## Pesticide Extraction

Regex-based extraction of:

### Agrochemicals

- Chlorpyrifos
- Imidacloprid
- Thiamethoxam
- etc.

### Fertilizers

- Urea
- DAP
- SSP
- MOP
- Zinc Sulphate
- Nano Urea
- Nano DAP

Captures:

- Formulation
- Percentage
- Dosage
- Brand names

---

## Symptom Extraction

Extracts symptom phrases such as:

- Yellow leaves
- Leaf curling
- Root rot
- Stem rot
- Powdery growth
- Wilting
- Dead heart

from both query and response text.

---

# Stage 4: LLM-Based Extraction

Two independent LLMs are used.

## Gemma 3

Model:

```text
google/gemma-3-12b-it
```

Tasks:

- Pest extraction
- Pesticide extraction
- Symptom extraction

---

## Qwen 3

Model:

```text
Qwen/Qwen3-14B
```

Tasks:

- Pest extraction
- Pesticide extraction
- Symptom extraction
- Structured pesticide JSON generation

---

## Why Two Models?

Running two independent models provides:

- Cross-validation
- Higher confidence
- Reduced missed entities
- Better robustness

Outputs are stored separately for comparison.

---

# Technologies Used

## NLP

- Regex
- RapidFuzz
- Custom stemming
- Dictionary matching

## Translation

- IndicTrans2
- Google Translate

## Language Detection

- MIRA Indic LID

## LLMs

- Gemma 3 12B
- Qwen3 14B

## Frameworks

- Python
- Pandas
- Hugging Face Transformers
- BitsAndBytes

---

# Installation

```bash
git clone https://github.com/yourusername/kcc-pipeline.git

cd kcc-pipeline

pip install -r requirements.txt
```

---

# Project Structure

```text
kcc-pipeline/
│
├── ingest.py
├── stage2_language_trans.py
├── stage3_keyword_extraction.py
├── stage4_llm.py
│
├── dictionaries/
│   ├── pest_dictionary.json
│   └── regex_patterns.py
│
├── checkpoints/
├── outputs/
├── data/
│
├── requirements.txt
└── README.md
```

---

# Usage

Run the complete pipeline:

```bash
python run_pipeline.py
```

Process a specific file:

```bash
python run_pipeline.py --input data/MP_July_2025.xlsx
```

Force a complete rerun:

```bash
python run_pipeline.py --input data/MP_July_2025.xlsx --force_rerun
```

---

# Output

The pipeline generates an enriched Excel file containing:

## Rule-Based Outputs

```text
pest_QueryText
pest_KccAns
pesticide_KccAns
symptoms
```

## LLM Outputs

```text
KccAns_pest_gemma
KccAns_pest_qwen3

KccAns_pesticide_gemma
KccAns_pesticide_qwen3

symptoms_gemma
symptoms_qwen3
```

## Structured JSON

```text
pesticide_detail
```

## Language Detection

```text
KccAns_lang_detected_mira
KccAns_lang_confidence_mira
```

## Translation Outputs

```text
KccAns_text_english_indicTrans
KccAns_text_english_google
```

---

# Performance Highlights

For the Madhya Pradesh July 2025 sample dataset:

- 450 original rows
- 307 irrelevant rows filtered
- ~75 minutes of LLM processing saved
- 1,000+ multilingual pest variants supported
- Structured pesticide extraction with dosage and brand names
- Checkpoint recovery support

---

# Future Improvements

- Support all Indian states
- Expand pest and pesticide dictionary
- Add additional Indian languages
- Parallel LLM inference
- Active learning feedback loop
- Pest normalization and taxonomy mapping
- Agricultural analytics dashboard

---

# Acknowledgements

Developed during internship work at:

**Centre of Excellence for Intelligent Sensors and Systems (ISenS)**  
**CSIR – Central Scientific Instruments Organisation (CSIO)**  
Chandigarh, India

Special thanks to the KCC data team and research mentors for their guidance and support.

---

# License

This project is intended for research and educational purposes.

Please ensure compliance with KCC data usage policies before using the dataset.
