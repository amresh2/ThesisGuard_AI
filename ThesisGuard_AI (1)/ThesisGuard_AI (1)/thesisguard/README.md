# ThesisGuard AI

A Streamlit app that scans thesis/project report/assignment PDFs or DOCX files
and estimates **"X% of characteristics commonly associated with AI-generated
writing"** — a transparent risk score, not a verdict — with a paragraph-level
breakdown and a downloadable PDF report.

Built entirely from **free / open-source tools**. An optional Groq free-tier
LLM call can rephrase the results in plain English for faculty, but the app
works completely without any API key.

> ⚠️ **Ethical note:** No detector can reliably prove text is AI-written.
> This tool reports a statistical likelihood based on writing-style
> indicators (sentence uniformity, predictability, repetition, vocabulary
> richness, etc.), and should always be paired with human judgment before
> any academic decision is made.

---

## What it does

1. **Upload** a PDF or DOCX report.
2. **Extracts and cleans text** (drops references/bibliography, page numbers, headers).
3. **Splits into paragraphs** and computes, for the whole document and each paragraph:
   - Burstiness (sentence-length variation)
   - GPT-2 perplexity proxy (predictability of wording)
   - Lexical diversity (type-token ratio)
   - Vocabulary richness (Yule's K)
   - Repeated n-gram / phrase score
   - Passive-voice ratio
   - Formulaic transition-word density (e.g. "furthermore", "moreover")
   - Readability (Flesch reading ease / grade level)
4. **Combines these into a weighted, fully explainable 0–100 AI-likelihood score**
   (see `src/scoring.py` — every point is traceable to a specific indicator).
5. **Runs a second, independent "holistic" check** (optional, needs a free Groq
   key): an LLM reads the full document and reasons about genericness,
   template/placeholder artifacts, uniform section depth, and lack of
   specific first-hand detail — signals that survive even when an AI writer
   deliberately varies sentence length to defeat the statistical indicators
   above. **Known limitation this addresses:** modern LLMs (GPT-4/Claude-class)
   can write with high sentence-length variation and sparing use of stock
   transition words, which makes the pure-statistics score in step 4 read as
   "low risk" even for fully AI-generated academic reports. The two scores are
   shown separately (not blended into one number) because they catch
   different failure modes and neither is authoritative alone.
6. **Explains the result** in plain English — via Groq's free-tier Llama 3
   model if you provide a key, or a deterministic built-in fallback if not.
6. **Highlights the riskiest paragraphs** so a reviewer can focus attention
   instead of re-reading the whole document.
7. **Generates a downloadable PDF report** (ReportLab) with the overall score,
   writing statistics, explanation, and paragraph-by-paragraph breakdown.

---

## Why no "trained AI-vs-human classifier"?

The original spec called for fine-tuning RoBERTa/DeBERTa on 120,000 labeled
human/AI essays. That requires a labeled dataset, a GPU, and days of training
— it's not something that can be produced as a ready-to-run script. Instead,
this build uses **transparent, weighted statistical indicators** (the same
signals researchers cite when discussing AI-text detection: burstiness,
perplexity, lexical diversity, repetition, formulaic phrasing). This has two
advantages for a student/faculty tool:

- **No paid GPU/cloud training required** — runs on a laptop.
- **Every score is explainable** — you can point to exactly which indicators
  drove the number, rather than trusting an opaque neural classifier.

If you later collect your own labeled dataset (human vs. ChatGPT/Claude/Gemini
essays on the same topics), you can retrain the weights in `src/scoring.py`
(`WEIGHTS` dict) using logistic regression or XGBoost against your labels —
the feature-extraction code in `src/features.py` already produces the exact
inputs you'd need.

---

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies (all free/open-source)
pip install -r requirements.txt

# 3. (First run only) NLTK will auto-download 'punkt' tokenizer data,
#    and Transformers will auto-download GPT-2 weights (~500MB, one-time).

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Optional: Groq free-tier explanations

1. Get a free API key at https://console.groq.com (no credit card needed for the free tier).
2. Paste it into the sidebar field "Groq API key" when running the app,
   or set it as an environment variable before launching:
   ```bash
   export GROQ_API_KEY="gsk_..."
   streamlit run app.py
   ```
3. Tick "Use Groq for explanation" in the sidebar.

If you skip this, the app still works — it falls back to a deterministic,
template-based explanation built from the same numbers.

---

## Project structure

```
thesisguard/
├── app.py                  # Streamlit dashboard (entry point)
├── requirements.txt
├── src/
│   ├── text_extraction.py  # PDF/DOCX text extraction + cleaning
│   ├── features.py         # Statistical/stylometric feature extraction (incl. GPT-2 perplexity)
│   ├── scoring.py           # Weighted, explainable AI-likelihood scoring
│   ├── groq_explain.py      # Optional Groq free-tier explanation layer
│   └── report.py            # PDF report generation (ReportLab)
└── README.md
```

---

## Tech stack (all free)

| Component        | Technology                                  |
|-------------------|----------------------------------------------|
| Frontend          | Streamlit                                    |
| PDF/DOCX parsing  | PyMuPDF, pdfplumber, python-docx             |
| NLP               | NLTK, textstat                               |
| Predictability    | Open-weight GPT-2 via Hugging Face Transformers |
| Scoring           | Custom weighted-indicator model (transparent, no training required) |
| Explanation (optional) | Groq API, free tier (Llama 3.1 8B Instant) |
| Report            | ReportLab                                    |

No paid APIs are required anywhere in this project.

---

## Limitations (please read)

- This is a **heuristic risk score**, not a validated classifier — it hasn't
  been benchmarked against a labeled ground-truth dataset.
- Non-native English writers, technical/formal writing styles, and heavily
  edited text can all trigger false positives.
- Very short documents produce less reliable statistics — the app merges
  short paragraphs together to mitigate this, but treat single-paragraph
  scores with extra caution.
- Always present results as "shows N% of characteristics associated with
  AI-generated writing," never as "this was written by AI."
- **Known false-negative case:** a polished, well-structured academic report
  written by a capable modern LLM can score "low risk" on statistics alone —
  its sentence lengths vary naturally (high burstiness) and it avoids
  robotic transition words, both of which read as "human" to the statistical
  model. Enable the Groq holistic judge (Settings sidebar) for a second
  opinion in these cases; it looks for genericness, template placeholders,
  and lack of specific detail instead of surface statistics.
