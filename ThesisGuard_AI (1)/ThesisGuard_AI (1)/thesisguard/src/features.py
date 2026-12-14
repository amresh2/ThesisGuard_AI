"""
features.py
-----------
Computes the linguistic / statistical signals used to estimate whether a
piece of text shows characteristics commonly associated with AI-generated
writing. Every feature here is computed with free, open-source tools:

  - textstat        -> readability
  - nltk             -> tokenization, POS tags, n-grams
  - transformers/GPT-2 (open weights) -> perplexity proxy
  - pure python/numpy -> burstiness, lexical diversity, repetition, etc.

No paid APIs are required for feature extraction. Groq is used later,
optionally, only to turn the numbers into a plain-English explanation.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import textstat

try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize

    _NLTK_READY = True
except Exception:  # pragma: no cover
    _NLTK_READY = False


def ensure_nltk_data():
    """Download the small NLTK corpora needed, only if missing."""
    for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Lazy GPT-2 perplexity scorer (loaded once, reused across the session)
# ---------------------------------------------------------------------------

class PerplexityScorer:
    """
    Uses the open-weight GPT-2 model (free, no API key) to approximate how
    'predictable' a passage of text is. Very low perplexity (highly
    predictable token sequences) is one of several weak signals associated
    with AI-generated text; it is NOT proof on its own.
    """

    _instance = None

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.available = False
        try:
            import torch
            from transformers import GPT2LMHeadModel, GPT2TokenizerFast

            self.torch = torch
            self.tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
            self.model = GPT2LMHeadModel.from_pretrained("gpt2")
            self.model.eval()
            self.available = True
        except Exception as e:  # model download may fail offline
            self.available = False
            self._error = str(e)

    @classmethod
    def get(cls) -> "PerplexityScorer":
        if cls._instance is None:
            cls._instance = PerplexityScorer()
        return cls._instance

    def perplexity(self, text: str, max_tokens: int = 512) -> float | None:
        if not self.available or not text.strip():
            return None
        import torch

        encodings = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
        input_ids = encodings.input_ids
        if input_ids.shape[1] < 2:
            return None
        with torch.no_grad():
            outputs = self.model(input_ids, labels=input_ids)
            neg_log_likelihood = outputs.loss.item()
        return float(math.exp(neg_log_likelihood))


# ---------------------------------------------------------------------------
# Core statistical / stylometric features
# ---------------------------------------------------------------------------

@dataclass
class FeatureResult:
    values: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _sentences(text: str) -> list[str]:
    if _NLTK_READY:
        try:
            return [s for s in sent_tokenize(text) if s.strip()]
        except Exception:
            pass
    # Fallback naive splitter
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _words(text: str) -> list[str]:
    if _NLTK_READY:
        try:
            return [w for w in word_tokenize(text) if re.search(r"[A-Za-z0-9]", w)]
        except Exception:
            pass
    return re.findall(r"[A-Za-z0-9']+", text)


def sentence_length_stats(sentences: list[str]) -> tuple[float, float]:
    """Returns (avg_sentence_length, burstiness). Burstiness = std/mean of
    sentence lengths; AI text tends to have LOW burstiness (more uniform)."""
    lengths = [len(_words(s)) for s in sentences if s.strip()]
    if not lengths:
        return 0.0, 0.0
    avg = float(np.mean(lengths))
    std = float(np.std(lengths))
    burstiness = std / avg if avg > 0 else 0.0
    return avg, burstiness


def lexical_diversity(words: list[str]) -> float:
    """Type-Token Ratio (unique words / total words)."""
    if not words:
        return 0.0
    lowered = [w.lower() for w in words]
    return len(set(lowered)) / len(lowered)


def vocabulary_richness_yules_k(words: list[str]) -> float:
    """Yule's K measure: lower = richer vocabulary, higher = more repetitive."""
    if not words:
        return 0.0
    freqs = Counter(w.lower() for w in words)
    N = sum(freqs.values())
    freq_of_freqs = Counter(freqs.values())
    s2 = sum((freq ** 2) * count for freq, count in freq_of_freqs.items())
    if N == 0:
        return 0.0
    k = 10_000 * (s2 - N) / (N ** 2)
    return float(k)


def repetition_score(words: list[str], n: int = 3) -> float:
    """Fraction of repeated n-grams -- higher means more repetitive phrasing."""
    if len(words) < n + 1:
        return 0.0
    lowered = [w.lower() for w in words]
    ngrams = [tuple(lowered[i:i + n]) for i in range(len(lowered) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(c for c in counts.values() if c > 1)
    return repeated / len(ngrams) if ngrams else 0.0


PASSIVE_RE = re.compile(
    r"\b(am|is|are|was|were|be|been|being)\b\s+\w+ed\b|\b(am|is|are|was|were|be|been|being)\b\s+\w+en\b",
    re.IGNORECASE,
)

TRANSITION_WORDS = {
    "furthermore", "moreover", "additionally", "in conclusion", "overall",
    "therefore", "consequently", "as a result", "in summary", "however",
    "in addition", "it is important to note", "it is worth noting",
}


def passive_voice_ratio(sentences: list[str]) -> float:
    if not sentences:
        return 0.0
    hits = sum(1 for s in sentences if PASSIVE_RE.search(s))
    return hits / len(sentences)


def transition_word_density(text: str) -> float:
    lowered = text.lower()
    words = _words(text)
    if not words:
        return 0.0
    count = sum(lowered.count(tw) for tw in TRANSITION_WORDS)
    return count / len(words) * 100


def avg_word_length(words: list[str]) -> float:
    if not words:
        return 0.0
    return float(np.mean([len(w) for w in words]))


def readability_scores(text: str) -> dict:
    try:
        return {
            "flesch_reading_ease": textstat.flesch_reading_ease(text),
            "flesch_kincaid_grade": textstat.flesch_kincaid_grade(text),
        }
    except Exception:
        return {"flesch_reading_ease": None, "flesch_kincaid_grade": None}


def extract_features(text: str, use_perplexity: bool = True) -> FeatureResult:
    """Compute the full feature set for a chunk of text (paragraph or full doc)."""
    ensure_nltk_data()
    sentences = _sentences(text)
    words = _words(text)

    avg_sent_len, burstiness = sentence_length_stats(sentences)
    ttr = lexical_diversity(words)
    yules_k = vocabulary_richness_yules_k(words)
    rep_score = repetition_score(words)
    passive = passive_voice_ratio(sentences)
    transitions = transition_word_density(text)
    word_len = avg_word_length(words)
    readability = readability_scores(text)

    perplexity = None
    if use_perplexity:
        scorer = PerplexityScorer.get()
        perplexity = scorer.perplexity(text)

    values = {
        "avg_sentence_length": round(avg_sent_len, 2),
        "burstiness": round(burstiness, 3),
        "lexical_diversity_ttr": round(ttr, 3),
        "vocabulary_richness_yules_k": round(yules_k, 2),
        "repetition_score": round(rep_score, 3),
        "passive_voice_ratio": round(passive, 3),
        "transition_word_density": round(transitions, 3),
        "avg_word_length": round(word_len, 2),
        "flesch_reading_ease": readability["flesch_reading_ease"],
        "flesch_kincaid_grade": readability["flesch_kincaid_grade"],
        "perplexity": round(perplexity, 2) if perplexity is not None else None,
        "word_count": len(words),
        "sentence_count": len(sentences),
    }

    return FeatureResult(values=values)
