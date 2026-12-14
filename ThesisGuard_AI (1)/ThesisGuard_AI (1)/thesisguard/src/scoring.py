"""
scoring.py
----------
Combines the individual linguistic/statistical features into a single,
explainable "AI-likelihood" score between 0-100.

IMPORTANT: This is a heuristic, weighted-indicator model, not a trained
classifier guaranteeing ground truth. It is designed to be transparent
(every point is explainable) rather than a black box, and results should
always be framed as a risk/likelihood estimate -- never a verdict.

Thresholds below were chosen from general observations in AI-text-detection
literature (uniform sentence length, low perplexity/burstiness, heavy use of
stock transition phrases, etc.). Feel free to recalibrate the WEIGHTS dict
against your own labeled dataset if you build one later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .features import FeatureResult


# Each indicator contributes points (0-1 scale) toward the overall AI score.
# Weight = how much this indicator matters in the final blended score.
WEIGHTS = {
    "low_burstiness": 0.18,
    "low_perplexity": 0.20,
    "low_lexical_diversity": 0.14,
    "high_repetition": 0.12,
    "high_transition_density": 0.12,
    "uniform_sentence_length": 0.10,
    "low_yules_k_variation": 0.08,
    "passive_voice": 0.06,
}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score_indicators(f: dict) -> dict:
    """Map raw feature values to normalized 0-1 'AI-likeness' sub-scores."""
    indicators = {}

    # Burstiness: human writing varies sentence length more (higher burstiness).
    # burstiness typically ranges ~0.2 (very uniform) to ~1.0+ (very varied).
    burst = f.get("burstiness") or 0
    indicators["low_burstiness"] = _clamp01((0.55 - burst) / 0.45)

    # Perplexity: lower = more predictable/generic phrasing (GPT-2 proxy).
    # Typical human academic writing: ~40-90. Typical raw LLM output: ~10-35.
    perp = f.get("perplexity")
    if perp is None:
        indicators["low_perplexity"] = 0.0
    else:
        indicators["low_perplexity"] = _clamp01((60 - perp) / 45)

    # Lexical diversity (TTR): lower = more repetitive vocabulary.
    ttr = f.get("lexical_diversity_ttr") or 0
    indicators["low_lexical_diversity"] = _clamp01((0.55 - ttr) / 0.30)

    # Repeated n-grams: higher = more templated phrasing.
    rep = f.get("repetition_score") or 0
    indicators["high_repetition"] = _clamp01(rep / 0.25)

    # Transition word density: AI text often overuses "furthermore",
    # "moreover", "in conclusion", etc.
    trans = f.get("transition_word_density") or 0
    indicators["high_transition_density"] = _clamp01(trans / 3.0)

    # Uniform sentence length: very low std combined with mid-length sentences.
    avg_len = f.get("avg_sentence_length") or 0
    indicators["uniform_sentence_length"] = _clamp01((22 - abs(avg_len - 18)) / 22) if avg_len else 0.0

    # Vocabulary richness (Yule's K): higher K = more repetitive vocabulary use.
    yk = f.get("vocabulary_richness_yules_k") or 0
    indicators["low_yules_k_variation"] = _clamp01((yk - 80) / 120)

    # Passive voice: weak signal, formal/uniform passive use nudges AI-likeness.
    passive = f.get("passive_voice_ratio") or 0
    indicators["passive_voice"] = _clamp01(passive / 0.35)

    return indicators


REASON_TEMPLATES = {
    "low_burstiness": "Sentence lengths are unusually uniform (low burstiness)",
    "low_perplexity": "Wording is highly predictable (low perplexity)",
    "low_lexical_diversity": "Vocabulary is repetitive (low lexical diversity)",
    "high_repetition": "Noticeable repeated phrases/n-grams",
    "high_transition_density": "Heavy use of formulaic transition words (e.g. 'furthermore', 'moreover')",
    "uniform_sentence_length": "Sentence length clusters tightly around a common pattern",
    "low_yules_k_variation": "Vocabulary richness score suggests repetitive word choice",
    "passive_voice": "Frequent, uniform passive-voice construction",
}


@dataclass
class ScoreResult:
    ai_probability: float
    human_probability: float
    indicator_scores: dict = field(default_factory=dict)
    top_reasons: list = field(default_factory=list)
    raw_features: dict = field(default_factory=dict)


def compute_ai_score(feature_result: FeatureResult) -> ScoreResult:
    f = feature_result.values
    indicators = score_indicators(f)

    weighted_sum = sum(indicators[k] * WEIGHTS[k] for k in WEIGHTS)
    total_weight = sum(WEIGHTS.values())
    ai_prob = _clamp01(weighted_sum / total_weight) * 100

    # Sort indicators by contribution to surface the top explanatory reasons
    contributions = sorted(
        ((k, indicators[k] * WEIGHTS[k]) for k in WEIGHTS),
        key=lambda kv: kv[1],
        reverse=True,
    )
    top_reasons = [
        REASON_TEMPLATES[k] for k, v in contributions if indicators[k] > 0.45
    ][:6]

    return ScoreResult(
        ai_probability=round(ai_prob, 1),
        human_probability=round(100 - ai_prob, 1),
        indicator_scores={k: round(v, 3) for k, v in indicators.items()},
        top_reasons=top_reasons,
        raw_features=f,
    )


def risk_label(ai_probability: float) -> str:
    if ai_probability >= 75:
        return "High AI-characteristic risk"
    if ai_probability >= 50:
        return "Moderate AI-characteristic risk"
    if ai_probability >= 25:
        return "Low-moderate AI-characteristic risk"
    return "Low AI-characteristic risk"
