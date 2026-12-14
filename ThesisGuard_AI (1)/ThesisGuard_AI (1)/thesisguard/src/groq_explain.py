"""
groq_explain.py
---------------
Optional layer that turns the numeric feature scores into a plain-English
explanation using Groq's free-tier API (fast open-weight models like
Llama-3.1-8b-instant / Llama-3.3-70b-versatile).

This is entirely optional -- the app works fully without it, since the
statistical scoring in scoring.py already produces a score + reasons.
Groq is only used to phrase things more naturally for a faculty reader.

Get a free API key at https://console.groq.com (no credit card required for
the free tier). Set it as the GROQ_API_KEY environment variable, or paste it
into the sidebar of the Streamlit app.
"""

from __future__ import annotations

import os

DEFAULT_MODEL = "llama-3.1-8b-instant"


def get_groq_client(api_key: str | None = None):
    """Create a Groq client. Returns None if the SDK/key isn't available."""
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq

        return Groq(api_key=key)
    except Exception:
        return None


def explain_with_groq(
    api_key: str | None,
    ai_probability: float,
    indicator_scores: dict,
    raw_features: dict,
    top_reasons: list[str],
    model: str = DEFAULT_MODEL,
) -> str | None:
    """
    Ask Groq's free-tier LLM to write a short, faculty-friendly explanation
    of why the document received its score. Returns None if unavailable,
    so callers should always have a fallback (see build_fallback_explanation).
    """
    client = get_groq_client(api_key)
    if client is None:
        return None

    prompt = f"""You are assisting an academic integrity reviewer. You are NOT
allowed to claim certainty -- only describe likelihood based on statistical
writing-style indicators. Never say a document "is AI-written"; say it "shows
characteristics associated with AI-assisted writing" or similar cautious language.

Document overall AI-characteristic score: {ai_probability}/100

Key statistical indicators (0-1 scale, higher = more AI-like):
{indicator_scores}

Raw writing metrics:
{raw_features}

Top contributing reasons already identified:
{top_reasons}

Write a concise (4-6 sentence) explanation for a faculty member, in plain
English, that:
1. States this is a statistical risk estimate, not a definitive verdict.
2. Summarizes the 2-3 strongest contributing factors in plain language.
3. Recommends human review before any academic decision is made.
Do not invent facts not present in the data above.
"""

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=350,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return None


def build_fallback_explanation(ai_probability: float, top_reasons: list[str], risk_label: str) -> str:
    """A deterministic, no-API-needed explanation used when Groq isn't configured."""
    reasons_txt = "; ".join(top_reasons) if top_reasons else "no single indicator dominated"
    return (
        f"This document received an overall AI-characteristic score of {ai_probability}/100 "
        f"({risk_label}). This is a statistical estimate based on writing-style indicators, "
        f"not a definitive judgment. The strongest contributing factors were: {reasons_txt}. "
        f"As with all automated writing-style analysis, false positives and false negatives are "
        f"possible -- human review of the flagged sections is recommended before any academic "
        f"decision is made."
    )
