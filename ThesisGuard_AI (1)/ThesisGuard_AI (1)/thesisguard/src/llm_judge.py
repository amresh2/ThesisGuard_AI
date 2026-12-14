"""
llm_judge.py
------------
A second, complementary detection path to the surface-statistics scoring in
scoring.py. Surface stats (burstiness, perplexity, transition-word density,
etc.) can be defeated by capable modern LLMs that are prompted to vary
sentence length and avoid robotic connector words. An LLM judge instead reads
the document and reasons about things stats can't see: generic boilerplate,
absence of specific first-hand detail, template-like structure, uncanny
evenness of *depth* across sections, etc.

This requires a Groq API key (free tier). It is a SEPARATE signal from the
statistical score, not a replacement -- the app shows both, since each
catches different failure modes and neither is authoritative on its own.
"""

from __future__ import annotations

import json
import re

from src.groq_explain import get_groq_client, DEFAULT_MODEL

JUDGE_PROMPT = """You are helping an academic reviewer assess whether a document
shows characteristics of AI-assisted writing. You are NOT a certain detector --
no such thing exists -- you are giving a careful, reasoned estimate.

Read the document excerpt below and evaluate it on these dimensions:
1. Genericness: Does the content read like generic, textbook-style boilerplate
   rather than specific, first-hand engagement with the actual project/topic?
2. Structural uniformity: Do sections have suspiciously even depth/length and
   near-identical rhetorical patterns (e.g. every subsection ends with a
   forward-looking summary sentence)?
3. Absence of specificity: Are there few or no concrete, idiosyncratic details
   (real numbers, named tools with version quirks, personal decisions,
   mistakes/dead-ends) that a student doing hands-on work would naturally
   mention?
4. Placeholder/template artifacts: Bracketed placeholders like [STUDENT NAME],
   unfilled fields, or template scaffolding left in place.
5. Tone consistency: Does the register stay uniformly formal/polished
   throughout with no natural variation in voice?

Respond ONLY with a JSON object, no other text, in this exact shape:
{{"ai_likelihood_percent": <integer 0-100>, "confidence": "low"|"medium"|"high",
  "reasons": ["short phrase", "short phrase", ...],
  "caveat": "one sentence noting this is a holistic estimate, not proof"}}

Document excerpt (may be truncated):
---
{document_text}
---
"""


def _extract_json(text: str) -> dict | None:
    """Best-effort extraction of a JSON object from the model's reply."""
    text = text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: find the first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def judge_document(api_key: str | None, document_text: str, model: str = DEFAULT_MODEL,
                    max_chars: int = 6000) -> dict | None:
    """
    Returns a dict: {ai_likelihood_percent, confidence, reasons, caveat}
    or None if Groq is unavailable / the call fails.
    """
    client = get_groq_client(api_key)
    if client is None:
        return None

    excerpt = document_text[:max_chars]
    prompt = JUDGE_PROMPT.format(document_text=excerpt)

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500,
        )
        raw = completion.choices[0].message.content
        parsed = _extract_json(raw)
        if not parsed:
            return None
        # Basic sanity/clamping
        pct = parsed.get("ai_likelihood_percent")
        if not isinstance(pct, (int, float)):
            return None
        parsed["ai_likelihood_percent"] = max(0, min(100, round(float(pct))))
        parsed.setdefault("confidence", "medium")
        parsed.setdefault("reasons", [])
        parsed.setdefault("caveat", "This is a holistic estimate, not proof of authorship.")
        return parsed
    except Exception:
        return None
