"""
ThesisGuard AI -- Intelligent AI-Content Risk Assessment for Academic Reports
==============================================================================
Streamlit dashboard. Run with:

    streamlit run app.py

Every core capability (text extraction, feature scoring, PDF report) uses
free/open-source libraries. Groq's free-tier API is used ONLY as an optional
add-on to phrase explanations in plain English -- the app fully works
without any API key.

IMPORTANT ETHICAL NOTE (see also the banner in the UI):
No tool can reliably prove a document was AI-written. This app produces a
statistical RISK ESTIMATE based on writing-style indicators, and always
frames results that way. Do not use this as a sole basis for academic
discipline -- pair it with human judgment.
"""

import sys
import os
import time

import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(__file__))

from src.text_extraction import extract_text, split_into_paragraphs
from src.features import extract_features
from src.scoring import compute_ai_score, risk_label
from src.groq_explain import explain_with_groq, build_fallback_explanation
from src.llm_judge import judge_document
from src.report import build_pdf_report


st.set_page_config(
    page_title="ThesisGuard AI",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛡️ ThesisGuard AI")
    st.caption("Writing-style risk assessment for academic reports")

    st.markdown("---")
    st.subheader("Settings")

    use_perplexity = st.checkbox(
        "Compute GPT-2 perplexity (recommended)",
        value=True,
        help="Uses the free, open-weight GPT-2 model locally (downloaded once) "
             "to estimate how predictable the text is. Adds a few seconds per document.",
    )

    st.markdown("---")
    st.subheader("Optional: Groq explanation")
    st.caption(
        "Free-tier LLM (Llama 3 via Groq) turns the numbers into a plain-English "
        "summary for faculty. Get a free key at console.groq.com — not required."
    )
    groq_api_key = st.text_input("Groq API key", type="password", placeholder="gsk_...")
    use_groq = st.checkbox("Use Groq for explanation", value=bool(groq_api_key))
    use_llm_judge = st.checkbox(
        "Use Groq as a second 'holistic' AI-likelihood judge",
        value=bool(groq_api_key),
        help="Statistical indicators (burstiness, perplexity, etc.) can be fooled by modern "
             "LLMs that vary sentence length naturally. This asks an LLM to read the document "
             "and reason about genericness, template artifacts, and lack of specific detail -- "
             "signals that are much harder for a generated document to fake. Requires a Groq key.",
    )

    st.markdown("---")
    min_words_per_chunk = st.slider(
        "Minimum words per analyzed paragraph", 20, 100, 40, step=5,
        help="Short paragraphs are merged together so each chunk has enough text for reliable statistics.",
    )

    st.markdown("---")
    st.caption(
        "⚠️ This tool estimates *likelihood*, not certainty. Always pair results "
        "with human academic judgment."
    )


# ---------------------------------------------------------------------------
# Header + disclaimer banner
# ---------------------------------------------------------------------------
st.title("ThesisGuard AI")
st.subheader("Intelligent AI-content risk assessment for theses, reports, and assignments")

st.warning(
    "**Reality check:** No AI detector can reliably confirm whether text was AI-written. "
    "This app reports *'X% of characteristics commonly associated with AI-generated writing'* — "
    "a risk estimate to support human review, never a verdict.",
    icon="⚠️",
)

uploaded_file = st.file_uploader(
    "Upload a thesis, project report, or assignment",
    type=["pdf", "docx"],
    help="PDF and DOCX supported.",
)

analyze_clicked = st.button("🔍 Analyze Document", type="primary", disabled=uploaded_file is None)


# ---------------------------------------------------------------------------
# Helper: run full pipeline
# ---------------------------------------------------------------------------
def run_pipeline(file_name: str, file_bytes: bytes):
    progress = st.progress(0, text="Extracting text...")

    text = extract_text(file_name, file_bytes)
    if not text.strip():
        st.error("Couldn't extract any text from this file. It may be a scanned/image-only PDF.")
        st.stop()

    progress.progress(15, text="Splitting into paragraphs...")
    paragraphs = split_into_paragraphs(text, min_words=min_words_per_chunk)
    if not paragraphs:
        paragraphs = [text]

    # Overall document score (based on the whole cleaned text, capped for perplexity speed)
    progress.progress(30, text="Scoring overall document...")
    overall_features = extract_features(text[:8000], use_perplexity=use_perplexity)
    overall_score = compute_ai_score(overall_features)

    # Per-paragraph scores
    para_scores = []
    n = len(paragraphs)
    for i, para in enumerate(paragraphs):
        pct = 30 + int(60 * (i + 1) / max(n, 1))
        progress.progress(min(pct, 90), text=f"Scoring paragraph {i + 1}/{n}...")
        feat = extract_features(para, use_perplexity=use_perplexity)
        score = compute_ai_score(feat)
        para_scores.append({
            "index": i + 1,
            "text": para,
            "ai_probability": score.ai_probability,
            "human_probability": score.human_probability,
            "risk_label": risk_label(score.ai_probability),
            "top_reasons": score.top_reasons,
            "raw_features": score.raw_features,
        })

    progress.progress(92, text="Running holistic LLM review...")
    llm_judgment = None
    if use_llm_judge and groq_api_key:
        llm_judgment = judge_document(api_key=groq_api_key, document_text=text)

    progress.progress(95, text="Generating explanation...")
    label = risk_label(overall_score.ai_probability)
    explanation = None
    if use_groq and groq_api_key:
        explanation = explain_with_groq(
            api_key=groq_api_key,
            ai_probability=overall_score.ai_probability,
            indicator_scores=overall_score.indicator_scores,
            raw_features=overall_score.raw_features,
            top_reasons=overall_score.top_reasons,
        )
    if not explanation:
        explanation = build_fallback_explanation(overall_score.ai_probability, overall_score.top_reasons, label)

    progress.progress(100, text="Done.")
    time.sleep(0.3)
    progress.empty()

    return {
        "text": text,
        "overall_score": overall_score,
        "label": label,
        "explanation": explanation,
        "paragraphs": para_scores,
        "llm_judgment": llm_judgment,
    }


# ---------------------------------------------------------------------------
# Run analysis + render dashboard
# ---------------------------------------------------------------------------
if analyze_clicked and uploaded_file is not None:
    file_bytes = uploaded_file.read()
    with st.spinner("Analyzing... this may take a moment on first run (downloading GPT-2 weights)."):
        result = run_pipeline(uploaded_file.name, file_bytes)
    st.session_state["result"] = result
    st.session_state["file_name"] = uploaded_file.name

if "result" in st.session_state:
    result = st.session_state["result"]
    overall = result["overall_score"]

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("AI-characteristic probability", f"{overall.ai_probability}%")
    col2.metric("Human-characteristic probability", f"{overall.human_probability}%")
    col3.metric("Risk level", result["label"])

    st.progress(int(overall.ai_probability), text=f"Statistical indicator score: {overall.ai_probability}%")

    llm_judgment = result.get("llm_judgment")
    if llm_judgment:
        st.subheader("Holistic LLM Review (second, independent signal)")
        st.caption(
            "This score comes from an LLM reading the document for genericness, template "
            "artifacts, and lack of specific detail -- signals that survive even when an AI "
            "writer varies sentence length to defeat the statistical indicators above."
        )
        jcol1, jcol2 = st.columns(2)
        jcol1.metric("LLM-judged AI likelihood", f"{llm_judgment['ai_likelihood_percent']}%")
        jcol2.metric("Judge confidence", llm_judgment.get("confidence", "medium").title())
        if llm_judgment.get("reasons"):
            st.write("**Reasons noted by the judge:** " + "; ".join(llm_judgment["reasons"]))
        st.caption(llm_judgment.get("caveat", ""))
    elif use_llm_judge and groq_api_key:
        st.info("The holistic LLM judge didn't return a usable result for this document (Groq call may have failed).")
    elif not groq_api_key:
        st.caption(
            "💡 Tip: statistical indicators alone can miss well-written AI text. Add a free Groq "
            "API key in the sidebar to enable a second, holistic LLM-based review."
        )

    st.subheader("Explanation")
    st.info(result["explanation"])

    st.subheader("Writing Statistics")
    stats_df = pd.DataFrame(
        [{"Metric": k, "Value": v} for k, v in overall.raw_features.items() if v is not None]
    )
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.subheader("AI-Likelihood by Paragraph")
    para_df = pd.DataFrame([
        {"Paragraph": f"P{p['index']}", "AI Likelihood %": p["ai_probability"]}
        for p in result["paragraphs"]
    ])
    st.bar_chart(para_df.set_index("Paragraph"))

    st.subheader("Highlighted Sections (highest risk first)")
    sorted_paras = sorted(result["paragraphs"], key=lambda p: p["ai_probability"], reverse=True)
    for p in sorted_paras:
        risk = p["ai_probability"]
        color = "🔴" if risk >= 75 else "🟠" if risk >= 50 else "🟡" if risk >= 25 else "🟢"
        with st.expander(f"{color} Paragraph {p['index']} — {risk}% ({p['risk_label']})"):
            st.write(p["text"][:1200] + ("..." if len(p["text"]) > 1200 else ""))
            if p["top_reasons"]:
                st.caption("Contributing factors: " + "; ".join(p["top_reasons"]))

    st.markdown("---")
    st.subheader("Download Report")

    paragraph_results_for_pdf = [
        {
            "index": p["index"],
            "ai_probability": p["ai_probability"],
            "risk_label": p["risk_label"],
            "preview_text": p["text"][:500] + ("..." if len(p["text"]) > 500 else ""),
            "top_reasons": p["top_reasons"],
        }
        for p in result["paragraphs"]
    ]

    pdf_bytes = build_pdf_report(
        document_name=st.session_state.get("file_name", "document"),
        overall_ai_probability=overall.ai_probability,
        overall_human_probability=overall.human_probability,
        risk_label=result["label"],
        explanation_text=result["explanation"],
        raw_features=overall.raw_features,
        paragraph_results=paragraph_results_for_pdf,
        llm_judgment=result.get("llm_judgment"),
    )

    st.download_button(
        "📄 Download Full PDF Report",
        data=pdf_bytes,
        file_name=f"ThesisGuard_Report_{st.session_state.get('file_name', 'document').rsplit('.', 1)[0]}.pdf",
        mime="application/pdf",
    )

else:
    st.markdown(
        "Upload a PDF or DOCX file and click **Analyze Document** to get started. "
        "On first run, the app downloads the small open-weight GPT-2 model (~500MB) "
        "used for the perplexity signal — this only happens once."
    )
