"""
report.py
---------
Generates a downloadable PDF summary report using ReportLab (free/open-source,
no paid services required).
"""

from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def build_pdf_report(
    document_name: str,
    overall_ai_probability: float,
    overall_human_probability: float,
    risk_label: str,
    explanation_text: str,
    raw_features: dict,
    paragraph_results: list[dict],
    llm_judgment: dict | None = None,
) -> bytes:
    """
    paragraph_results: list of dicts with keys:
        index, ai_probability, risk_label, preview_text, top_reasons
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=20, spaceAfter=6)
    subtitle_style = ParagraphStyle("SubtitleCustom", parent=styles["Normal"], fontSize=10, textColor=colors.grey)
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["BodyText"], fontSize=9, textColor=colors.HexColor("#7a1f1f"),
        backColor=colors.HexColor("#fdecea"), borderPadding=8,
    )

    story = []
    story.append(Paragraph("ThesisGuard AI -- Writing Analysis Report", title_style))
    story.append(Paragraph(f"Document: {document_name}", subtitle_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", subtitle_style))
    story.append(Spacer(1, 14))

    story.append(Paragraph(
        "<b>Important:</b> This report estimates the likelihood that a document shows "
        "writing-style characteristics statistically associated with AI-assisted text. "
        "It is a risk assessment, not proof of authorship. No automated tool can reliably "
        "confirm whether text was AI-generated or human-written. Always pair this report "
        "with human judgment before making any academic decision.",
        disclaimer_style,
    ))
    story.append(Spacer(1, 16))

    # Summary table
    story.append(Paragraph("Overall Result", h2))
    summary_data = [
        ["Metric", "Value"],
        ["AI-characteristic probability", f"{overall_ai_probability}%"],
        ["Human-characteristic probability", f"{overall_human_probability}%"],
        ["Risk level", risk_label],
    ]
    summary_table = Table(summary_data, colWidths=[8 * cm, 8 * cm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b3a55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 16))

    if llm_judgment:
        story.append(Paragraph("Holistic LLM Review (independent second signal)", h2))
        story.append(Paragraph(
            "Statistical indicators can be fooled by AI writers that vary sentence length "
            "naturally. This section comes from an LLM reading the full document for "
            "genericness, template artifacts, and lack of specific detail.",
            body,
        ))
        judge_rows = [
            ["Metric", "Value"],
            ["LLM-judged AI likelihood", f"{llm_judgment.get('ai_likelihood_percent', 'N/A')}%"],
            ["Judge confidence", str(llm_judgment.get("confidence", "N/A")).title()],
        ]
        judge_table = Table(judge_rows, colWidths=[8 * cm, 8 * cm])
        judge_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b3a55")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        story.append(judge_table)
        if llm_judgment.get("reasons"):
            story.append(Paragraph(
                "Reasons noted: " + "; ".join(llm_judgment["reasons"]), body,
            ))
        if llm_judgment.get("caveat"):
            story.append(Paragraph(f"<i>{llm_judgment['caveat']}</i>", body))
        story.append(Spacer(1, 16))

    story.append(Paragraph("Explanation", h2))
    story.append(Paragraph(explanation_text.replace("\n", "<br/>"), body))
    story.append(Spacer(1, 16))

    story.append(Paragraph("Writing Statistics", h2))
    stat_rows = [["Metric", "Value"]]
    friendly_names = {
        "avg_sentence_length": "Average sentence length (words)",
        "burstiness": "Burstiness (sentence-length variation)",
        "lexical_diversity_ttr": "Lexical diversity (type-token ratio)",
        "vocabulary_richness_yules_k": "Vocabulary richness (Yule's K)",
        "repetition_score": "Repeated phrase (n-gram) score",
        "passive_voice_ratio": "Passive voice ratio",
        "transition_word_density": "Formulaic transition-word density",
        "avg_word_length": "Average word length",
        "flesch_reading_ease": "Flesch reading ease",
        "flesch_kincaid_grade": "Flesch-Kincaid grade level",
        "perplexity": "GPT-2 perplexity proxy",
        "word_count": "Word count",
        "sentence_count": "Sentence count",
    }
    for key, label in friendly_names.items():
        val = raw_features.get(key)
        if val is not None:
            stat_rows.append([label, str(val)])
    stat_table = Table(stat_rows, colWidths=[10 * cm, 6 * cm])
    stat_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b3a55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
    ]))
    story.append(stat_table)
    story.append(PageBreak())

    story.append(Paragraph("Paragraph-Level Breakdown", h2))
    story.append(Paragraph(
        "Each paragraph below is scored independently. Use this to focus human "
        "review on the highest-risk sections rather than re-reading the entire document.",
        body,
    ))
    story.append(Spacer(1, 10))

    for para in paragraph_results:
        header = f"Paragraph {para['index']} -- AI likelihood: {para['ai_probability']}% ({para['risk_label']})"
        story.append(Paragraph(header, ParagraphStyle("ParaHeader", parent=styles["Heading4"])))
        preview = para["preview_text"]
        story.append(Paragraph(preview, body))
        if para.get("top_reasons"):
            reasons_txt = "Contributing factors: " + "; ".join(para["top_reasons"])
            story.append(Paragraph(f"<i>{reasons_txt}</i>", ParagraphStyle("Reasons", parent=body, textColor=colors.HexColor("#555555"), fontSize=8.5)))
        story.append(Spacer(1, 10))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()
