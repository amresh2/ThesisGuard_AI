"""
text_extraction.py
-------------------
Extracts raw text from uploaded PDF or DOCX files and cleans it
(removes references, headers/footers artifacts, extra whitespace).

Uses only free/open-source libraries: pdfplumber, PyMuPDF (fitz), python-docx.
"""

import re
import io
import fitz  # PyMuPDF
import pdfplumber
import docx


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF using PyMuPDF, falling back to pdfplumber."""
    text_parts = []
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            text_parts.append(page.get_text())
        doc.close()
        text = "\n".join(text_parts)
        if text.strip():
            return text
    except Exception:
        pass

    # Fallback: pdfplumber (slower but sometimes more robust)
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX file using python-docx."""
    doc = docx.Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs]
    # Also pull text from tables (common in reports)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text)
    return "\n".join(paragraphs)


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Dispatch extraction based on file extension."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        raw = extract_text_from_pdf(file_bytes)
    elif lower.endswith(".docx"):
        raw = extract_text_from_docx(file_bytes)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF or DOCX file.")
    return clean_text(raw)


REFERENCE_HEADERS = re.compile(
    r"^\s*(references|bibliography|works cited|appendix[es]*)\s*$",
    re.IGNORECASE,
)


def clean_text(raw_text: str) -> str:
    """
    Normalize whitespace, drop likely reference/bibliography sections,
    and strip common header/footer noise (page numbers, repeated lines).
    """
    lines = raw_text.split("\n")
    cleaned_lines = []
    in_references = False

    for line in lines:
        stripped = line.strip()

        # Once we hit a References/Bibliography heading, drop everything after it.
        if REFERENCE_HEADERS.match(stripped):
            in_references = True
        if in_references:
            continue

        # Skip bare page numbers e.g. "12" or "Page 12"
        if re.fullmatch(r"(page\s*)?\d{1,4}", stripped, re.IGNORECASE):
            continue

        # Skip empty lines (we'll re-join with paragraph breaks below)
        if not stripped:
            cleaned_lines.append("")
            continue

        cleaned_lines.append(stripped)

    text = "\n".join(cleaned_lines)

    # Collapse 3+ blank lines into paragraph breaks, normalize spacing
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)

    return text.strip()


def split_into_paragraphs(text: str, min_words: int = 30) -> list[str]:
    """
    Split cleaned text into paragraphs suitable for per-section scoring.
    Merges very short paragraphs into neighboring ones so each chunk has
    enough words for reliable statistics.
    """
    raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    merged = []
    buffer = ""
    for para in raw_paragraphs:
        buffer = (buffer + " " + para).strip() if buffer else para
        if len(buffer.split()) >= min_words:
            merged.append(buffer)
            buffer = ""
    if buffer:
        if merged:
            merged[-1] = merged[-1] + " " + buffer
        else:
            merged.append(buffer)

    return merged
