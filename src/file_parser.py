"""Utilities for extracting plain text from uploaded study notes."""

from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx")
MAX_NOTE_CHARACTERS = 40_000


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract readable text from TXT, MD, PDF, or DOCX bytes."""
    if not data:
        raise ValueError("The uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file type '{ext}'. Supported types: {supported}")

    if ext in (".txt", ".md"):
        text = _decode_text(data)
    elif ext == ".pdf":
        text = _extract_pdf(data)
    else:
        text = _extract_docx(data)

    cleaned = clean_notes_text(text)
    if not cleaned:
        raise ValueError(
            "No readable text could be extracted from this file. "
            "If it is a scanned PDF, please paste the text directly."
        )
    return cleaned


def clean_notes_text(text: str, max_chars: int = MAX_NOTE_CHARACTERS) -> str:
    """Normalize whitespace and cap length to keep prompts within safe limits."""
    lines = [line.strip() for line in text.replace("\r\n", "\n").splitlines()]
    normalized_lines: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank and normalized_lines:
                normalized_lines.append("")
            previous_blank = True
        else:
            normalized_lines.append(line)
            previous_blank = False

    cleaned = "\n".join(normalized_lines).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)
    return "\n\n".join(pages)


def _extract_docx(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    blocks: list[str] = []

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            blocks.append(paragraph.text.strip())

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    return "\n".join(blocks)
