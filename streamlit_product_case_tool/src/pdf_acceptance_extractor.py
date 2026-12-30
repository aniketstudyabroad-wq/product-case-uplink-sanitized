"""
Text-based PDF acceptance criteria extraction (no OCR).
Uses PyMuPDF (import name: fitz).
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.acceptance_classifier import (
    has_defect_condition_keyword,
    is_trivial_label,
    looks_like_part_name_only,
)
from src.part_validation import is_defect_category_label, is_forbidden_part_candidate, is_repair_only_text

PDF_OUTPUT_COLUMNS = [
    "product_variant",
    "source_file",
    "source_type",
    "source_page",
    "source_row",
    "part",
    "acceptance_criteria_text",
    "repair_method_text",
    "extraction_method",
    "extraction_confidence",
    "needs_review",
    "extraction_note",
]

ACCEPTANCE_SIGNAL_PHRASES = [
    "no crack",
    "not allowed",
    "not acceptable",
    "must not",
    "shall not",
    "allowed",
    "must meet",
    "shall be",
    "should be",
    "acceptable",
    "unacceptable",
    "damage",
    "deformation",
    "material loss",
    "corrosion",
    "pitting",
    "wear",
    "scratch",
    "dent",
    "insulation resistance",
    "criteria",
    "criterion",
    "inspect",
    "maximum",
    "minimum",
    "tolerance",
    "reusable",
    "reject",
    "scrap",
]

REPAIR_SECTION_MARKERS = [
    "repair method",
    "repair methods",
    "repair instruction",
    "repair instructions",
    "repair procedure",
    "repair procedures",
    "rework method",
]

ACCEPTANCE_SECTION_MARKERS = [
    "acceptance criteria",
    "acceptance criterion",
    "inspection criteria",
    "parts acceptance",
    "condition",
]


def _normalize_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _line_has_acceptance_signal(text: str) -> bool:
    lower = text.lower()
    if has_defect_condition_keyword(text):
        return True
    return any(phrase in lower for phrase in ACCEPTANCE_SIGNAL_PHRASES)


def _is_repair_section_heading(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in REPAIR_SECTION_MARKERS)


def _is_acceptance_section_heading(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in ACCEPTANCE_SECTION_MARKERS)


def _is_part_heading_line(text: str, current_part: str) -> bool:
    if not text or is_trivial_label(text):
        return False
    if _line_has_acceptance_signal(text):
        return False
    if _is_repair_section_heading(text) or _is_acceptance_section_heading(text):
        return False
    words = text.split()
    if len(words) > 8:
        return False
    if looks_like_part_name_only(text, current_part, ""):
        return True
    if len(words) <= 5 and text.upper() == text and any(c.isalpha() for c in text):
        return True
    if re.match(r"^\d+[\.\)]\s+[A-Z]", text):
        return True
    return False


def _confidence_for_row(part: str, acceptance_text: str) -> str:
    if part and _line_has_acceptance_signal(acceptance_text):
        return "High"
    if _line_has_acceptance_signal(acceptance_text):
        return "Medium"
    return "Low"


def _parse_page_lines(
    lines: list[str],
    *,
    product_variant: str,
    source_file: str,
    source_page: int,
    start_row: int,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    mode = "acceptance"
    current_part = ""
    repair_buffer: list[str] = []
    row_counter = start_row

    for raw_line in lines:
        line = _normalize_line(raw_line)
        if not line or is_trivial_label(line):
            continue

        if _is_repair_section_heading(line):
            mode = "repair"
            repair_buffer.clear()
            continue

        if _is_acceptance_section_heading(line):
            mode = "acceptance"
            repair_buffer.clear()
            continue

        if _is_part_heading_line(line, current_part):
            from src.part_validation import sanitize_part_candidate

            cleaned = sanitize_part_candidate(line)
            if cleaned:
                current_part = cleaned
            repair_buffer.clear()
            continue

        if is_defect_category_label(line):
            continue

        if is_forbidden_part_candidate(line) and len(line.split()) <= 3:
            continue

        if mode == "repair":
            if not _line_has_acceptance_signal(line):
                repair_buffer.append(line)
            continue

        if not _line_has_acceptance_signal(line):
            continue

        if is_repair_only_text(line) and not has_defect_condition_keyword(line):
            repair_buffer.append(line)
            continue

        repair_text = _normalize_line(" ".join(repair_buffer))
        repair_buffer.clear()
        confidence = _confidence_for_row(current_part, line)
        note = "Extracted from PDF text layer"
        if not current_part:
            note += "; part inferred from page context only — review required"
        if confidence == "Low":
            note += "; low-confidence PDF line match"

        row_counter += 1
        rows.append(
            {
                "product_variant": product_variant,
                "source_file": source_file,
                "source_type": "pdf_acceptance_criteria",
                "source_page": str(source_page),
                "source_row": str(row_counter),
                "part": current_part,
                "acceptance_criteria_text": line,
                "repair_method_text": repair_text,
                "extraction_method": "pymupdf_text",
                "extraction_confidence": confidence,
                "needs_review": "Yes",
                "extraction_note": note,
            }
        )

    return rows, row_counter


def extract_acceptance_from_pdf(
    file_bytes: bytes,
    source_file: str,
    product_variant: str,
) -> pd.DataFrame:
    """Extract candidate acceptance criteria rows from a PDF text layer."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError(
            "pymupdf package is not installed. Run: pip install pymupdf"
        ) from exc

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    all_rows: list[dict[str, Any]] = []
    row_counter = 0

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_text = page.get_text("text") or ""
            if not page_text.strip():
                continue
            lines = page_text.splitlines()
            page_rows, row_counter = _parse_page_lines(
                lines,
                product_variant=product_variant,
                source_file=source_file,
                source_page=page_index + 1,
                start_row=row_counter,
            )
            all_rows.extend(page_rows)
    finally:
        doc.close()

    if not all_rows:
        return pd.DataFrame(columns=PDF_OUTPUT_COLUMNS)

    return pd.DataFrame(all_rows)[PDF_OUTPUT_COLUMNS]
