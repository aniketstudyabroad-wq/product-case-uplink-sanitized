"""
DOCX acceptance criteria extraction via python-docx.
Extracts table rows and sectioned paragraph text without sending full pages to LLM.
"""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd

from src.acceptance_classifier import has_defect_condition_keyword, is_trivial_label
from src.semantic_field_mapper import (
    ACCEPTANCE_SECTION_MARKERS,
    REPAIR_SECTION_MARKERS,
    classify_header_field,
    forward_fill_parent_sections,
    normalize_header_text,
    section_kind_from_label,
)

DOCX_OUTPUT_COLUMNS = [
    "product_variant",
    "source_file",
    "source_type",
    "source_page",
    "source_row",
    "part",
    "acceptance_criteria_text",
    "repair_method_text",
    "raw_row_text",
    "extraction_method",
    "extraction_confidence",
    "needs_review",
    "extraction_note",
]


def _cell_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _is_section_heading(text: str) -> bool:
    h = normalize_header_text(text)
    return any(m in h for m in ACCEPTANCE_SECTION_MARKERS + REPAIR_SECTION_MARKERS)


def _parse_table_rows(
    table,
    *,
    product_variant: str,
    source_file: str,
    table_index: int,
    start_row: int,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    row_counter = start_row

    if not table.rows:
        return rows, row_counter

    header_cells = [_cell_str(c.text) for c in table.rows[0].cells]
    parent_sections = forward_fill_parent_sections(header_cells)
    field_cols: dict[str, int] = {}

    for idx, header in enumerate(header_cells):
        parent = parent_sections[idx] if idx < len(parent_sections) else ""
        kind = classify_header_field(header, parent)
        if kind == "part_description" and "part_col" not in field_cols:
            field_cols["part_col"] = idx
        elif kind in ("part_number", "bom_number") and "part_number_col" not in field_cols:
            field_cols["part_number_col"] = idx
        elif kind == "acceptance_criteria" or (
            parent == "acceptance_criteria" and "description" in normalize_header_text(header)
        ):
            if "acceptance_col" not in field_cols:
                field_cols["acceptance_col"] = idx
        elif kind == "repair_method" or (
            parent == "repair_methods" and "description" in normalize_header_text(header)
        ):
            if "repair_col" not in field_cols:
                field_cols["repair_col"] = idx

    if "acceptance_col" not in field_cols:
        for idx, header in enumerate(header_cells):
            if "description" in normalize_header_text(header) and "repair" not in normalize_header_text(header):
                field_cols["acceptance_col"] = idx
                break

    data_start = 1 if len(table.rows) > 1 else 0
    current_part = ""

    for r_idx in range(data_start, len(table.rows)):
        cells = [_cell_str(c.text) for c in table.rows[r_idx].cells]
        if not any(cells):
            continue

        part = cells[field_cols["part_col"]] if "part_col" in field_cols and field_cols["part_col"] < len(cells) else ""
        acceptance = (
            cells[field_cols["acceptance_col"]]
            if "acceptance_col" in field_cols and field_cols["acceptance_col"] < len(cells)
            else ""
        )
        repair = (
            cells[field_cols["repair_col"]]
            if "repair_col" in field_cols and field_cols["repair_col"] < len(cells)
            else ""
        )
        raw_row_text = " | ".join(c for c in cells if c)

        if part and not acceptance and not repair:
            current_part = part
            continue

        if not acceptance:
            continue

        if is_trivial_label(acceptance):
            continue

        part_candidate = part or current_part
        confidence = "High" if part_candidate and has_defect_condition_keyword(acceptance) else "Low"
        row_counter += 1
        rows.append(
            {
                "product_variant": product_variant,
                "source_file": source_file,
                "source_type": "docx_acceptance_criteria",
                "source_page": f"table_{table_index + 1}",
                "source_row": str(row_counter),
                "part": part_candidate,
                "acceptance_criteria_text": acceptance,
                "repair_method_text": repair,
                "raw_row_text": raw_row_text,
                "extraction_method": "python_docx",
                "extraction_confidence": confidence,
                "needs_review": "Yes",
                "extraction_note": "Extracted from DOCX table; review required for weak structure",
            }
        )

    return rows, row_counter


def _parse_paragraph_lines(
    paragraphs: list[str],
    *,
    product_variant: str,
    source_file: str,
    start_row: int,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    mode = "acceptance"
    current_part = ""
    row_counter = start_row

    for raw in paragraphs:
        line = re.sub(r"\s+", " ", raw.strip())
        if not line or is_trivial_label(line):
            continue

        lower = line.lower()
        if any(m in lower for m in REPAIR_SECTION_MARKERS):
            mode = "repair"
            continue
        if any(m in lower for m in ACCEPTANCE_SECTION_MARKERS):
            mode = "acceptance"
            continue

        if mode == "repair":
            continue

        if not has_defect_condition_keyword(line):
            if len(line.split()) <= 6 and line.upper() == line:
                current_part = line
            continue

        confidence = "Medium" if current_part else "Low"
        row_counter += 1
        rows.append(
            {
                "product_variant": product_variant,
                "source_file": source_file,
                "source_type": "docx_acceptance_criteria",
                "source_page": "paragraphs",
                "source_row": str(row_counter),
                "part": current_part,
                "acceptance_criteria_text": line,
                "repair_method_text": "",
                "raw_row_text": line,
                "extraction_method": "python_docx",
                "extraction_confidence": confidence,
                "needs_review": "Yes",
                "extraction_note": "DOCX paragraph extraction; low-confidence structure",
            }
        )

    return rows, row_counter


def extract_acceptance_from_docx(
    file_bytes: bytes,
    source_file: str,
    product_variant: str,
) -> pd.DataFrame:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("python-docx is not installed. Run: pip install python-docx") from exc

    doc = Document(io.BytesIO(file_bytes))
    all_rows: list[dict[str, Any]] = []
    row_counter = 0

    for t_idx, table in enumerate(doc.tables):
        table_rows, row_counter = _parse_table_rows(
            table,
            product_variant=product_variant,
            source_file=source_file,
            table_index=t_idx,
            start_row=row_counter,
        )
        all_rows.extend(table_rows)

    paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
    para_rows, _ = _parse_paragraph_lines(
        paragraphs,
        product_variant=product_variant,
        source_file=source_file,
        start_row=row_counter,
    )
    all_rows.extend(para_rows)

    if not all_rows:
        return pd.DataFrame(columns=DOCX_OUTPUT_COLUMNS)

    return pd.DataFrame(all_rows)[DOCX_OUTPUT_COLUMNS]
