"""
Semantic field detection for acceptance/BOM documents.
Maps columns and text regions by header meaning, not fixed position.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

FieldKind = Literal[
    "part_number",
    "bom_number",
    "part_description",
    "english_part_description",
    "acceptance_criteria",
    "repair_method",
    "ok_image",
    "nok_image",
    "repair_image",
    "notes",
    "unknown",
]

SectionKind = Literal["acceptance_criteria", "repair_methods", "bom", "other", ""]

FIELD_SYNONYMS: dict[FieldKind, list[str]] = {
    "part_number": [
        "part no",
        "part number",
        "part nr",
        "item no",
        "item number",
        "item nr",
        "pos",
        "position",
        "nr",
        "no.",
    ],
    "bom_number": [
        "bom no",
        "bom number",
        "bom nr",
        "nr in bom",
        "number in bom",
        "number in illustration",
        "number in illistration",
        "illustration number",
        "item in bom",
        "bom",
        "bill of material",
        "material number",
        "mat no",
    ],
    "part_description": [
        "part",
        "component",
        "item",
        "part name",
        "part description",
        "description",
        "benämning",
        "benamning",
        "bezeichnung",
        "component name",
    ],
    "english_part_description": [
        "english description",
        "description english",
        "part description english",
        "translated description",
        "description translated",
        "benämning engelska",
        "benamning engelska",
        "name en",
        "description en",
        "part name en",
        "name english",
        "english",
        "engelsk",
    ],
    "acceptance_criteria": [
        "acceptance criteria",
        "acceptance criterion",
        "inspection criteria",
        "criteria",
        "requirement",
        "acceptable condition",
        "allowed",
        "not allowed",
        "acceptance",
        "criterion",
        "defect",
        "reject condition",
        "condition",
    ],
    "repair_method": [
        "repair method",
        "repair methods",
        "rework",
        "restoration method",
        "treatment",
        "cleaning method",
        "repair description",
        "repair instruction",
        "repair procedure",
    ],
    "ok_image": [
        "ok",
        "ok image",
        "ok picture",
        "ok photo",
        "pass",
        "accept",
    ],
    "nok_image": [
        "nok",
        "nok image",
        "nok picture",
        "not ok",
        "reject",
        "fail",
        "scrap",
    ],
    "repair_image": [
        "repair image",
        "repair picture",
        "repair photo",
    ],
    "notes": [
        "notes",
        "note",
        "comment",
        "comments",
        "remarks",
        "remark",
    ],
}

ACCEPTANCE_SECTION_MARKERS = [
    "acceptance criteria",
    "acceptance criterion",
    "inspection criteria",
    "parts acceptance",
    "acceptable condition",
]

REPAIR_SECTION_MARKERS = [
    "repair method",
    "repair methods",
    "repair",
    "rework",
    "restoration method",
    "treatment",
    "cleaning method",
]


def normalize_header_text(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def cell_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def classify_header_field(header: str, parent_section: SectionKind = "") -> FieldKind:
    """Classify a single header cell into a semantic field kind."""
    h = normalize_header_text(header)
    if not h:
        return "unknown"

    if h == "repair" or (
        any(marker in h for marker in REPAIR_SECTION_MARKERS) and "description" not in h
    ):
        if "image" in h or "picture" in h or "photo" in h:
            return "repair_image"
        if h in ("ok", "nok", "not ok"):
            return "unknown"
        return "repair_method"

    if any(marker in h for marker in ACCEPTANCE_SECTION_MARKERS) and "description" not in h:
        if h in ("ok", "nok", "not ok"):
            return "unknown"
        return "acceptance_criteria"

    scores: dict[FieldKind, int] = {k: 0 for k in FIELD_SYNONYMS}
    for kind, synonyms in FIELD_SYNONYMS.items():
        for syn in synonyms:
            if h == syn:
                scores[kind] += 10
            elif syn in h or h in syn:
                scores[kind] += 5

    if "english" in h or "engelsk" in h or "translated" in h:
        scores["english_part_description"] += 8
    if "description" in h and parent_section == "acceptance_criteria":
        scores["acceptance_criteria"] += 6
    elif "description" in h and parent_section == "repair_methods":
        scores["repair_method"] += 6
    elif "description" in h or h in ("desc", "criteria"):
        scores["part_description"] += 2
        scores["acceptance_criteria"] += 1
        scores["repair_method"] += 1

    if ("ok" in h and ("image" in h or "picture" in h or "photo" in h)) or h == "ok":
        scores["ok_image"] += 8
    if ("nok" in h and ("image" in h or "picture" in h or "photo" in h)) or h in (
        "nok",
        "not ok",
    ):
        scores["nok_image"] += 8
    if "repair" in h and ("image" in h or "picture" in h or "photo" in h):
        scores["repair_image"] += 8

    best = max(scores.items(), key=lambda x: x[1])
    if best[1] <= 0:
        return "unknown"
    return best[0]


def is_section_label(text: str) -> bool:
    h = normalize_header_text(text)
    if not h:
        return False
    return any(m in h for m in ACCEPTANCE_SECTION_MARKERS + REPAIR_SECTION_MARKERS)


def section_kind_from_label(text: str) -> SectionKind:
    h = normalize_header_text(text)
    if not h:
        return ""
    if any(m in h for m in ACCEPTANCE_SECTION_MARKERS):
        return "acceptance_criteria"
    if any(m in h for m in REPAIR_SECTION_MARKERS):
        return "repair_methods"
    return "other"


def forward_fill_parent_sections(row: list[object]) -> list[SectionKind]:
    sections: list[SectionKind] = []
    current: SectionKind = ""
    for cell in row:
        text = normalize_header_text(cell)
        if text and is_section_label(text):
            current = section_kind_from_label(text)
        sections.append(current)
    return sections


def merge_subheader_parent_sections(
    section_row: list[object],
    subheader_row: list[object],
) -> list[SectionKind]:
    """Combine section-row spans with subheader-row labels (e.g. REPAIR / OK / NOK)."""
    base = forward_fill_parent_sections(section_row)
    width = max(len(base), len(subheader_row))
    while len(base) < width:
        base.append(base[-1] if base else "")

    merged: list[SectionKind] = []
    overlay: SectionKind = ""
    for idx in range(width):
        sub_text = normalize_header_text(cell_text(subheader_row[idx])) if idx < len(subheader_row) else ""
        if sub_text and is_section_label(sub_text):
            overlay = section_kind_from_label(sub_text)
        if overlay:
            merged.append(overlay)
        else:
            merged.append(base[idx] if idx < len(base) else "")
    return merged


def _apply_structural_header_cells(
    cells: list[object],
    fieldmap: SemanticFieldMap,
    *,
    parent_sections: list[SectionKind] | None = None,
) -> None:
    """Map part/BOM columns from a header row (section row or single-row header)."""
    for idx, cell in enumerate(cells):
        parent = parent_sections[idx] if parent_sections and idx < len(parent_sections) else ""
        if parent in ("acceptance_criteria", "repair_methods"):
            continue
        h = cell_text(cell)
        nh = normalize_header_text(h)
        if not nh:
            continue
        kind = classify_header_field(h, parent)
        if kind == "bom_number" and fieldmap.bom_number_col is None:
            fieldmap.bom_number_col = idx
        elif kind == "part_number" and fieldmap.part_number_col is None:
            fieldmap.part_number_col = idx
        elif kind == "part_description" and fieldmap.part_col is None:
            if nh not in ("part", "component", "item") or "description" in nh:
                fieldmap.part_col = idx
        elif kind == "english_part_description" and fieldmap.part_col is None:
            fieldmap.part_col = idx


def _row_has_semantic_subheaders(row: list[object]) -> bool:
    for cell in row:
        h = normalize_header_text(cell)
        if not h:
            continue
        if classify_header_field(h) != "unknown":
            return True
        if h in ("part", "component", "item") or "description" in h:
            return True
    return False


@dataclass
class SemanticFieldMap:
    """Resolved semantic columns for a tabular document region."""

    section_row: int
    subheader_row: int
    data_start_row: int
    part_col: int | None = None
    part_number_col: int | None = None
    bom_number_col: int | None = None
    acceptance_criteria_col: int | None = None
    failure_mode_col: int | None = None
    criteria_no_col: int | None = None
    repair_method_col: int | None = None
    ok_image_col: int | None = None
    nok_image_col: int | None = None
    repair_image_col: int | None = None
    notes_col: int | None = None
    criteria_text_fallback_col: int | None = None
    duplicate_description_resolved: bool = False
    confidence: str = "Medium"
    parse_notes: list[str] = field(default_factory=list)
    header_row_index: int = -1
    table_start_row: int = -1
    column_score_summary: str = ""
    source_selected_reason: str = ""

    def __post_init__(self) -> None:
        if self.header_row_index < 0:
            self.header_row_index = self.section_row
        if self.table_start_row < 0:
            self.table_start_row = self.data_start_row

    @property
    def detected_part_field(self) -> str:
        if self.part_col is not None:
            return f"column {self.part_col + 1}"
        if self.part_number_col is not None:
            return f"column {self.part_number_col + 1}"
        return ""

    @property
    def detected_acceptance_field(self) -> str:
        if self.acceptance_criteria_col is not None:
            return f"column {self.acceptance_criteria_col + 1}"
        if self.criteria_text_fallback_col is not None:
            return f"column {self.criteria_text_fallback_col + 1} (criteria fallback)"
        return ""

    @property
    def detected_repair_field(self) -> str:
        if self.repair_method_col is not None:
            return f"column {self.repair_method_col + 1}"
        return ""


@dataclass
class SemanticFieldAudit:
    source_file: str
    source_sheet_or_page: str
    detected_part_field: str
    detected_acceptance_field: str
    detected_repair_field: str
    confidence: str
    notes: str
    selected_part_col: str = ""
    selected_part_number_col: str = ""
    selected_criteria_no_col: str = ""
    selected_failure_mode_col: str = ""
    selected_acceptance_criteria_col: str = ""
    selected_repair_method_col: str = ""
    selected_header_row_index: str = ""
    table_start_row: str = ""
    column_score_summary: str = ""
    source_selected_reason: str = ""


REAL_TABLE_HEADER_MARKERS = (
    "part description",
    "original p/n",
    "failure mode",
    "acceptance criteria no",
    "acceptance criteria",
    "repair methods",
    "repair method",
    "comments",
)

REVISION_CHANGELOG_MARKERS = (
    "created by",
    "creation date",
    "approved by",
    "approval date",
    "pd number change",
    "brush number change",
    "added information",
    "added acceptance criteria",
    "additional description for",
    "point ",
)

FAILURE_MODE_SHORT_LABELS = (
    "corrosion",
    "damage",
    "wear",
    "crack",
    "cracks",
    "deformation",
    "mechanical parameters control",
    "electrical parameters control",
    "residue after cleaning",
    "mechanical damage",
    "burned",
    "pitting",
    "scoring",
    "thread damage",
)

ACCEPTANCE_RULE_PHRASES = (
    "not allowed",
    "not acceptable",
    "is being rejected",
    "out of limit",
    "out of limits",
    "must be free",
    "100% visual control",
    "100% control",
    "control of below parameters",
    "according to instruction",
    "dimensional",
    "resistance requirement",
    "any corrosion",
    "any damage",
    "any crack",
    "excessive wear",
    "shall not",
    "must not",
)

REPAIR_METHOD_PHRASES = (
    "can be repaired",
    "method described",
    "according to instruction",
    "welding",
    "retaping",
    "threaded insert",
    "sandblasting",
    "galvanized",
    "grinding",
    "painting",
    "polish",
    "rework",
)

PART_NUMBER_TOKEN_RE = re.compile(
    r"\b(?:D01-|PFI\.|ACM\d|1920-|1908-|63012)",
    re.IGNORECASE,
)
CRITERIA_NUMBER_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3})?$")


def is_revision_changelog_row(row: list[object]) -> bool:
    """True when a row is document metadata or revision history, not table data."""
    cells = [cell_text(c) for c in row if cell_text(c)]
    if not cells:
        return False
    joined = normalize_header_text(" ".join(cells))
    if not joined:
        return False
    if any(marker in joined for marker in REVISION_CHANGELOG_MARKERS):
        return True
    if joined in {"picture", "foto", "photo", "ok", "nok"}:
        return True
    if len(cells) == 1 and CRITERIA_NUMBER_RE.match(normalize_header_text(cells[0])):
        return True
    # Rev./Date/Description header row
    if "rev." in joined and "date" in joined and "description" in joined:
        return True
    # Numeric rev index + date in first columns
    if (
        len(cells) >= 2
        and cells[0].strip().isdigit()
        and re.search(r"\d{4}-\d{2}-\d{2}", cells[1])
    ):
        return True
    return False


def _row_has_real_table_header(row: list[object]) -> bool:
    headers = [normalize_header_text(c) for c in row]
    has_part = any("part description" in h or h == "part" for h in headers if h)
    has_failure_or_criteria = any(
        "failure mode" in h or "acceptance criteria" in h for h in headers if h
    )
    return has_part and has_failure_or_criteria


def _row_has_description_subheaders(row: list[object]) -> bool:
    return sum(1 for c in row if "description" in normalize_header_text(c)) >= 1


def _find_real_acceptance_table_region(
    matrix: list[list[object]],
) -> tuple[int, int, int] | None:
    """Return (header_row, subheader_row, data_start_row) for the wide acceptance table."""
    for r in range(len(matrix)):
        row = matrix[r]
        if not row or is_revision_changelog_row(row):
            continue
        if not _row_has_real_table_header(row):
            continue
        subheader_row = r
        if r + 1 < len(matrix) and _row_has_description_subheaders(matrix[r + 1]):
            subheader_row = r + 1
        return r, subheader_row, subheader_row + 1
    return None


def _map_columns_from_table_headers(
    matrix: list[list[object]],
    header_row: int,
    subheader_row: int,
    data_start_row: int,
) -> SemanticFieldMap:
    header_cells = matrix[header_row]
    sub_cells = matrix[subheader_row] if subheader_row < len(matrix) else header_cells
    parent_sections = merge_subheader_parent_sections(header_cells, sub_cells)

    fieldmap = SemanticFieldMap(
        section_row=header_row,
        subheader_row=subheader_row,
        data_start_row=data_start_row,
        header_row_index=header_row,
        table_start_row=data_start_row,
        confidence="High",
        source_selected_reason="wide_acceptance_table_header_detected",
    )

    _apply_structural_header_cells(header_cells, fieldmap)

    for idx, cell in enumerate(header_cells):
        nh = normalize_header_text(cell)
        if not nh:
            continue
        if "part description" in nh or nh == "part":
            fieldmap.part_col = idx
        elif "original p/n" in nh or "feiler" in nh or "part number" in nh:
            fieldmap.part_number_col = idx
        elif "failure mode" in nh or "acceptance criteria no" in nh:
            fieldmap.criteria_no_col = idx

    description_cols: list[tuple[int, SectionKind]] = []
    for idx, cell in enumerate(sub_cells):
        parent = parent_sections[idx] if idx < len(parent_sections) else ""
        nh = normalize_header_text(cell)
        if not nh:
            continue
        if nh in ("picture", "foto", "photo"):
            continue
        if "description" in nh:
            if parent == "repair_methods" or (
                idx > 0
                and "repair" in normalize_header_text(header_cells[idx] if idx < len(header_cells) else "")
            ):
                description_cols.append((idx, "repair_methods"))
            else:
                description_cols.append((idx, "acceptance_criteria"))
        elif "repair" in nh:
            fieldmap.repair_method_col = idx

    for idx, cell in enumerate(header_cells):
        nh = normalize_header_text(cell)
        if "repair method" in nh:
            fieldmap.repair_method_col = idx
        if "comment" in nh:
            fieldmap.notes_col = idx

    for idx, parent in description_cols:
        if parent == "acceptance_criteria" and fieldmap.acceptance_criteria_col is None:
            fieldmap.acceptance_criteria_col = idx
        elif parent == "repair_methods" and fieldmap.repair_method_col is None:
            fieldmap.repair_method_col = idx

    if fieldmap.acceptance_criteria_col is None:
        ac_candidates = [i for i, p in description_cols if p == "acceptance_criteria"]
        if ac_candidates:
            fieldmap.acceptance_criteria_col = ac_candidates[0]

    if fieldmap.failure_mode_col is None and fieldmap.criteria_no_col is not None:
        # In many workbooks failure-mode labels share the criteria-number column's neighbor.
        neighbor = fieldmap.criteria_no_col - 1
        if neighbor >= 0:
            fieldmap.failure_mode_col = neighbor

    return fieldmap


def _collect_column_values(matrix: list[list[object]], col: int, start_row: int) -> list[str]:
    values: list[str] = []
    for r in range(start_row, len(matrix)):
        row = matrix[r]
        if not row or is_revision_changelog_row(row):
            continue
        if col >= len(row):
            continue
        text = cell_text(row[col])
        if text:
            values.append(text)
    return values


def _score_column_roles(
    matrix: list[list[object]],
    data_start_row: int,
    max_cols: int,
) -> dict[int, dict[str, float]]:
    scores: dict[int, dict[str, float]] = {
        c: {
            "part": 0.0,
            "part_number": 0.0,
            "criteria_no": 0.0,
            "failure_mode": 0.0,
            "acceptance": 0.0,
            "repair": 0.0,
        }
        for c in range(max_cols)
    }

    for r in range(data_start_row, len(matrix)):
        row = matrix[r]
        if not row or is_revision_changelog_row(row):
            continue
        for c in range(min(max_cols, len(row))):
            text = cell_text(row[c])
            if not text:
                continue
            norm = normalize_header_text(text)
            if not norm:
                continue

            if PART_NUMBER_TOKEN_RE.search(text):
                scores[c]["part_number"] += 3.0
            if CRITERIA_NUMBER_RE.match(norm):
                scores[c]["criteria_no"] += 3.0
            if any(phrase in norm for phrase in ACCEPTANCE_RULE_PHRASES):
                scores[c]["acceptance"] += 5.0
                if len(text) > 40:
                    scores[c]["acceptance"] += 2.0
            if any(phrase in norm for phrase in REPAIR_METHOD_PHRASES):
                scores[c]["repair"] += 3.0
            if any(label in norm for label in FAILURE_MODE_SHORT_LABELS):
                scores[c]["failure_mode"] += 2.0
                if len(text) < 55 and not any(p in norm for p in ACCEPTANCE_RULE_PHRASES):
                    scores[c]["failure_mode"] += 2.0
            if (
                len(text) < 60
                and not any(p in norm for p in ACCEPTANCE_RULE_PHRASES)
                and not CRITERIA_NUMBER_RE.match(norm)
                and not PART_NUMBER_TOKEN_RE.search(text)
                and " " in text
                and scores[c]["failure_mode"] == 0
            ):
                scores[c]["part"] += 1.0
            elif (
                len(text) < 45
                and not any(p in norm for p in ACCEPTANCE_RULE_PHRASES)
                and not CRITERIA_NUMBER_RE.match(norm)
                and not PART_NUMBER_TOKEN_RE.search(text)
            ):
                scores[c]["part"] += 0.5

    return scores


def _column_looks_like_failure_mode_labels(values: list[str]) -> bool:
    if not values:
        return False
    hits = 0
    rule_hits = 0
    for value in values:
        norm = normalize_header_text(value)
        if any(label in norm for label in FAILURE_MODE_SHORT_LABELS):
            hits += 1
        if any(phrase in norm for phrase in ACCEPTANCE_RULE_PHRASES):
            rule_hits += 1
    if rule_hits >= max(2, len(values) * 0.1):
        return False
    return hits >= max(2, len(values) * 0.25)


def _column_looks_like_acceptance_text(values: list[str]) -> bool:
    if not values:
        return False
    rule_hits = sum(
        1
        for value in values
        if any(phrase in normalize_header_text(value) for phrase in ACCEPTANCE_RULE_PHRASES)
    )
    return rule_hits >= max(2, len(values) * 0.12)


def _refine_columns_by_content_scoring(
    matrix: list[list[object]],
    fieldmap: SemanticFieldMap,
) -> None:
    max_cols = max((len(r) for r in matrix), default=0)
    if max_cols <= 0:
        return

    scores = _score_column_roles(matrix, fieldmap.data_start_row, max_cols)
    summary_parts: list[str] = []

    def _best(role: str, exclude: set[int] | None = None) -> int | None:
        exclude = exclude or set()
        ranked = sorted(
            ((col, role_scores[role]) for col, role_scores in scores.items() if col not in exclude),
            key=lambda item: item[1],
            reverse=True,
        )
        if ranked and ranked[0][1] > 0:
            return ranked[0][0]
        return None

    for col, role_scores in sorted(scores.items()):
        top = max(role_scores.items(), key=lambda item: item[1])
        if top[1] > 0:
            summary_parts.append(f"c{col + 1}:{top[0]}={top[1]:.0f}")

    fieldmap.column_score_summary = "; ".join(summary_parts[:12])

    if fieldmap.part_col is None:
        fieldmap.part_col = _best("part")
    if fieldmap.part_number_col is None:
        fieldmap.part_number_col = _best("part_number", exclude={fieldmap.part_col} if fieldmap.part_col is not None else set())
    if fieldmap.criteria_no_col is None:
        fieldmap.criteria_no_col = _best("criteria_no")
    if fieldmap.failure_mode_col is None:
        fieldmap.failure_mode_col = _best("failure_mode")

    acceptance_candidates = sorted(
        ((col, s["acceptance"]) for col, s in scores.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    best_acceptance_col: int | None = None
    for col, accept_score in acceptance_candidates:
        if accept_score <= 0:
            break
        values = _collect_column_values(matrix, col, fieldmap.data_start_row)
        if _column_looks_like_failure_mode_labels(values):
            continue
        if _column_looks_like_acceptance_text(values):
            best_acceptance_col = col
            break

    current_acceptance_ok = False
    if fieldmap.acceptance_criteria_col is not None:
        values = _collect_column_values(matrix, fieldmap.acceptance_criteria_col, fieldmap.data_start_row)
        current_acceptance_ok = _column_looks_like_acceptance_text(values) and not _column_looks_like_failure_mode_labels(
            values
        )

    if best_acceptance_col is not None and not current_acceptance_ok:
        if fieldmap.acceptance_criteria_col != best_acceptance_col:
            fieldmap.parse_notes.append(
                f"Content scoring moved acceptance criteria from column "
                f"{(fieldmap.acceptance_criteria_col or 0) + 1} to column {best_acceptance_col + 1}"
            )
        fieldmap.acceptance_criteria_col = best_acceptance_col
        fieldmap.source_selected_reason = (
            fieldmap.source_selected_reason or "header_detected"
        ) + "+content_scoring"

    if fieldmap.repair_method_col is None:
        fieldmap.repair_method_col = _best(
            "repair",
            exclude={
                x
                for x in (
                    fieldmap.acceptance_criteria_col,
                    fieldmap.part_col,
                    fieldmap.failure_mode_col,
                )
                if x is not None
            },
        )

    # Never use failure-mode label column as acceptance text.
    if fieldmap.acceptance_criteria_col is not None:
        values = _collect_column_values(matrix, fieldmap.acceptance_criteria_col, fieldmap.data_start_row)
        if _column_looks_like_failure_mode_labels(values) and best_acceptance_col is not None:
            fieldmap.acceptance_criteria_col = best_acceptance_col


def _detect_structured_acceptance_workbook(matrix: list[list[object]]) -> SemanticFieldMap | None:
    region = _find_real_acceptance_table_region(matrix)
    if region is None:
        return None

    header_row, subheader_row, data_start_row = region
    fieldmap = _map_columns_from_table_headers(matrix, header_row, subheader_row, data_start_row)
    _refine_columns_by_content_scoring(matrix, fieldmap)

    if fieldmap.acceptance_criteria_col is None:
        return None

    notes = [
        f"Real acceptance table header at row {header_row + 1}",
        f"Table data starts at row {data_start_row + 1}",
        f"Part description -> column {(fieldmap.part_col or 0) + 1}",
        f"Acceptance criteria text -> column {fieldmap.acceptance_criteria_col + 1}",
    ]
    if fieldmap.part_number_col is not None:
        notes.append(f"Part number -> column {fieldmap.part_number_col + 1}")
    if fieldmap.criteria_no_col is not None:
        notes.append(f"Criteria number -> column {fieldmap.criteria_no_col + 1}")
    if fieldmap.failure_mode_col is not None:
        notes.append(f"Failure mode -> column {fieldmap.failure_mode_col + 1}")
    if fieldmap.repair_method_col is not None:
        notes.append(f"Repair method -> column {fieldmap.repair_method_col + 1}")
    if fieldmap.column_score_summary:
        notes.append(f"Column scores: {fieldmap.column_score_summary}")
    fieldmap.parse_notes.extend(notes)
    return fieldmap


def detect_excel_semantic_fields(matrix: list[list[object]]) -> SemanticFieldMap | None:
    """
    Detect semantic fields in an Excel matrix, including multi-row parent headers.
    Resolves duplicate Description columns using parent section headers.
    """
    if not matrix:
        return None

    structured = _detect_structured_acceptance_workbook(matrix)
    if structured is not None:
        return structured

    limit = min(len(matrix), 30)
    section_row = -1
    for r in range(limit):
        row = matrix[r]
        if not row:
            continue
        if any(is_section_label(cell_text(c)) for c in row):
            section_row = r
            break

    if section_row >= 0:
        subheader_row = section_row + 1 if section_row + 1 < len(matrix) else section_row
        if subheader_row != section_row and not _row_has_semantic_subheaders(matrix[subheader_row]):
            subheader_row = section_row

        subheader_cells = matrix[subheader_row]
        parent_sections = merge_subheader_parent_sections(matrix[section_row], subheader_cells)

        fieldmap = SemanticFieldMap(
            section_row=section_row,
            subheader_row=subheader_row,
            data_start_row=subheader_row + 1,
            confidence="High",
        )

        _apply_structural_header_cells(matrix[section_row], fieldmap)

        description_cols: list[tuple[int, SectionKind]] = []
        for idx, cell in enumerate(subheader_cells):
            parent = parent_sections[idx] if idx < len(parent_sections) else ""
            h = cell_text(cell)
            nh = normalize_header_text(h)
            kind = classify_header_field(h, parent)

            if "description" in nh or nh in ("desc", "criteria"):
                if parent == "acceptance_criteria":
                    description_cols.append((idx, "acceptance_criteria"))
                    continue
                if parent == "repair_methods":
                    description_cols.append((idx, "repair_methods"))
                    continue
                description_cols.append((idx, parent or "other"))

            if kind == "part_description" and fieldmap.part_col is None:
                if parent not in ("repair_methods", "acceptance_criteria") and nh in (
                    "part",
                    "component",
                    "item",
                ):
                    fieldmap.part_col = idx
            elif kind == "part_number" and fieldmap.part_number_col is None:
                fieldmap.part_number_col = idx
            elif kind == "bom_number" and fieldmap.bom_number_col is None:
                fieldmap.bom_number_col = idx
            elif kind == "acceptance_criteria":
                if fieldmap.acceptance_criteria_col is None:
                    fieldmap.acceptance_criteria_col = idx
            elif kind == "repair_method":
                if fieldmap.repair_method_col is None:
                    fieldmap.repair_method_col = idx
            elif kind == "ok_image":
                fieldmap.ok_image_col = idx
            elif kind == "nok_image":
                fieldmap.nok_image_col = idx
            elif kind == "repair_image":
                fieldmap.repair_image_col = idx
            elif kind == "notes":
                fieldmap.notes_col = idx
        if description_cols:
            fieldmap.duplicate_description_resolved = len(description_cols) > 1
            for idx, parent in description_cols:
                if parent == "acceptance_criteria":
                    fieldmap.acceptance_criteria_col = idx
                elif parent == "repair_methods":
                    fieldmap.repair_method_col = idx

            if fieldmap.acceptance_criteria_col is None:
                ac_candidates = [i for i, p in description_cols if p != "repair_methods"]
                if ac_candidates:
                    fieldmap.acceptance_criteria_col = ac_candidates[0]
            if fieldmap.repair_method_col is None:
                repair_candidates = [i for i, p in description_cols if p == "repair_methods"]
                if repair_candidates:
                    fieldmap.repair_method_col = repair_candidates[0]

        if fieldmap.repair_method_col is not None and description_cols:
            repair_desc = [i for i, p in description_cols if p == "repair_methods"]
            if repair_desc:
                fieldmap.repair_method_col = repair_desc[0]

        if fieldmap.acceptance_criteria_col is None and fieldmap.repair_method_col is not None:
            fieldmap.criteria_text_fallback_col = fieldmap.repair_method_col
            fieldmap.parse_notes.append(
                "No acceptance-criteria description column; criteria text may fall back to "
                f"repair/description column {fieldmap.repair_method_col + 1}"
            )
        elif (
            fieldmap.acceptance_criteria_col is not None
            and fieldmap.repair_method_col is not None
            and fieldmap.acceptance_criteria_col == fieldmap.repair_method_col
        ):
            fieldmap.acceptance_criteria_col = None
            fieldmap.criteria_text_fallback_col = fieldmap.repair_method_col

        if fieldmap.part_col is None and fieldmap.bom_number_col is None:
            _apply_structural_header_cells(subheader_cells, fieldmap, parent_sections=parent_sections)

        if fieldmap.acceptance_criteria_col is not None or fieldmap.criteria_text_fallback_col is not None:
            criteria_col = fieldmap.acceptance_criteria_col or fieldmap.criteria_text_fallback_col
            notes = [
                f"Section headers at row {section_row + 1}",
                f"Acceptance criteria -> column {criteria_col + 1}",
            ]
            if fieldmap.part_col is not None:
                notes.append(f"Part description -> column {fieldmap.part_col + 1}")
            if fieldmap.bom_number_col is not None:
                notes.append(f"BOM number -> column {fieldmap.bom_number_col + 1}")
            if fieldmap.repair_method_col is not None:
                notes.append(f"Repair method -> column {fieldmap.repair_method_col + 1}")
            if fieldmap.criteria_text_fallback_col is not None:
                notes.append(
                    f"Criteria text fallback -> column {fieldmap.criteria_text_fallback_col + 1}"
                )
            if fieldmap.duplicate_description_resolved:
                notes.append(
                    "Duplicate Description fields detected; parent headers used to separate "
                    "acceptance and repair text"
                )
            fieldmap.parse_notes.extend(notes)
            return fieldmap

    # Single-row header fallback
    header_row = -1
    hints = ["part", "component", "criterion", "acceptance", "defect", "repair", "description"]
    for r in range(limit):
        row = matrix[r]
        if not row:
            continue
        headers = [normalize_header_text(c) for c in row]
        match_count = sum(1 for h in headers if h and any(hint in h for hint in hints))
        has_part = any(h in ("part", "component", "item") for h in headers if h)
        has_content = any(
            any(k in h for k in ("description", "criterion", "acceptance", "defect", "repair"))
            for h in headers
            if h
        )
        if match_count >= 2 or (has_part and has_content):
            header_row = r
            break

    if header_row < 0:
        return None

    headers = [cell_text(c) for c in matrix[header_row]]
    fieldmap = SemanticFieldMap(
        section_row=header_row,
        subheader_row=header_row,
        data_start_row=header_row + 1,
        confidence="Medium",
    )

    description_cols: list[int] = []
    repair_boundary = len(headers)

    _apply_structural_header_cells(headers, fieldmap)

    for idx, h in enumerate(headers):
        kind = classify_header_field(h)
        nh = normalize_header_text(h)
        if kind == "part_description" or nh in ("part", "component", "item"):
            if fieldmap.part_col is None:
                fieldmap.part_col = idx
        elif kind == "part_number" and fieldmap.part_number_col is None:
            fieldmap.part_number_col = idx
        elif kind == "bom_number" and fieldmap.bom_number_col is None:
            fieldmap.bom_number_col = idx
        elif kind == "acceptance_criteria" and "repair" not in nh:
            fieldmap.acceptance_criteria_col = idx
        elif kind == "repair_method":
            fieldmap.repair_method_col = idx
            repair_boundary = min(repair_boundary, idx)
        elif kind == "ok_image":
            fieldmap.ok_image_col = idx
        elif kind == "nok_image":
            fieldmap.nok_image_col = idx
        elif kind == "repair_image":
            fieldmap.repair_image_col = idx
        elif kind == "notes":
            fieldmap.notes_col = idx
        elif "description" in nh:
            description_cols.append(idx)

    if fieldmap.acceptance_criteria_col is None and description_cols:
        before_repair = [i for i in description_cols if i < repair_boundary]
        after_repair = [i for i in description_cols if i >= repair_boundary]
        fieldmap.duplicate_description_resolved = len(description_cols) > 1
        if before_repair:
            fieldmap.acceptance_criteria_col = before_repair[0]
        elif description_cols:
            fieldmap.acceptance_criteria_col = description_cols[0]
        if after_repair and fieldmap.repair_method_col is None:
            fieldmap.repair_method_col = after_repair[0]

    if fieldmap.acceptance_criteria_col is None and fieldmap.repair_method_col is not None:
        fieldmap.criteria_text_fallback_col = fieldmap.repair_method_col

    if fieldmap.acceptance_criteria_col is not None or fieldmap.criteria_text_fallback_col is not None:
        fieldmap.parse_notes.append(
            f"Single-row header at row {header_row + 1}; "
            f"acceptance criteria -> column "
            f"{(fieldmap.acceptance_criteria_col or fieldmap.criteria_text_fallback_col or 0) + 1}"
        )
        if fieldmap.duplicate_description_resolved:
            fieldmap.parse_notes.append(
                "Duplicate Description fields detected; position relative to repair headers "
                "used to separate acceptance and repair text"
            )
        return fieldmap

    return None


def detect_csv_semantic_fields(columns: list[str]) -> SemanticFieldMap:
    """Detect semantic fields from CSV column headers."""
    fieldmap = SemanticFieldMap(
        section_row=0,
        subheader_row=0,
        data_start_row=1,
        confidence="Medium",
    )

    description_cols: list[tuple[int, SectionKind]] = []
    for idx, col in enumerate(columns):
        h = cell_text(col)
        nh = normalize_header_text(h)

        if nh in ("part", "component", "item", "part name"):
            fieldmap.part_col = idx
            continue
        if any(m in nh for m in ACCEPTANCE_SECTION_MARKERS) or (
            "acceptance" in nh and "criteria" in nh
        ):
            fieldmap.acceptance_criteria_col = idx
            continue
        if any(m in nh for m in REPAIR_SECTION_MARKERS) or (
            "repair" in nh and ("method" in nh or "description" in nh)
        ):
            fieldmap.repair_method_col = idx
            continue

        kind = classify_header_field(h)
        if kind == "part_number":
            fieldmap.part_number_col = idx
        elif kind == "bom_number":
            fieldmap.bom_number_col = idx
        elif kind == "notes":
            fieldmap.notes_col = idx
        elif "description" in nh:
            parent: SectionKind = "repair_methods" if "repair" in nh else "acceptance_criteria"
            description_cols.append((idx, parent))
        elif kind == "part_description" and fieldmap.part_col is None:
            fieldmap.part_col = idx

    for idx, parent in description_cols:
        if parent == "acceptance_criteria" and fieldmap.acceptance_criteria_col is None:
            fieldmap.acceptance_criteria_col = idx
        elif parent == "repair_methods" and fieldmap.repair_method_col is None:
            fieldmap.repair_method_col = idx

    if len(description_cols) > 1:
        fieldmap.duplicate_description_resolved = True
        fieldmap.parse_notes.append(
            "Duplicate Description fields detected; column names used to separate acceptance and repair"
        )

    return fieldmap


def semantic_field_audit_from_map(
    source_file: str,
    source_sheet_or_page: str,
    fieldmap: SemanticFieldMap,
) -> SemanticFieldAudit:
    notes = "; ".join(fieldmap.parse_notes) if fieldmap.parse_notes else ""

    def _col_label(col: int | None) -> str:
        return f"column {col + 1}" if col is not None else ""

    return SemanticFieldAudit(
        source_file=source_file,
        source_sheet_or_page=source_sheet_or_page,
        detected_part_field=fieldmap.detected_part_field,
        detected_acceptance_field=fieldmap.detected_acceptance_field,
        detected_repair_field=fieldmap.detected_repair_field,
        confidence=fieldmap.confidence,
        notes=notes,
        selected_part_col=_col_label(fieldmap.part_col),
        selected_part_number_col=_col_label(fieldmap.part_number_col),
        selected_criteria_no_col=_col_label(fieldmap.criteria_no_col),
        selected_failure_mode_col=_col_label(fieldmap.failure_mode_col),
        selected_acceptance_criteria_col=_col_label(fieldmap.acceptance_criteria_col),
        selected_repair_method_col=_col_label(fieldmap.repair_method_col),
        selected_header_row_index=str(fieldmap.header_row_index + 1)
        if fieldmap.header_row_index >= 0
        else "",
        table_start_row=str(fieldmap.table_start_row + 1) if fieldmap.table_start_row >= 0 else "",
        column_score_summary=fieldmap.column_score_summary,
        source_selected_reason=fieldmap.source_selected_reason,
    )
