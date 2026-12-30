"""
Acceptance-criteria row classification: part headings vs defect conditions.
Rule-based only — no AI interpretation.

Also resolves multi-row Excel headers so Acceptance Criteria -> Description is
separate from Repair methods -> Description.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

RowClassification = Literal[
    "Part heading / section label",
    "Acceptance condition",
    "Reject condition",
    "Inspection note",
    "Unknown / needs review",
]

CLASSIFICATION_PART_HEADING: RowClassification = "Part heading / section label"
CLASSIFICATION_ACCEPTANCE: RowClassification = "Acceptance condition"
CLASSIFICATION_REJECT: RowClassification = "Reject condition"
CLASSIFICATION_INSPECTION: RowClassification = "Inspection note"
CLASSIFICATION_UNKNOWN: RowClassification = "Unknown / needs review"

MISSING_ACCEPTANCE_CRITERIA_REASON = "Missing Acceptance Criteria Description"

TRIVIAL_LABELS = {
    "ok",
    "nok",
    "description",
    "accept",
    "reject",
    "pass",
    "fail",
    "na",
    "n/a",
    "-",
    "—",
    "yes",
    "no",
    "y",
    "n",
}

DEFECT_CONDITION_KEYWORDS = [
    "not allowed",
    "not acceptable",
    "shall not",
    "must not",
    "scrap",
    "replace",
    "replacement",
    "crack",
    "cracked",
    "fracture",
    "wear",
    "worn",
    "broken",
    "dimension",
    "diameter",
    "tolerance",
    "clearance",
    "oversize",
    "undersize",
    "corrosion",
    "rust",
    "defect",
    "damage",
    "damaged",
    "missing",
    "pitting",
    "erosion",
    "deformation",
    "bent",
    "distorted",
    "seized",
    "contamination",
    "deposit",
    "scoring",
    "scored",
    "abrasion",
    "limit",
    "maximum",
    "minimum",
    "allowed",
    "acceptable",
    "criteria",
    "criterion",
    "condition",
    "inspect",
    "measure",
    "mm",
    "max ",
    "min ",
]

REJECT_KEYWORDS = [
    "not allowed",
    "not acceptable",
    "shall not",
    "must not",
    "scrap",
    "reject",
    "nok",
    "fail",
    "discard",
    "replace only",
    "not reusable",
    "not permitted",
]


@dataclass
class ClassifiedAcceptanceRow:
    row_classification: RowClassification
    part_context: str
    part_name: str
    condition_text: str
    eligible_for_defect_state: bool
    skip_reason: str | None = None
    classification_confidence: str = "Medium"
    classification_reason: str = ""


def _normalize_key(text: str) -> str:
    t = re.sub(r"\s+", " ", text.strip().lower())
    t = re.sub(r"[^\w\s]", "", t)
    return t.strip()


def _normalize_compare(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.strip().lower())


def is_trivial_label(text: str) -> bool:
    if not text or not text.strip():
        return True
    return _normalize_key(text) in TRIVIAL_LABELS


def has_defect_condition_keyword(text: str) -> bool:
    lower = _normalize_key(text)
    if not lower:
        return False
    return any(kw in lower for kw in DEFECT_CONDITION_KEYWORDS)


def has_reject_signal(text: str, accept_reject_wording: str) -> bool:
    combined = f"{text} {accept_reject_wording}".lower()
    return any(kw in combined for kw in REJECT_KEYWORDS)


def has_measurable_or_reject_wording(accept_reject_wording: str) -> bool:
    if not accept_reject_wording or not accept_reject_wording.strip():
        return False
    lower = accept_reject_wording.lower()
    return any(tok in lower for tok in ("nok", "reject", "fail", "scrap", "not ok", "no"))


def text_matches_part_name(text: str, *part_names: str) -> bool:
    text_key = _normalize_compare(text)
    if not text_key:
        return False
    for name in part_names:
        if not name or not name.strip():
            continue
        if text_key == _normalize_compare(name):
            return True
    return False


def looks_like_part_name_only(
    text: str,
    part_context: str,
    part_direct: str,
    *,
    has_separate_acceptance_text: bool = False,
) -> bool:
    """True when text appears to be a section/part label, not a defect condition."""
    if has_separate_acceptance_text:
        return False
    if not text or not text.strip():
        return True
    if is_trivial_label(text):
        return True
    if text_matches_part_name(text, part_context, part_direct):
        return True
    if not has_defect_condition_keyword(text):
        words = text.strip().split()
        if len(words) <= 5 and text.upper() == text and not has_measurable_or_reject_wording(""):
            return True
        if len(words) <= 4 and not has_defect_condition_keyword(text):
            return True
    return False


def _is_repair_instruction_only(text: str) -> bool:
    lower = _normalize_key(text)
    repair_markers = (
        "repair method",
        "cleaning method",
        "rework",
        "restoration",
        "treatment",
        "polish",
        "grind",
        "replace with new",
    )
    if not lower:
        return False
    if any(m in lower for m in repair_markers) and not has_defect_condition_keyword(text):
        return True
    return False


def classify_acceptance_row(
    part_direct: str,
    raw_criterion: str,
    accept_reject_wording: str,
    inspection_method: str,
    current_part_context: str,
    *,
    controlled_part: str = "",
    repair_method_text: str = "",
) -> ClassifiedAcceptanceRow:
    """
    Classify one acceptance sheet row and resolve inherited part context.

    When controlled_part is set from the BOM dictionary, rows with acceptance criteria
    text are not skipped merely because the part description looks like a heading.
    """
    part_direct = part_direct.strip()
    raw_criterion = raw_criterion.strip()
    accept_reject = accept_reject_wording.strip()
    inspection = inspection_method.strip()
    context = current_part_context.strip()
    controlled = controlled_part.strip()
    repair = repair_method_text.strip()

    if repair and not raw_criterion:
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_UNKNOWN,
            part_context=context or controlled,
            part_name=controlled or part_direct or context,
            condition_text="",
            eligible_for_defect_state=False,
            skip_reason="Repair method text only; no acceptance criteria",
            classification_confidence="High",
            classification_reason="Repair method text only",
        )

    if _is_repair_instruction_only(raw_criterion) and not has_defect_condition_keyword(raw_criterion):
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_UNKNOWN,
            part_context=context or controlled,
            part_name=controlled or part_direct or context,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="Repair instruction only, not an acceptance criterion",
            classification_confidence="High",
            classification_reason="Repair instruction only",
        )

    if controlled and raw_criterion and has_defect_condition_keyword(raw_criterion):
        classification: RowClassification = (
            CLASSIFICATION_REJECT
            if has_reject_signal(raw_criterion, accept_reject)
            else CLASSIFICATION_ACCEPTANCE
        )
        return ClassifiedAcceptanceRow(
            row_classification=classification,
            part_context=controlled,
            part_name=controlled,
            condition_text=raw_criterion,
            eligible_for_defect_state=True,
            skip_reason=None,
            classification_confidence="High",
            classification_reason="Controlled BOM part with valid acceptance criteria text",
        )

    if not raw_criterion and part_direct:
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_PART_HEADING,
            part_context=part_direct,
            part_name=part_direct,
            condition_text="",
            eligible_for_defect_state=False,
            skip_reason="Row appears to be a part heading or non-defect label, not a defect state",
            classification_confidence="High",
            classification_reason="Part heading row with no acceptance criteria text",
        )

    if not raw_criterion and not part_direct:
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_UNKNOWN,
            part_context=context,
            part_name=context,
            condition_text="",
            eligible_for_defect_state=False,
            skip_reason="Blank row with no part or condition text",
            classification_confidence="Low",
            classification_reason="Empty row",
        )

    if part_direct and text_matches_part_name(raw_criterion, part_direct) and not has_defect_condition_keyword(
        raw_criterion
    ):
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_PART_HEADING,
            part_context=part_direct,
            part_name=part_direct,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="Row appears to be a part heading or non-defect label, not a defect state",
            classification_confidence="High",
            classification_reason="Criterion text matches part name only",
        )

    if (
        context
        and text_matches_part_name(raw_criterion, context)
        and not part_direct
        and not has_defect_condition_keyword(raw_criterion)
    ):
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_PART_HEADING,
            part_context=context,
            part_name=context,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="Row appears to be a part heading or non-defect label, not a defect state",
            classification_confidence="High",
            classification_reason="Criterion text matches inherited part context only",
        )

    if is_trivial_label(raw_criterion):
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_UNKNOWN,
            part_context=context if not part_direct else part_direct,
            part_name=part_direct or context,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason=f"Trivial label '{raw_criterion}' is not a defect condition",
            classification_confidence="High",
            classification_reason="Table header or trivial label",
        )

    if looks_like_part_name_only(raw_criterion, context, part_direct):
        new_context = part_direct or raw_criterion
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_PART_HEADING,
            part_context=new_context,
            part_name=new_context,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="Row appears to be a part heading or non-defect label, not a defect state",
            classification_confidence="Medium",
            classification_reason="Part heading pattern without separate acceptance text",
        )

    effective_part = controlled or part_direct or context

    if inspection and not has_defect_condition_keyword(raw_criterion) and not has_measurable_or_reject_wording(
        accept_reject
    ):
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_INSPECTION,
            part_context=context if not part_direct else part_direct,
            part_name=effective_part,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="Row appears to be an inspection note without a defect condition",
            classification_confidence="Medium",
            classification_reason="Inspection note without defect condition",
        )

    if not has_defect_condition_keyword(raw_criterion) and not has_measurable_or_reject_wording(accept_reject):
        return ClassifiedAcceptanceRow(
            row_classification=CLASSIFICATION_UNKNOWN,
            part_context=context if not part_direct else part_direct,
            part_name=effective_part,
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="No defect/rejection/condition keyword found",
            classification_confidence="Low",
            classification_reason="No acceptance/rejection signal in text",
        )

    if has_reject_signal(raw_criterion, accept_reject):
        classification = CLASSIFICATION_REJECT
    else:
        classification = CLASSIFICATION_ACCEPTANCE

    if not effective_part:
        return ClassifiedAcceptanceRow(
            row_classification=classification,
            part_context=context,
            part_name="",
            condition_text=raw_criterion,
            eligible_for_defect_state=False,
            skip_reason="Condition row has no inherited part context",
            classification_confidence="Medium",
            classification_reason="Acceptance text present but part not assigned",
        )

    return ClassifiedAcceptanceRow(
        row_classification=classification,
        part_context=context if not part_direct else part_direct,
        part_name=effective_part,
        condition_text=raw_criterion,
        eligible_for_defect_state=True,
        skip_reason=None,
        classification_confidence="High",
        classification_reason="Valid acceptance criterion with part context",
    )


def update_part_context(
    current_context: str,
    classified: ClassifiedAcceptanceRow,
    part_direct: str,
) -> str:
    """Advance part heading context when a section label row is detected."""
    from src.part_validation import sanitize_part_candidate

    cleaned_direct = sanitize_part_candidate(part_direct)
    if cleaned_direct:
        return cleaned_direct
    if classified.row_classification == CLASSIFICATION_PART_HEADING:
        if classified.condition_text and looks_like_part_name_only(
            classified.condition_text, current_context, part_direct
        ):
            return classified.condition_text.strip()
        if classified.part_name:
            return classified.part_name.strip()
    return current_context


def _header_text(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _is_section_label(text: str) -> bool:
    if not text:
        return False
    if "acceptance" in text and "criteria" in text:
        return True
    if "repair" in text and "method" in text:
        return True
    return False


def _section_kind(text: str) -> str:
    if "acceptance" in text and "criteria" in text:
        return "acceptance_criteria"
    if "repair" in text and "method" in text:
        return "repair_methods"
    return ""


def _is_subheader_label(text: str) -> bool:
    if not text:
        return False
    if text in ("part", "component", "item") or text.startswith("part "):
        return True
    if "description" in text or text in ("desc", "criteria"):
        return True
    if "picture" in text or "image" in text or "photo" in text:
        return True
    if text in ("ok", "nok", "not ok", "pass", "fail"):
        return True
    return False


def _classify_subheader(text: str) -> str:
    if not text:
        return ""
    if text in ("part", "component", "item") or text.startswith("part "):
        return "part"
    if "description" in text or text in ("desc",):
        return "description"
    if ("ok" in text and ("picture" in text or "image" in text or "photo" in text)) or text == "ok":
        return "ok_image"
    if (
        ("nok" in text and ("picture" in text or "image" in text or "photo" in text))
        or text in ("nok", "not ok")
    ):
        return "nok_image"
    if "repair" in text and ("picture" in text or "image" in text or "photo" in text):
        return "repair_image"
    return ""


def _forward_fill_sections(row: list[object]) -> list[str]:
    sections: list[str] = []
    current = ""
    for cell in row:
        text = _header_text(cell)
        if text and _is_section_label(text):
            current = _section_kind(text)
        sections.append(current)
    return sections


def _row_has_subheaders(row: list[object]) -> bool:
    return any(_classify_subheader(_header_text(cell)) for cell in row)


@dataclass
class AcceptanceSheetColumnMap:
    """Resolved columns for a two-tier acceptance criteria sheet."""

    section_row: int
    subheader_row: int
    data_start_row: int
    part_col: int | None = None
    acceptance_criteria_desc_col: int | None = None
    repair_method_desc_col: int | None = None
    ok_image_col: int | None = None
    nok_image_col: int | None = None
    repair_image_col: int | None = None
    parse_notes: list[str] = field(default_factory=list)


def detect_acceptance_sheet_columns(matrix: list[list[object]]) -> AcceptanceSheetColumnMap | None:
    """
    Detect Acceptance Criteria vs Repair methods columns via semantic field mapper.
    """
    from src.semantic_field_mapper import detect_excel_semantic_fields

    fieldmap = detect_excel_semantic_fields(matrix)
    if fieldmap is None or fieldmap.acceptance_criteria_col is None:
        return None

    part_col = fieldmap.part_col if fieldmap.part_col is not None else fieldmap.part_number_col
    return AcceptanceSheetColumnMap(
        section_row=fieldmap.section_row,
        subheader_row=fieldmap.subheader_row,
        data_start_row=fieldmap.data_start_row,
        part_col=part_col,
        acceptance_criteria_desc_col=fieldmap.acceptance_criteria_col,
        repair_method_desc_col=fieldmap.repair_method_col,
        ok_image_col=fieldmap.ok_image_col,
        nok_image_col=fieldmap.nok_image_col,
        repair_image_col=fieldmap.repair_image_col,
        parse_notes=list(fieldmap.parse_notes),
    )


def image_cell_present(value: object) -> bool:
    text = _cell_text(value)
    if not text:
        return False
    return not is_trivial_label(text)


def get_acceptance_criteria_text(row: Any) -> str:
    for name in (
        "acceptance_criteria_text",
        "raw_defect_criterion_text",
        "raw_defect_text",
        "extracted_text",
    ):
        val = ""
        if isinstance(row, dict):
            val = str(row.get(name, "")).strip()
        elif hasattr(row, name):
            val = str(getattr(row, name, "")).strip()
        if val and val.lower() != "nan":
            return val if not is_trivial_label(val) else ""
    return ""


def get_repair_method_text(row: Any) -> str:
    if isinstance(row, dict):
        val = str(row.get("repair_method_text", "")).strip()
    elif hasattr(row, "repair_method_text"):
        val = str(getattr(row, "repair_method_text", "")).strip()
    else:
        val = ""
    if val and val.lower() != "nan" and not is_trivial_label(val):
        return val
    return ""


def build_llm_source_text(acceptance_criteria_text: str) -> str:
    """LLM source_text is the Acceptance Criteria Description only."""
    text = acceptance_criteria_text.strip()
    if not text or is_trivial_label(text):
        return ""
    return text


def build_llm_source_text_from_row(row: Any) -> str:
    return build_llm_source_text(get_acceptance_criteria_text(row))


def has_acceptance_criteria_for_llm(row: Any) -> bool:
    return bool(build_llm_source_text_from_row(row))
