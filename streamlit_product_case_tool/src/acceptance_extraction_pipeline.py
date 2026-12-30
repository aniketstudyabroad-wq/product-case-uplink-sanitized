"""
Post-extraction pipeline: part assignment, classification, row status, audit tables, warnings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.acceptance_classifier import (
    CLASSIFICATION_ACCEPTANCE,
    CLASSIFICATION_PART_HEADING,
    CLASSIFICATION_REJECT,
    classify_acceptance_row,
    has_defect_condition_keyword,
)
from src.bom_part_dictionary import (
    UNASSIGNED_REVIEW_REQUIRED,
    assign_part_from_row,
    build_bom_part_dictionary,
    is_valid_controlled_part_name,
    validate_assigned_parts,
    validate_bom_dictionary,
)
from src.part_assignment_helpers import (
    CONTEXT_DRIFT_EXCLUSION,
    classify_unassigned_reason,
    detect_context_drift,
)
from src.context_consistency import check_context_consistency
from src.defect_mapper import (
    is_acceptable_boundary_only,
    is_inspection_only_text,
    is_measurable_criterion,
)
from src.extraction_contract import RowGateStatus, UNIFIED_ROW_SCHEMA
from src.part_validation import (
    is_defect_category_label,
    is_forbidden_part_candidate,
    is_repair_only_text,
    sanitize_part_candidate,
)
from src.semantic_field_mapper import SemanticFieldAudit

DIRECT_ASSIGNMENT_METHODS = frozenset(
    {
        "part_number",
        "bom_number",
        "original_name",
        "english_name",
        "fuzzy_original",
        "fuzzy_english",
        "manual",
    }
)

ACCEPTANCE_CRITERIA_ROW_COLUMNS = list(UNIFIED_ROW_SCHEMA) + ["row_status"]


@dataclass
class _InheritanceContext:
    part: str = ""
    source_row: int = 0
    source_key: str = ""


@dataclass
class ExtractionPipelineResult:
    bom_dictionary: Any
    parse_warnings: list[str] = field(default_factory=list)
    semantic_field_audits: list[SemanticFieldAudit] = field(default_factory=list)
    skipped_rows: list[dict[str, str]] = field(default_factory=list)
    assigned_rows: int = 0
    unassigned_rows: int = 0
    inherited_context_rows: int = 0
    forbidden_candidates_blocked: int = 0


def _get(row: Any, name: str, default: str = "") -> str:
    if isinstance(row, dict):
        return str(row.get(name, default)).strip()
    return str(getattr(row, name, default)).strip()


def _set(row: Any, name: str, value: Any) -> None:
    if isinstance(row, dict):
        row[name] = value
    else:
        setattr(row, name, value)


def _context_key(row: Any) -> str:
    return f"{_get(row, 'source_file')}\0{_get(row, 'source_page') or _get(row, 'source_sheet')}"


def _normalize_row_status(status: str) -> RowGateStatus:
    if status == "ready_for_llm":
        return "ready_for_mapping"
    if status in (
        "ready_for_mapping",
        "needs_part_review",
        "needs_acceptance_text_review",
        "acceptable_boundary",
        "repair_method_only",
        "inspection_method_only",
        "non_defect_label",
        "metadata",
        "unsupported_layout",
        "extraction_failed",
        "ready_for_part_assignment",
    ):
        return status  # type: ignore[return-value]
    return "needs_acceptance_text_review"


def compute_row_status(row: Any, *, ignore_needs_review: bool = False) -> RowGateStatus:
    acceptance = _get(row, "acceptance_criteria_text") or _get(row, "raw_defect_criterion_text")
    repair = _get(row, "repair_method_text")
    inspection = _get(row, "inspection_method_text")
    part = _get(row, "part_name") or _get(row, "part")
    classification = _get(row, "row_classification")
    extraction_note = _get(row, "extraction_note").lower()
    method = _get(row, "part_assignment_method")
    raw_candidate = _get(row, "raw_part_candidate")

    if "unsupported" in extraction_note or "not supported" in extraction_note:
        return "unsupported_layout"
    if "failed" in extraction_note or "could not parse" in extraction_note:
        return "extraction_failed"

    if raw_candidate and is_forbidden_part_candidate(raw_candidate):
        return "metadata"
    if acceptance and is_defect_category_label(acceptance):
        return "non_defect_label"

    if inspection and is_inspection_only_text(inspection) and not acceptance:
        return "inspection_method_only"
    if acceptance and is_inspection_only_text(acceptance):
        return "inspection_method_only"

    if not acceptance and repair and is_repair_only_text(repair):
        return "repair_method_only"
    if acceptance and is_repair_only_text(acceptance) and not has_defect_condition_keyword(acceptance):
        return "repair_method_only"

    if acceptance and is_acceptable_boundary_only(acceptance):
        return "acceptable_boundary"

    if not acceptance:
        if classification == CLASSIFICATION_PART_HEADING:
            return "non_defect_label"
        if repair:
            return "repair_method_only"
        return "needs_acceptance_text_review"

    if method == "unassigned" or not part or part == UNASSIGNED_REVIEW_REQUIRED:
        return "needs_part_review"

    if classification == CLASSIFICATION_PART_HEADING:
        return "non_defect_label"

    if not ignore_needs_review and _get(row, "needs_review") == "Yes":
        return "needs_acceptance_text_review"

    if classification in (CLASSIFICATION_ACCEPTANCE, CLASSIFICATION_REJECT):
        if getattr(row, "eligible_for_defect_state", False):
            if _get(row, "part_assignment_confidence") == "Low":
                return "needs_acceptance_text_review"
            if _get(row, "ambiguous_match_candidates"):
                return "needs_part_review"
            return "ready_for_mapping"
        return "needs_acceptance_text_review"

    if has_defect_condition_keyword(acceptance):
        return "needs_part_review"

    return "needs_acceptance_text_review"


def classify_row_after_assignment(row: Any, dictionary: Any | None = None) -> None:
    """Re-classify row using controlled part context."""
    part_direct = _get(row, "raw_part_candidate")
    acceptance = _get(row, "acceptance_criteria_text") or _get(row, "raw_defect_criterion_text")
    repair = _get(row, "repair_method_text")
    context = _get(row, "part_context")
    controlled_part = _get(row, "part_name") or _get(row, "part")
    has_controlled = bool(controlled_part) and controlled_part != UNASSIGNED_REVIEW_REQUIRED
    method = _get(row, "part_assignment_method")
    conf = _get(row, "part_assignment_confidence")

    classified = classify_acceptance_row(
        part_direct,
        acceptance,
        "",
        _get(row, "inspection_method_text"),
        context,
        controlled_part=controlled_part if has_controlled else "",
        repair_method_text=repair,
    )

    eligible = classified.eligible_for_defect_state
    if has_controlled and acceptance and has_defect_condition_keyword(acceptance):
        if is_inspection_only_text(acceptance):
            eligible = False
        elif is_measurable_criterion(acceptance):
            from src.acceptance_classifier import ClassifiedAcceptanceRow

            eligible = True
            classified = ClassifiedAcceptanceRow(
                row_classification=CLASSIFICATION_ACCEPTANCE,
                part_context=controlled_part,
                part_name=controlled_part,
                condition_text=acceptance,
                eligible_for_defect_state=True,
                skip_reason=None,
                classification_confidence="High",
                classification_reason="Measurable acceptance criterion with dimensional boundary",
            )
        elif is_acceptable_boundary_only(acceptance):
            eligible = False
            classified.classification_reason = "Acceptable/allowed wording without clear rejection boundary"
        else:
            from src.defect_mapper import is_acceptance_boundary_ambiguous

            eligible = not is_acceptance_boundary_ambiguous(acceptance)
            from src.acceptance_classifier import ClassifiedAcceptanceRow

            classified = ClassifiedAcceptanceRow(
                row_classification=CLASSIFICATION_ACCEPTANCE
                if classified.row_classification == CLASSIFICATION_PART_HEADING
                else classified.row_classification,
                part_context=controlled_part,
                part_name=controlled_part,
                condition_text=acceptance,
                eligible_for_defect_state=eligible,
                skip_reason=None if eligible else "Acceptance text lacks clear rejection boundary",
                classification_confidence="High" if eligible else "Medium",
                classification_reason="Controlled BOM part with acceptance criteria text"
                if eligible
                else "Ambiguous acceptable/allowed wording",
            )

    _set(row, "row_classification", classified.row_classification)
    _set(row, "part_context", classified.part_context)
    _set(row, "eligible_for_defect_state", eligible)
    _set(row, "classification_confidence", classified.classification_confidence)
    classification_reason = classified.classification_reason or classified.skip_reason or ""

    if dictionary is not None:
        drift = detect_context_drift(row, dictionary)
    else:
        drift = None
        _set(row, "context_drift_flag", "No")
        _set(row, "context_drift_candidate_part", "")
    if drift and drift.flag:
        _set(row, "context_drift_flag", "Yes")
        _set(row, "context_drift_candidate_part", drift.candidate_part)
        classification_reason = (
            f"{CONTEXT_DRIFT_EXCLUSION}: text suggests '{drift.candidate_part}' "
            f"but assigned '{controlled_part}'"
        )
        eligible = False
    else:
        _set(row, "context_drift_flag", "No")
        _set(row, "context_drift_candidate_part", "")

    consistency = check_context_consistency(acceptance, controlled_part)
    _set(row, "context_consistency_status", consistency.status)
    _set(row, "explicit_subject_detected", consistency.explicit_subject_detected)
    _set(row, "context_consistency_reason", consistency.reason)
    if consistency.blocking:
        classification_reason = consistency.reason
        eligible = False
        _set(row, "context_drift_flag", "Yes")
        if not _get(row, "context_drift_candidate_part"):
            _set(row, "context_drift_candidate_part", consistency.explicit_subject_detected)

    _set(row, "eligible_for_defect_state", eligible)
    _set(row, "classification_reason", classification_reason)

    provisional = compute_row_status(row, ignore_needs_review=True)
    needs_review = "Yes"
    if (
        provisional == "ready_for_mapping"
        and eligible
        and has_controlled
        and method not in ("unassigned", "")
        and conf in ("High", "Medium")
        and not _get(row, "ambiguous_match_candidates")
        and _get(row, "context_drift_flag") != "Yes"
        and _get(row, "context_consistency_status") != "inconsistent"
    ):
        needs_review = "No"

    _set(row, "needs_review", needs_review)
    status = compute_row_status(row)
    _set(row, "row_status", status)
    _set(row, "row_gate", status)
    _set(row, "extraction_status", "assigned" if has_controlled else "unassigned")


def assign_and_finalize_acceptance_rows(
    acceptance_rows: list[Any],
    bom_rows: list[Any],
    *,
    bom_parse_notes: list[str] | None = None,
    english_column_detected: bool = True,
    semantic_audits: list[SemanticFieldAudit] | None = None,
) -> ExtractionPipelineResult:
    """Build BOM dictionary, assign parts with scoped context inheritance, classify, compute status."""
    dictionary = build_bom_part_dictionary(
        bom_rows,
        parse_notes=bom_parse_notes,
        english_column_detected=english_column_detected,
    )
    warnings = list(validate_bom_dictionary(dictionary))
    allowed = dictionary.allowed_part_keys()

    assigned = 0
    unassigned = 0
    inherited = 0
    forbidden_blocked = 0
    ctx = _InheritanceContext()

    for row in acceptance_rows:
        row_key = _context_key(row)
        if ctx.source_key and ctx.source_key != row_key:
            ctx = _InheritanceContext()

        raw_original = _get(row, "raw_part_candidate") or _get(row, "part_context")
        if raw_original and is_forbidden_part_candidate(raw_original):
            forbidden_blocked += 1
            _set(row, "raw_part_candidate", "")
            note = _get(row, "extraction_note")
            _set(row, "extraction_note", f"{note}; forbidden part candidate blocked".strip("; "))
        else:
            _set(row, "raw_part_candidate", sanitize_part_candidate(raw_original))

        raw = _get(row, "raw_part_candidate")

        result = assign_part_from_row(
            row,
            dictionary,
            inherited_controlled_part=ctx.part,
            inherited_from_source_row=str(ctx.source_row) if ctx.part else "",
        )

        if result.assigned_part != UNASSIGNED_REVIEW_REQUIRED:
            if result.method == "inherited_context":
                inherited += 1
            if is_valid_controlled_part_name(result.assigned_part, allowed):
                if result.method in DIRECT_ASSIGNMENT_METHODS or result.method == "inherited_context":
                    ctx.part = result.assigned_part
                    ctx.source_row = int(getattr(row, "source_row", 0) or 0)
                    ctx.source_key = row_key
                assigned += 1
            else:
                result = assign_part_from_row(row, dictionary)
                unassigned += 1
        else:
            unassigned += 1
            reason = classify_unassigned_reason(row, had_inherited_context=bool(ctx.part))
            result.note = f"{result.note}; unassigned_reason={reason}".strip("; ")

        _set(row, "part_name", result.assigned_part)
        _set(row, "part", result.assigned_part)
        _set(row, "part_number", result.part_number)
        _set(row, "canonical_part_original", result.canonical_part_original)
        _set(row, "part_display_name_en", result.part_display_name_en)
        _set(row, "part_assignment_method", result.method)
        _set(row, "part_assignment_confidence", result.confidence)
        _set(row, "part_assignment_note", result.note)
        _set(row, "inherited_from_source_row", result.inherited_from_source_row)
        _set(row, "ambiguous_match_candidates", result.ambiguous_match_candidates)

        classify_row_after_assignment(row, dictionary)

    warnings.extend(validate_assigned_parts(acceptance_rows, dictionary))
    forbidden_final = sum(
        1
        for r in acceptance_rows
        if _get(r, "part_name") not in (UNASSIGNED_REVIEW_REQUIRED, "")
        and not is_valid_controlled_part_name(_get(r, "part_name"), allowed)
    )
    if forbidden_final:
        warnings.append(
            f"Rows blocked because final part was forbidden/non-controlled ({forbidden_final} row(s))."
        )
    warnings.extend(build_specific_warnings(acceptance_rows, semantic_audits or []))

    return ExtractionPipelineResult(
        bom_dictionary=dictionary,
        parse_warnings=warnings,
        semantic_field_audits=semantic_audits or [],
        assigned_rows=assigned,
        unassigned_rows=unassigned,
        inherited_context_rows=inherited,
        forbidden_candidates_blocked=forbidden_blocked,
    )


def build_specific_warnings(
    acceptance_rows: list[Any],
    semantic_audits: list[SemanticFieldAudit],
) -> list[str]:
    warnings: list[str] = []
    status_counts = count_rows_by_status(acceptance_rows)

    ac_no_part = sum(
        1
        for r in acceptance_rows
        if (_get(r, "acceptance_criteria_text") or _get(r, "raw_defect_criterion_text"))
        and (_get(r, "part_name") or _get(r, "part")) == UNASSIGNED_REVIEW_REQUIRED
    )
    if ac_no_part:
        warnings.append(
            f"Acceptance criteria text detected but part assignment failed ({ac_no_part} row(s))."
        )

    candidates_unmatched = sum(
        1
        for r in acceptance_rows
        if _get(r, "raw_part_candidate")
        and (_get(r, "part_name") or _get(r, "part")) == UNASSIGNED_REVIEW_REQUIRED
        and not is_forbidden_part_candidate(_get(r, "raw_part_candidate"))
    )
    if candidates_unmatched:
        warnings.append(
            f"Part candidates found but none matched the controlled BOM dictionary "
            f"({candidates_unmatched} row(s))."
        )

    if any("Duplicate Description" in a.notes for a in semantic_audits):
        warnings.append(
            "Duplicate Description fields detected; parent headers used to separate "
            "acceptance and repair text."
        )

    pdf_low = [
        r
        for r in acceptance_rows
        if _get(r, "source_type") == "pdf_acceptance_criteria"
        and _get(r, "extraction_confidence") == "Low"
    ]
    if pdf_low:
        warnings.append(
            f"PDF acceptance file extracted as low-confidence text; manual review required "
            f"({len(pdf_low)} row(s))."
        )

    repair_only = status_counts.get("repair_method_only", 0)
    if repair_only:
        warnings.append(
            f"Rows skipped because they were repair-method-only ({repair_only} row(s))."
        )

    ready = status_counts.get("ready_for_mapping", 0)
    evidence = sum(
        1
        for r in acceptance_rows
        if (_get(r, "acceptance_criteria_text") or _get(r, "raw_defect_criterion_text"))
        and not is_inspection_only_text(
            _get(r, "acceptance_criteria_text") or _get(r, "raw_defect_criterion_text")
        )
    )
    if evidence > 0 and ready == 0:
        warnings.append(
            "Valid acceptance evidence exists, but no model-ready mappings were generated."
        )

    return warnings


def count_rows_by_status(acceptance_rows: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in acceptance_rows:
        status = _normalize_row_status(_get(row, "row_status") or compute_row_status(row))
        counts[status] = counts.get(status, 0) + 1
    return counts


def row_classification_summary_to_dataframe(acceptance_rows: list[Any]) -> pd.DataFrame:
    counts = count_rows_by_status(acceptance_rows)
    columns = ["row_status", "count"]
    if not counts:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        [{"row_status": k, "count": v} for k, v in sorted(counts.items(), key=lambda x: -x[1])]
    )[columns]


def collect_skipped_rows(acceptance_rows: list[Any]) -> list[dict[str, str]]:
    skipped: list[dict[str, str]] = []
    for row in acceptance_rows:
        status = _normalize_row_status(_get(row, "row_status") or compute_row_status(row))
        if status == "ready_for_mapping":
            continue
        reason = _get(row, "classification_reason") or _get(row, "part_assignment_note") or status
        if status == "non_defect_label":
            reason = _get(row, "classification_reason") or "Non-defect label or part heading"
        elif status == "repair_method_only":
            reason = "Repair method text only; no acceptance criteria"
        elif status == "inspection_method_only":
            reason = "Inspection method only; not a defect condition"
        elif status == "acceptable_boundary":
            reason = "Acceptable/allowed boundary without rejection wording"
        elif status == "metadata":
            reason = "Metadata or forbidden label row"
        skipped.append(
            {
                "source_file": _get(row, "source_file"),
                "source_row_or_page": f"{_get(row, 'source_page') or _get(row, 'source_sheet')}:{_get(row, 'source_row')}",
                "raw_row_text": _get(row, "raw_row_text")
                or _get(row, "acceptance_criteria_text")
                or _get(row, "raw_defect_criterion_text"),
                "skipped_reason": reason,
            }
        )
    return skipped


def acceptance_criteria_rows_to_unified_dataframe(rows: list[Any]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=ACCEPTANCE_CRITERIA_ROW_COLUMNS)

    records = []
    for r in rows:
        part = _get(r, "part_name") or _get(r, "part")
        acceptance = _get(r, "acceptance_criteria_text") or _get(r, "raw_defect_criterion_text")
        records.append(
            {
                "product_variant": _get(r, "product_variant"),
                "source_file": _get(r, "source_file"),
                "source_type": _get(r, "source_type"),
                "source_sheet": _get(r, "source_sheet"),
                "source_page": _get(r, "source_page") or _get(r, "source_sheet"),
                "source_row": getattr(r, "source_row", _get(r, "source_row")),
                "raw_row_text": _get(r, "raw_row_text"),
                "raw_part_candidate": _get(r, "raw_part_candidate"),
                "part": part,
                "canonical_part_original": _get(r, "canonical_part_original"),
                "part_display_name_en": _get(r, "part_display_name_en"),
                "part_number": _get(r, "part_number"),
                "bom_number": _get(r, "bom_number"),
                "acceptance_criteria_text": acceptance,
                "repair_method_text": _get(r, "repair_method_text"),
                "inspection_method_text": _get(r, "inspection_method_text"),
                "notes_text": _get(r, "notes_text") or _get(r, "notes"),
                "row_classification": _get(r, "row_classification"),
                "classification_confidence": _get(r, "classification_confidence"),
                "classification_reason": _get(r, "classification_reason"),
                "extraction_status": _get(r, "extraction_status"),
                "needs_review": _get(r, "needs_review"),
                "extraction_note": _get(r, "extraction_note"),
                "part_assignment_method": _get(r, "part_assignment_method"),
                "part_assignment_confidence": _get(r, "part_assignment_confidence"),
                "part_assignment_note": _get(r, "part_assignment_note"),
                "inherited_from_source_row": _get(r, "inherited_from_source_row"),
                "ambiguous_match_candidates": _get(r, "ambiguous_match_candidates"),
                "row_status": _normalize_row_status(_get(r, "row_status") or compute_row_status(r)),
            }
        )
    return pd.DataFrame(records)[ACCEPTANCE_CRITERIA_ROW_COLUMNS]


def semantic_field_audit_to_dataframe(audits: list[SemanticFieldAudit]) -> pd.DataFrame:
    columns = [
        "source_file",
        "source_sheet_or_page",
        "detected_part_field",
        "detected_acceptance_field",
        "detected_repair_field",
        "confidence",
        "notes",
        "selected_part_col",
        "selected_part_number_col",
        "selected_criteria_no_col",
        "selected_failure_mode_col",
        "selected_acceptance_criteria_col",
        "selected_repair_method_col",
        "selected_header_row_index",
        "table_start_row",
        "column_score_summary",
        "source_selected_reason",
    ]
    if not audits:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(
        [
            {
                "source_file": a.source_file,
                "source_sheet_or_page": a.source_sheet_or_page,
                "detected_part_field": a.detected_part_field,
                "detected_acceptance_field": a.detected_acceptance_field,
                "detected_repair_field": a.detected_repair_field,
                "confidence": a.confidence,
                "notes": a.notes,
                "selected_part_col": a.selected_part_col,
                "selected_part_number_col": a.selected_part_number_col,
                "selected_criteria_no_col": a.selected_criteria_no_col,
                "selected_failure_mode_col": a.selected_failure_mode_col,
                "selected_acceptance_criteria_col": a.selected_acceptance_criteria_col,
                "selected_repair_method_col": a.selected_repair_method_col,
                "selected_header_row_index": a.selected_header_row_index,
                "table_start_row": a.table_start_row,
                "column_score_summary": a.column_score_summary,
                "source_selected_reason": a.source_selected_reason,
            }
            for a in audits
        ]
    )[columns]


def acceptance_extraction_audit_to_dataframe(rows: list[Any]) -> pd.DataFrame:
    columns = [
        "source_file",
        "source_row_or_page",
        "raw_part_candidate",
        "assigned_part",
        "acceptance_criteria_text",
        "repair_method_text",
        "row_classification",
        "classification_reason",
        "row_status",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    records = []
    for r in rows:
        records.append(
            {
                "source_file": _get(r, "source_file"),
                "source_row_or_page": f"{_get(r, 'source_page') or _get(r, 'source_sheet')}:{getattr(r, 'source_row', _get(r, 'source_row'))}",
                "raw_part_candidate": _get(r, "raw_part_candidate"),
                "assigned_part": _get(r, "part_name") or _get(r, "part"),
                "acceptance_criteria_text": _get(r, "acceptance_criteria_text")
                or _get(r, "raw_defect_criterion_text"),
                "repair_method_text": _get(r, "repair_method_text"),
                "row_classification": _get(r, "row_classification"),
                "classification_reason": _get(r, "classification_reason"),
                "row_status": _normalize_row_status(_get(r, "row_status") or compute_row_status(r)),
            }
        )
    return pd.DataFrame(records)[columns]


def skipped_rows_audit_to_dataframe(skipped: list[dict[str, str]]) -> pd.DataFrame:
    columns = ["source_file", "source_row_or_page", "raw_row_text", "skipped_reason"]
    if not skipped:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(skipped)[columns]


def validate_model_ready_parts(part_names: list[str], allowed_keys: set[str]) -> list[str]:
    """Return invalid part names that must not appear in model-ready CSVs."""
    invalid: list[str] = []
    for part in part_names:
        p = str(part).strip()
        if not p:
            continue
        if not is_valid_controlled_part_name(p, allowed_keys):
            invalid.append(p)
    return invalid
