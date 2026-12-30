"""
Draft model-ready CSV generation (Phase 2).
Generates rule-assisted translations flagged for human review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.acceptance_classifier import (
    CLASSIFICATION_ACCEPTANCE,
    CLASSIFICATION_PART_HEADING,
    CLASSIFICATION_REJECT,
)
from src.bom_part_dictionary import (
    UNASSIGNED_REVIEW_REQUIRED,
    BomPartDictionary,
    build_bom_part_dictionary,
    controlled_parts_audit_to_dataframe,
    count_assignments_by_method,
    is_valid_controlled_part_name,
)
from src.defect_mapper import (
    assess_mapping_confidence,
    derive_defect_state_label,
    derive_defect_states_from_criterion,
    is_acceptance_boundary_ambiguous,
    is_inspection_only_text,
    pair_defect_states_with_attributes,
    suggest_attributes,
)
from src.document_inventory import DraftAcceptanceRow, DraftBomRow
from src.mapping_validation import validate_mapping_exports
from src.part_validation import is_forbidden_part_candidate
from src.row_type_classifier import (
    build_row_id,
    classify_row_type,
    classify_row_type_fields,
    iter_mappable_subconditions,
)

PART_INPUT_COLUMNS = [
    "part",
    "material",
    "mass_m_kg",
    "new_replacement_mass_kg",
    "baseline_virgin_feedstock_kg",
    "recycling_recovery_rate",
    "unrecoverable_eol_fraction",
    "new_subpart_replacement_cost",
    "currency",
    "data_quality",
    "notes",
]

DEFECT_MAPPING_COLUMNS = [
    "part",
    "defect_state",
    "defect_attribute",
    "output",
    "notes",
]

AUDIT_COLUMNS = [
    "product_variant",
    "source_file",
    "source_sheet",
    "source_row",
    "source_type",
    "row_classification",
    "row_gate",
    "extracted_part",
    "raw_part_candidate",
    "part_number",
    "canonical_part_original",
    "part_assignment_method",
    "part_assignment_confidence",
    "extracted_text",
    "row_type",
    "row_type_confidence",
    "row_type_reason",
    "automatic_mapping_allowed",
    "exclusion_reason",
    "suggested_subconditions",
    "review_required_reason",
    "split_from_row_id",
    "subcondition_text",
    "subcondition_index",
    "generated_from_multi_condition",
    "suggested_defect_state",
    "suggested_defect_attributes",
    "confidence",
    "needs_review",
    "reason",
]

MAPPING_EXPORT_AUDIT_COLUMNS = [
    "extracted_part",
    "acceptance_criteria_text",
    "row_type",
    "row_type_confidence",
    "row_type_reason",
    "automatic_mapping_allowed",
    "exclusion_reason",
    "suggested_subconditions",
    "review_required_reason",
    "split_from_row_id",
    "subcondition_text",
    "subcondition_index",
    "generated_from_multi_condition",
    "suggested_defect_state",
    "suggested_defect_attributes",
    "context_drift_flag",
    "context_drift_candidate_part",
    "context_consistency_status",
    "explicit_subject_detected",
    "context_consistency_reason",
    "needs_review",
    "ready_for_mapping",
    "exported_to_mapping",
    "mapping_exclusion_reason",
]


@dataclass
class Phase2DraftResult:
    part_input_df: pd.DataFrame
    defect_mapping_df: pd.DataFrame
    audit_df: pd.DataFrame
    mapping_export_audit_df: pd.DataFrame
    controlled_parts_audit_df: pd.DataFrame
    validation_df: pd.DataFrame
    unique_parts: int
    defect_states: int
    mapping_rows: int
    rows_needing_review: int
    rows_no_suggested_attribute: int
    acceptance_rows_parsed: int
    part_heading_rows_detected: int
    condition_rows_detected: int
    defect_states_generated: int
    skipped_non_defect_rows: int
    rows_excluded_from_mapping: int = 0
    invalid_parts_in_outputs: list[str] = field(default_factory=list)
    mapping_validation_passed: bool = True


def _blank_part_input_row() -> dict[str, str]:
    return {col: "" for col in PART_INPUT_COLUMNS}


def _build_part_notes(row: DraftBomRow) -> str:
    parts = [f"source: {row.source_file} (sheet {row.source_sheet}, row {row.source_row})"]
    if row.part_number:
        parts.append(f"part_number: {row.part_number}")
    if row.canonical_part_original:
        parts.append(f"original: {row.canonical_part_original}")
    if row.part_name_en:
        parts.append(f"english: {row.part_name_en}")
    parts.append(f"extraction_confidence: {row.extraction_confidence}")
    return " | ".join(parts)


def generate_draft_part_input_data(
    bom_rows: list[DraftBomRow],
    bom_dictionary=None,
) -> pd.DataFrame:
    """One row per unique controlled BOM part."""
    dictionary = bom_dictionary or build_bom_part_dictionary(bom_rows)
    allowed = dictionary.allowed_part_keys()

    seen: dict[str, DraftBomRow] = {}
    for row in bom_rows:
        part = row.part_name.strip()
        if not part or not is_valid_controlled_part_name(part, allowed):
            continue
        key = part.lower()
        if key not in seen:
            seen[key] = row

    records: list[dict[str, str]] = []
    for row in sorted(seen.values(), key=lambda r: r.part_name.lower()):
        record = _blank_part_input_row()
        record["part"] = row.part_name.strip()
        record["currency"] = "EUR"
        record["data_quality"] = "Draft - requires cost/mass input"
        record["notes"] = _build_part_notes(row)
        records.append(record)

    if not records:
        return pd.DataFrame(columns=PART_INPUT_COLUMNS)
    return pd.DataFrame(records)[PART_INPUT_COLUMNS]


def _acceptance_text(row: DraftAcceptanceRow) -> str:
    return (row.acceptance_criteria_text or row.raw_defect_criterion_text).strip()


def _row_type_audit_fields(row: DraftAcceptanceRow) -> dict[str, str]:
    return classify_row_type_fields(
        _acceptance_text(row),
        row_classification=row.row_classification,
        row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
        repair_method_text=row.repair_method_text or "",
    )


def _parent_row_id(row: DraftAcceptanceRow) -> str:
    return build_row_id(row.source_file, row.source_sheet, row.source_row)


def _is_parent_row_eligible_for_mapping(row: DraftAcceptanceRow) -> bool:
    """Base eligibility shared by parent rows and split subconditions."""
    status = getattr(row, "row_status", "") or ""
    if status and status not in ("ready_for_mapping", "ready_for_llm"):
        return False
    if row.needs_review == "Yes":
        return False
    if not row.eligible_for_defect_state:
        return False
    if row.row_classification not in (CLASSIFICATION_ACCEPTANCE, CLASSIFICATION_REJECT):
        return False
    if not row.part_name.strip() or row.part_name.strip() == UNASSIGNED_REVIEW_REQUIRED:
        return False
    if getattr(row, "context_drift_flag", "No") == "Yes":
        return False
    if getattr(row, "context_consistency_status", "") == "inconsistent":
        return False
    if _row_gate(row) != "ready_for_mapping":
        return False
    return True


def _is_eligible_condition_row(row: DraftAcceptanceRow) -> bool:
    """Only reject_condition rows with automatic_mapping_allowed enter defect mapping."""
    raw = _acceptance_text(row)
    if not raw:
        return False
    if not _is_parent_row_eligible_for_mapping(row):
        return False
    row_type_fields = _row_type_audit_fields(row)
    if row_type_fields["row_type"] == "multi_condition_inspection":
        return bool(
            iter_mappable_subconditions(
                raw,
                parent_row_id=_parent_row_id(row),
                row_classification=row.row_classification,
                row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
                repair_method_text=row.repair_method_text or "",
            )
        )
    if row_type_fields["row_type"] != "reject_condition":
        return False
    if row_type_fields["automatic_mapping_allowed"] != "Yes":
        return False
    if not derive_defect_states_from_criterion(raw):
        return False
    return True


def _row_gate(row: DraftAcceptanceRow) -> str:
    gate = getattr(row, "row_gate", "") or getattr(row, "row_status", "")
    if gate in ("ready_for_llm",):
        return "ready_for_mapping"
    return gate or "needs_acceptance_text_review"


def _compute_mapping_exclusion_reason(
    row: DraftAcceptanceRow,
    *,
    ready: bool,
    exported: bool,
    has_attributes: bool,
    has_defect_states: bool,
    row_type_fields: dict[str, str] | None = None,
) -> str:
    if exported:
        return ""
    row_type_fields = row_type_fields or _row_type_audit_fields(row)
    if row_type_fields.get("automatic_mapping_allowed") == "No":
        gate_reason = row_type_fields.get("exclusion_reason", "").strip()
        if gate_reason:
            return gate_reason
    if getattr(row, "context_consistency_status", "") == "inconsistent":
        return "explicit_subject_part_mismatch"
    if getattr(row, "context_drift_flag", "No") == "Yes":
        return "possible_wrong_part_context"
    gate = _row_gate(row)
    if gate not in ("ready_for_mapping",):
        return gate
    if row.needs_review == "Yes":
        return "needs_review"
    if row.part_name.strip() == UNASSIGNED_REVIEW_REQUIRED:
        return "needs_part_review"
    if not row.eligible_for_defect_state:
        return "not_eligible_for_defect_state"
    if not has_defect_states:
        return "no_normalized_defect_state"
    if not has_attributes:
        return "no_suggested_defect_attributes"
    if not ready:
        return "failed_mapping_eligibility"
    return "mapping_confidence_review"


def _skip_reason_for_row(row: DraftAcceptanceRow) -> str:
    row_type_fields = _row_type_audit_fields(row)
    if row_type_fields.get("review_required_reason"):
        return row_type_fields["review_required_reason"]
    if row.row_classification == CLASSIFICATION_PART_HEADING:
        return "Row appears to be a part heading or non-defect label, not a defect state"
    raw = _acceptance_text(row)
    if is_inspection_only_text(raw):
        return "Inspection-only row; not a defect condition"
    if is_acceptance_boundary_ambiguous(raw):
        return "Acceptable/allowed wording without clear rejection boundary"
    if row.part_name.strip() == UNASSIGNED_REVIEW_REQUIRED:
        return row.part_assignment_note or "Part not assigned from BOM dictionary"
    if getattr(row, "row_status", "") == "repair_method_only":
        return "Repair method text only; no acceptance criteria"
    if not row.eligible_for_defect_state:
        return "Row is not an acceptance or reject condition eligible for defect-state mapping"
    return row.classification_reason or "Excluded from model-ready mapping"


def generate_draft_translation_audit(acceptance_rows: list[DraftAcceptanceRow]) -> pd.DataFrame:
    records: list[dict[str, str]] = []

    for row in acceptance_rows:
        raw = _acceptance_text(row)
        candidate = row.raw_part_candidate.strip()
        if not raw and not row.part_name.strip() and not candidate:
            continue

        row_type_fields = _row_type_audit_fields(row)
        eligible = _is_eligible_condition_row(row)
        part_fields = {
            "raw_part_candidate": candidate,
            "part_number": row.part_number.strip(),
            "canonical_part_original": row.canonical_part_original.strip(),
            "part_assignment_method": row.part_assignment_method.strip(),
            "part_assignment_confidence": row.part_assignment_confidence.strip(),
        }

        if row_type_fields["row_type"] == "reject_condition":
            suggestion = suggest_attributes(raw) if raw else suggest_attributes("")
            defect_states = derive_defect_states_from_criterion(raw) if raw else []
        else:
            suggestion = suggest_attributes("")
            defect_states = []
        defect_state = defect_states[0] if defect_states else ""

        confidence, assess_review, reason = assess_mapping_confidence(
            row.part_name,
            row.extraction_confidence,
            suggestion,
        )

        needs_review = row.needs_review == "Yes"
        if row_type_fields["automatic_mapping_allowed"] == "No":
            needs_review = True
            reason = row_type_fields.get("review_required_reason") or row_type_fields["row_type_reason"]
        elif not eligible:
            needs_review = True
            reason = _skip_reason_for_row(row)
        elif assess_review and row.needs_review != "No":
            needs_review = True

        records.append(
            {
                "product_variant": row.product_variant,
                "source_file": row.source_file,
                "source_sheet": row.source_sheet,
                "source_row": str(row.source_row),
                "source_type": row.source_type or "Acceptance Criteria",
                "row_classification": row.row_classification,
                "row_gate": _row_gate(row),
                "extracted_part": row.part_name.strip() or row.part_context.strip(),
                "extracted_text": raw,
                **row_type_fields,
                "suggested_defect_state": defect_state,
                "suggested_defect_attributes": "; ".join(suggestion.suggested_attributes),
                "confidence": confidence,
                "needs_review": "Yes" if needs_review else "No",
                "reason": reason,
                **part_fields,
            }
        )

        if row_type_fields["row_type"] == "multi_condition_inspection":
            parent_id = _parent_row_id(row)
            for target in iter_mappable_subconditions(
                raw,
                parent_row_id=parent_id,
                row_classification=row.row_classification,
                row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
                repair_method_text=row.repair_method_text or "",
            ):
                sub_fields = classify_row_type_fields(
                    target.text,
                    row_classification=row.row_classification,
                    row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
                    repair_method_text=row.repair_method_text or "",
                    split_from_row_id=target.split_from_row_id,
                    subcondition_text=target.text,
                    subcondition_index=str(target.subcondition_index),
                    generated_from_multi_condition=target.generated_from_multi_condition,
                )
                sub_suggestion = suggest_attributes(target.text)
                sub_states = derive_defect_states_from_criterion(target.text)
                sub_state = sub_states[0] if sub_states else ""
                sub_confidence, _, _ = assess_mapping_confidence(
                    row.part_name,
                    row.extraction_confidence,
                    sub_suggestion,
                )
                records.append(
                    {
                        "product_variant": row.product_variant,
                        "source_file": row.source_file,
                        "source_sheet": row.source_sheet,
                        "source_row": str(row.source_row),
                        "source_type": row.source_type or "Acceptance Criteria",
                        "row_classification": row.row_classification,
                        "row_gate": _row_gate(row),
                        "extracted_part": row.part_name.strip() or row.part_context.strip(),
                        "extracted_text": target.text,
                        **sub_fields,
                        "suggested_defect_state": sub_state,
                        "suggested_defect_attributes": "; ".join(
                            sub_suggestion.suggested_attributes
                        ),
                        "confidence": sub_confidence,
                        "needs_review": "Yes" if row.needs_review == "Yes" else "No",
                        "reason": "Split reject subcondition from multi-condition row.",
                        **part_fields,
                    }
                )

    if not records:
        return pd.DataFrame(columns=AUDIT_COLUMNS)
    return pd.DataFrame(records)[AUDIT_COLUMNS]


def generate_mapping_export_audit(
    acceptance_rows: list[DraftAcceptanceRow],
    defect_mapping_df: pd.DataFrame,
) -> pd.DataFrame:
    """Per-row mapping export decision with exclusion reasons."""
    exported_keys: set[str] = set()
    if defect_mapping_df is not None and not defect_mapping_df.empty:
        for _, m in defect_mapping_df.iterrows():
            notes = str(m.get("notes", ""))
            exported_keys.add(notes)

    records: list[dict[str, str]] = []
    for row in acceptance_rows:
        raw = _acceptance_text(row)
        if not raw and not row.part_name.strip():
            continue

        row_type_fields = _row_type_audit_fields(row)
        if row_type_fields["row_type"] == "reject_condition":
            suggestion = suggest_attributes(raw)
            defect_states = derive_defect_states_from_criterion(raw)
        else:
            suggestion = suggest_attributes("")
            defect_states = []
        defect_state = defect_states[0] if defect_states else ""
        ready = _is_eligible_condition_row(row) and _row_gate(row) == "ready_for_mapping"

        mapping_notes = (
            f"source: {row.source_file} (sheet {row.source_sheet}, row {row.source_row}) | "
            f"acceptance_criteria: {raw}"
        )
        exported = any(mapping_notes in key for key in exported_keys) and row.needs_review == "No"

        mapping_exclusion = _compute_mapping_exclusion_reason(
            row,
            ready=ready,
            exported=exported,
            has_attributes=bool(suggestion.suggested_attributes),
            has_defect_states=bool(defect_states),
            row_type_fields=row_type_fields,
        )

        records.append(
            {
                "extracted_part": row.part_name.strip(),
                "acceptance_criteria_text": raw,
                **row_type_fields,
                "suggested_defect_state": defect_state,
                "suggested_defect_attributes": "; ".join(suggestion.suggested_attributes),
                "context_drift_flag": getattr(row, "context_drift_flag", "No"),
                "context_drift_candidate_part": getattr(row, "context_drift_candidate_part", ""),
                "context_consistency_status": getattr(row, "context_consistency_status", ""),
                "explicit_subject_detected": getattr(row, "explicit_subject_detected", ""),
                "context_consistency_reason": getattr(row, "context_consistency_reason", ""),
                "needs_review": row.needs_review,
                "ready_for_mapping": "Yes" if ready else "No",
                "exported_to_mapping": "Yes" if exported else "No",
                "mapping_exclusion_reason": mapping_exclusion,
            }
        )

        if row_type_fields["row_type"] == "multi_condition_inspection":
            parent_id = _parent_row_id(row)
            for target in iter_mappable_subconditions(
                raw,
                parent_row_id=parent_id,
                row_classification=row.row_classification,
                row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
                repair_method_text=row.repair_method_text or "",
            ):
                sub_fields = classify_row_type_fields(
                    target.text,
                    row_classification=row.row_classification,
                    row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
                    repair_method_text=row.repair_method_text or "",
                    split_from_row_id=target.split_from_row_id,
                    subcondition_text=target.text,
                    subcondition_index=str(target.subcondition_index),
                    generated_from_multi_condition=target.generated_from_multi_condition,
                )
                sub_suggestion = suggest_attributes(target.text)
                sub_states = derive_defect_states_from_criterion(target.text)
                sub_state = sub_states[0] if sub_states else ""
                sub_ready = _is_eligible_condition_row(row)
                sub_notes = (
                    f"source: {row.source_file} (sheet {row.source_sheet}, row {row.source_row}) | "
                    f"acceptance_criteria: {target.text}"
                )
                sub_exported = (
                    any(sub_notes in key for key in exported_keys) and row.needs_review == "No"
                )
                sub_exclusion = _compute_mapping_exclusion_reason(
                    row,
                    ready=sub_ready,
                    exported=sub_exported,
                    has_attributes=bool(sub_suggestion.suggested_attributes),
                    has_defect_states=bool(sub_states),
                    row_type_fields=sub_fields,
                )
                records.append(
                    {
                        "extracted_part": row.part_name.strip(),
                        "acceptance_criteria_text": target.text,
                        **sub_fields,
                        "suggested_defect_state": sub_state,
                        "suggested_defect_attributes": "; ".join(
                            sub_suggestion.suggested_attributes
                        ),
                        "context_drift_flag": getattr(row, "context_drift_flag", "No"),
                        "context_drift_candidate_part": getattr(
                            row, "context_drift_candidate_part", ""
                        ),
                        "context_consistency_status": getattr(
                            row, "context_consistency_status", ""
                        ),
                        "explicit_subject_detected": getattr(
                            row, "explicit_subject_detected", ""
                        ),
                        "context_consistency_reason": getattr(
                            row, "context_consistency_reason", ""
                        ),
                        "needs_review": row.needs_review,
                        "ready_for_mapping": "Yes" if sub_ready else "No",
                        "exported_to_mapping": "Yes" if sub_exported else "No",
                        "mapping_exclusion_reason": sub_exclusion,
                    }
                )

    if not records:
        return pd.DataFrame(columns=MAPPING_EXPORT_AUDIT_COLUMNS)
    return pd.DataFrame(records)[MAPPING_EXPORT_AUDIT_COLUMNS]


def generate_draft_defect_state_mapping(
    acceptance_rows: list[DraftAcceptanceRow],
    audit_df: pd.DataFrame,
) -> pd.DataFrame:
    """Yes-only mapping rows for eligible, reviewed acceptance criteria."""
    records: list[dict[str, str]] = []

    for row in acceptance_rows:
        if not _is_eligible_condition_row(row):
            continue

        raw = (row.acceptance_criteria_text or row.raw_defect_criterion_text).strip()
        part = row.part_name.strip()
        parent_id = _parent_row_id(row)

        targets = iter_mappable_subconditions(
            raw,
            parent_row_id=parent_id,
            row_classification=row.row_classification,
            row_status=getattr(row, "row_status", "") or getattr(row, "row_gate", ""),
            repair_method_text=row.repair_method_text or "",
        )
        if not targets:
            continue

        for target in targets:
            defect_states = derive_defect_states_from_criterion(target.text)
            if not defect_states:
                continue

            suggestion = suggest_attributes(target.text)
            if not suggestion.suggested_attributes:
                continue

            if suggestion.force_review:
                continue

            confidence, needs_review, _ = assess_mapping_confidence(
                part,
                row.extraction_confidence,
                suggestion,
            )
            if needs_review and row.needs_review != "No":
                continue

            confidence = "High" if row.needs_review == "No" else confidence
            suggested_set = set(suggestion.suggested_attributes)
            state_attribute_pairs = pair_defect_states_with_attributes(
                defect_states,
                sorted(suggested_set),
            )
            if not state_attribute_pairs:
                continue
            sub_note = ""
            if target.generated_from_multi_condition == "Yes":
                sub_note = (
                    f" | subcondition_index: {target.subcondition_index}"
                    f" | split_from_row_id: {target.split_from_row_id}"
                    f" | generated_from_multi_condition: Yes"
                )

            for defect_state, attribute in state_attribute_pairs:
                if defect_state == "unspecified_defect":
                    continue
                mapping_notes = (
                    f"source: {row.source_file} (sheet {row.source_sheet}, row {row.source_row}) | "
                    f"acceptance_criteria: {target.text} | mapping_confidence: {confidence}"
                    f"{sub_note}"
                )
                records.append(
                    {
                        "part": part,
                        "defect_state": defect_state,
                        "defect_attribute": attribute,
                        "output": "Yes",
                        "notes": mapping_notes,
                    }
                )

    if not records:
        return pd.DataFrame(columns=DEFECT_MAPPING_COLUMNS)
    return pd.DataFrame(records)[DEFECT_MAPPING_COLUMNS]


def _count_acceptance_evidence(acceptance_rows: list[DraftAcceptanceRow]) -> int:
    from src.part_validation import is_defect_category_label

    count = 0
    for row in acceptance_rows:
        raw = (row.acceptance_criteria_text or row.raw_defect_criterion_text).strip()
        if not raw or is_inspection_only_text(raw) or is_defect_category_label(raw):
            continue
        count += 1
    return count


def build_mapping_validation_summary(
    part_input_df: pd.DataFrame,
    defect_mapping_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    allowed_parts: set[str],
    *,
    acceptance_evidence_count: int = 0,
    assignment_counts: dict[str, int] | None = None,
    english_names_count: int = 0,
    english_column_detected: bool = False,
    ready_for_mapping_count: int = 0,
    unassigned_count: int = 0,
    total_acceptance_rows: int = 0,
    pdf_table_row_count: int = 0,
    inherited_context_count: int = 0,
    mapping_export_audit_df: pd.DataFrame | None = None,
    controlled_parts_audit_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str], bool]:
    result = validate_mapping_exports(
        part_input_df,
        defect_mapping_df,
        audit_df,
        allowed_parts,
        acceptance_evidence_count=acceptance_evidence_count,
        assignment_counts=assignment_counts,
        english_names_count=english_names_count,
        english_column_detected=english_column_detected,
        ready_for_mapping_count=ready_for_mapping_count,
        unassigned_count=unassigned_count,
        total_acceptance_rows=total_acceptance_rows,
        pdf_table_row_count=pdf_table_row_count,
        inherited_context_count=inherited_context_count,
        mapping_export_audit_df=mapping_export_audit_df,
        controlled_parts_audit_df=controlled_parts_audit_df,
        defect_mapping_row_count=len(defect_mapping_df) if defect_mapping_df is not None else 0,
    )
    passed = result.overall == "pass"
    return pd.DataFrame(result.checks), result.invalid_parts, passed


def _count_acceptance_stats(
    acceptance_rows: list[DraftAcceptanceRow],
    audit_df: pd.DataFrame,
    defect_mapping_df: pd.DataFrame,
) -> dict[str, int]:
    parsed = len(acceptance_rows)
    part_headings = sum(
        1 for r in acceptance_rows if r.row_classification == CLASSIFICATION_PART_HEADING
    )
    conditions = sum(
        1
        for r in acceptance_rows
        if r.row_classification in (CLASSIFICATION_ACCEPTANCE, CLASSIFICATION_REJECT)
    )
    skipped = sum(1 for r in acceptance_rows if not r.eligible_for_defect_state)
    excluded = sum(1 for r in acceptance_rows if not _is_eligible_condition_row(r))

    defect_states_generated = 0
    if not defect_mapping_df.empty:
        defect_states_generated = defect_mapping_df["defect_state"].nunique()

    rows_needing_review = 0
    rows_no_attr = 0
    if not audit_df.empty:
        rows_needing_review = int((audit_df["needs_review"] == "Yes").sum())
        rows_no_attr = int(
            audit_df["suggested_defect_attributes"].astype(str).str.strip().eq("").sum()
        )

    return {
        "acceptance_rows_parsed": parsed,
        "part_heading_rows_detected": part_headings,
        "condition_rows_detected": conditions,
        "defect_states_generated": defect_states_generated,
        "skipped_non_defect_rows": skipped,
        "rows_needing_review": rows_needing_review,
        "rows_no_suggested_attribute": rows_no_attr,
        "rows_excluded_from_mapping": excluded,
    }


def generate_phase2_drafts(
    bom_rows: list[DraftBomRow],
    acceptance_rows: list[DraftAcceptanceRow],
    *,
    bom_dictionary: BomPartDictionary | None = None,
    bom_rejected_rows: list[dict[str, str]] | None = None,
    english_column_detected: bool = False,
) -> Phase2DraftResult:
    dictionary = bom_dictionary or build_bom_part_dictionary(
        bom_rows, english_column_detected=english_column_detected
    )
    allowed = dictionary.allowed_part_keys()

    part_input_df = generate_draft_part_input_data(bom_rows, dictionary)
    controlled_parts_audit_df = controlled_parts_audit_to_dataframe(
        dictionary, bom_rejected_rows
    )
    audit_df = generate_draft_translation_audit(acceptance_rows)
    defect_mapping_df = generate_draft_defect_state_mapping(acceptance_rows, audit_df)
    mapping_export_audit_df = generate_mapping_export_audit(
        acceptance_rows, defect_mapping_df
    )
    evidence_count = _count_acceptance_evidence(acceptance_rows)
    assignment_counts = count_assignments_by_method(acceptance_rows)
    from src.acceptance_extraction_pipeline import count_rows_by_status

    gate_counts = count_rows_by_status(acceptance_rows)
    ready_count = gate_counts.get("ready_for_mapping", 0)
    unassigned = assignment_counts.get("unassigned", 0)
    pdf_rows = sum(
        1
        for r in acceptance_rows
        if r.source_type in ("pdf_acceptance_criteria", "docx_acceptance_criteria", "excel_acceptance_criteria")
    )
    validation_df, invalid_parts, mapping_ok = build_mapping_validation_summary(
        part_input_df,
        defect_mapping_df,
        audit_df,
        allowed,
        acceptance_evidence_count=evidence_count,
        assignment_counts=assignment_counts,
        english_names_count=dictionary.english_names_count,
        english_column_detected=dictionary.english_column_detected,
        ready_for_mapping_count=ready_count,
        unassigned_count=unassigned,
        total_acceptance_rows=len(acceptance_rows),
        pdf_table_row_count=pdf_rows,
        inherited_context_count=assignment_counts.get("inherited_context", 0),
        mapping_export_audit_df=mapping_export_audit_df,
        controlled_parts_audit_df=controlled_parts_audit_df,
    )

    stats = _count_acceptance_stats(acceptance_rows, audit_df, defect_mapping_df)

    return Phase2DraftResult(
        part_input_df=part_input_df,
        defect_mapping_df=defect_mapping_df,
        audit_df=audit_df,
        mapping_export_audit_df=mapping_export_audit_df,
        controlled_parts_audit_df=controlled_parts_audit_df,
        validation_df=validation_df,
        unique_parts=len(part_input_df),
        defect_states=stats["defect_states_generated"],
        mapping_rows=len(defect_mapping_df),
        rows_needing_review=stats["rows_needing_review"],
        rows_no_suggested_attribute=stats["rows_no_suggested_attribute"],
        acceptance_rows_parsed=stats["acceptance_rows_parsed"],
        part_heading_rows_detected=stats["part_heading_rows_detected"],
        condition_rows_detected=stats["condition_rows_detected"],
        defect_states_generated=stats["defect_states_generated"],
        skipped_non_defect_rows=stats["skipped_non_defect_rows"],
        rows_excluded_from_mapping=stats["rows_excluded_from_mapping"],
        invalid_parts_in_outputs=invalid_parts,
        mapping_validation_passed=mapping_ok,
    )


def save_phase2_drafts_to_outputs(
    result: Phase2DraftResult,
    output_dir: Path,
    variant_label: str,
) -> list[Path]:
    """Write Phase 2 draft CSVs to outputs/ (explicit user action only)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_variant = "".join(c if c.isalnum() or c in "-_" else "_" for c in variant_label)
    written: list[Path] = []

    paths = {
        "draft_part_input_data": output_dir / f"draft_part_input_data_{safe_variant}.csv",
        "draft_defect_state_mapping": output_dir / f"draft_defect_state_mapping_{safe_variant}.csv",
        "draft_translation_audit": output_dir / f"draft_translation_audit_{safe_variant}.csv",
        "draft_mapping_validation": output_dir / f"draft_mapping_validation_{safe_variant}.csv",
        "controlled_parts_audit": output_dir / f"controlled_parts_audit_{safe_variant}.csv",
        "mapping_export_audit": output_dir / f"mapping_export_audit_{safe_variant}.csv",
    }

    result.part_input_df.to_csv(paths["draft_part_input_data"], index=False)
    written.append(paths["draft_part_input_data"])

    result.defect_mapping_df.to_csv(paths["draft_defect_state_mapping"], index=False)
    written.append(paths["draft_defect_state_mapping"])

    result.audit_df.to_csv(paths["draft_translation_audit"], index=False)
    written.append(paths["draft_translation_audit"])

    result.validation_df.to_csv(paths["draft_mapping_validation"], index=False)
    written.append(paths["draft_mapping_validation"])

    result.controlled_parts_audit_df.to_csv(paths["controlled_parts_audit"], index=False)
    written.append(paths["controlled_parts_audit"])

    result.mapping_export_audit_df.to_csv(paths["mapping_export_audit"], index=False)
    written.append(paths["mapping_export_audit"])

    return written


def export_draft_tables_to_outputs(
    bom_df: pd.DataFrame,
    acceptance_df: pd.DataFrame,
    output_dir: Path,
    variant_label: str,
) -> list[Path]:
    """Write draft BOM and acceptance tables to outputs/ (Phase 1 helper)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_variant = "".join(c if c.isalnum() or c in "-_" else "_" for c in variant_label)
    written: list[Path] = []

    bom_path = output_dir / f"draft_bom_{safe_variant}.csv"
    bom_df.to_csv(bom_path, index=False)
    written.append(bom_path)

    ac_path = output_dir / f"draft_acceptance_{safe_variant}.csv"
    acceptance_df.to_csv(ac_path, index=False)
    written.append(ac_path)

    return written
