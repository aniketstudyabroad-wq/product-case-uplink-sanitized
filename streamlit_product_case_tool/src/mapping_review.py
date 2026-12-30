"""
Phase 3: Review and resolution for unresolved Phase 2 mapping rows.
Optional LLM assist on selected rows only. No framework execution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from src.bom_part_dictionary import UNASSIGNED_REVIEW_REQUIRED
from src.defect_mapper import FIXED_DEFECT_ATTRIBUTE_LIST
from src.schema_validator import FIXED_DEFECT_ATTRIBUTES

Phase3Status = Literal["Not started", "In review", "Ready", "Blocked"]

Phase3FilterMode = Literal[
    "Unresolved rows only",
    "No-attribute rows",
    "Context-drift rows",
    "Needs-review rows",
    "Exported mappings review",
]

PHASE3_FILTER_OPTIONS: list[Phase3FilterMode] = [
    "Unresolved rows only",
    "No-attribute rows",
    "Context-drift rows",
    "Needs-review rows",
    "Exported mappings review",
]

PHASE3_REVIEW_TABLE_COLUMNS = [
    "review_id",
    "product_variant",
    "source_file",
    "source_row",
    "part",
    "canonical_part_original",
    "acceptance_criteria_text",
    "row_type",
    "row_type_confidence",
    "automatic_mapping_allowed",
    "exclusion_reason",
    "review_required_reason",
    "current_suggested_defect_state",
    "current_suggested_attributes",
    "mapping_exclusion_reason",
    "context_drift_flag",
    "needs_review",
    "exported_to_mapping",
    "llm_suggested_defect_state",
    "llm_suggested_attributes",
    "llm_assist_reason",
    "llm_remain_review_only",
    "assist_source",
    "rule_override_applied",
    "llm_contradiction_flag",
    "contradiction_reason",
    "attribute_definition_used",
    "reviewer_decision",
    "approved_defect_state",
    "approved_defect_attributes",
    "reviewer_notes",
]

ALLOWED_REVIEWER_DECISIONS = ["", "approve", "edit", "reject", "keep_unresolved"]

REVIEWED_ADDITIONS_COLUMNS = ["part", "defect_state", "defect_attribute", "output", "notes"]


@dataclass
class Phase3ReviewValidation:
    review_rows: int
    pending_decisions: int
    approve_rows: int
    edit_rows: int
    reject_rows: int
    keep_unresolved_rows: int
    blank_approved_state_rows: int
    missing_attributes_rows: int
    invalid_attribute_rows: int
    includable_rows: int


@dataclass
class ReviewedAdditionsResult:
    additions_df: pd.DataFrame
    validation: Phase3ReviewValidation
    errors: list[str]


@dataclass
class Phase3PipelineValidation:
    phase2_base_mapping_rows: int
    phase2_exported_source_rows: int
    unresolved_rows_count: int
    reviewed_additions_rows: int
    merged_mapping_rows: int
    duplicates_removed: int
    checks: list[dict[str, str]]


def parse_approved_attributes(text: str) -> list[str]:
    if not text or not str(text).strip():
        return []
    parts = re.split(r"[,;]", str(text))
    return [p.strip() for p in parts if p.strip()]


def validate_attribute_list(attrs: list[str]) -> tuple[bool, list[str]]:
    invalid = [a for a in attrs if a not in FIXED_DEFECT_ATTRIBUTES]
    return len(invalid) == 0, invalid


def audit_row_key(part: str, acceptance_text: str) -> str:
    return f"{part.strip().lower()}\0{acceptance_text.strip().lower()}"


def _blank_review_row() -> dict[str, str]:
    return {col: "" for col in PHASE3_REVIEW_TABLE_COLUMNS}


def _build_translation_lookup(translation_audit_df: pd.DataFrame) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    if translation_audit_df is None or translation_audit_df.empty:
        return lookup
    for _, row in translation_audit_df.iterrows():
        part = str(row.get("extracted_part", "")).strip()
        text = str(row.get("extracted_text", "")).strip()
        lookup[audit_row_key(part, text)] = row.to_dict()
    return lookup


def _has_no_suggested_attributes(mea_row: pd.Series) -> bool:
    attrs = str(mea_row.get("suggested_defect_attributes", "")).strip()
    mapping_exclusion = str(mea_row.get("mapping_exclusion_reason", "")).strip()
    return not attrs or mapping_exclusion == "no_suggested_defect_attributes"


def is_base_unresolved_row(mea_row: pd.Series) -> bool:
    """True when Phase 2 could not confidently map the row."""
    ac_text = str(mea_row.get("acceptance_criteria_text", "")).strip()
    if not ac_text:
        return False

    needs_review = str(mea_row.get("needs_review", "")).strip() == "Yes"
    exclusion = str(mea_row.get("exclusion_reason", "")).strip()
    context_drift = str(mea_row.get("context_drift_flag", "")).strip() == "Yes"
    ready = str(mea_row.get("ready_for_mapping", "")).strip()

    return (
        needs_review
        or bool(exclusion)
        or _has_no_suggested_attributes(mea_row)
        or context_drift
        or ready == "No"
    )


def _is_exported_row(mea_row: pd.Series) -> bool:
    return str(mea_row.get("exported_to_mapping", "")).strip() == "Yes"


def row_matches_filter(mea_row: pd.Series, filter_mode: Phase3FilterMode) -> bool:
    if filter_mode == "Exported mappings review":
        return _is_exported_row(mea_row)

    if not is_base_unresolved_row(mea_row):
        return False
    if _is_exported_row(mea_row):
        return False

    if filter_mode == "Unresolved rows only":
        return True
    if filter_mode == "No-attribute rows":
        return _has_no_suggested_attributes(mea_row)
    if filter_mode == "Context-drift rows":
        return str(mea_row.get("context_drift_flag", "")).strip() == "Yes"
    if filter_mode == "Needs-review rows":
        return str(mea_row.get("needs_review", "")).strip() == "Yes"
    return False


def count_unresolved_rows(
    mapping_export_audit_df: pd.DataFrame,
    *,
    filter_mode: Phase3FilterMode = "Unresolved rows only",
) -> int:
    if mapping_export_audit_df is None or mapping_export_audit_df.empty:
        return 0
    return int(mapping_export_audit_df.apply(lambda r: row_matches_filter(r, filter_mode), axis=1).sum())


def count_exported_source_rows(mapping_export_audit_df: pd.DataFrame) -> int:
    if mapping_export_audit_df is None or mapping_export_audit_df.empty:
        return 0
    return int((mapping_export_audit_df["exported_to_mapping"].astype(str).str.strip() == "Yes").sum())


def build_phase3_review_table(
    mapping_export_audit_df: pd.DataFrame,
    translation_audit_df: pd.DataFrame,
    *,
    filter_mode: Phase3FilterMode = "Unresolved rows only",
    existing_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build Phase 3 review rows from Phase 2 audit outputs."""
    if mapping_export_audit_df is None or mapping_export_audit_df.empty:
        return pd.DataFrame(columns=PHASE3_REVIEW_TABLE_COLUMNS)

    translation_lookup = _build_translation_lookup(translation_audit_df)
    existing = (
        existing_df.copy()
        if existing_df is not None and not existing_df.empty
        else pd.DataFrame(columns=PHASE3_REVIEW_TABLE_COLUMNS)
    )
    existing_by_key: dict[str, int] = {}
    for idx, row in existing.iterrows():
        existing_by_key[
            audit_row_key(
                str(row.get("part", "")),
                str(row.get("acceptance_criteria_text", "")),
            )
        ] = idx

    next_id = 1
    if not existing.empty:
        for rid in existing["review_id"].astype(str):
            if rid.startswith("R") and rid[1:].isdigit():
                next_id = max(next_id, int(rid[1:]) + 1)

    records: list[dict[str, str]] = []
    for _, mea_row in mapping_export_audit_df.iterrows():
        if not row_matches_filter(mea_row, filter_mode):
            continue

        part = str(mea_row.get("extracted_part", "")).strip()
        ac_text = str(mea_row.get("acceptance_criteria_text", "")).strip()
        key = audit_row_key(part, ac_text)
        translation = translation_lookup.get(key, {})

        row_data = _blank_review_row()
        row_data.update(
            {
                "product_variant": str(translation.get("product_variant", "")).strip(),
                "source_file": str(translation.get("source_file", "")).strip(),
                "source_row": str(translation.get("source_row", "")).strip(),
                "part": part,
                "canonical_part_original": str(translation.get("canonical_part_original", "")).strip(),
                "acceptance_criteria_text": ac_text,
                "row_type": str(mea_row.get("row_type", translation.get("row_type", ""))).strip(),
                "row_type_confidence": str(
                    mea_row.get("row_type_confidence", translation.get("row_type_confidence", ""))
                ).strip(),
                "automatic_mapping_allowed": str(
                    mea_row.get(
                        "automatic_mapping_allowed",
                        translation.get("automatic_mapping_allowed", ""),
                    )
                ).strip(),
                "exclusion_reason": str(mea_row.get("exclusion_reason", translation.get("exclusion_reason", ""))).strip(),
                "review_required_reason": str(
                    mea_row.get(
                        "review_required_reason",
                        translation.get("review_required_reason", ""),
                    )
                ).strip(),
                "current_suggested_defect_state": str(
                    mea_row.get("suggested_defect_state", "")
                ).strip(),
                "current_suggested_attributes": str(
                    mea_row.get("suggested_defect_attributes", "")
                ).strip(),
                "mapping_exclusion_reason": str(
                    mea_row.get("mapping_exclusion_reason", "")
                ).strip(),
                "context_drift_flag": str(mea_row.get("context_drift_flag", "No")).strip(),
                "needs_review": str(mea_row.get("needs_review", "")).strip(),
                "exported_to_mapping": str(mea_row.get("exported_to_mapping", "")).strip(),
            }
        )

        if key in existing_by_key:
            idx = existing_by_key[key]
            preserved = {
                col: str(existing.at[idx, col])
                for col in (
                    "review_id",
                    "llm_suggested_defect_state",
                    "llm_suggested_attributes",
                    "llm_assist_reason",
                    "llm_remain_review_only",
                    "assist_source",
                    "rule_override_applied",
                    "llm_contradiction_flag",
                    "contradiction_reason",
                    "attribute_definition_used",
                    "reviewer_decision",
                    "approved_defect_state",
                    "approved_defect_attributes",
                    "reviewer_notes",
                    "row_type",
                    "row_type_confidence",
                    "automatic_mapping_allowed",
                    "exclusion_reason",
                    "review_required_reason",
                    "mapping_exclusion_reason",
                )
                if col in existing.columns
            }
            for col, val in row_data.items():
                if col not in preserved:
                    existing.at[idx, col] = val
            for col, val in preserved.items():
                existing.at[idx, col] = val
        else:
            row_data["review_id"] = f"R{next_id:04d}"
            next_id += 1
            records.append(row_data)

    if records:
        existing = pd.concat([existing, pd.DataFrame(records)], ignore_index=True)

    if existing.empty:
        return pd.DataFrame(columns=PHASE3_REVIEW_TABLE_COLUMNS)

    filtered_keys = {
        audit_row_key(
            str(row.get("extracted_part", "")),
            str(row.get("acceptance_criteria_text", "")),
        )
        for _, row in mapping_export_audit_df.iterrows()
        if row_matches_filter(row, filter_mode)
    }
    keep_mask = existing.apply(
        lambda r: audit_row_key(
            str(r.get("part", "")),
            str(r.get("acceptance_criteria_text", "")),
        )
        in filtered_keys,
        axis=1,
    )
    return existing.loc[keep_mask, PHASE3_REVIEW_TABLE_COLUMNS].reset_index(drop=True)


def apply_llm_assist_to_review_table(
    review_df: pd.DataFrame,
    llm_results: list[dict],
) -> pd.DataFrame:
    """Merge optional LLM assist suggestions into selected review rows. Never auto-approves."""
    if review_df is None or review_df.empty:
        return pd.DataFrame(columns=PHASE3_REVIEW_TABLE_COLUMNS)

    updated = review_df.copy()
    index_by_key: dict[str, int] = {}
    for idx, row in updated.iterrows():
        index_by_key[
            audit_row_key(
                str(row.get("part", "")),
                str(row.get("acceptance_criteria_text", "")),
            )
        ] = idx

    for item in llm_results:
        if str(item.get("error", "")).strip():
            continue
        key = audit_row_key(
            str(item.get("part", "")),
            str(item.get("acceptance_criteria_text", "")),
        )
        if key not in index_by_key:
            continue
        idx = index_by_key[key]
        updated.at[idx, "llm_suggested_defect_state"] = str(
            item.get("llm_suggested_defect_state", "")
        ).strip()
        updated.at[idx, "llm_suggested_attributes"] = str(
            item.get("llm_suggested_attributes", "")
        ).strip()
        updated.at[idx, "llm_assist_reason"] = str(item.get("llm_assist_reason", "")).strip()
        updated.at[idx, "llm_remain_review_only"] = str(
            item.get("llm_remain_review_only", "")
        ).strip()
        updated.at[idx, "assist_source"] = str(item.get("assist_source", "")).strip()
        updated.at[idx, "rule_override_applied"] = str(
            item.get("rule_override_applied", "No")
        ).strip()
        updated.at[idx, "llm_contradiction_flag"] = str(
            item.get("llm_contradiction_flag", "No")
        ).strip()
        updated.at[idx, "contradiction_reason"] = str(
            item.get("contradiction_reason", "")
        ).strip()
        updated.at[idx, "attribute_definition_used"] = str(
            item.get("attribute_definition_used", "")
        ).strip()

    return updated[PHASE3_REVIEW_TABLE_COLUMNS]


def _row_has_invalid_attributes(row: pd.Series) -> bool:
    decision = str(row.get("reviewer_decision", "")).strip().lower()
    if decision not in ("approve", "edit"):
        return False
    attrs = parse_approved_attributes(str(row.get("approved_defect_attributes", "")))
    if not attrs:
        return False
    valid, _ = validate_attribute_list(attrs)
    return not valid


def _row_missing_defect_state(row: pd.Series) -> bool:
    decision = str(row.get("reviewer_decision", "")).strip().lower()
    if decision not in ("approve", "edit"):
        return False
    return not str(row.get("approved_defect_state", "")).strip()


def _row_missing_attributes(row: pd.Series) -> bool:
    decision = str(row.get("reviewer_decision", "")).strip().lower()
    if decision not in ("approve", "edit"):
        return False
    attrs = parse_approved_attributes(str(row.get("approved_defect_attributes", "")))
    return len(attrs) == 0


def _row_is_includable(row: pd.Series) -> bool:
    decision = str(row.get("reviewer_decision", "")).strip().lower()
    if decision not in ("approve", "edit"):
        return False
    part = str(row.get("part", "")).strip()
    if not part or part == UNASSIGNED_REVIEW_REQUIRED:
        return False
    if not str(row.get("approved_defect_state", "")).strip():
        return False
    attrs = parse_approved_attributes(str(row.get("approved_defect_attributes", "")))
    if not attrs:
        return False
    valid, _ = validate_attribute_list(attrs)
    return valid


def validate_phase3_review_table(review_df: pd.DataFrame) -> Phase3ReviewValidation:
    if review_df is None or review_df.empty:
        return Phase3ReviewValidation(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    decision = review_df["reviewer_decision"].astype(str).str.strip().str.lower()
    pending = decision.eq("") | decision.eq("keep_unresolved")
    return Phase3ReviewValidation(
        review_rows=len(review_df),
        pending_decisions=int(pending.sum()),
        approve_rows=int(decision.eq("approve").sum()),
        edit_rows=int(decision.eq("edit").sum()),
        reject_rows=int(decision.eq("reject").sum()),
        keep_unresolved_rows=int(decision.eq("keep_unresolved").sum()),
        blank_approved_state_rows=int(review_df.apply(_row_missing_defect_state, axis=1).sum()),
        missing_attributes_rows=int(review_df.apply(_row_missing_attributes, axis=1).sum()),
        invalid_attribute_rows=int(review_df.apply(_row_has_invalid_attributes, axis=1).sum()),
        includable_rows=int(review_df.apply(_row_is_includable, axis=1).sum()),
    )


def compute_phase3_status(review_df: pd.DataFrame) -> Phase3Status:
    if review_df is None or review_df.empty:
        return "Not started"

    approved_edited = review_df[
        review_df["reviewer_decision"].astype(str).str.strip().str.lower().isin(["approve", "edit"])
    ]
    if not approved_edited.empty and approved_edited.apply(_row_has_invalid_attributes, axis=1).any():
        return "Blocked"

    rv = validate_phase3_review_table(review_df)
    if rv.includable_rows >= 1:
        return "Ready"
    return "In review"


def generate_reviewed_additions(review_df: pd.DataFrame) -> ReviewedAdditionsResult:
    """Build reviewed_defect_state_mapping_additions from approve/edit rows only."""
    validation = validate_phase3_review_table(review_df)
    errors: list[str] = []
    records: list[dict[str, str]] = []

    if review_df is None or review_df.empty:
        errors.append("Review table is empty.")
        return ReviewedAdditionsResult(
            additions_df=pd.DataFrame(columns=REVIEWED_ADDITIONS_COLUMNS),
            validation=validation,
            errors=errors,
        )

    includable = review_df[review_df.apply(_row_is_includable, axis=1)]
    for _, row in review_df.iterrows():
        decision = str(row.get("reviewer_decision", "")).strip().lower()
        if decision in ("approve", "edit") and not _row_is_includable(row):
            rid = row.get("review_id", "")
            if _row_has_invalid_attributes(row):
                errors.append(f"{rid}: invalid approved_defect_attributes.")
            elif _row_missing_defect_state(row):
                errors.append(f"{rid}: missing approved_defect_state.")
            elif _row_missing_attributes(row):
                errors.append(f"{rid}: missing approved_defect_attributes.")

    if includable.empty:
        errors.append("No approve/edit rows with valid fixed attributes.")

    for _, row in includable.iterrows():
        part = str(row.get("part", "")).strip()
        defect_state = str(row.get("approved_defect_state", "")).strip()
        attrs = parse_approved_attributes(str(row.get("approved_defect_attributes", "")))
        approved_set = set(attrs)
        notes = (
            f"phase3_review_id: {row.get('review_id', '')} | "
            f"acceptance_criteria: {row.get('acceptance_criteria_text', '')} | "
            f"reviewer_decision: {row.get('reviewer_decision', '')} | "
            f"reviewer_notes: {row.get('reviewer_notes', '')}"
        ).strip()
        for attribute in FIXED_DEFECT_ATTRIBUTE_LIST:
            if attribute in approved_set:
                records.append(
                    {
                        "part": part,
                        "defect_state": defect_state,
                        "defect_attribute": attribute,
                        "output": "Yes",
                        "notes": notes,
                    }
                )

    additions_df = (
        pd.DataFrame(records)[REVIEWED_ADDITIONS_COLUMNS]
        if records
        else pd.DataFrame(columns=REVIEWED_ADDITIONS_COLUMNS)
    )
    return ReviewedAdditionsResult(
        additions_df=additions_df,
        validation=validation,
        errors=errors,
    )


def merge_reviewed_additions(
    base_mapping_df: pd.DataFrame,
    additions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """
    Append Phase 3 reviewed additions to Phase 2 base mapping.
    Never overwrites existing part-defect_state-defect_attribute rows.
    """
    base_cols = REVIEWED_ADDITIONS_COLUMNS
    base = (
        base_mapping_df[base_cols].copy()
        if base_mapping_df is not None and not base_mapping_df.empty
        else pd.DataFrame(columns=base_cols)
    )
    additions = (
        additions_df[base_cols].copy()
        if additions_df is not None and not additions_df.empty
        else pd.DataFrame(columns=base_cols)
    )

    if additions.empty:
        return base.reset_index(drop=True), 0

    existing_keys = {
        (
            str(r["part"]).strip().lower(),
            str(r["defect_state"]).strip().lower(),
            str(r["defect_attribute"]).strip().lower(),
        )
        for _, r in base.iterrows()
    }

    append_rows: list[dict[str, str]] = []
    duplicates_removed = 0
    for _, row in additions.iterrows():
        key = (
            str(row["part"]).strip().lower(),
            str(row["defect_state"]).strip().lower(),
            str(row["defect_attribute"]).strip().lower(),
        )
        if key in existing_keys:
            duplicates_removed += 1
            continue
        append_rows.append(row.to_dict())
        existing_keys.add(key)

    if append_rows:
        merged = pd.concat([base, pd.DataFrame(append_rows)], ignore_index=True)
    else:
        merged = base

    return merged[base_cols].reset_index(drop=True), duplicates_removed


def validate_phase3_pipeline(
    base_mapping_df: pd.DataFrame,
    mapping_export_audit_df: pd.DataFrame,
    review_df: pd.DataFrame | None,
    additions_df: pd.DataFrame | None,
    merged_df: pd.DataFrame | None,
) -> Phase3PipelineValidation:
    base_rows = len(base_mapping_df) if base_mapping_df is not None and not base_mapping_df.empty else 0
    exported_source_rows = count_exported_source_rows(mapping_export_audit_df)
    unresolved_rows = count_unresolved_rows(mapping_export_audit_df)
    additions_rows = len(additions_df) if additions_df is not None and not additions_df.empty else 0
    merged_rows = len(merged_df) if merged_df is not None and not merged_df.empty else 0

    duplicates_removed = 0
    if additions_df is not None and not additions_df.empty and base_mapping_df is not None:
        _, duplicates_removed = merge_reviewed_additions(base_mapping_df, additions_df)

    review_count = len(review_df) if review_df is not None and not review_df.empty else 0
    checks = [
        {
            "check": "phase2_base_mapping_rows",
            "status": "pass",
            "detail": f"{base_rows} Yes-only mapping row(s) in Phase 2 draft_defect_state_mapping.",
        },
        {
            "check": "phase2_exported_source_rows",
            "status": "pass",
            "detail": f"{exported_source_rows} acceptance row(s) exported by Phase 2.",
        },
        {
            "check": "phase3_unresolved_rows",
            "status": "pass" if unresolved_rows > 0 or review_count == 0 else "warning",
            "detail": f"{unresolved_rows} unresolved row(s) eligible for Phase 3 (default filter).",
        },
        {
            "check": "phase3_reviewed_additions_rows",
            "status": "pass" if additions_rows > 0 or review_count == 0 else "warning",
            "detail": f"{additions_rows} reviewed addition row(s) from Phase 3 approve/edit decisions.",
        },
        {
            "check": "final_merged_mapping_rows",
            "status": "pass",
            "detail": f"{merged_rows} row(s) after optional merge (base {base_rows} + additions, deduplicated).",
        },
        {
            "check": "duplicate_part_defect_attribute_rows_removed",
            "status": "pass",
            "detail": f"{duplicates_removed} duplicate part-defect-attribute row(s) skipped during merge.",
        },
    ]
    return Phase3PipelineValidation(
        phase2_base_mapping_rows=base_rows,
        phase2_exported_source_rows=exported_source_rows,
        unresolved_rows_count=unresolved_rows,
        reviewed_additions_rows=additions_rows,
        merged_mapping_rows=merged_rows,
        duplicates_removed=duplicates_removed,
        checks=checks,
    )
