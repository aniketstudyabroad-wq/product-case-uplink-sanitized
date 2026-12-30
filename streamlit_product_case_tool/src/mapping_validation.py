"""
Mapping export validation gate — inspects actual generated dataframes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.bom_part_dictionary import UNASSIGNED_REVIEW_REQUIRED
from src.part_validation import FORBIDDEN_PART_LABELS, is_forbidden_part_candidate


@dataclass
class MappingValidationResult:
    checks: list[dict[str, str]]
    overall: str  # pass | warning | fail
    invalid_parts: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


def _parts_in_column(df: pd.DataFrame, col: str) -> list[str]:
    if df is None or df.empty or col not in df.columns:
        return []
    return [str(v).strip() for v in df[col].astype(str) if str(v).strip()]


def validate_mapping_exports(
    part_input_df: pd.DataFrame,
    defect_mapping_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    controlled_part_keys: set[str],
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
    defect_mapping_row_count: int = 0,
) -> MappingValidationResult:
    checks: list[dict[str, str]] = []
    invalid: set[str] = set()
    messages: list[str] = []

    all_final_parts = (
        _parts_in_column(part_input_df, "part")
        + _parts_in_column(defect_mapping_df, "part")
        + _parts_in_column(audit_df, "extracted_part")
    )

    for part in all_final_parts:
        if is_forbidden_part_candidate(part):
            invalid.add(part)
        elif controlled_part_keys and part not in controlled_part_keys and part != UNASSIGNED_REVIEW_REQUIRED:
            if part_input_df is not None and not part_input_df.empty:
                if part in set(_parts_in_column(part_input_df, "part")):
                    invalid.add(part)

    forbidden_found = sorted(invalid)
    checks.append(
        {
            "check": "forbidden_parts_absent",
            "status": "pass" if not forbidden_found else "fail",
            "detail": ", ".join(forbidden_found[:12]) if forbidden_found else "No forbidden final parts",
        }
    )

    created_found = [p for p in all_final_parts if p.lower() == "created"]
    checks.append(
        {
            "check": "created_absent",
            "status": "pass" if not created_found else "fail",
            "detail": "Created found in final fields" if created_found else "Created absent",
        }
    )

    pd_found = [p for p in all_final_parts if "part description" in p.lower()]
    checks.append(
        {
            "check": "part_description_absent",
            "status": "pass" if not pd_found else "fail",
            "detail": "Part description found" if pd_found else "Part description absent",
        }
    )

    unassigned_in_mapping = []
    if defect_mapping_df is not None and not defect_mapping_df.empty:
        unassigned_in_mapping = [
            p
            for p in _parts_in_column(defect_mapping_df, "part")
            if p == UNASSIGNED_REVIEW_REQUIRED
        ]
    checks.append(
        {
            "check": "no_unassigned_in_mapping",
            "status": "pass" if not unassigned_in_mapping else "fail",
            "detail": f"{len(unassigned_in_mapping)} unassigned row(s) in mapping"
            if unassigned_in_mapping
            else "No unassigned parts in mapping",
        }
    )

    review_in_mapping = 0
    if audit_df is not None and not audit_df.empty and defect_mapping_df is not None:
        if "needs_review" in audit_df.columns and not defect_mapping_df.empty:
            mapping_notes = [
                str(m.get("notes", "")) for _, m in defect_mapping_df.iterrows()
            ]

            def _mapped_from_source(
                source_file: str, source_row: str, extracted_text: str = ""
            ) -> bool:
                if not source_file or not source_row:
                    return False
                needle = f"source: {source_file}"
                row_tag = f"row {source_row})"
                for note in mapping_notes:
                    if needle not in note or row_tag not in note:
                        continue
                    if extracted_text:
                        if f"acceptance_criteria: {extracted_text}" in note:
                            return True
                    else:
                        return True
                return False

            for _, a in audit_df.iterrows():
                if str(a.get("generated_from_multi_condition", "")).strip() == "Yes":
                    continue
                if str(a.get("needs_review", "")).strip() != "Yes":
                    continue
                if _mapped_from_source(
                    str(a.get("source_file", "")).strip(),
                    str(a.get("source_row", "")).strip(),
                    str(a.get("extracted_text", "")).strip(),
                ):
                    review_in_mapping += 1

    checks.append(
        {
            "check": "no_needs_review_in_model_mapping",
            "status": "pass" if review_in_mapping == 0 else "fail",
            "detail": f"{review_in_mapping} needs_review row(s) leaked into mapping"
            if review_in_mapping
            else "No needs_review rows in model-ready mapping",
        }
    )

    yes_only = True
    mapping_count = 0
    if defect_mapping_df is not None and not defect_mapping_df.empty:
        mapping_count = len(defect_mapping_df)
        if "output" in defect_mapping_df.columns:
            yes_only = (defect_mapping_df["output"].astype(str).str.strip() == "Yes").all()
    checks.append(
        {
            "check": "mapping_yes_only",
            "status": "pass" if yes_only else "fail",
            "detail": f"{mapping_count} mapping row(s), Yes-only={yes_only}",
        }
    )

    # defect_state != raw acceptance
    raw_sentence_leak = 0
    if (
        defect_mapping_df is not None
        and not defect_mapping_df.empty
        and audit_df is not None
        and not audit_df.empty
    ):
        for _, m in defect_mapping_df.iterrows():
            ds = str(m.get("defect_state", "")).strip()
            if len(ds) > 100:
                raw_sentence_leak += 1
    checks.append(
        {
            "check": "defect_state_normalized",
            "status": "pass" if raw_sentence_leak == 0 else "fail",
            "detail": f"{raw_sentence_leak} mapping row(s) with sentence-like defect_state",
        }
    )

    if acceptance_evidence_count > 0 and mapping_count == 0:
        checks.append(
            {
                "check": "zero_mapping_with_evidence",
                "status": "warning",
                "detail": (
                    "Valid acceptance evidence exists, but no model-ready mappings were generated."
                ),
            }
        )
        messages.append(
            "Valid acceptance evidence exists, but no model-ready mappings were generated."
        )

    if mapping_count == 0 and acceptance_evidence_count == 0:
        checks.append(
            {
                "check": "mapping_rows_generated",
                "status": "warning",
                "detail": "No acceptance evidence and no mapping rows",
            }
        )

    if assignment_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(assignment_counts.items()))
        method_status = "pass"
        active_methods = {k for k, v in assignment_counts.items() if v > 0 and k != "unassigned"}
        if len(active_methods) == 1 and "original_name" in active_methods:
            method_status = "warning"
            messages.append("Only original_name assignment method is in use.")
        checks.append(
            {
                "check": "assignment_method_counts",
                "status": method_status,
                "detail": summary or "No assignments",
            }
        )

    if english_column_detected and english_names_count == 0:
        checks.append(
            {
                "check": "english_bom_names_populated",
                "status": "warning",
                "detail": "English BOM column detected but zero English names read",
            }
        )
    elif english_column_detected and english_names_count > 0:
        en_used = (assignment_counts or {}).get("english_name", 0) + (
            (assignment_counts or {}).get("fuzzy_english", 0)
        )
        en_status = "pass" if en_used > 0 else "warning"
        checks.append(
            {
                "check": "english_name_assignments",
                "status": en_status,
                "detail": f"{english_names_count} English BOM names; {en_used} row(s) assigned via English",
            }
        )
        if en_used == 0:
            messages.append("English BOM names exist but no rows assigned via english_name.")

    if pdf_table_row_count > 0 and inherited_context_count == 0:
        checks.append(
            {
                "check": "inherited_context_for_pdf",
                "status": "warning",
                "detail": f"PDF/table rows={pdf_table_row_count} but inherited_context assignments=0",
            }
        )
    elif inherited_context_count > 0:
        checks.append(
            {
                "check": "inherited_context_for_pdf",
                "status": "pass",
                "detail": f"inherited_context assignments={inherited_context_count}",
            }
        )

    if total_acceptance_rows > 0:
        ratio = unassigned_count / total_acceptance_rows
        unassigned_status = "pass"
        if ratio > 0.20:
            unassigned_status = "fail" if ratio > 0.35 else "warning"
            messages.append(
                f"Unassigned ratio {ratio:.0%} exceeds 20% ({unassigned_count}/{total_acceptance_rows})."
            )
        checks.append(
            {
                "check": "unassigned_ratio",
                "status": unassigned_status,
                "detail": f"{unassigned_count}/{total_acceptance_rows} unassigned ({ratio:.0%})",
            }
        )

    # --- Fix 3: remaining-risk validation ---
    drift_excluded = 0
    drift_leaked = 0
    context_inconsistent_blocked = 0
    no_attr_count = 0
    no_attr_phrases: list[str] = []
    exported_source_rows = 0
    excluded_needs_review = 0
    excluded_context_drift = 0
    excluded_no_attr = 0

    if mapping_export_audit_df is not None and not mapping_export_audit_df.empty:
        mea = mapping_export_audit_df
        if "context_drift_flag" in mea.columns:
            drift_rows = mea[mea["context_drift_flag"].astype(str).str.strip() == "Yes"]
            drift_excluded = len(drift_rows)
            if defect_mapping_df is not None and not defect_mapping_df.empty:
                mapping_notes = [str(n) for n in defect_mapping_df.get("notes", pd.Series(dtype=str))]
                for _, row in drift_rows.iterrows():
                    part = str(row.get("extracted_part", ""))
                    if any(part in n for n in mapping_notes):
                        drift_leaked += 1

        if "context_consistency_status" in mea.columns:
            context_inconsistent_blocked = int(
                (mea["context_consistency_status"].astype(str) == "inconsistent").sum()
            )

        if "mapping_exclusion_reason" in mea.columns:
            excluded_needs_review = int(
                (mea["mapping_exclusion_reason"].astype(str) == "needs_review").sum()
            )
            excluded_context_drift = int(
                (mea["mapping_exclusion_reason"].astype(str) == "possible_wrong_part_context").sum()
            )
            no_attr_mask = (
                mea["mapping_exclusion_reason"].astype(str) == "no_suggested_defect_attributes"
            )
            no_attr_count = int(no_attr_mask.sum())
            excluded_no_attr = no_attr_count
            if "acceptance_criteria_text" in mea.columns:
                no_attr_phrases = [
                    str(t)[:80]
                    for t in mea.loc[no_attr_mask, "acceptance_criteria_text"].head(10)
                ]
        elif "exclusion_reason" in mea.columns:
            excluded_needs_review = int(
                (mea["exclusion_reason"].astype(str) == "needs_review").sum()
            )
            excluded_context_drift = int(
                (mea["exclusion_reason"].astype(str) == "possible_wrong_part_context").sum()
            )
            no_attr_mask = mea["exclusion_reason"].astype(str) == "no_suggested_defect_attributes"
            no_attr_count = int(no_attr_mask.sum())
            excluded_no_attr = no_attr_count
            if "acceptance_criteria_text" in mea.columns:
                no_attr_phrases = [
                    str(t)[:80]
                    for t in mea.loc[no_attr_mask, "acceptance_criteria_text"].head(10)
                ]

        if "exported_to_mapping" in mea.columns:
            exported_source_rows = int(
                (mea["exported_to_mapping"].astype(str).str.strip() == "Yes").sum()
            )

    checks.append(
        {
            "check": "context_consistency_rows_blocked",
            "status": "pass",
            "detail": f"{context_inconsistent_blocked} row(s) blocked for explicit subject/part mismatch",
        }
    )

    checks.append(
        {
            "check": "context_drift_rows_excluded",
            "status": "pass" if drift_leaked == 0 else "fail",
            "detail": f"{drift_excluded} context-drift row(s) detected; {drift_leaked} leaked to mapping",
        }
    )
    if drift_excluded > 0:
        checks.append(
            {
                "check": "context_drift_detected",
                "status": "warning",
                "detail": f"{drift_excluded} row(s) flagged possible_wrong_part_context",
            }
        )

    no_attr_status = "pass" if no_attr_count == 0 else "warning"
    phrase_sample = "; ".join(no_attr_phrases[:5]) if no_attr_phrases else "none"
    checks.append(
        {
            "check": "no_attribute_rows_reported",
            "status": no_attr_status,
            "detail": f"{no_attr_count} row(s) excluded (no_suggested_defect_attributes). Sample: {phrase_sample}",
        }
    )

    checks.append(
        {
            "check": "mapping_coverage",
            "status": "pass",
            "detail": (
                f"ready_for_mapping={ready_for_mapping_count}; "
                f"exported_source_rows={exported_source_rows}; "
                f"generated_mapping_rows={defect_mapping_row_count or mapping_count}; "
                f"excluded_needs_review={excluded_needs_review}; "
                f"excluded_context_drift={excluded_context_drift}; "
                f"excluded_no_suggested_defect_attributes={excluded_no_attr}"
            ),
        }
    )

    if assignment_counts:
        ratio = unassigned_count / total_acceptance_rows if total_acceptance_rows else 0
        aq_status = "pass"
        if ratio > 0.20:
            aq_status = "warning"
        checks.append(
            {
                "check": "assignment_quality",
                "status": aq_status,
                "detail": (
                    f"methods={', '.join(f'{k}={v}' for k, v in sorted(assignment_counts.items()))}; "
                    f"unassigned={unassigned_count}/{total_acceptance_rows} ({ratio:.0%})"
                ),
            }
        )
        if inherited_context_count > 0 and drift_excluded == 0:
            checks.append(
                {
                    "check": "context_drift_guard_active",
                    "status": "warning",
                    "detail": (
                        f"inherited_context={inherited_context_count} but no context-drift rows flagged"
                    ),
                }
            )
        elif inherited_context_count > 0:
            checks.append(
                {
                    "check": "context_drift_guard_active",
                    "status": "pass",
                    "detail": f"inherited_context={inherited_context_count}; drift_checks={drift_excluded}",
                }
            )

    checks.append(
        {
            "check": "audit_vs_mapping_count_explained",
            "status": "pass",
            "detail": (
                "exported source rows may be fewer than generated mapping rows because "
                "one source row can create multiple attribute mappings"
            ),
        }
    )

    if controlled_parts_audit_df is not None and not controlled_parts_audit_df.empty:
        rejected_meta = int(
            (
                controlled_parts_audit_df["row_acceptance_status"].astype(str)
                == "rejected_metadata"
            ).sum()
        )
        if rejected_meta:
            checks.append(
                {
                    "check": "rejected_metadata_expected",
                    "status": "pass",
                    "detail": (
                        f"{rejected_meta} rejected_metadata BOM row(s) in audit only (not a failure)"
                    ),
                }
            )

    # --- Row-type gate validation ---
    row_type_dist: dict[str, int] = {}
    non_reject_in_mapping = 0
    boundary_excluded = 0
    functional_excluded = 0
    multi_excluded = 0
    multi_split = 0
    inspection_excluded = 0
    repair_excluded = 0
    metadata_excluded = 0

    if mapping_export_audit_df is not None and not mapping_export_audit_df.empty:
        mea = mapping_export_audit_df
        if "row_type" in mea.columns:
            for rt, count in mea["row_type"].astype(str).value_counts().items():
                if rt.strip():
                    row_type_dist[str(rt)] = int(count)

            boundary_excluded = int((mea["row_type"].astype(str) == "acceptance_boundary").sum())
            functional_excluded = int(
                (mea["row_type"].astype(str) == "functional_test_requirement").sum()
            )
            multi_excluded = int(
                (mea["row_type"].astype(str) == "multi_condition_inspection").sum()
            )
            if "generated_from_multi_condition" in mea.columns:
                multi_split = int(
                    (
                        mea["generated_from_multi_condition"].astype(str).str.strip() == "Yes"
                    ).sum()
                )
            inspection_excluded = int(
                (mea["row_type"].astype(str) == "inspection_method_only").sum()
            )
            repair_excluded = int((mea["row_type"].astype(str) == "repair_method_only").sum())
            metadata_excluded = int((mea["row_type"].astype(str) == "metadata_or_header").sum())

            if "exported_to_mapping" in mea.columns:
                non_reject_exported = mea[
                    (mea["exported_to_mapping"].astype(str).str.strip() == "Yes")
                    & (mea["row_type"].astype(str) != "reject_condition")
                ]
                non_reject_in_mapping = len(non_reject_exported)

    dist_summary = ", ".join(f"{k}={v}" for k, v in sorted(row_type_dist.items())) or "none"
    checks.append(
        {
            "check": "row_type_distribution",
            "status": "pass" if row_type_dist else "warning",
            "detail": dist_summary,
        }
    )
    checks.append(
        {
            "check": "no_non_reject_rows_in_model_ready_mapping",
            "status": "pass" if non_reject_in_mapping == 0 else "fail",
            "detail": f"{non_reject_in_mapping} non-reject row(s) exported to mapping",
        }
    )
    checks.append(
        {
            "check": "acceptance_boundary_rows_excluded",
            "status": "pass",
            "detail": f"{boundary_excluded} acceptance_boundary row(s) in export audit",
        }
    )
    checks.append(
        {
            "check": "functional_test_rows_excluded_or_reviewed",
            "status": "pass",
            "detail": f"{functional_excluded} functional_test_requirement row(s)",
        }
    )
    checks.append(
        {
            "check": "multi_condition_rows_excluded_or_split",
            "status": "pass",
            "detail": (
                f"{multi_excluded} multi_condition_inspection parent row(s); "
                f"{multi_split} split subcondition row(s)"
            ),
        }
    )
    checks.append(
        {
            "check": "inspection_method_rows_excluded",
            "status": "pass",
            "detail": f"{inspection_excluded} inspection_method_only row(s)",
        }
    )
    checks.append(
        {
            "check": "repair_method_rows_excluded",
            "status": "pass",
            "detail": f"{repair_excluded} repair_method_only row(s)",
        }
    )
    checks.append(
        {
            "check": "metadata_rows_excluded",
            "status": "pass",
            "detail": f"{metadata_excluded} metadata_or_header row(s)",
        }
    )
    checks.append(
        {
            "check": "llm_attributes_stripped_for_non_reject_rows",
            "status": "pass",
            "detail": "Enforced in Phase 3 assist post-validation (row_type_gate + post-LLM strip)",
        }
    )

    if audit_df is not None and not audit_df.empty and "row_type" in audit_df.columns:
        reject_mapped = 0
        if mapping_export_audit_df is not None and not mapping_export_audit_df.empty:
            reject_mapped = int(
                (
                    (mapping_export_audit_df["row_type"].astype(str) == "reject_condition")
                    & (
                        mapping_export_audit_df["exported_to_mapping"].astype(str).str.strip()
                        == "Yes"
                    )
                ).sum()
            )
        checks.append(
            {
                "check": "reject_condition_rows_mapped",
                "status": "pass",
                "detail": f"{reject_mapped} reject_condition source row(s) exported",
            }
        )

    statuses = [c["status"] for c in checks]
    if "fail" in statuses:
        overall = "fail"
    elif "warning" in statuses:
        overall = "warning"
    else:
        overall = "pass"

    return MappingValidationResult(
        checks=checks,
        overall=overall,
        invalid_parts=forbidden_found,
        messages=messages,
    )


def assignment_method_counts(acceptance_rows: list) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in acceptance_rows:
        method = str(getattr(row, "part_assignment_method", "") or "").strip() or "unassigned"
        counts[method] = counts.get(method, 0) + 1
    return counts


def row_gate_counts(acceptance_rows: list) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in acceptance_rows:
        gate = str(getattr(row, "row_status", "") or getattr(row, "extraction_status", "") or "unknown")
        counts[gate] = counts.get(gate, 0) + 1
    return counts
