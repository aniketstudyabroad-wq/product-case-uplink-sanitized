"""
Product Case Transfer — local Streamlit prototype.

Upload a product ZIP, generate defect-state mappings, resolve unresolved rows, export CSVs.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.acceptance_extraction_pipeline import (  # noqa: E402
    acceptance_extraction_audit_to_dataframe,
    count_rows_by_status,
    row_classification_summary_to_dataframe,
    semantic_field_audit_to_dataframe,
    skipped_rows_audit_to_dataframe,
)
from src.bom_part_dictionary import (  # noqa: E402
    bom_part_dictionary_to_dataframe,
    build_bom_part_dictionary,
    count_assignments_by_method,
    part_assignment_audit_to_dataframe,
    resolve_english_column_detected,
)
from src.document_inventory import (  # noqa: E402
    acceptance_criteria_rows_to_dataframe,
    acceptance_rows_to_dataframe,
    bom_rows_to_dataframe,
    build_reman_inventory_from_zip_bytes,
    classified_files_to_dataframe,
    filter_files_by_variant,
    filter_inventory_by_variant,
    variant_acceptance_extraction_status,
)
from src.csv_generator import (  # noqa: E402
    generate_phase2_drafts,
    save_phase2_drafts_to_outputs,
)
from src.llm_defect_mapper import (  # noqa: E402
    DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OPENAI_MODEL,
    assist_rows_with_llm,
    llm_assist_results_to_dataframe,
    select_rows_for_llm_assist,
)
from src.mapping_review import (  # noqa: E402
    ALLOWED_REVIEWER_DECISIONS,
    PHASE3_FILTER_OPTIONS,
    apply_llm_assist_to_review_table,
    build_phase3_review_table,
    compute_phase3_status,
    count_exported_source_rows,
    count_unresolved_rows,
    generate_reviewed_additions,
    merge_reviewed_additions,
    validate_phase3_pipeline,
    validate_phase3_review_table,
)
from src.schema_validator import validate_phase2_drafts  # noqa: E402

st.set_page_config(
    page_title="Product Case Transfer",
    page_icon="📦",
    layout="wide",
)

OUTPUTS_DIR = ROOT / "outputs"

DOCUMENT_TYPE_ORDER = [
    "Bill of Material",
    "Acceptance Criteria",
    "Cleaning Method",
    "End-of-Line Test",
    "Product Definition",
    "Other",
]

PHASE3_VISIBLE_COLUMNS = [
    "review_id",
    "part",
    "acceptance_criteria_text",
    "row_type",
    "exclusion_reason",
    "llm_suggested_defect_state",
    "llm_suggested_attributes",
    "assist_source",
    "llm_contradiction_flag",
    "reviewer_decision",
    "approved_defect_state",
    "approved_defect_attributes",
    "reviewer_notes",
]

def _primary_variant_options(inventory) -> list[str]:
    variants = sorted(
        {v.product_variant for v in inventory.product_variants},
        key=lambda x: (x == "Unassigned", x),
    )
    return [v for v in variants if v != "Unassigned"] or list(variants)


def _document_type_counts_df(files) -> pd.DataFrame:
    type_counts: dict[str, int] = {t: 0 for t in DOCUMENT_TYPE_ORDER}
    for f in files:
        key = f.detected_type if f.detected_type in type_counts else "Other"
        type_counts[key] = type_counts.get(key, 0) + 1
    return pd.DataFrame(
        [{"document_type": doc_type, "file_count": int(type_counts[doc_type])} for doc_type in DOCUMENT_TYPE_ORDER]
    )


def _compute_variant_availability(inventory) -> dict[str, dict[str, int | bool]]:
    stats: dict[str, dict[str, int | bool]] = {}
    for summary in inventory.product_variants:
        variant = summary.product_variant
        variant_files = [
            f for f in inventory.files if (f.product_variant or "Unassigned") == variant
        ]
        bom_rows = len(filter_inventory_by_variant(inventory.bom_rows, variant))
        acceptance_rows = len(filter_inventory_by_variant(inventory.acceptance_rows, variant))
        extraction_status = variant_acceptance_extraction_status(
            inventory.files, inventory.acceptance_rows, variant
        )
        stats[variant] = {
            "has_bom_xlsx": any(
                f.detected_type == "Bill of Material" and f.extension == ".xlsx" for f in variant_files
            ),
            "has_acceptance_xlsx": any(
                f.detected_type == "Acceptance Criteria" and f.extension == ".xlsx" for f in variant_files
            ),
            "has_acceptance_pdf": any(
                f.is_acceptance_criteria_candidate and f.extension == ".pdf" for f in variant_files
            ),
            "bom_rows_extracted": bom_rows,
            "acceptance_rows_extracted": acceptance_rows,
            "acceptance_extraction_status": extraction_status,
        }
    return stats


def _pick_default_variant(options: list[str], stats: dict[str, dict]) -> str:
    def _rows(key: str, field: str) -> int:
        return int(stats.get(key, {}).get(field, 0) or 0)

    both = [
        v
        for v in options
        if _rows(v, "bom_rows_extracted") > 0 and _rows(v, "acceptance_rows_extracted") > 0
    ]
    if both:
        return sorted(both)[0]
    bom_only = [v for v in options if _rows(v, "bom_rows_extracted") > 0]
    if bom_only:
        return sorted(bom_only)[0]
    acceptance_only = [v for v in options if _rows(v, "acceptance_rows_extracted") > 0]
    if acceptance_only:
        return sorted(acceptance_only)[0]
    return options[0] if options else ""


def _variant_has_extractable_tables(selected: str, stats: dict[str, dict]) -> bool:
    s = stats.get(selected, {})
    return int(s.get("bom_rows_extracted", 0) or 0) > 0 or int(
        s.get("acceptance_rows_extracted", 0) or 0
    ) > 0


def _csv_zip_bytes(files: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in files.items():
            if df is not None and not df.empty:
                zf.writestr(name, df.to_csv(index=False))
    return buf.getvalue()


def _merge_review_edits(full_df: pd.DataFrame, edited_visible: pd.DataFrame) -> pd.DataFrame:
    """Apply data_editor changes from visible columns back onto the full review table."""
    updated = full_df.copy()
    key_cols = ["review_id"]
    for _, vis_row in edited_visible.iterrows():
        rid = str(vis_row.get("review_id", "")).strip()
        mask = updated["review_id"].astype(str).str.strip() == rid
        if not mask.any():
            continue
        idx = updated.index[mask][0]
        for col in PHASE3_VISIBLE_COLUMNS:
            if col in vis_row.index and col not in key_cols:
                updated.at[idx, col] = vis_row[col]
    return updated


def _render_blocking_pdf_warnings(inventory) -> None:
    for pdf_file in inventory.files:
        if not pdf_file.is_acceptance_criteria_candidate or pdf_file.extension != ".pdf":
            continue
        if pdf_file.extraction_status == "no_rows":
            st.warning(
                f'PDF "{pdf_file.path}" found but no acceptance rows were extracted. '
                "Manual review required."
            )
        elif pdf_file.extraction_status == "failed":
            st.error(
                f'PDF "{pdf_file.path}" could not be extracted: {pdf_file.extraction_note}'
            )


def _render_diagnostics_expander(
    inventory,
    selected: str,
    variant_stats: dict,
    bom_dictionary_df: pd.DataFrame,
    bom_filtered,
    acceptance_filtered,
    semantic_audit_df: pd.DataFrame,
    extraction_audit_df: pd.DataFrame,
    skipped_audit_df: pd.DataFrame,
    part_assignment_audit_df: pd.DataFrame,
    row_gate_df: pd.DataFrame,
    status_counts: dict,
    assignment_counts: dict,
    english_name_assignments: int,
    unassigned_count: int,
    variant_english_detected: bool,
) -> None:
    with st.expander("Diagnostics & extraction details", expanded=False):
        st.markdown("**ZIP extraction summary**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ZIP entries", inventory.total_zip_entries)
        c2.metric("Classified files", len(inventory.files))
        c3.metric("Product variants", len(inventory.product_variants))
        c4.metric("Rows needing review", inventory.rows_needing_review)

        st.dataframe(_document_type_counts_df(inventory.files), use_container_width=True, hide_index=True)

        if inventory.product_variants:
            rows = []
            for v in inventory.product_variants:
                s = variant_stats.get(v.product_variant, {})
                rows.append(
                    {
                        "product_variant": v.product_variant,
                        "product_family": v.product_family,
                        "bom_rows": int(s.get("bom_rows_extracted", 0) or 0),
                        "acceptance_rows": int(s.get("acceptance_rows_extracted", 0) or 0),
                        "status": s.get("acceptance_extraction_status", ""),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("**ZIP file inventory**")
        st.dataframe(
            classified_files_to_dataframe(inventory.files),
            use_container_width=True,
            hide_index=True,
        )

        if inventory.bom_column_detection_notes:
            st.caption("BOM column detection")
            for note in inventory.bom_column_detection_notes:
                st.write(note)

        if not variant_english_detected:
            st.warning("English BOM column was not detected.")
        st.markdown("**BOM controlled part dictionary**")
        if bom_dictionary_df.empty:
            st.info("No BOM rows for this variant.")
        else:
            st.dataframe(bom_dictionary_df, use_container_width=True, hide_index=True)

        st.caption(
            f"BOM parts: **{len(bom_dictionary_df)}** · "
            f"ready_for_mapping: **{status_counts.get('ready_for_mapping', 0)}** · "
            f"unassigned: **{unassigned_count}** · "
            f"English assignments: **{english_name_assignments}**"
        )

        tab_sem, tab_extract, tab_skip, tab_part, tab_gate = st.tabs(
            ["Semantic fields", "Extraction", "Skipped", "Part assignment", "Row gates"]
        )
        with tab_sem:
            st.dataframe(semantic_audit_df, use_container_width=True, hide_index=True)
        with tab_extract:
            st.dataframe(extraction_audit_df, use_container_width=True, hide_index=True)
        with tab_skip:
            st.dataframe(skipped_audit_df, use_container_width=True, hide_index=True)
        with tab_part:
            st.dataframe(part_assignment_audit_df, use_container_width=True, hide_index=True)
        with tab_gate:
            st.dataframe(row_gate_df, use_container_width=True, hide_index=True)

        bom_df = bom_rows_to_dataframe(bom_filtered)
        acceptance_df = acceptance_criteria_rows_to_dataframe(acceptance_filtered)
        acceptance_detail_df = acceptance_rows_to_dataframe(acceptance_filtered)

        st.markdown("**Draft source tables**")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.dataframe(bom_df.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Download draft BOM",
                data=bom_df.to_csv(index=False).encode("utf-8"),
                file_name=f"draft_bom_{selected}.csv",
                mime="text/csv",
                disabled=bom_df.empty,
                key=f"diag_dl_bom_{selected}",
            )
        with dl2:
            st.dataframe(acceptance_df.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Download acceptance rows",
                data=acceptance_df.to_csv(index=False).encode("utf-8"),
                file_name=f"acceptance_criteria_rows_{selected}.csv",
                mime="text/csv",
                disabled=acceptance_df.empty,
                key=f"diag_dl_ac_{selected}",
            )
        with st.expander("Detailed extraction fields", expanded=False):
            st.dataframe(acceptance_detail_df, use_container_width=True, hide_index=True)


def _render_phase2_advanced(phase2_result, inventory, dl_disabled: bool) -> None:
    with st.expander("Mapping diagnostics & audit tables", expanded=False):
        validation = validate_phase2_drafts(
            phase2_result.part_input_df,
            phase2_result.defect_mapping_df,
            phase2_result.audit_df,
        )
        st.markdown(
            f"**Validation:** {validation.overall.upper()} — "
            f"{phase2_result.acceptance_rows_parsed} parsed, "
            f"{phase2_result.condition_rows_detected} conditions, "
            f"{phase2_result.defect_states_generated} defect states, "
            f"{phase2_result.unique_parts} parts"
        )
        st.dataframe(pd.DataFrame(validation.checks), use_container_width=True, hide_index=True)

        tab_pi, tab_audit, tab_val = st.tabs(
            ["part_input_data", "Translation audit", "Mapping validation"]
        )
        with tab_pi:
            st.dataframe(phase2_result.part_input_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download draft_part_input_data.csv",
                data=phase2_result.part_input_df.to_csv(index=False).encode("utf-8"),
                file_name="draft_part_input_data.csv",
                mime="text/csv",
                disabled=phase2_result.part_input_df.empty or dl_disabled,
                key="dl_part_input_adv",
            )
        with tab_audit:
            st.dataframe(phase2_result.audit_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download draft_translation_audit.csv",
                data=phase2_result.audit_df.to_csv(index=False).encode("utf-8"),
                file_name="draft_translation_audit.csv",
                mime="text/csv",
                disabled=phase2_result.audit_df.empty,
                key="dl_audit_adv",
            )
        with tab_val:
            st.dataframe(phase2_result.validation_df, use_container_width=True, hide_index=True)

        for msg in inventory.parse_warnings:
            if any(
                token in msg
                for token in (
                    "part assignment failed",
                    "matched the controlled BOM",
                    "Duplicate Description",
                    "low-confidence text",
                    "repair-method-only",
                )
            ):
                st.warning(msg)


def main() -> None:
    st.title("Product Case Transfer")
    st.caption("Upload ZIP → generate mapping → resolve unresolved rows → export CSVs")

    with st.sidebar:
        st.markdown("**About**")
        st.markdown(
            "Maps remanufacturing acceptance criteria to framework defect states. "
            "Keyword mapping is draft-only; human review required before model use."
        )
        st.divider()
        st.markdown(f"**Outputs:** `{OUTPUTS_DIR}`")

    uploaded = st.file_uploader(
        "Upload product ZIP",
        type=["zip"],
        accept_multiple_files=False,
        key="product_zip_uploader",
    )
    if uploaded is None:
        st.info("Upload a product ZIP (e.g. Starter.zip) to begin.")
        return

    if "inventory" not in st.session_state or st.session_state.get("zip_name") != uploaded.name:
        with st.spinner("Reading ZIP and extracting BOM / acceptance criteria…"):
            inventory = build_reman_inventory_from_zip_bytes(uploaded.name, uploaded.getvalue())
        st.session_state["inventory"] = inventory
        st.session_state["zip_name"] = uploaded.name
        st.session_state.pop("selected_variant", None)
        st.session_state.pop("phase2_variant", None)
        for key in list(st.session_state.keys()):
            if (
                str(key).startswith("phase2_")
                or str(key).startswith("phase3_")
                or str(key).startswith("review_")
                or str(key).startswith("approved_")
                or str(key).startswith("llm_review_")
                or str(key).startswith("llm_processed_")
                or str(key).startswith("llm_raw_")
            ):
                st.session_state.pop(key, None)
    else:
        inventory = st.session_state["inventory"]

    if inventory.parse_warnings:
        for msg in inventory.parse_warnings:
            st.error(msg)

    variant_stats = _compute_variant_availability(inventory)
    options = _primary_variant_options(inventory)
    if not options:
        st.warning("No product variants detected.")
        st.stop()

    prev = st.session_state.get("selected_variant")
    default_variant = prev if prev in options else _pick_default_variant(options, variant_stats)
    st.session_state["selected_variant"] = default_variant

    selected = st.selectbox(
        "Product variant",
        options=options,
        index=options.index(default_variant),
        help="Select the variant to map. Defaults to the first variant with BOM and acceptance data.",
    )
    st.session_state["selected_variant"] = selected

    bom_filtered = filter_inventory_by_variant(inventory.bom_rows, selected)
    acceptance_filtered = filter_inventory_by_variant(inventory.acceptance_rows, selected)

    if not _variant_has_extractable_tables(selected, variant_stats):
        st.info("This variant has no extractable BOM or acceptance-criteria rows.")
    else:
        variant_status = variant_stats.get(selected, {}).get("acceptance_extraction_status", "")
        if variant_status == "Acceptance criteria present but not machine-extracted":
            st.warning(
                f"Variant **{selected}**: acceptance files found but rows were not machine-extracted."
            )

    _render_blocking_pdf_warnings(inventory)

    variant_english_detected = resolve_english_column_detected(
        bom_filtered,
        inventory.bom_column_detection_notes,
        selected,
    )
    bom_dictionary = build_bom_part_dictionary(
        bom_filtered,
        parse_notes=inventory.bom_column_detection_notes,
        english_column_detected=variant_english_detected,
    )
    bom_dictionary_df = bom_part_dictionary_to_dataframe(bom_dictionary)
    semantic_source_audits = [
        a for a in inventory.semantic_field_audits if selected in a.source_file
    ]
    semantic_audit_df = semantic_field_audit_to_dataframe(semantic_source_audits)
    extraction_audit_df = acceptance_extraction_audit_to_dataframe(acceptance_filtered)
    skipped_audit_df = skipped_rows_audit_to_dataframe(
        [s for s in inventory.skipped_rows if selected in s.get("source_file", "")]
    )
    part_assignment_audit_df = part_assignment_audit_to_dataframe(acceptance_filtered)
    status_counts = count_rows_by_status(acceptance_filtered)
    assignment_counts = count_assignments_by_method(acceptance_filtered)
    english_name_assignments = assignment_counts.get("english_name", 0) + assignment_counts.get(
        "fuzzy_english", 0
    )
    unassigned_count = assignment_counts.get("unassigned", 0)
    row_gate_df = row_classification_summary_to_dataframe(acceptance_filtered)

    acceptance_row_count = len(acceptance_filtered)
    needs_review_count = sum(1 for r in acceptance_filtered if r.needs_review == "Yes")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Acceptance rows", acceptance_row_count)
    s2.metric("BOM parts", len(bom_dictionary_df))
    s3.metric("Unassigned parts", unassigned_count)
    s4.metric("Extraction flags", needs_review_count, help="Rows flagged needs_review in extraction")

    _render_diagnostics_expander(
        inventory,
        selected,
        variant_stats,
        bom_dictionary_df,
        bom_filtered,
        acceptance_filtered,
        semantic_audit_df,
        extraction_audit_df,
        skipped_audit_df,
        part_assignment_audit_df,
        row_gate_df,
        status_counts,
        assignment_counts,
        english_name_assignments,
        unassigned_count,
        variant_english_detected,
    )

    st.divider()
    st.subheader("Generate mapping")

    phase2_key = f"phase2_{selected}"
    can_generate = bool(bom_filtered) or bool(acceptance_filtered)

    if st.button(
        "Generate mapping",
        type="primary",
        disabled=not can_generate,
        key="phase2_generate_btn",
    ):
        with st.spinner("Generating defect-state mapping and part inputs…"):
            phase2_result = generate_phase2_drafts(
                bom_filtered,
                acceptance_filtered,
                bom_dictionary=build_bom_part_dictionary(
                    bom_filtered,
                    parse_notes=inventory.bom_column_detection_notes,
                    english_column_detected=variant_english_detected,
                ),
                bom_rejected_rows=[
                    r
                    for r in inventory.bom_rejected_audit_rows
                    if selected in r.get("source_file", "")
                ],
                english_column_detected=variant_english_detected,
            )
        st.session_state[phase2_key] = phase2_result
        st.session_state["phase2_variant"] = selected
        for suffix in ("review", "filter", "assist_raw", "additions", "merged"):
            st.session_state.pop(f"phase3_{suffix}_{selected}", None)
        if not phase2_result.invalid_parts_in_outputs:
            written = save_phase2_drafts_to_outputs(phase2_result, OUTPUTS_DIR, selected)
            st.session_state[f"phase2_saved_{selected}"] = written

    phase2_result = st.session_state.get(phase2_key)
    if phase2_result is None or st.session_state.get("phase2_variant") != selected:
        if not can_generate:
            st.info("No BOM or acceptance data for this variant.")
        return

    mapping_export_audit_df = phase2_result.mapping_export_audit_df
    mapped_rows = len(phase2_result.defect_mapping_df)
    unresolved_rows = count_unresolved_rows(mapping_export_audit_df)
    exported_source_rows = count_exported_source_rows(mapping_export_audit_df)

    m1, m2, m3 = st.columns(3)
    m1.metric("Mapped rows", mapped_rows)
    m2.metric("Source rows exported", exported_source_rows)
    m3.metric("Unresolved rows", unresolved_rows)

    dl_disabled = bool(phase2_result.invalid_parts_in_outputs)
    if phase2_result.invalid_parts_in_outputs:
        st.error(
            "Invalid part names in outputs: "
            + ", ".join(phase2_result.invalid_parts_in_outputs[:12])
        )
    elif phase2_result.mapping_validation_passed:
        st.success("Mapping validation passed for controlled part names.")
    else:
        st.warning("Mapping validation reported issues — review before use.")

    phase3_merged_key = f"phase3_merged_{selected}"
    merged_df = st.session_state.get(phase3_merged_key)
    final_mapping_df = (
        merged_df
        if merged_df is not None and not merged_df.empty
        else phase2_result.defect_mapping_df
    )

    st.markdown("**Defect state mapping**")
    st.dataframe(final_mapping_df, use_container_width=True, hide_index=True, height=320)

    bundle_files = {
        "draft_part_input_data.csv": phase2_result.part_input_df,
        "defect_state_mapping.csv": final_mapping_df,
    }
    dl_col1, dl_col2, dl_col3 = st.columns(3)
    with dl_col1:
        st.download_button(
            "Download mapping CSV",
            data=final_mapping_df.to_csv(index=False).encode("utf-8"),
            file_name="defect_state_mapping.csv",
            mime="text/csv",
            disabled=final_mapping_df.empty or dl_disabled,
            key="dl_defect_mapping_main",
        )
    with dl_col2:
        st.download_button(
            "Download part_input CSV",
            data=phase2_result.part_input_df.to_csv(index=False).encode("utf-8"),
            file_name="draft_part_input_data.csv",
            mime="text/csv",
            disabled=phase2_result.part_input_df.empty or dl_disabled,
            key="dl_part_input_main",
        )
    with dl_col3:
        st.download_button(
            "Download CSV bundle (zip)",
            data=_csv_zip_bytes(bundle_files),
            file_name=f"mapping_bundle_{selected}.zip",
            mime="application/zip",
            disabled=final_mapping_df.empty or dl_disabled,
            key="dl_bundle_main",
        )

    saved_paths = st.session_state.get(f"phase2_saved_{selected}")
    if saved_paths:
        st.caption(f"Auto-saved {len(saved_paths)} draft file(s) to `{OUTPUTS_DIR}`.")

    _render_phase2_advanced(phase2_result, inventory, dl_disabled)

    # ---- Resolve unresolved rows -------------------------------------------
    st.divider()
    st.subheader("Resolve unresolved rows")
    st.caption(
        "Review rows Phase 2 could not export. Optional LLM assist suggests fixes but never auto-approves."
    )

    phase3_review_key = f"phase3_review_{selected}"
    phase3_assist_raw_key = f"phase3_assist_raw_{selected}"
    phase3_additions_key = f"phase3_additions_{selected}"

    row_filter = "Unresolved rows only"
    with st.expander("Advanced review filters", expanded=False):
        row_filter = st.selectbox(
            "Review row filter",
            options=PHASE3_FILTER_OPTIONS,
            index=0,
            key=f"phase3_row_filter_{selected}",
        )

    existing_review = st.session_state.get(phase3_review_key)
    review_df = build_phase3_review_table(
        mapping_export_audit_df,
        phase2_result.audit_df,
        filter_mode=row_filter,
        existing_df=existing_review,
    )
    st.session_state[phase3_review_key] = review_df

    if review_df.empty:
        st.success("No unresolved rows for the current filter — mapping is complete for this scope.")
        return

    phase3_status = compute_phase3_status(review_df)
    status_icons = {"Not started": "⚪", "In review": "🟡", "Ready": "🟢", "Blocked": "🔴"}
    st.markdown(f"**Review status:** {status_icons.get(phase3_status, '')} {phase3_status}")

    assist_ids = st.multiselect(
        "Rows for LLM assist",
        options=review_df["review_id"].astype(str).tolist(),
        key=f"phase3_assist_select_{selected}",
        placeholder="Select one or more review IDs",
    )

    llm_col1, llm_col2 = st.columns([1, 3])
    with llm_col1:
        run_assist_clicked = st.button(
            "Run LLM on selected",
            disabled=not assist_ids,
            key=f"phase3_run_llm_{selected}",
        )
    with llm_col2:
        st.caption("Defaults to Ollama local. Open provider settings below if needed.")

    llm_provider = "Ollama local"
    api_key_input = ""
    ollama_endpoint = DEFAULT_OLLAMA_ENDPOINT
    model_name = DEFAULT_OLLAMA_MODEL
    max_rows = min(5, len(review_df))

    with st.expander("LLM provider settings", expanded=False):
        llm_provider = st.radio(
            "Provider",
            options=["Ollama local", "OpenAI API"],
            horizontal=True,
            key=f"phase3_llm_provider_{selected}",
        )
        max_rows = st.number_input(
            "Max rows per run",
            min_value=1,
            max_value=50,
            value=min(5, len(review_df)),
            step=1,
            key=f"phase3_max_rows_{selected}",
        )
        if llm_provider == "OpenAI API":
            api_key_input = st.text_input("OpenAI API key", type="password")
            model_name = st.text_input("Model", value=DEFAULT_OPENAI_MODEL, key=f"phase3_openai_model_{selected}")
        else:
            ollama_endpoint = st.text_input("Ollama endpoint", value=DEFAULT_OLLAMA_ENDPOINT)
            model_name = st.text_input("Model", value=DEFAULT_OLLAMA_MODEL, key=f"phase3_ollama_model_{selected}")

    if run_assist_clicked:
        if llm_provider == "OpenAI API" and not api_key_input.strip():
            st.error("Enter an OpenAI API key in LLM provider settings.")
        else:
            assist_rows = select_rows_for_llm_assist(review_df, assist_ids, int(max_rows))
            default_model = DEFAULT_OPENAI_MODEL if llm_provider == "OpenAI API" else DEFAULT_OLLAMA_MODEL
            with st.spinner(f"Running LLM assist on {len(assist_rows)} row(s)…"):
                assist_results = assist_rows_with_llm(
                    assist_rows,
                    llm_provider,
                    model_name.strip() or default_model,
                    limit=int(max_rows),
                    api_key=api_key_input.strip() if llm_provider == "OpenAI API" else "",
                    ollama_endpoint=ollama_endpoint.strip() or DEFAULT_OLLAMA_ENDPOINT,
                )
            st.session_state[phase3_assist_raw_key] = llm_assist_results_to_dataframe(assist_results)
            st.session_state[phase3_review_key] = apply_llm_assist_to_review_table(
                st.session_state[phase3_review_key],
                assist_results,
            )
            st.session_state.pop(phase3_additions_key, None)
            st.session_state.pop(phase3_merged_key, None)
            ok_count = sum(1 for r in assist_results if not str(r.get("error", "")).strip())
            if ok_count == 0 and assist_results:
                st.error(str(assist_results[0].get("error", "LLM assist failed")))
            elif ok_count > 0:
                st.success(f"LLM assist complete for {ok_count} row(s). Set reviewer decisions below.")
            st.rerun()

    review_df = st.session_state.get(phase3_review_key, review_df)
    visible_cols = [c for c in PHASE3_VISIBLE_COLUMNS if c in review_df.columns]
    display_df = review_df[visible_cols].copy()

    edited_visible = st.data_editor(
        display_df,
        column_config={
            "review_id": st.column_config.TextColumn("ID", disabled=True),
            "part": st.column_config.TextColumn("part", disabled=True),
            "acceptance_criteria_text": st.column_config.TextColumn(
                "acceptance_criteria", disabled=True, width="large"
            ),
            "row_type": st.column_config.TextColumn("row_type", disabled=True),
            "exclusion_reason": st.column_config.TextColumn("exclusion_reason", disabled=True),
            "llm_suggested_defect_state": st.column_config.TextColumn(
                "llm_defect_state", disabled=True
            ),
            "llm_suggested_attributes": st.column_config.TextColumn(
                "llm_attributes", disabled=True
            ),
            "assist_source": st.column_config.TextColumn("assist_source", disabled=True),
            "llm_contradiction_flag": st.column_config.TextColumn(
                "contradiction", disabled=True
            ),
            "reviewer_decision": st.column_config.SelectboxColumn(
                "decision",
                options=ALLOWED_REVIEWER_DECISIONS,
                required=False,
            ),
            "approved_defect_state": st.column_config.TextColumn("approved_state"),
            "approved_defect_attributes": st.column_config.TextColumn(
                "approved_attributes",
                help="Comma-separated fixed attributes",
            ),
            "reviewer_notes": st.column_config.TextColumn("notes"),
        },
        hide_index=True,
        use_container_width=True,
        num_rows="fixed",
        key=f"phase3_review_editor_{selected}",
    )
    edited_review = _merge_review_edits(review_df, edited_visible)
    st.session_state[phase3_review_key] = edited_review

    with st.expander("Full review row details (all columns)", expanded=False):
        st.dataframe(edited_review, use_container_width=True, hide_index=True)
        assist_raw_df = st.session_state.get(phase3_assist_raw_key)
        if assist_raw_df is not None and not assist_raw_df.empty:
            st.markdown("**Raw LLM responses**")
            st.dataframe(assist_raw_df, use_container_width=True, hide_index=True)

    rv = validate_phase3_review_table(edited_review)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Unresolved in view", rv.review_rows)
    r2.metric("Pending decision", rv.pending_decisions)
    r3.metric("Ready to include", rv.includable_rows)
    r4.metric("Invalid attributes", rv.invalid_attribute_rows)

    phase3_status = compute_phase3_status(edited_review)
    export_enabled = rv.includable_rows >= 1 and phase3_status != "Blocked"

    if phase3_status == "Blocked":
        st.error("Fix invalid approve/edit attributes before applying to final mapping.")

    apply_col1, apply_col2 = st.columns([1, 2])
    with apply_col1:
        if st.button(
            "Apply approved to final mapping",
            type="primary",
            disabled=not export_enabled,
            key=f"apply_phase3_{selected}",
        ):
            additions_result = generate_reviewed_additions(edited_review)
            st.session_state[phase3_additions_key] = additions_result
            if additions_result.errors and additions_result.additions_df.empty:
                for err in additions_result.errors:
                    st.error(err)
            elif additions_result.additions_df.empty:
                st.warning("No rows to add.")
            else:
                merged_df, duplicates_removed = merge_reviewed_additions(
                    phase2_result.defect_mapping_df,
                    additions_result.additions_df,
                )
                st.session_state[phase3_merged_key] = merged_df
                st.success(
                    f"Final mapping updated: {len(merged_df)} rows "
                    f"({duplicates_removed} duplicate(s) skipped)."
                )
                st.rerun()
    with apply_col2:
        if st.button("Clear review decisions", key=f"reset_phase3_review_{selected}"):
            for suffix in ("review", "assist_raw", "additions", "merged"):
                st.session_state.pop(f"phase3_{suffix}_{selected}", None)
            st.rerun()

    additions_result = st.session_state.get(phase3_additions_key)
    additions_df = additions_result.additions_df if additions_result else None
    merged_df = st.session_state.get(phase3_merged_key)

    with st.expander("Phase 3 validation checks", expanded=False):
        pipeline_validation = validate_phase3_pipeline(
            phase2_result.defect_mapping_df,
            mapping_export_audit_df,
            edited_review,
            additions_df,
            merged_df,
        )
        st.dataframe(pd.DataFrame(pipeline_validation.checks), use_container_width=True, hide_index=True)


main()
