"""
Unified extraction contract: schema columns, row gates, and extraction status.
"""

from __future__ import annotations

from typing import Literal

UNIFIED_ROW_SCHEMA = [
    "product_variant",
    "source_file",
    "source_type",
    "source_sheet",
    "source_page",
    "source_row",
    "raw_row_text",
    "raw_part_candidate",
    "part",
    "canonical_part_original",
    "part_display_name_en",
    "part_number",
    "bom_number",
    "acceptance_criteria_text",
    "repair_method_text",
    "inspection_method_text",
    "notes_text",
    "row_classification",
    "classification_confidence",
    "classification_reason",
    "extraction_status",
    "needs_review",
    "extraction_note",
    "part_assignment_method",
    "part_assignment_confidence",
    "part_assignment_note",
    "inherited_from_source_row",
    "ambiguous_match_candidates",
]

RowGateStatus = Literal[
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
]

ExtractionStatus = Literal[
    "extracted",
    "assigned",
    "unassigned",
    "skipped",
    "failed",
    "unsupported",
]

# Backward-compatible alias used by LLM path
READY_FOR_LLM_ALIAS = "ready_for_mapping"
