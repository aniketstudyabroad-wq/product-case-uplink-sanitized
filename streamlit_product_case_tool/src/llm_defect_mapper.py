"""
Primary LLM defect-state inference via OpenAI API or local Ollama.
LLM first, human approval second. API keys are not persisted to disk.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from src.acceptance_classifier import (
    CLASSIFICATION_ACCEPTANCE,
    CLASSIFICATION_INSPECTION,
    CLASSIFICATION_PART_HEADING,
    CLASSIFICATION_REJECT,
    MISSING_ACCEPTANCE_CRITERIA_REASON,
    build_llm_source_text,
    build_llm_source_text_from_row,
    get_acceptance_criteria_text,
    get_repair_method_text,
    has_acceptance_criteria_for_llm,
)
from src.bom_part_dictionary import UNASSIGNED_REVIEW_REQUIRED
from src.row_type_classifier import (
    apply_row_type_post_llm_validation,
    classify_row_type_fields,
)

ALLOWED_DEFECT_ATTRIBUTES = [
    "material_loss",
    "surface_wear",
    "crack_fracture",
    "dimensional_deviation",
    "deformation_distortion",
    "contamination_deposit",
    "seizure_motion_impairment",
    "broken_feature",
    "structural_section",
    "rotating_surface",
    "flow_surface",
    "bore_seat",
    "interface_joint",
    "fastening_feature",
    "sensing_feature",
]

DEFECT_ATTRIBUTE_DEFINITIONS: dict[str, str] = {
    "material_loss": "defect involves loss of material or section",
    "surface_wear": (
        "defect involves wear, scoring, fretting, abrasion, pitting, burrs, or rough surface"
    ),
    "crack_fracture": "defect involves crack, fracture, or rupture",
    "deformation_distortion": (
        "defect involves bending, warping, distortion, or runout-type geometry change"
    ),
    "broken_feature": (
        "discrete local feature is broken, chipped, missing, or physically damaged"
    ),
    "seizure_motion_impairment": (
        "defect involves seizure, stuck motion, restricted movement, or non-rotation"
    ),
    "dimensional_deviation": (
        "defect primarily involves out-of-limit size, position, clearance, tolerance, "
        "diameter, length, or runout"
    ),
    "contamination_deposit": (
        "defect is caused by fouling, deposits, dirt, residue, foreign material, corrosion, "
        "grease, or contamination"
    ),
    "structural_section": "affected zone is a load-bearing or housing-critical section",
    "interface_joint": "affected zone is a mating, sealing, mounting, or joint interface",
    "bore_seat": "affected zone is a bore, seat, journal, or locating feature",
    "rotating_surface": "affected zone is a rotating or balance-sensitive surface",
    "flow_surface": "affected zone is a gas, air, or fluid path geometry or finish",
    "fastening_feature": (
        "affected zone is a thread, boss, hole, bolt, screw, or fastening feature"
    ),
    "sensing_feature": (
        "affected zone is a sensor seat, probe bore, or measurement interface"
    ),
}

ASSIST_LLM_TEMPERATURE = 0.0
ASSIST_LLM_TOP_P = 0.1
ASSIST_LLM_SEED = 42

CONTAMINATION_ASSIST_TERMS = (
    "residue",
    "remaining residue",
    "residue after cleaning",
    "previous material",
    "material from previous brush cable",
    "material from the previous brush cable",
    "previous brush cable",
    "foreign material",
    "deposit",
    "dirt",
    "grease",
    "contamination",
    "corrosion",
    "rust",
)

EXPLICIT_BREAKAGE_TERMS = (
    "broken",
    "chipped",
    "missing",
    "snapped",
    "fractured",
    "damaged",
)

# (keywords longest-first within rule, defect_state, attributes) — first match wins
ASSIST_RULE_PATTERNS: list[tuple[list[str], str, list[str]]] = [
    (
        [
            "material from the previous brush cable",
            "material from previous brush cable",
            "previous brush cable",
            "residue after cleaning",
            "remaining residue",
            "previous material",
            "foreign material",
            "residue",
            "deposit",
            "dirt",
            "grease",
            "contamination",
        ],
        "residue / foreign material present",
        ["contamination_deposit"],
    ),
    (["corrosion", "rust"], "corrosion present", ["contamination_deposit"]),
    (
        ["crack", "cracked", "fracture", "rupture"],
        "crack present",
        ["crack_fracture"],
    ),
    (
        [
            "excessive wear",
            "rough surface",
            "abrasion",
            "fretting",
            "pitting",
            "scoring",
            "burr",
            "wear",
            "worn",
        ],
        "wear / surface damage present",
        ["surface_wear"],
    ),
    (
        ["material loss", "missing material", "loss of material"],
        "material loss present",
        ["material_loss"],
    ),
    (
        ["deformation", "bent", "distorted", "warped", "runout"],
        "deformation present",
        ["deformation_distortion"],
    ),
    (
        [
            "out of dimension",
            "out of tolerance",
            "measurement limit",
            "clearance",
            "diameter",
            "length",
        ],
        "dimensional deviation present",
        ["dimensional_deviation"],
    ),
    (
        ["damaged thread", "stripped thread", "broken thread"],
        "thread damaged",
        ["broken_feature", "fastening_feature"],
    ),
    (
        ["damaged teeth", "broken tooth", "broken teeth", "teeth damage"],
        "tooth / teeth damaged",
        ["broken_feature"],
    ),
    (
        ["stuck", "seized", "does not rotate", "restricted movement"],
        "motion impairment present",
        ["seizure_motion_impairment"],
    ),
]

ALLOWED_CONFIDENCE = {"High", "Medium", "Low"}

SOURCE_BASIS_VALUES = [
    "Explicit defect wording",
    "Inferred from acceptance requirement",
    "Visual-only or insufficient text",
    "Part heading or non-defect text",
]

LLM_RAW_OUTPUT_COLUMNS = [
    "part",
    "acceptance_criteria_text",
    "repair_method_text",
    "source_text",
    "rule_based_defect_state",
    "rule_based_attributes",
    "llm_inferred_defect_state",
    "llm_defect_attributes",
    "llm_confidence",
    "llm_needs_review",
    "llm_source_basis",
    "llm_reason",
    "validation_warnings",
    "error",
    "product_variant",
    "source_file",
    "source_row",
]

LLM_ASSIST_RAW_OUTPUT_COLUMNS = [
    "part",
    "acceptance_criteria_text",
    "row_type",
    "row_type_confidence",
    "automatic_mapping_allowed",
    "exclusion_reason",
    "current_suggested_defect_state",
    "current_suggested_attributes",
    "llm_suggested_defect_state",
    "llm_suggested_attributes",
    "llm_assist_reason",
    "llm_remain_review_only",
    "assist_source",
    "rule_override_applied",
    "llm_contradiction_flag",
    "contradiction_reason",
    "attribute_definition_used",
    "validation_warnings",
    "error",
    "product_variant",
    "source_file",
    "source_row",
]

RowFilterMode = Literal[
    "All extracted acceptance rows with text",
    "Selected product variant only",
    "Only rows not yet processed by LLM",
]

Phase3Status = Literal["Not started", "In review", "Ready", "Blocked"]

LLMProvider = Literal["OpenAI API", "Ollama local"]

DEFAULT_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


@dataclass
class LlmEligibilityDebug:
    total_acceptance_rows: int
    rows_with_text: int
    part_heading_rows: int
    visual_only_rows: int
    acceptance_reject_rows: int
    already_processed: int
    eligible_under_filter: int
    blank_text_rows: int


def _normalize_compare(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def row_key(part: str, source_text: str, source_file: str = "", source_row: str = "") -> str:
    return f"{source_file}\0{source_row}\0{part.strip().lower()}\0{source_text.strip().lower()}"


def _get_field(row: Any, *names: str) -> str:
    for name in names:
        if isinstance(row, dict):
            val = row.get(name)
        elif hasattr(row, name):
            val = getattr(row, name)
        elif hasattr(row, "get"):
            val = row.get(name)
        else:
            val = None
        if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
            return str(val).strip()
    return ""


def build_combined_source_text(row: Any) -> str:
    """LLM source_text: Acceptance Criteria Description only (not repair methods)."""
    return build_llm_source_text_from_row(row)


def has_useful_text(row: Any) -> bool:
    """True when Acceptance Criteria Description is present for LLM inference."""
    return has_acceptance_criteria_for_llm(row)


def _row_classification(row: Any) -> str:
    return _get_field(row, "row_classification")


def _variant_matches(row: Any, selected_variant: str | None) -> bool:
    if not selected_variant:
        return True
    return _get_field(row, "product_variant") == selected_variant


def is_eligible_for_llm_inference(
    row: Any,
    selected_variant: str | None = None,
    processed_keys: set[str] | None = None,
    *,
    skip_processed: bool = False,
) -> bool:
    """
    Eligibility: variant match + nonblank Acceptance Criteria Description.
    Repair method text alone does not qualify.
    """
    if not _variant_matches(row, selected_variant):
        return False
    if not has_acceptance_criteria_for_llm(row):
        return False
    assigned_part = _get_field(row, "part_name", "part")
    if not assigned_part or assigned_part == UNASSIGNED_REVIEW_REQUIRED:
        return False
    row_status = _get_field(row, "row_status")
    if row_status and row_status not in ("ready_for_mapping", "ready_for_llm"):
        return False
    if skip_processed and processed_keys:
        record = row_to_llm_record(row)
        key = row_key(
            record["part"],
            record["source_text"],
            record["source_file"],
            record["source_row"],
        )
        if key in processed_keys:
            return False
    return True


def row_to_llm_record(row: Any, audit_lookup: dict[str, dict] | None = None) -> dict[str, Any]:
    """Normalize acceptance or audit row into an LLM input record."""
    acceptance_text = get_acceptance_criteria_text(row)
    repair_text = get_repair_method_text(row)
    source_text = build_llm_source_text(acceptance_text)
    source_file = _get_field(row, "source_file")
    source_row = _get_field(row, "source_row")
    part = _get_field(row, "part_name", "extracted_part", "part", "part_context")

    rule_state = _get_field(row, "suggested_defect_state", "rule_based_defect_state")
    rule_attrs = _get_field(row, "suggested_defect_attributes", "rule_based_attributes")

    if audit_lookup:
        audit_key = f"{source_file}\0{source_row}"
        audit_row = audit_lookup.get(audit_key)
        if audit_row:
            if not acceptance_text:
                acceptance_text = get_acceptance_criteria_text(audit_row)
                source_text = build_llm_source_text(acceptance_text)
            if not repair_text:
                repair_text = get_repair_method_text(audit_row)
            if not rule_state:
                rule_state = str(audit_row.get("suggested_defect_state", "")).strip()
            if not rule_attrs:
                rule_attrs = str(audit_row.get("suggested_defect_attributes", "")).strip()

    return {
        "product_variant": _get_field(row, "product_variant"),
        "source_file": source_file,
        "source_sheet": _get_field(row, "source_sheet"),
        "source_row": source_row,
        "source_type": _get_field(row, "source_type") or "excel_acceptance_criteria",
        "source_page": _get_field(row, "source_page") or _get_field(row, "source_sheet"),
        "part": part,
        "assigned_part": part,
        "part_number": _get_field(row, "part_number"),
        "canonical_part_original": _get_field(row, "canonical_part_original"),
        "raw_part_candidate": _get_field(row, "raw_part_candidate"),
        "acceptance_criteria_text": acceptance_text,
        "repair_method_text": repair_text,
        "source_text": source_text,
        "extraction_note": _get_field(row, "extraction_note"),
        "part_assignment_method": _get_field(row, "part_assignment_method"),
        "rule_based_defect_state": rule_state,
        "rule_based_attributes": rule_attrs,
        "row_classification": _row_classification(row),
    }


def _build_audit_lookup(audit_df) -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    if audit_df is None or audit_df.empty:
        return lookup
    for _, row in audit_df.iterrows():
        key = f"{row.get('source_file', '')}\0{row.get('source_row', '')}"
        lookup[key] = row.to_dict()
    return lookup


def _iter_source_rows(acceptance_rows: list | None, audit_df):
    """Yield rows from acceptance extraction first, then audit fallback."""
    if acceptance_rows:
        for row in acceptance_rows:
            yield row
        return
    if audit_df is not None and not audit_df.empty:
        for _, row in audit_df.iterrows():
            yield row


def compute_llm_eligibility_debug(
    acceptance_rows: list | None,
    audit_df,
    mode: RowFilterMode,
    selected_variant: str | None,
    processed_keys: set[str] | None,
    limit: int,
) -> LlmEligibilityDebug:
    processed_keys = processed_keys or set()
    skip_processed = mode == "Only rows not yet processed by LLM"
    variant_filter = selected_variant if mode == "Selected product variant only" else selected_variant

    total = 0
    with_text = 0
    part_heading = 0
    visual_only = 0
    accept_reject = 0
    blank_text = 0
    already_processed = 0
    eligible = 0

    for row in _iter_source_rows(acceptance_rows, audit_df):
        total += 1
        if not has_useful_text(row):
            blank_text += 1
            continue
        with_text += 1

        classification = _row_classification(row)
        if classification == CLASSIFICATION_PART_HEADING:
            part_heading += 1
        elif classification == CLASSIFICATION_INSPECTION:
            visual_only += 1
        elif classification in (CLASSIFICATION_ACCEPTANCE, CLASSIFICATION_REJECT):
            accept_reject += 1

        record = row_to_llm_record(row)
        key = row_key(record["part"], record["source_text"], record["source_file"], record["source_row"])
        if key in processed_keys:
            already_processed += 1

        if is_eligible_for_llm_inference(
            row,
            variant_filter,
            processed_keys,
            skip_processed=skip_processed,
        ):
            eligible += 1

    eligible_under_filter = min(eligible, limit) if eligible else 0

    return LlmEligibilityDebug(
        total_acceptance_rows=total,
        rows_with_text=with_text,
        part_heading_rows=part_heading,
        visual_only_rows=visual_only,
        acceptance_reject_rows=accept_reject,
        already_processed=already_processed,
        eligible_under_filter=eligible_under_filter if eligible else 0,
        blank_text_rows=blank_text,
    )


def select_rows_for_llm(
    acceptance_rows: list | None,
    audit_df,
    mode: RowFilterMode,
    selected_variant: str | None,
    processed_keys: set[str] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Select acceptance rows for primary LLM inference (relaxed eligibility)."""
    processed_keys = processed_keys or set()
    skip_processed = mode == "Only rows not yet processed by LLM"
    variant_filter = selected_variant if mode == "Selected product variant only" else selected_variant
    audit_lookup = _build_audit_lookup(audit_df)

    candidates: list[dict[str, Any]] = []
    for row in _iter_source_rows(acceptance_rows, audit_df):
        if not is_eligible_for_llm_inference(
            row,
            variant_filter,
            processed_keys,
            skip_processed=skip_processed,
        ):
            continue
        candidates.append(row_to_llm_record(row, audit_lookup))

    return candidates[: max(1, limit)]


LLM_SOURCE_PREVIEW_COLUMNS = [
    "source_file",
    "source_type",
    "source_page",
    "part",
    "acceptance_criteria_text",
    "repair_method_text",
    "source_text_sent_to_llm",
    "extraction_note",
    "llm_eligible",
    "ineligible_reason",
]


def build_llm_source_preview_table(
    acceptance_rows: list | None,
    audit_df,
    mode: RowFilterMode,
    selected_variant: str | None,
    processed_keys: set[str] | None,
    limit: int,
):
    """Debug table showing exactly what text would be sent to the LLM."""
    import pandas as pd

    processed_keys = processed_keys or set()
    skip_processed = mode == "Only rows not yet processed by LLM"
    variant_filter = selected_variant if mode == "Selected product variant only" else selected_variant
    records: list[dict[str, str]] = []

    for row in _iter_source_rows(acceptance_rows, audit_df):
        record = row_to_llm_record(row)
        part = record["part"]
        acceptance_text = record["acceptance_criteria_text"]
        repair_text = record["repair_method_text"]
        source_text = record["source_text"]
        eligible = is_eligible_for_llm_inference(
            row,
            variant_filter,
            processed_keys,
            skip_processed=skip_processed,
        )
        reason = ""
        if not acceptance_text.strip():
            reason = MISSING_ACCEPTANCE_CRITERIA_REASON
        elif part == UNASSIGNED_REVIEW_REQUIRED:
            reason = "Part not assigned from BOM dictionary"
        elif not eligible:
            if skip_processed:
                key = row_key(
                    record["part"],
                    record["source_text"],
                    record["source_file"],
                    record["source_row"],
                )
                if key in processed_keys:
                    reason = "Already processed by LLM"
            if not reason and variant_filter and not _variant_matches(row, variant_filter):
                reason = "Variant filter excluded row"

        records.append(
            {
                "source_file": record["source_file"],
                "source_type": record["source_type"],
                "source_page": record["source_page"],
                "part": part,
                "acceptance_criteria_text": acceptance_text,
                "repair_method_text": repair_text,
                "source_text_sent_to_llm": source_text,
                "extraction_note": record.get("extraction_note", ""),
                "llm_eligible": "Yes" if eligible else "No",
                "ineligible_reason": reason,
            }
        )

    if not records:
        return pd.DataFrame(columns=LLM_SOURCE_PREVIEW_COLUMNS)

    preview = pd.DataFrame(records)
    eligible_df = preview[preview["llm_eligible"] == "Yes"]
    if not eligible_df.empty:
        return eligible_df.head(limit)[LLM_SOURCE_PREVIEW_COLUMNS]
    return preview.head(limit)[LLM_SOURCE_PREVIEW_COLUMNS]


def format_no_eligible_rows_message(
    debug: LlmEligibilityDebug,
    selected_variant: str | None,
    acceptance_rows: list | None,
    audit_df,
) -> str:
    """Detailed diagnostic when no rows are eligible."""
    lines = [
        f"**Selected variant:** {selected_variant or '(all variants)'}",
        f"**Total acceptance rows extracted:** {debug.total_acceptance_rows}",
        f"**Rows with blank combined text:** {debug.blank_text_rows}",
        f"**Rows with useful text:** {debug.rows_with_text}",
        f"**Already processed by LLM:** {debug.already_processed}",
    ]

    if acceptance_rows and len(acceptance_rows) > 0:
        sample = acceptance_rows[:5]
        lines.append("**Sample rows (first 5):**")
        for i, row in enumerate(sample, 1):
            if isinstance(row, dict):
                part = row.get("part_name") or row.get("extracted_part", "")
                ac = row.get("acceptance_criteria_text") or row.get("raw_defect_criterion_text", "")
                repair = row.get("repair_method_text", "")
            else:
                part = getattr(row, "part_name", "")
                ac = getattr(row, "acceptance_criteria_text", "") or getattr(
                    row, "raw_defect_criterion_text", ""
                )
                repair = getattr(row, "repair_method_text", "")
            source = build_llm_source_text_from_row(row)
            lines.append(
                f"  {i}. part=`{part}` acceptance=`{ac}` repair=`{repair}` llm_source=`{source}`"
            )
    elif audit_df is not None and not audit_df.empty:
        lines.append(f"**Available audit columns:** {', '.join(audit_df.columns.astype(str))}")
        lines.append("**Sample audit rows (first 5):**")
        for i, (_, row) in enumerate(audit_df.head(5).iterrows(), 1):
            lines.append(
                f"  {i}. part=`{row.get('extracted_part', '')}` "
                f"text=`{row.get('extracted_text', '')}` "
                f"class=`{row.get('row_classification', '')}`"
            )
    else:
        lines.append("**No acceptance rows or audit data available.** Generate Phase 2 drafts first.")

    return "\n\n".join(lines)


def build_llm_prompt(
    part: str,
    source_text: str,
    rule_based_state: str = "",
    rule_based_attrs: str = "",
    canonical_part_original: str = "",
    part_number: str = "",
) -> str:
    """Build strict defect-mapping prompt (shared by OpenAI and Ollama)."""
    attrs_list = ", ".join(ALLOWED_DEFECT_ATTRIBUTES)
    rule_hint = ""
    if rule_based_state or rule_based_attrs:
        rule_hint = (
            f"\nOptional rule-based context (supporting only, may be wrong): "
            f'state="{rule_based_state}", attributes="{rule_based_attrs}"'
        )

    bom_context = ""
    if part_number:
        bom_context += f'\nBOM part number: "{part_number}"'
    if canonical_part_original and canonical_part_original.strip().lower() != part.strip().lower():
        bom_context += f'\nBOM original part name: "{canonical_part_original}"'

    return f"""You are the primary translator of remanufacturing acceptance criteria into defect-state mappings for a circular economy framework.

You are given the Acceptance Criteria description only. Infer the opposite defect state that would violate this acceptance criterion. Do not infer from repair method instructions.

The part has already been assigned from the BOM-controlled dictionary. Do not rename the part. Infer only the defect state and fixed defect attributes from the acceptance criterion.

Assigned part (BOM-controlled): "{part}"{bom_context}
Acceptance Criteria description: "{source_text}"{rule_hint}

Rules:
- Infer defect_state and defect_attributes only from the Acceptance Criteria description above.
- If the text states what must be acceptable, infer the violated condition that would cause rejection.
- Example: "No crack, pitting, deformation, material loss allowed." -> crack present (crack_fracture), pitting (surface_wear or material_loss), deformation (deformation_distortion), material loss (material_loss).
- Example: "The coil need to meet the insulation resistance requirements as the OE." -> insulation resistance below OE requirement (electrical/functional nonconformance). If no fixed defect attribute matches, use unmapped_terms and confidence "Low" instead of inventing attributes.
- defect_attributes must ONLY use values from this allowed list: {attrs_list}
- Do not invent attributes outside the allowed list.
- If the text is only a part name or section heading, return defect_attributes as [], confidence "Low", needs_review true, source_basis "Part heading or non-defect text".
- If the text is visual-only or lacks technical defect information, return defect_attributes as [], confidence "Low", needs_review true, source_basis "Visual-only or insufficient text".
- inferred_defect_state must be a short cleaned label from the defect/condition meaning, NOT the part name.
- Always set needs_review to true because engineering approval is required.
- Return JSON only with this exact schema:
{{
  "part": "string",
  "source_text": "string",
  "inferred_defect_state": "string",
  "defect_attributes": ["string"],
  "confidence": "High|Medium|Low",
  "needs_review": true,
  "reason": "string",
  "source_basis": "Explicit defect wording|Inferred from acceptance requirement|Visual-only or insufficient text|Part heading or non-defect text",
  "unmapped_terms": ["string"]
}}"""


def _parse_json_from_text(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())
        raise


def validate_llm_mapping(mapping: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Clean LLM mapping. Always forces needs_review=true."""
    warnings: list[str] = []
    cleaned = dict(mapping)

    attrs = cleaned.get("defect_attributes") or []
    if not isinstance(attrs, list):
        attrs = [str(attrs)]
    attrs = [str(a).strip() for a in attrs if str(a).strip()]

    valid_attrs: list[str] = []
    invalid_attrs: list[str] = []
    for a in attrs:
        if a in ALLOWED_DEFECT_ATTRIBUTES:
            valid_attrs.append(a)
        else:
            invalid_attrs.append(a)

    unmapped = cleaned.get("unmapped_terms") or []
    if not isinstance(unmapped, list):
        unmapped = [str(unmapped)]
    unmapped = [str(u).strip() for u in unmapped if str(u).strip()]

    if invalid_attrs:
        warnings.append(f"Removed invalid attributes: {', '.join(invalid_attrs)}")
        unmapped = list(dict.fromkeys([*unmapped, *invalid_attrs]))
        cleaned["confidence"] = "Low"

    cleaned["defect_attributes"] = valid_attrs
    cleaned["unmapped_terms"] = unmapped

    inferred = str(cleaned.get("inferred_defect_state", "")).strip()
    if not inferred:
        warnings.append("inferred_defect_state is blank.")

    if not valid_attrs:
        warnings.append("No valid defect_attributes returned.")

    conf = str(cleaned.get("confidence", "Low")).strip()
    if conf not in ALLOWED_CONFIDENCE:
        warnings.append(f"Invalid confidence '{conf}' — set to Low.")
        cleaned["confidence"] = "Low"
    else:
        cleaned["confidence"] = conf

    basis = str(cleaned.get("source_basis", "")).strip()
    if basis not in SOURCE_BASIS_VALUES:
        cleaned["source_basis"] = "Inferred from acceptance requirement"

    cleaned["needs_review"] = True

    return cleaned, warnings


def _get_requests():
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "requests package is not installed. Run: pip install requests"
        ) from exc
    return requests


def _rule_context_from_dict(rule_based_context: dict[str, str] | None) -> tuple[str, str]:
    if not rule_based_context:
        return "", ""
    state = str(
        rule_based_context.get("rule_based_defect_state")
        or rule_based_context.get("state")
        or ""
    ).strip()
    attrs = str(
        rule_based_context.get("rule_based_attributes")
        or rule_based_context.get("attrs")
        or ""
    ).strip()
    return state, attrs


def _friendly_ollama_error(exc: Exception, response_text: str = "") -> str:
    msg = str(exc).lower()
    combined = f"{msg} {response_text}".lower()
    connection_error = False
    try:
        import requests

        connection_error = isinstance(exc, requests.exceptions.ConnectionError)
    except ImportError:
        pass
    if connection_error or "connection" in msg or "refused" in msg:
        return "Ollama is not running. Open PowerShell and run: ollama serve"
    if "not found" in combined and "model" in combined:
        return "Model not found. Run: ollama pull qwen2.5:7b"
    if isinstance(exc, json.JSONDecodeError):
        return "Local model returned invalid JSON. Try qwen2.5:7b or process fewer rows."
    if "invalid json" in msg:
        return "Local model returned invalid JSON. Try qwen2.5:7b or process fewer rows."
    return str(exc)


def call_ollama_mapper(
    model_name: str,
    endpoint: str,
    part: str,
    source_text: str,
    rule_based_context: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Call local Ollama /api/generate and return cleaned mapping dict."""
    requests = _get_requests()
    rule_state, rule_attrs = _rule_context_from_dict(rule_based_context)
    canonical = ""
    part_number = ""
    if rule_based_context:
        canonical = str(rule_based_context.get("canonical_part_original", "")).strip()
        part_number = str(rule_based_context.get("part_number", "")).strip()
    prompt = build_llm_prompt(
        part, source_text, rule_state, rule_attrs, canonical, part_number
    )

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }

    try:
        response = requests.post(endpoint, json=payload, timeout=180)
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            "Ollama is not running. Start it with: ollama serve"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ConnectionError(_friendly_ollama_error(exc)) from exc

    response_text = response.text or ""

    if response.status_code == 404 or (
        response.status_code >= 400 and "not found" in response_text.lower()
    ):
        raise ValueError("Model not found. Run: ollama pull qwen2.5:7b")

    if not response.ok:
        raise RuntimeError(_friendly_ollama_error(RuntimeError(response_text), response_text))

    try:
        body = response.json()
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Ollama returned invalid JSON. Try a stronger model or reduce row batch size."
        ) from exc

    content = body.get("response", "")
    if not content:
        raise ValueError(
            "Ollama returned invalid JSON. Try a stronger model or reduce row batch size."
        )

    try:
        raw = _parse_json_from_text(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Ollama returned invalid JSON. Try a stronger model or reduce row batch size."
        ) from exc

    raw.setdefault("part", part)
    raw.setdefault("source_text", source_text)
    cleaned, warnings = validate_llm_mapping(raw)
    cleaned["_validation_warnings"] = warnings
    return cleaned


def call_llm_mapper(
    api_key: str,
    model_name: str,
    part: str,
    source_text: str,
    rule_based_state: str = "",
    rule_based_attrs: str = "",
    canonical_part_original: str = "",
    part_number: str = "",
) -> dict[str, Any]:
    """Call OpenAI API and return cleaned mapping dict."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package is not installed. Run: pip install openai") from exc

    client = OpenAI(api_key=api_key)
    prompt = build_llm_prompt(
        part,
        source_text,
        rule_based_state,
        rule_based_attrs,
        canonical_part_original,
        part_number,
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a remanufacturing acceptance-criteria translation assistant. "
                    "Respond with JSON only. Always set needs_review to true."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    content = response.choices[0].message.content or "{}"
    raw = _parse_json_from_text(content)
    raw.setdefault("part", part)
    raw.setdefault("source_text", source_text)
    cleaned, warnings = validate_llm_mapping(raw)
    cleaned["_validation_warnings"] = warnings
    return cleaned


def _apply_mapping_to_result(base: dict[str, Any], mapping: dict[str, Any]) -> dict[str, Any]:
    warnings = mapping.pop("_validation_warnings", [])
    attrs = mapping.get("defect_attributes") or []
    base.update(
        {
            "llm_inferred_defect_state": str(mapping.get("inferred_defect_state", "")).strip(),
            "llm_defect_attributes": ", ".join(attrs) if isinstance(attrs, list) else str(attrs),
            "llm_confidence": str(mapping.get("confidence", "Low")),
            "llm_needs_review": "Yes",
            "llm_source_basis": str(mapping.get("source_basis", "")),
            "llm_reason": str(mapping.get("reason", "")),
            "validation_warnings": "; ".join(warnings),
        }
    )
    return base


def map_rows_with_llm(
    rows: list[dict[str, Any]],
    provider: LLMProvider,
    model_name: str,
    limit: int | None = None,
    api_key: str = "",
    ollama_endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
) -> list[dict[str, Any]]:
    """Process rows with OpenAI or Ollama. Row-level errors captured; app does not crash."""
    results: list[dict[str, Any]] = []
    batch = rows[:limit] if limit else rows

    for row in batch:
        part = str(row.get("part", "")).strip()
        source_text = str(row.get("source_text", "")).strip()
        rule_state = str(row.get("rule_based_defect_state", "")).strip()
        rule_attrs = str(row.get("rule_based_attributes", "")).strip()
        rule_context = {
            "rule_based_defect_state": rule_state,
            "rule_based_attributes": rule_attrs,
            "canonical_part_original": str(row.get("canonical_part_original", "")).strip(),
            "part_number": str(row.get("part_number", "")).strip(),
        }

        acceptance_text = str(row.get("acceptance_criteria_text", "")).strip() or source_text
        repair_text = str(row.get("repair_method_text", "")).strip()

        base = {
            "part": part,
            "acceptance_criteria_text": acceptance_text,
            "repair_method_text": repair_text,
            "source_text": source_text,
            "source_type": str(row.get("source_type", "")).strip(),
            "source_page": str(row.get("source_page", "")).strip(),
            "extraction_note": str(row.get("extraction_note", "")).strip(),
            "rule_based_defect_state": rule_state,
            "rule_based_attributes": rule_attrs,
            "llm_inferred_defect_state": "",
            "llm_defect_attributes": "",
            "llm_confidence": "",
            "llm_needs_review": "Yes",
            "llm_source_basis": "",
            "llm_reason": "",
            "validation_warnings": "",
            "error": "",
            "product_variant": str(row.get("product_variant", "")).strip(),
            "source_file": str(row.get("source_file", "")).strip(),
            "source_row": str(row.get("source_row", "")).strip(),
        }

        if provider == "OpenAI API" and (not api_key or not api_key.strip()):
            base["error"] = "API key is missing."
            results.append(base)
            continue

        if not source_text:
            base["error"] = MISSING_ACCEPTANCE_CRITERIA_REASON
            base["llm_reason"] = MISSING_ACCEPTANCE_CRITERIA_REASON
            results.append(base)
            continue

        try:
            if provider == "Ollama local":
                mapping = call_ollama_mapper(
                    model_name,
                    ollama_endpoint,
                    part,
                    source_text,
                    rule_context,
                )
            else:
                mapping = call_llm_mapper(
                    api_key,
                    model_name,
                    part,
                    source_text,
                    rule_state,
                    rule_attrs,
                    str(row.get("canonical_part_original", "")).strip(),
                    str(row.get("part_number", "")).strip(),
                )
            _apply_mapping_to_result(base, mapping)
        except Exception as exc:
            if provider == "Ollama local":
                base["error"] = _friendly_ollama_error(exc)
                base["llm_reason"] = base["error"]
            else:
                base["error"] = str(exc)
                base["llm_reason"] = f"LLM call failed: {exc}"

        results.append(base)

    return results


def llm_raw_results_to_dataframe(results: list[dict[str, Any]]):
    """Convert raw LLM API results to DataFrame."""
    import pandas as pd

    if not results:
        return pd.DataFrame(columns=LLM_RAW_OUTPUT_COLUMNS)
    return pd.DataFrame(results)[LLM_RAW_OUTPUT_COLUMNS]


def _normalize_assist_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _keyword_matches_text(keyword: str, normalized: str) -> bool:
    """Match keyword allowing optional article 'the' in acceptance text."""
    if keyword in normalized:
        return True
    collapsed_text = re.sub(r"\bthe\b", "", normalized)
    collapsed_text = re.sub(r"\s+", " ", collapsed_text).strip()
    collapsed_keyword = re.sub(r"\bthe\b", "", keyword)
    collapsed_keyword = re.sub(r"\s+", " ", collapsed_keyword).strip()
    return collapsed_keyword in collapsed_text


def _format_attribute_definitions_for_prompt() -> str:
    lines = []
    for attr in ALLOWED_DEFECT_ATTRIBUTES:
        definition = DEFECT_ATTRIBUTE_DEFINITIONS.get(attr, "")
        lines.append(f"- {attr}: {definition}")
    return "\n".join(lines)


def _text_has_contamination_terms(text: str) -> bool:
    normalized = _normalize_assist_text(text)
    return any(_keyword_matches_text(term, normalized) for term in CONTAMINATION_ASSIST_TERMS)


def _text_has_explicit_breakage_terms(text: str) -> bool:
    normalized = _normalize_assist_text(text)
    return any(term in normalized for term in EXPLICIT_BREAKAGE_TERMS)


def _primary_attribute_definition_note(attributes: list[str]) -> str:
    if not attributes:
        return ""
    primary = attributes[0]
    definition = DEFECT_ATTRIBUTE_DEFINITIONS.get(primary, "")
    return f"{primary}: {definition}" if definition else primary


def try_assist_rule_override(acceptance_text: str) -> dict[str, Any] | None:
    """
    Deterministic Phase 3 assist when acceptance wording matches high-priority patterns.
    Returns a mapping dict or None when no rule applies.
    """
    normalized = _normalize_assist_text(acceptance_text)
    if not normalized:
        return None

    for keywords, defect_state, attributes in ASSIST_RULE_PATTERNS:
        for keyword in sorted(keywords, key=len, reverse=True):
            if _keyword_matches_text(keyword, normalized):
                valid_attrs = [a for a in attributes if a in ALLOWED_DEFECT_ATTRIBUTES]
                if not valid_attrs:
                    continue
                return {
                    "suggested_defect_state": defect_state,
                    "defect_attributes": valid_attrs,
                    "exclusion_explanation": (
                        f"Deterministic assist rule matched '{keyword}' in acceptance criteria."
                    ),
                    "attribute_definition_used": _primary_attribute_definition_note(valid_attrs),
                    "remain_review_only": True,
                    "reason": f"Rule override for pattern '{keyword}'.",
                }
    return None


def apply_assist_contradiction_check(
    acceptance_text: str,
    attributes: list[str],
) -> tuple[list[str], bool, str]:
    """
    Post-LLM sanity check: contamination/residue wording should not map to broken_feature
    unless explicit physical breakage is stated.
    """
    if not attributes:
        return attributes, False, ""

    if "broken_feature" not in attributes:
        return attributes, False, ""

    if not _text_has_contamination_terms(acceptance_text):
        return attributes, False, ""

    if _text_has_explicit_breakage_terms(acceptance_text):
        return attributes, False, ""

    corrected = [a for a in attributes if a != "broken_feature"]
    if "contamination_deposit" not in corrected:
        corrected.append("contamination_deposit")
    reason = (
        "Contamination/residue/foreign-material wording present but LLM suggested "
        "broken_feature without explicit breakage terms; replaced with contamination_deposit."
    )
    return corrected, True, reason


def build_llm_assist_prompt(
    part: str,
    acceptance_text: str,
    exclusion_reason: str = "",
    current_defect_state: str = "",
    current_attributes: str = "",
    canonical_part_original: str = "",
    row_type: str = "",
    row_type_reason: str = "",
) -> str:
    """Prompt for optional Phase 3 assist on unresolved rows only."""
    attribute_definitions = _format_attribute_definitions_for_prompt()
    bom_context = ""
    if canonical_part_original and canonical_part_original.strip().lower() != part.strip().lower():
        bom_context = f'\nBOM original part name: "{canonical_part_original}"'

    return f"""You are assisting a human reviewer resolving remanufacturing acceptance-criteria rows that Phase 2 could not confidently map.

The part is already assigned from the BOM-controlled dictionary. Do NOT rename the part. Do NOT approve the row.

Assigned part (fixed): "{part}"{bom_context}
Acceptance criteria text: "{acceptance_text}"
Deterministic row_type (do not override): "{row_type}"
row_type_reason: "{row_type_reason}"
Phase 2 exclusion reason: "{exclusion_reason}"
Phase 2 suggested defect state: "{current_defect_state}"
Phase 2 suggested attributes: "{current_attributes}"

Allowed defect attributes with definitions:
{attribute_definitions}

Your task:
1. Confirm the deterministic row_type above (return the same row_type value).
2. Explain briefly why Phase 2 likely excluded or flagged this row.
3. Only if row_type is reject_condition: suggest defect_state and defect_attributes.
4. If row_type is acceptance_boundary, functional_test_requirement, inspection_method_only, repair_method_only, metadata_or_header, multi_condition_inspection, or ambiguous_condition: leave defect_attributes empty and explain why review is required.
5. Provide attribute_definition_used when attributes are suggested.
6. Always set remain_review_only to true.

Rules:
- Only suggest defect attributes if row_type is reject_condition.
- If the row is an acceptance boundary, functional test requirement, inspection method, repair method, metadata, or multi-condition list, leave defect_attributes empty and explain why review is required.
- Classify residue, previous material, deposits, dirt, grease, corrosion, contamination, and foreign material as contamination_deposit, NOT broken_feature, unless the text explicitly says a feature is physically broken, missing, snapped, chipped, or damaged.
- broken_feature is only for discrete local features that are broken, chipped, missing, or physically damaged.
- defect_attributes must ONLY use allowed attribute names from the list above.
- Do not override the deterministic row_type gate.
- Always set remain_review_only to true — you never approve rows.
- Return JSON only with this exact schema:
{{
  "part": "string",
  "row_type": "string",
  "exclusion_explanation": "string",
  "suggested_defect_state": "string",
  "defect_attributes": ["string"],
  "attribute_definition_used": "string",
  "remain_review_only": true,
  "reason": "string"
}}"""


def validate_llm_assist_mapping(mapping: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Clean Phase 3 assist output. Never approves rows."""
    warnings: list[str] = []
    cleaned = dict(mapping)

    attrs = cleaned.get("defect_attributes") or []
    if not isinstance(attrs, list):
        attrs = [str(attrs)]
    attrs = [str(a).strip() for a in attrs if str(a).strip()]

    valid_attrs: list[str] = []
    invalid_attrs: list[str] = []
    for attr in attrs:
        if attr in ALLOWED_DEFECT_ATTRIBUTES:
            valid_attrs.append(attr)
        else:
            invalid_attrs.append(attr)

    if invalid_attrs:
        warnings.append(f"Removed invalid attributes: {', '.join(invalid_attrs)}")
        cleaned["confidence"] = "Low"

    cleaned["defect_attributes"] = valid_attrs
    cleaned["remain_review_only"] = True
    cleaned["suggested_defect_state"] = str(cleaned.get("suggested_defect_state", "")).strip()
    cleaned["exclusion_explanation"] = str(
        cleaned.get("exclusion_explanation") or cleaned.get("reason", "")
    ).strip()
    cleaned["attribute_definition_used"] = str(
        cleaned.get("attribute_definition_used", "")
    ).strip()
    if not cleaned["attribute_definition_used"] and valid_attrs:
        cleaned["attribute_definition_used"] = _primary_attribute_definition_note(valid_attrs)

    return cleaned, warnings


def _empty_assist_audit_fields() -> dict[str, str]:
    return {
        "assist_source": "",
        "rule_override_applied": "No",
        "llm_contradiction_flag": "No",
        "contradiction_reason": "",
        "attribute_definition_used": "",
    }


def _apply_assist_mapping_to_result(
    base: dict[str, Any],
    mapping: dict[str, Any],
    *,
    assist_source: str = "llm",
    rule_override_applied: str = "No",
    llm_contradiction_flag: str = "No",
    contradiction_reason: str = "",
) -> dict[str, Any]:
    warnings = mapping.pop("_validation_warnings", [])
    attrs = mapping.get("defect_attributes") or []
    attr_definition = str(mapping.get("attribute_definition_used", "")).strip()
    if not attr_definition and isinstance(attrs, list) and attrs:
        attr_definition = _primary_attribute_definition_note(attrs)

    base.update(
        {
            "llm_suggested_defect_state": str(mapping.get("suggested_defect_state", "")).strip(),
            "llm_suggested_attributes": ", ".join(attrs) if isinstance(attrs, list) else str(attrs),
            "llm_assist_reason": str(mapping.get("exclusion_explanation", "")).strip(),
            "llm_remain_review_only": "Yes",
            "assist_source": assist_source,
            "rule_override_applied": rule_override_applied,
            "llm_contradiction_flag": llm_contradiction_flag,
            "contradiction_reason": contradiction_reason,
            "attribute_definition_used": attr_definition,
            "validation_warnings": "; ".join(warnings),
        }
    )
    return base


def _call_ollama_assist_json(
    model_name: str,
    prompt: str,
    endpoint: str,
) -> dict[str, Any]:
    requests = _get_requests()
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": ASSIST_LLM_TEMPERATURE,
            "top_p": ASSIST_LLM_TOP_P,
            "seed": ASSIST_LLM_SEED,
        },
    }
    response = requests.post(endpoint, json=payload, timeout=180)
    response_text = response.text or ""
    if response.status_code == 404 or (
        response.status_code >= 400 and "not found" in response_text.lower()
    ):
        raise ValueError("Model not found. Run: ollama pull qwen2.5:7b")
    if not response.ok:
        raise RuntimeError(_friendly_ollama_error(RuntimeError(response_text), response_text))
    body = response.json()
    content = body.get("response", "")
    return _parse_json_from_text(content)


def _call_openai_assist_json(api_key: str, model_name: str, prompt: str) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("openai package is not installed. Run: pip install openai") from exc

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "You assist human reviewers with unresolved defect mappings. "
                    "Respond with JSON only. Always set remain_review_only to true."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        temperature=ASSIST_LLM_TEMPERATURE,
        top_p=ASSIST_LLM_TOP_P,
        seed=ASSIST_LLM_SEED,
    )
    content = response.choices[0].message.content or "{}"
    return _parse_json_from_text(content)


def select_rows_for_llm_assist(
    review_df,
    selected_review_ids: list[str] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """Select unresolved Phase 3 review rows for optional LLM assist."""
    if review_df is None or review_df.empty:
        return []

    subset = review_df
    if selected_review_ids:
        ids = {str(rid).strip() for rid in selected_review_ids}
        subset = review_df[review_df["review_id"].astype(str).str.strip().isin(ids)]

    records: list[dict[str, Any]] = []
    for _, row in subset.iterrows():
        records.append(
            {
                "review_id": str(row.get("review_id", "")).strip(),
                "product_variant": str(row.get("product_variant", "")).strip(),
                "source_file": str(row.get("source_file", "")).strip(),
                "source_row": str(row.get("source_row", "")).strip(),
                "part": str(row.get("part", "")).strip(),
                "canonical_part_original": str(row.get("canonical_part_original", "")).strip(),
                "acceptance_criteria_text": str(row.get("acceptance_criteria_text", "")).strip(),
                "row_type": str(row.get("row_type", "")).strip(),
                "row_type_confidence": str(row.get("row_type_confidence", "")).strip(),
                "automatic_mapping_allowed": str(
                    row.get("automatic_mapping_allowed", "")
                ).strip(),
                "exclusion_reason": str(row.get("exclusion_reason", "")).strip(),
                "review_required_reason": str(row.get("review_required_reason", "")).strip(),
                "current_suggested_defect_state": str(
                    row.get("current_suggested_defect_state", "")
                ).strip(),
                "current_suggested_attributes": str(
                    row.get("current_suggested_attributes", "")
                ).strip(),
            }
        )
    return records[: max(1, limit)]


def assist_rows_with_llm(
    rows: list[dict[str, Any]],
    provider: LLMProvider,
    model_name: str,
    limit: int | None = None,
    api_key: str = "",
    ollama_endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
) -> list[dict[str, Any]]:
    """Optional LLM assist for selected unresolved Phase 3 rows."""
    results: list[dict[str, Any]] = []
    batch = rows[:limit] if limit else rows

    for row in batch:
        part = str(row.get("part", "")).strip()
        acceptance_text = str(row.get("acceptance_criteria_text", "")).strip()
        row_type_fields = classify_row_type_fields(acceptance_text)
        row_type = str(row.get("row_type", "")).strip() or row_type_fields["row_type"]
        row_type_reason = row_type_fields["row_type_reason"]
        gate_exclusion = row_type_fields["exclusion_reason"]

        base = {
            "part": part,
            "acceptance_criteria_text": acceptance_text,
            "row_type": row_type,
            "row_type_confidence": str(row.get("row_type_confidence", "")).strip()
            or row_type_fields["row_type_confidence"],
            "automatic_mapping_allowed": str(
                row.get("automatic_mapping_allowed", "")
            ).strip()
            or row_type_fields["automatic_mapping_allowed"],
            "exclusion_reason": str(row.get("exclusion_reason", "")).strip() or gate_exclusion,
            "current_suggested_defect_state": str(
                row.get("current_suggested_defect_state", "")
            ).strip(),
            "current_suggested_attributes": str(
                row.get("current_suggested_attributes", "")
            ).strip(),
            "llm_suggested_defect_state": "",
            "llm_suggested_attributes": "",
            "llm_assist_reason": "",
            "llm_remain_review_only": "Yes",
            "validation_warnings": "",
            "error": "",
            "product_variant": str(row.get("product_variant", "")).strip(),
            "source_file": str(row.get("source_file", "")).strip(),
            "source_row": str(row.get("source_row", "")).strip(),
            **_empty_assist_audit_fields(),
        }

        if not acceptance_text:
            base["error"] = MISSING_ACCEPTANCE_CRITERIA_REASON
            results.append(base)
            continue

        if row_type != "reject_condition":
            gate_mapping = {
                "suggested_defect_state": "",
                "defect_attributes": [],
                "exclusion_explanation": row_type_fields.get("review_required_reason")
                or row_type_fields["row_type_reason"],
                "attribute_definition_used": "",
                "remain_review_only": True,
            }
            _apply_assist_mapping_to_result(
                base,
                gate_mapping,
                assist_source="row_type_gate",
                rule_override_applied="No",
                llm_contradiction_flag="No",
            )
            results.append(base)
            continue

        rule_override = try_assist_rule_override(acceptance_text)
        if rule_override is not None:
            _apply_assist_mapping_to_result(
                base,
                dict(rule_override),
                assist_source="rule_override",
                rule_override_applied="Yes",
            )
            results.append(base)
            continue

        if provider == "OpenAI API" and (not api_key or not api_key.strip()):
            base["error"] = "API key is missing."
            results.append(base)
            continue

        prompt = build_llm_assist_prompt(
            part,
            acceptance_text,
            base["exclusion_reason"],
            base["current_suggested_defect_state"],
            base["current_suggested_attributes"],
            str(row.get("canonical_part_original", "")).strip(),
            row_type=row_type,
            row_type_reason=row_type_reason,
        )

        try:
            if provider == "Ollama local":
                raw = _call_ollama_assist_json(
                    model_name,
                    prompt,
                    ollama_endpoint.strip() or DEFAULT_OLLAMA_ENDPOINT,
                )
            else:
                raw = _call_openai_assist_json(api_key, model_name, prompt)

            raw.setdefault("part", part)
            raw.setdefault("row_type", row_type)
            cleaned, warnings = validate_llm_assist_mapping(raw)
            cleaned["_validation_warnings"] = warnings

            row_attrs, row_contra, row_contra_reason, row_excl = apply_row_type_post_llm_validation(
                acceptance_text,
                row_type,
                cleaned.get("defect_attributes") or [],
            )
            cleaned["defect_attributes"] = row_attrs

            corrected_attrs, contam_contra, contam_reason = apply_assist_contradiction_check(
                acceptance_text,
                row_attrs,
            )
            cleaned["defect_attributes"] = corrected_attrs

            contradicted = row_contra or contam_contra
            contradiction_reason = row_contra_reason or contam_reason
            if contradicted and contradiction_reason:
                warnings.append(contradiction_reason)
                cleaned["_validation_warnings"] = warnings
            if contradicted and corrected_attrs:
                cleaned["attribute_definition_used"] = _primary_attribute_definition_note(
                    corrected_attrs
                )
            if row_excl:
                base["exclusion_reason"] = row_excl

            _apply_assist_mapping_to_result(
                base,
                cleaned,
                assist_source="llm",
                rule_override_applied="No",
                llm_contradiction_flag="Yes" if contradicted else "No",
                contradiction_reason=contradiction_reason if contradicted else "",
            )
        except Exception as exc:
            if provider == "Ollama local":
                base["error"] = _friendly_ollama_error(exc)
            else:
                base["error"] = str(exc)

        results.append(base)

    return results


def llm_assist_results_to_dataframe(results: list[dict[str, Any]]):
    import pandas as pd

    if not results:
        return pd.DataFrame(columns=LLM_ASSIST_RAW_OUTPUT_COLUMNS)
    df = pd.DataFrame(results)
    for col in LLM_ASSIST_RAW_OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[LLM_ASSIST_RAW_OUTPUT_COLUMNS]


# Backward-compatible alias
select_eligible_rows_for_llm = select_rows_for_llm
