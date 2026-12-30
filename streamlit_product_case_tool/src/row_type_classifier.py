"""
Generic row-type classification gate before defect-attribute mapping.

Classifies acceptance-criteria text by function (reject vs boundary vs test vs method)
without product-specific hard-coding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.acceptance_classifier import (
    CLASSIFICATION_PART_HEADING,
    CLASSIFICATION_INSPECTION,
)
from src.defect_mapper import (
    is_acceptance_boundary_ambiguous,
    is_inspection_only_text,
    suggest_attributes,
)

RowType = Literal[
    "reject_condition",
    "acceptance_boundary",
    "functional_test_requirement",
    "multi_condition_inspection",
    "inspection_method_only",
    "repair_method_only",
    "metadata_or_header",
    "ambiguous_condition",
]

Confidence = Literal["High", "Medium", "Low"]

AUTOMATIC_MAPPING_ALLOWED: dict[RowType, bool] = {
    "reject_condition": True,
    "acceptance_boundary": False,
    "functional_test_requirement": False,
    "multi_condition_inspection": False,
    "inspection_method_only": False,
    "repair_method_only": False,
    "metadata_or_header": False,
    "ambiguous_condition": False,
}

ROW_TYPE_EXCLUSION_REASONS: dict[RowType, str] = {
    "reject_condition": "",
    "acceptance_boundary": "acceptable_boundary_requires_review",
    "functional_test_requirement": "no_matching_fixed_defect_attribute",
    "multi_condition_inspection": "multi_condition_requires_splitting",
    "inspection_method_only": "inspection_method_only",
    "repair_method_only": "repair_method_only",
    "metadata_or_header": "metadata_or_header",
    "ambiguous_condition": "ambiguous_condition_requires_review",
}

METADATA_PATTERNS = (
    r"^\s*rev\.?\s*\d",
    r"^\s*tool\s+number",
    r"^\s*criteria\s+no",
    r"^\s*point\s+\d",
    r"^\s*\d+\.\d+\s*$",
    r"^\s*description\s*$",
    r"^\s*acceptance\s+criteria\s*$",
    r"^\s*repair\s+method",
    r"^\s*photo\s*$",
    r"^\s*foto\s*$",
    r"^\s*image\s*$",
    r"^\s*ok\s*$",
    r"^\s*nok\s*$",
)

REPAIR_PROCESS_TERMS = (
    "grinding",
    "machining",
    "milling",
    "polishing",
    "rework",
    "remove material",
    "removing material",
    "cleaning method",
    "repair method",
    "repair procedure",
    "surface treatment",
    "refurbish",
)

FUNCTIONAL_TEST_TERMS = (
    "insulation resistance",
    "resistance must",
    "resistance requirement",
    "torque",
    "voltage",
    "pressure",
    "final test",
    "end of line test",
    "eol test",
    "functional test",
    "performance test",
    "meet oe",
    "meet the oe",
    "as the oe",
    "oe requirement",
    "oe spec",
    "measured functional",
    "test requirement",
    "electrical requirement",
    "continuity test",
    "hipot",
    "dielectric",
)

CONDITIONAL_ACCEPTANCE_MARKERS = (
    "acceptable as long as",
    "allowed as long as",
    "acceptable only if",
    "allowed only if",
    "acceptable if",
    "allowed if",
    "acceptable when",
    "allowed when",
    "as long as",
    "provided that",
    "without affecting",
    "not affected",
)

REJECT_TERMS = (
    "not allowed",
    "not acceptable",
    "not accepted",
    "not permitted",
    "shall not",
    "must not",
    "no longer allowed",
    "is rejected",
    "being rejected",
    "reject",
    "scrap",
    "discard",
    "defective",
    "out of limit",
    "out of limits",
    "out of tolerance",
    "oversize",
    "undersize",
    "damaged",
    "cracked",
    "corroded",
    "worn",
    "excessive wear",
)

DIRECT_REJECTION_REGEXES = (
    r"\b(is|are)\s+not\s+(allowed|acceptable)\b",
    r"\bmust\s+be\s+free\s+from\b",
    r"\bfree\s+from\s+(?:any\s+)?(?:damage|crack|deformation|corrosion|wear|contamination)",
    r"\bcannot\s+have\b",
    r"\bcan\s+not\s+have\b",
    r"\bno\s+visible\s+damage\b",
    r"^no\s+.+\s+allowed\.?$",
    r"\bno\s+[\w\s,/\-]+(?:allowed|permitted)\.?$",
)

AMBIGUOUS_DAMAGE_TERMS = (
    "any damage",
    "visual mechanical damage",
    "mechanical damage",
    "damaged component",
    "any defect",
    "not accepted damages",
)

BOUNDARY_IMPLIED_ATTRIBUTES = frozenset(
    {"surface_wear", "deformation_distortion", "dimensional_deviation"}
)

SUBCONDITION_AUDIT_DEFAULTS = {
    "split_from_row_id": "",
    "subcondition_text": "",
    "subcondition_index": "",
    "generated_from_multi_condition": "No",
}


@dataclass
class RowTypeResult:
    row_type: RowType
    row_type_confidence: Confidence
    row_type_reason: str
    automatic_mapping_allowed: bool
    exclusion_reason: str
    suggested_subconditions: str
    review_required_reason: str


@dataclass
class MappingSubcondition:
    text: str
    subcondition_index: int
    split_from_row_id: str
    generated_from_multi_condition: str
    row_type: RowType
    automatic_mapping_allowed: bool


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _matches_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def build_row_id(source_file: str, source_sheet: str, source_row: str | int) -> str:
    return f"{str(source_file).strip()}|{str(source_sheet).strip()}|{str(source_row).strip()}"


def _is_metadata_or_header(text: str, *, row_classification: str = "") -> bool:
    if row_classification == CLASSIFICATION_PART_HEADING:
        return True
    normalized = _normalize(text)
    if not normalized or len(normalized) < 3:
        return True
    if len(normalized) < 25 and normalized.replace(".", "").replace(",", "").isdigit():
        return True
    for pattern in METADATA_PATTERNS:
        if re.search(pattern, normalized, re.IGNORECASE):
            return True
    if normalized in {"criteria no.", "criteria no", "criteria", "description"}:
        return True
    return False


def _is_repair_method_text(text: str, *, row_status: str = "", repair_method_text: str = "") -> bool:
    if row_status == "repair_method_only":
        return True
    normalized = _normalize(text)
    if not normalized:
        return bool(repair_method_text.strip())
    if repair_method_text.strip() and not _matches_any(normalized, REJECT_TERMS):
        repair_norm = _normalize(repair_method_text)
        if repair_norm and repair_norm == normalized:
            return True
    repair_hits = sum(1 for term in REPAIR_PROCESS_TERMS if term in normalized)
    reject_hits = sum(1 for term in REJECT_TERMS if term in normalized)
    return repair_hits >= 1 and reject_hits == 0


def _is_direct_rejection_pattern(text: str) -> bool:
    """Detect explicit rejection wording before conditional-acceptance heuristics."""
    normalized = _normalize(text)
    if not normalized:
        return False
    if _matches_any(normalized, REJECT_TERMS):
        return True
    for pattern in DIRECT_REJECTION_REGEXES:
        if re.search(pattern, normalized):
            return True
    if normalized.startswith("no ") and (
        "allowed" in normalized or "permitted" in normalized or "acceptable" in normalized
    ):
        return True
    if re.search(r"\bfree\s+from\b", normalized) and any(
        term in normalized
        for term in ("damage", "crack", "deformation", "corrosion", "wear", "contamination")
    ):
        return True
    if re.search(r"\d+([.,]\d+)?\s*mm", normalized) and (
        "limit" in normalized or "+" in normalized or "-" in normalized
    ):
        return True
    return False


def _is_conditional_acceptance_boundary(text: str) -> bool:
    """Conditional allowance — not direct rejection lists ending in 'allowed'."""
    normalized = _normalize(text)
    if not normalized or _is_direct_rejection_pattern(text):
        return False
    if not _matches_any(normalized, CONDITIONAL_ACCEPTANCE_MARKERS):
        return False
    if re.search(r"\b(are|is)\s+acceptable\b", normalized):
        if "not acceptable" in normalized or "not allowed" in normalized:
            return False
        return True
    if re.search(r"\b(are|is)\s+allowed\b", normalized):
        if "not allowed" in normalized or normalized.startswith("no "):
            return False
        return True
    if "may be present" in normalized:
        return True
    return False


def _is_acceptance_boundary(text: str) -> bool:
    normalized = _normalize(text)
    if not normalized:
        return False
    if _is_direct_rejection_pattern(text):
        return False
    if _is_conditional_acceptance_boundary(text):
        return True
    if is_acceptance_boundary_ambiguous(text) and not _matches_any(normalized, REJECT_TERMS):
        return True
    return False


def split_reject_subconditions(text: str) -> list[str]:
    """Split multi-part inspection/rejection text into independent subconditions."""
    raw = str(text or "").strip()
    if not raw:
        return []

    numbered = re.split(r"\s*(?:\d+[\.\)]\s+)", raw)
    numbered = [p.strip(" ;.") for p in numbered if p.strip(" ;.")]
    if len(numbered) >= 2:
        return numbered

    sentences = re.split(r"(?<=[.!?])\s+", raw)
    sentences = [p.strip(" ;.") for p in sentences if p.strip(" ;.")]
    if len(sentences) >= 2:
        return sentences

    if ";" in raw:
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        if len(parts) >= 2:
            return parts

    if re.search(r"\band\b", raw, re.IGNORECASE):
        parts = [p.strip() for p in re.split(r"\band\b", raw, flags=re.IGNORECASE) if p.strip()]
        keyword_parts = [
            p
            for p in parts
            if _is_direct_rejection_pattern(p)
            or _matches_any(_normalize(p), FUNCTIONAL_TEST_TERMS)
            or is_inspection_only_text(p)
        ]
        if len(keyword_parts) >= 2:
            return keyword_parts

    return []


def _reject_subcondition_count(text: str) -> int:
    return sum(1 for part in split_reject_subconditions(text) if _is_direct_rejection_pattern(part))


def _is_multi_condition_inspection(text: str) -> bool:
    subconditions = split_reject_subconditions(text)
    if len(subconditions) < 2:
        return False
    reject_parts = [p for p in subconditions if _is_direct_rejection_pattern(p)]
    if len(reject_parts) >= 2:
        return True
    independent = 0
    for part in subconditions:
        norm = _normalize(part)
        if is_inspection_only_text(part):
            independent += 1
        elif _matches_any(norm, FUNCTIONAL_TEST_TERMS):
            independent += 1
        elif _is_direct_rejection_pattern(part):
            independent += 1
        elif _is_conditional_acceptance_boundary(part):
            independent += 1
        elif re.search(r"\d+([.,]\d+)?\s*mm", norm):
            independent += 1
    return independent >= 2


def _is_functional_test_requirement(text: str) -> bool:
    normalized = _normalize(text)
    if not normalized:
        return False
    if _is_direct_rejection_pattern(text):
        return False
    if _matches_any(normalized, FUNCTIONAL_TEST_TERMS):
        return True
    if "resistance" in normalized and ("requirement" in normalized or "oe" in normalized):
        return True
    if "test" in normalized and not _matches_any(normalized, REJECT_TERMS):
        return True
    return False


def _is_clear_reject_condition(text: str) -> bool:
    if not str(text or "").strip():
        return False
    if _is_acceptance_boundary(text):
        return False
    if is_inspection_only_text(text):
        return False
    return _is_direct_rejection_pattern(text)


def classify_row_type(
    text: str,
    *,
    row_classification: str = "",
    row_status: str = "",
    repair_method_text: str = "",
) -> RowTypeResult:
    """Assign generic row_type and mapping gate for acceptance-criteria text."""
    raw = str(text or "").strip()
    normalized = _normalize(raw)

    if _is_metadata_or_header(raw, row_classification=row_classification):
        return RowTypeResult(
            row_type="metadata_or_header",
            row_type_confidence="High",
            row_type_reason="Text appears to be metadata, heading, or non-condition label.",
            automatic_mapping_allowed=False,
            exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["metadata_or_header"],
            suggested_subconditions="",
            review_required_reason="Metadata/header rows must not generate defect mappings.",
        )

    if row_classification == CLASSIFICATION_INSPECTION or is_inspection_only_text(raw):
        return RowTypeResult(
            row_type="inspection_method_only",
            row_type_confidence="High",
            row_type_reason="Text describes inspection or measurement method only.",
            automatic_mapping_allowed=False,
            exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["inspection_method_only"],
            suggested_subconditions="",
            review_required_reason="Inspection-method rows must not generate defect mappings.",
        )

    if _is_repair_method_text(raw, row_status=row_status, repair_method_text=repair_method_text):
        return RowTypeResult(
            row_type="repair_method_only",
            row_type_confidence="High",
            row_type_reason="Text describes a repair/rework process rather than a reject condition.",
            automatic_mapping_allowed=False,
            exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["repair_method_only"],
            suggested_subconditions="",
            review_required_reason="Repair-method rows must not generate defect mappings.",
        )

    subconditions = split_reject_subconditions(raw)
    if _is_multi_condition_inspection(raw):
        return RowTypeResult(
            row_type="multi_condition_inspection",
            row_type_confidence="High",
            row_type_reason="Text contains several independent inspection or requirement clauses.",
            automatic_mapping_allowed=False,
            exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["multi_condition_inspection"],
            suggested_subconditions=" | ".join(subconditions),
            review_required_reason="Multi-condition rows require splitting before attribute mapping.",
        )

    if _is_direct_rejection_pattern(raw):
        return RowTypeResult(
            row_type="reject_condition",
            row_type_confidence="High",
            row_type_reason="Text states a direct rejection condition (not allowed, not acceptable, or must be free from defect).",
            automatic_mapping_allowed=True,
            exclusion_reason="",
            suggested_subconditions="",
            review_required_reason="",
        )

    if _is_acceptance_boundary(raw):
        return RowTypeResult(
            row_type="acceptance_boundary",
            row_type_confidence="High",
            row_type_reason="Text states acceptable/allowed conditions with limits requiring interpretation.",
            automatic_mapping_allowed=False,
            exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["acceptance_boundary"],
            suggested_subconditions="",
            review_required_reason="Acceptance-boundary rows need human interpretation before mapping.",
        )

    if _is_functional_test_requirement(raw):
        suggestion = suggest_attributes(raw)
        exclusion = ROW_TYPE_EXCLUSION_REASONS["functional_test_requirement"]
        if suggestion.suggested_attributes:
            review = (
                "Functional/test requirement row — fixed attribute may exist but review is required."
            )
        else:
            review = "Functional/test requirement has no direct fixed defect attribute in vocabulary."
        return RowTypeResult(
            row_type="functional_test_requirement",
            row_type_confidence="High",
            row_type_reason="Text states performance, resistance, torque, voltage, or test requirement.",
            automatic_mapping_allowed=False,
            exclusion_reason=exclusion,
            suggested_subconditions="",
            review_required_reason=review,
        )

    if _matches_any(normalized, AMBIGUOUS_DAMAGE_TERMS) and not _matches_any(
        normalized, ("crack", "corrosion", "wear", "broken", "fracture")
    ):
        return RowTypeResult(
            row_type="ambiguous_condition",
            row_type_confidence="Medium",
            row_type_reason="Broad damage wording without enough specificity for automatic mapping.",
            automatic_mapping_allowed=False,
            exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["ambiguous_condition"],
            suggested_subconditions="",
            review_required_reason="Ambiguous condition requires reviewer interpretation.",
        )

    if _is_clear_reject_condition(raw):
        return RowTypeResult(
            row_type="reject_condition",
            row_type_confidence="High",
            row_type_reason="Text states a condition that is not allowed, defective, or out of limit.",
            automatic_mapping_allowed=True,
            exclusion_reason="",
            suggested_subconditions="",
            review_required_reason="",
        )

    return RowTypeResult(
        row_type="ambiguous_condition",
        row_type_confidence="Low",
        row_type_reason="Could not classify as a clear reject condition or structured non-defect row.",
        automatic_mapping_allowed=False,
        exclusion_reason=ROW_TYPE_EXCLUSION_REASONS["ambiguous_condition"],
        suggested_subconditions="",
        review_required_reason="Unclear row meaning — manual review required.",
    )


def iter_mappable_subconditions(
    text: str,
    *,
    parent_row_id: str,
    row_classification: str = "",
    row_status: str = "",
    repair_method_text: str = "",
) -> list[MappingSubcondition]:
    """Return reject subconditions that may be mapped after multi-condition splitting."""
    raw = str(text or "").strip()
    if not raw:
        return []

    parent_type = classify_row_type(
        raw,
        row_classification=row_classification,
        row_status=row_status,
        repair_method_text=repair_method_text,
    )
    if parent_type.row_type == "reject_condition" and parent_type.automatic_mapping_allowed:
        return [
            MappingSubcondition(
                text=raw,
                subcondition_index=1,
                split_from_row_id="",
                generated_from_multi_condition="No",
                row_type="reject_condition",
                automatic_mapping_allowed=True,
            )
        ]

    if parent_type.row_type != "multi_condition_inspection":
        return []

    mappable: list[MappingSubcondition] = []
    for idx, sub_text in enumerate(split_reject_subconditions(raw), 1):
        sub_type = classify_row_type(
            sub_text,
            row_classification=row_classification,
            row_status=row_status,
            repair_method_text=repair_method_text,
        )
        if sub_type.row_type != "reject_condition" or not sub_type.automatic_mapping_allowed:
            continue
        mappable.append(
            MappingSubcondition(
                text=sub_text,
                subcondition_index=idx,
                split_from_row_id=parent_row_id,
                generated_from_multi_condition="Yes",
                row_type="reject_condition",
                automatic_mapping_allowed=True,
            )
        )
    return mappable


def classify_row_type_fields(
    text: str,
    *,
    row_classification: str = "",
    row_status: str = "",
    repair_method_text: str = "",
    split_from_row_id: str = "",
    subcondition_text: str = "",
    subcondition_index: str = "",
    generated_from_multi_condition: str = "No",
) -> dict[str, str]:
    """Return audit-field dict for translation/mapping export audits."""
    result = classify_row_type(
        text,
        row_classification=row_classification,
        row_status=row_status,
        repair_method_text=repair_method_text,
    )
    return {
        "row_type": result.row_type,
        "row_type_confidence": result.row_type_confidence,
        "row_type_reason": result.row_type_reason,
        "automatic_mapping_allowed": "Yes" if result.automatic_mapping_allowed else "No",
        "exclusion_reason": result.exclusion_reason,
        "suggested_subconditions": result.suggested_subconditions,
        "review_required_reason": result.review_required_reason,
        "split_from_row_id": split_from_row_id,
        "subcondition_text": subcondition_text,
        "subcondition_index": subcondition_index,
        "generated_from_multi_condition": generated_from_multi_condition,
    }


def apply_row_type_post_llm_validation(
    acceptance_text: str,
    row_type: str,
    attributes: list[str],
) -> tuple[list[str], bool, str, str]:
    """
    Post-LLM validation for Phase 3 assist.
    Returns (corrected_attrs, contradiction_flag, contradiction_reason, exclusion_reason).
    """
    attrs = list(attributes or [])
    contradiction = False
    contradiction_reason = ""
    exclusion_reason = ""

    if row_type != "reject_condition" and attrs:
        contradiction = True
        contradiction_reason = (
            f"LLM suggested attributes for row_type={row_type}; attributes stripped."
        )
        exclusion_reason = ROW_TYPE_EXCLUSION_REASONS.get(row_type, "row_type_gate_blocked")
        return [], contradiction, contradiction_reason, exclusion_reason

    normalized = _normalize(acceptance_text)

    if row_type == "acceptance_boundary" and attrs:
        if any(a in BOUNDARY_IMPLIED_ATTRIBUTES for a in attrs):
            contradiction = True
            contradiction_reason = (
                "Acceptance-boundary text mapped to physical wear/deformation/dimension attributes."
            )
            exclusion_reason = "acceptable_boundary_requires_review"
            return [], contradiction, contradiction_reason, exclusion_reason

    if row_type == "functional_test_requirement" and attrs:
        valid = [a for a in attrs if a in suggest_attributes(acceptance_text).suggested_attributes]
        if not valid:
            contradiction = True
            contradiction_reason = (
                "Functional/test requirement mapped to unrelated physical attributes."
            )
            exclusion_reason = "no_matching_fixed_defect_attribute"
            return [], contradiction, contradiction_reason, exclusion_reason

    if row_type == "multi_condition_inspection" and attrs:
        contradiction = True
        contradiction_reason = "Multi-condition row collapsed to a single attribute."
        exclusion_reason = "multi_condition_requires_splitting"
        return [], contradiction, contradiction_reason, exclusion_reason

    if row_type == "reject_condition" and len(attrs) > 1:
        subconditions = split_reject_subconditions(acceptance_text)
        if len(subconditions) >= 2:
            contradiction = True
            contradiction_reason = "Reject row contains splittable subconditions mapped as one bundle."
            exclusion_reason = "multi_condition_requires_splitting"
            return attrs[:1], contradiction, contradiction_reason, exclusion_reason

    return attrs, contradiction, contradiction_reason, exclusion_reason
