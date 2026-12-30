"""
Rule-assisted defect-attribute suggestion (keyword heuristics only).
Not expert-validated; flags uncertain rows for human review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.schema_validator import FIXED_DEFECT_ATTRIBUTES

Confidence = Literal["High", "Medium", "Low"]

FIXED_DEFECT_ATTRIBUTE_LIST = sorted(FIXED_DEFECT_ATTRIBUTES)

# (keywords, attribute, specificity)
KEYWORD_RULES: list[tuple[list[str], str, Literal["specific", "generic"]]] = [
    (["residue after cleaning", "remaining residue", "residue remaining"], "contamination_deposit", "specific"),
    (["foreign material", "brush cable", "brus cable", "previous brush"], "contamination_deposit", "specific"),
    (["contaminated", "stained"], "contamination_deposit", "specific"),
    (["teeth damage", "tooth damage", "damaged teeth", "broken tooth", "broken teeth"], "broken_feature", "specific"),
    (["visual mechanical damage", "mechanical damage"], "broken_feature", "specific"),
    (["any damage is not allowed", "damaged component"], "broken_feature", "generic"),
    (["damaged thread", "thread damage", "stripped thread"], "broken_feature", "specific"),
    (["missing material", "material loss", "loss of material"], "material_loss", "specific"),
    (["excessive wear"], "surface_wear", "specific"),
    (["burr", "sharp edge", "rough edge"], "surface_wear", "generic"),
    (["broken crack", "cracked fracture"], "crack_fracture", "specific"),
    (["crack", "cracked", "fracture", "cracks"], "crack_fracture", "generic"),
    (["scoring", "scored", "abrasion", "fretting"], "surface_wear", "specific"),
    (["wear", "worn"], "surface_wear", "generic"),
    (["pitting", "erosion", "cavity"], "material_loss", "specific"),
    (["chipped", "chip", "dent with material loss"], "material_loss", "specific"),
    (["out of limit", "oversize", "undersize", "tolerance", "clearance"], "dimensional_deviation", "specific"),
    (["dimension", "diameter"], "dimensional_deviation", "generic"),
    (["bent", "deformation", "distorted", "warped"], "deformation_distortion", "generic"),
    (["oil sludge", "contamination"], "contamination_deposit", "specific"),
    (["corrosion", "rust", "dirt", "deposit"], "contamination_deposit", "generic"),
    (["seized", "blocked", "stuck", "jammed", "no movement"], "seizure_motion_impairment", "generic"),
    (["missing tooth", "damaged tooth"], "broken_feature", "specific"),
    (["snapped"], "broken_feature", "specific"),
    (["broken"], "broken_feature", "generic"),
    (["mounting ear"], "structural_section", "specific"),
    (["housing", "bracket", "casing", "support", "flange"], "structural_section", "generic"),
    (["rotating wheel", "impeller"], "rotating_surface", "specific"),
    (["shaft", "rotor", "bearing", "gear", "pinion", "rotating", "wheel"], "rotating_surface", "generic"),
    (["air path"], "flow_surface", "specific"),
    (["flow", "channel", "passage"], "flow_surface", "generic"),
    (["bearing seat", "bushing seat", "hole diameter"], "bore_seat", "specific"),
    (["bore"], "bore_seat", "generic"),
    (["mating face", "flange face"], "interface_joint", "specific"),
    (["contact surface", "contact surfaces"], "interface_joint", "specific"),
    (["interface", "joint"], "interface_joint", "generic"),
    (["mounting hole", "fastener"], "fastening_feature", "specific"),
    (["bolt", "screw", "thread"], "fastening_feature", "generic"),
    (["electrical contact"], "sensing_feature", "specific"),
    (["sensor", "connector", "terminal"], "sensing_feature", "generic"),
]

REPLACEMENT_JUDGMENT_PATTERNS = [
    "replace only",
    "replacement only",
    "not reusable",
    "scrap",
    "discard",
    "replacement",
]

NON_TECHNICAL_PATTERNS = [
    *REPLACEMENT_JUDGMENT_PATTERNS,
    "reject",
    "nok",
    "fail",
]


THERMAL_REVIEW_PHRASES = (
    "burned",
    "overheated",
    "heat damage",
    "thermal damage",
)

BROAD_DAMAGE_PHRASES = (
    "visual mechanical damage",
    "any damage is not allowed",
    "damaged component",
)

BURR_UNCERTAIN_PHRASES = ("burr", "sharp edge", "rough edge")


@dataclass
class AttributeSuggestion:
    suggested_attributes: list[str]
    match_specificity: Literal["specific", "generic", "none"]
    has_replacement_judgment: bool
    has_non_technical_only: bool
    force_review: bool = False
    review_note: str = ""


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


INSPECTION_ONLY_PATTERNS = [
    "measured by caliper",
    "controlled with caliper",
    "100% visual control",
    "100 visual control",
    "visual control",
    "visual inspection only",
    "inspect visually",
    "visual inspection should be done",
    "usage of automatic tester",
    "checked according to instruction",
]

ACCEPTANCE_ONLY_PATTERNS = [
    "is acceptable",
    "are acceptable",
    "is allowed",
    "are allowed",
    "small traces are allowed",
    "traces are allowed",
    "may be present",
]

REJECTION_BOUNDARY_MARKERS = [
    "not allowed",
    "not acceptable",
    "shall not",
    "must not",
    "no ",
    "reject",
    "scrap",
    "maximum",
    "minimum",
    "limit",
    "tolerance",
    "oversize",
    "undersize",
]

DEFECT_PHRASE_RULES: list[tuple[list[str], str]] = [
    (["corrosion", "rust"], "corrosion present"),
    (["excessive wear", "wear"], "excessive wear present"),
    (["mechanical damage", "damage"], "mechanical damage present"),
    (["damaged thread", "thread damage"], "thread damaged"),
    (["crack", "cracked", "fracture", "cracks"], "crack present"),
    (["pitting", "pit"], "pitting present"),
    (["deformation", "deformed", "distorted", "bent"], "deformation present"),
    (["material loss", "missing material", "erosion"], "material loss present"),
    (["contamination", "deposit", "residue"], "contamination present"),
    (["seized", "stuck", "jammed"], "seizure present"),
    (["scoring", "scored", "scratch"], "surface scoring present"),
    (["broken", "fractured"], "broken feature present"),
    (["mounting hole", "mounting holes"], "mounting hole dimensional deviation"),
    (["dimensional", "tolerance", "clearance", "oversize", "undersize", "out of limit"], "dimensional deviation present"),
    (["insulation resistance"], "insulation resistance below requirement"),
]


def is_measurable_criterion(raw_text: str) -> bool:
    """Dimensional/limit specifications define measurable rejection boundaries."""
    text = _normalize_text(raw_text)
    if not text:
        return False
    if re.search(r"\d+([.,]\d+)?\s*mm", text):
        return True
    if re.search(r"[+/-]{1,3}\s*\d", text):
        return True
    if "<=" in text or ">=" in text or "out of limit" in text or "runout" in text:
        return True
    if re.search(r"\d+[\.\)]\s+", text):
        return True
    return False


def is_acceptable_boundary_only(raw_text: str) -> bool:
    """Positive allowance without explicit rejection wording."""
    text = _normalize_text(raw_text)
    if not text:
        return False
    if is_measurable_criterion(raw_text):
        return False
    has_positive = any(p in text for p in ACCEPTANCE_ONLY_PATTERNS) or "acceptable" in text
    has_reject = any(m in text for m in REJECTION_BOUNDARY_MARKERS)
    return has_positive and not has_reject


def is_inspection_only_text(raw_text: str) -> bool:
    text = _normalize_text(raw_text)
    if not text:
        return False
    if any(p in text for p in INSPECTION_ONLY_PATTERNS):
        return not any(m in text for m in REJECTION_BOUNDARY_MARKERS)
    return False


def is_acceptance_boundary_ambiguous(raw_text: str) -> bool:
    """True when text lacks a clear rejection boundary for mapping."""
    text = _normalize_text(raw_text)
    if not text:
        return True
    if is_measurable_criterion(raw_text):
        return False
    has_boundary = any(m in text for m in REJECTION_BOUNDARY_MARKERS)
    if has_boundary:
        return False
    if is_acceptable_boundary_only(raw_text):
        return True
    if re.search(r"\d+\s*%", text) and "scrap" in text:
        return False
    if re.search(r"\d+\s*%", text) and "not" not in text and "no " not in text:
        return True
    return False


def derive_defect_states_from_criterion(raw_text: str) -> list[str]:
    """Convert acceptance criterion into concise canonical defect state labels."""
    if not raw_text or not raw_text.strip():
        return []
    if is_inspection_only_text(raw_text):
        return []
    if is_acceptance_boundary_ambiguous(raw_text):
        return []

    if is_measurable_criterion(raw_text):
        text = _normalize_text(raw_text)
        if "mounting hole" in text:
            return ["mounting hole dimensional deviation"]
        return ["dimensional deviation present"]

    text = _normalize_text(raw_text)
    states: list[str] = []
    seen: set[str] = set()

    for keywords, label in DEFECT_PHRASE_RULES:
        for kw in sorted(keywords, key=len, reverse=True):
            if kw in text and label not in seen:
                seen.add(label)
                states.append(label)
                break

    if states:
        return states

    if any(m in text for m in REJECTION_BOUNDARY_MARKERS):
        return ["nonconformance present"]

    return []


def derive_defect_state_label(raw_text: str, max_len: int = 80) -> str:
    """Primary defect state label — never the raw acceptance sentence."""
    states = derive_defect_states_from_criterion(raw_text)
    if not states:
        return "unspecified_defect"
    return states[0]


DEFECT_STATE_ATTRIBUTE_AFFINITY: dict[str, frozenset[str]] = {
    "crack present": frozenset({"crack_fracture"}),
    "deformation present": frozenset({"deformation_distortion"}),
    "corrosion present": frozenset({"contamination_deposit"}),
    "contamination present": frozenset({"contamination_deposit"}),
    "excessive wear present": frozenset({"surface_wear", "rotating_surface", "material_loss"}),
    "mechanical damage present": frozenset({"broken_feature", "interface_joint", "deformation_distortion"}),
    "material loss present": frozenset({"material_loss", "surface_wear"}),
    "pitting present": frozenset({"material_loss", "surface_wear"}),
    "surface scoring present": frozenset({"surface_wear"}),
    "broken feature present": frozenset({"broken_feature"}),
    "thread damaged": frozenset({"broken_feature", "fastening_feature"}),
    "dimensional deviation present": frozenset({"dimensional_deviation", "bore_seat"}),
    "mounting hole dimensional deviation": frozenset({"dimensional_deviation", "fastening_feature"}),
    "seizure present": frozenset({"seizure_motion_impairment"}),
    "insulation resistance below requirement": frozenset(),
    "nonconformance present": frozenset(),
}


def pair_defect_states_with_attributes(
    defect_states: list[str],
    attributes: list[str],
) -> list[tuple[str, str]]:
    """
    Pair defect states with compatible attributes.
    When multiple defect states exist, prevent cross-pairing (e.g. crack present -> deformation_distortion).
    """
    if not defect_states or not attributes:
        return []
    if len(defect_states) == 1:
        return [(defect_states[0], attribute) for attribute in attributes]

    pairs: list[tuple[str, str]] = []
    for state in defect_states:
        affinity = DEFECT_STATE_ATTRIBUTE_AFFINITY.get(state, frozenset())
        matched = [attribute for attribute in attributes if attribute in affinity]
        for attribute in matched:
            pairs.append((state, attribute))
    return pairs


def _contains_phrase(text: str, phrase: str) -> bool:
    return phrase in text


def suggest_attributes(raw_text: str) -> AttributeSuggestion:
    """Keyword-assisted attribute suggestion from acceptance criterion text."""
    text = _normalize_text(raw_text)
    if not text:
        return AttributeSuggestion([], "none", False, True)

    has_replacement = any(_contains_phrase(text, p) for p in REPLACEMENT_JUDGMENT_PATTERNS)
    matched: dict[str, Literal["specific", "generic"]] = {}
    best_specificity: Literal["specific", "generic", "none"] = "none"

    # Longer phrases first within each rule list (already ordered in KEYWORD_RULES)
    for keywords, attribute, specificity in KEYWORD_RULES:
        for kw in sorted(keywords, key=len, reverse=True):
            if _contains_phrase(text, kw):
                if attribute not in matched or (
                    specificity == "specific" and matched[attribute] == "generic"
                ):
                    matched[attribute] = specificity
                if specificity == "specific":
                    best_specificity = "specific"
                elif best_specificity == "none":
                    best_specificity = "generic"
                break

    if "pitting" in text:
        matched["surface_wear"] = "specific"
        if any(p in text for p in ("material loss", "missing material", "loss of material")):
            matched["material_loss"] = "specific"

    if any(p in text for p in ("damaged thread", "thread damage", "stripped thread")):
        matched["broken_feature"] = "specific"
        matched["fastening_feature"] = "specific"

    suggested = sorted(matched.keys())
    non_technical_only = not suggested and any(_contains_phrase(text, p) for p in NON_TECHNICAL_PATTERNS)

    force_review = False
    review_note = ""
    if any(_contains_phrase(text, p) for p in THERMAL_REVIEW_PHRASES):
        force_review = True
        review_note = "Thermal damage has no direct fixed defect attribute"
        if not suggested:
            suggested = []
    if any(_contains_phrase(text, p) for p in BROAD_DAMAGE_PHRASES):
        force_review = True
        review_note = review_note or "Broad damage wording; review before mapping"
    if any(_contains_phrase(text, p) for p in BURR_UNCERTAIN_PHRASES) and "surface_wear" in matched:
        force_review = True
        review_note = review_note or "Edge/burr wording may need manual attribute review"

    return AttributeSuggestion(
        suggested_attributes=suggested,
        match_specificity=best_specificity if suggested else "none",
        has_replacement_judgment=has_replacement,
        has_non_technical_only=non_technical_only,
        force_review=force_review,
        review_note=review_note,
    )


def assess_mapping_confidence(
    part_name: str,
    extraction_confidence: str,
    suggestion: AttributeSuggestion,
) -> tuple[Confidence, bool, str]:
    """
    Return (confidence, needs_review, reason).
    needs_review Yes unless High confidence with at least one suggested attribute.
    """
    reasons: list[str] = []
    part_missing = not part_name or not part_name.strip()
    part_inferred = extraction_confidence in ("Medium", "Low") and not part_missing

    if suggestion.force_review and suggestion.review_note:
        reasons.append(suggestion.review_note)

    if suggestion.has_replacement_judgment:
        reasons.append("Text contains replacement/scrap judgement (not a defect mechanism).")

    if not suggestion.suggested_attributes:
        reasons.append("No keyword match to fixed defect-attribute vocabulary.")

    if suggestion.has_non_technical_only and not suggestion.suggested_attributes:
        reasons.append("Criterion appears non-technical or judgement-only.")

    if part_missing:
        reasons.append("Part name missing from source row.")

    if part_inferred:
        reasons.append("Part name inferred from previous row (not directly stated).")

    # Confidence
    if part_missing or not suggestion.suggested_attributes:
        confidence: Confidence = "Low"
    elif suggestion.match_specificity == "specific" and not part_inferred:
        confidence = "High"
    else:
        confidence = "Medium"

    needs_review = (
        confidence in ("Medium", "Low")
        or not suggestion.suggested_attributes
        or suggestion.has_replacement_judgment
        or suggestion.force_review
    )

    if not needs_review and confidence == "High" and suggestion.suggested_attributes:
        reason = "Keyword match and part name present."
    else:
        reason = " ".join(reasons) if reasons else "Review recommended."

    return confidence, needs_review, reason
