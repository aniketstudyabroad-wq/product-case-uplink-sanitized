"""
Generic part-context consistency checks for acceptance criteria text vs assigned BOM part.

Detects explicit subject references (armature, coil, housing, etc.) and blocks export
when the assigned controlled part is incompatible — without product-specific row IDs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.part_validation import normalize_part_key

# (subject regex, required tokens in assigned part name, forbidden tokens in assigned part)
EXPLICIT_SUBJECT_RULES: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    (r"\barmature\b", ("armature",), ("gear", "shaft", "solenoid", "brush", "pinion", "lever", "ring")),
    (r"\bfield\s+coil\b", ("field", "coil", "winding", "excitation"), ("brush", "solenoid", "gear", "shaft", "holder")),
    (r"\bcoil\b", ("coil", "winding", "excitation", "field"), ("solenoid", "brush", "gear", "shaft", "holder", "cap")),
    (r"\bplanet(?:ary)?\s+gear\b", ("planet", "planetary", "pinion"), ("armature", "coil", "solenoid", "brush", "housing")),
    (r"\bplanet(?:ary)?\b", ("planet", "planetary"), ("armature", "coil", "solenoid", "brush")),
    (r"\bdrive\b", ("drive",), ("armature", "coil", "solenoid", "brush", "holder")),
    (r"\bfront\s+housing\b", ("front", "housing", "cover", "shield"), ("armature", "coil", "gear", "shaft", "brush")),
    (r"\brear\s+housing\b", ("rear", "housing", "cover", "shield"), ("armature", "coil", "gear", "shaft", "brush")),
    (r"\bbrush\s+holder\b", ("brush", "holder"), ("armature", "coil", "gear", "shaft", "solenoid", "planet")),
    (r"\bsolenoid\b", ("solenoid",), ("armature", "coil", "gear", "shaft", "brush", "holder", "planet")),
    (r"\bterminal\b", ("terminal", "contact", "switch"), ("armature", "coil", "gear", "shaft", "brush", "planet")),
]


@dataclass
class ContextConsistencyResult:
    status: str  # consistent | inconsistent | not_applicable
    explicit_subject_detected: str
    reason: str
    blocking: bool


def _part_tokens(part: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", str(part).lower()))


def _part_matches_tokens(part: str, required: tuple[str, ...], forbidden: tuple[str, ...]) -> bool:
    tokens = _part_tokens(part)
    norm = normalize_part_key(part)
    if forbidden:
        for token in forbidden:
            if token in tokens or token.replace(" ", "") in norm:
                return False
    if required:
        return any(token in tokens or token.replace(" ", "") in norm for token in required)
    return True


def check_context_consistency(acceptance_text: str, assigned_part: str) -> ContextConsistencyResult:
    """
    Return blocking inconsistency when acceptance text explicitly names a subject
    incompatible with the assigned controlled part.
    """
    text = str(acceptance_text or "").strip()
    part = str(assigned_part or "").strip()
    if not text or not part:
        return ContextConsistencyResult("not_applicable", "", "", False)

    lower = text.lower()
    for pattern, required, forbidden in EXPLICIT_SUBJECT_RULES:
        match = re.search(pattern, lower, re.IGNORECASE)
        if not match:
            continue
        subject = match.group(0).strip()
        if _part_matches_tokens(part, required, forbidden):
            return ContextConsistencyResult(
                "consistent",
                subject,
                f"Explicit subject '{subject}' is compatible with assigned part '{part}'.",
                False,
            )
        return ContextConsistencyResult(
            "inconsistent",
            subject,
            (
                f"Acceptance text explicitly refers to '{subject}' but row is assigned "
                f"to incompatible part '{part}'."
            ),
            True,
        )

    return ContextConsistencyResult("not_applicable", "", "", False)
