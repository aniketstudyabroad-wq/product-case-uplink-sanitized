"""
Part assignment helpers: unassigned reasons, text/part mismatch detection, part-number extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.bom_part_dictionary import UNASSIGNED_REVIEW_REQUIRED, BomPartDictionary, normalize_part_number
from src.part_validation import is_forbidden_part_candidate, normalize_part_key, sanitize_part_candidate

PART_NUMBER_PATTERN = re.compile(
    r"\b([A-Z]{1,3}\d{2,}[-/]\d{4,}(?:[-/]\d+)?|\d{4}-\d{4})\b",
    re.IGNORECASE,
)

# General remanufacturing feature terms mapped to likely BOM name tokens (not product-specific IDs).
FEATURE_PART_HINTS: list[tuple[str, tuple[str, ...]]] = [
    (r"\bcommutator\b", ("armature",)),
    (r"\barmature\b", ("armature",)),
    (r"\bbrush(es)?\b", ("armature", "brush")),
    (r"\bplanet(?:ary)?\b", ("planetary", "planet")),
    (r"\bpinion\b", ("pinion",)),
    (r"\bhousing\b", ("housing",)),
    (r"\bmounting hole", ("cover", "housing")),
    (r"\bthread\b", ("shaft", "cover", "ring")),
]

UNASSIGNED_REASON_MISSING_CANDIDATE = "missing part candidate"
UNASSIGNED_REASON_FORBIDDEN = "candidate forbidden"
UNASSIGNED_REASON_NOT_IN_BOM = "candidate not in BOM"
UNASSIGNED_REASON_AMBIGUOUS = "ambiguous candidate"
UNASSIGNED_REASON_CONTEXT_MISSING = "context missing"

CONTEXT_DRIFT_EXCLUSION = "possible_wrong_part_context"

# Generic tokens alone must not trigger context-drift (conservative).
GENERIC_DRIFT_TOKENS = frozenset(
    {"gear", "shaft", "screw", "ring", "washer", "bolt", "nut", "cover", "housing", "wheel", "lock"}
)


@dataclass
class ContextDriftResult:
    flag: bool
    candidate_part: str
    exclusion_reason: str = ""


def extract_part_number_from_text(text: str) -> str:
    match = PART_NUMBER_PATTERN.search(str(text).strip())
    return match.group(1) if match else ""


def _row_get(row: Any, name: str) -> str:
    if isinstance(row, dict):
        return str(row.get(name, "")).strip()
    return str(getattr(row, name, "")).strip()


def classify_unassigned_reason(row: Any, *, had_inherited_context: bool = False) -> str:
    """Structured reason when part remains UNASSIGNED_REVIEW_REQUIRED."""
    raw = sanitize_part_candidate(_row_get(row, "raw_part_candidate"))
    part_num = _row_get(row, "part_number")
    bom_num = _row_get(row, "bom_number")
    ambiguous = _row_get(row, "ambiguous_match_candidates")

    if ambiguous:
        return UNASSIGNED_REASON_AMBIGUOUS
    if raw and is_forbidden_part_candidate(raw):
        return UNASSIGNED_REASON_FORBIDDEN
    if raw or part_num or bom_num:
        return UNASSIGNED_REASON_NOT_IN_BOM
    if not had_inherited_context:
        return UNASSIGNED_REASON_CONTEXT_MISSING
    return UNASSIGNED_REASON_MISSING_CANDIDATE


def _label_tokens(label: str) -> set[str]:
    if not label:
        return set()
    stop = {"gear", "ring", "with", "part", "need", "wheel", "lock", "stop", "rear", "front"}
    return {
        w
        for w in re.findall(r"[a-z]{4,}", label.lower())
        if w not in stop
    }


def _feature_hint_tokens(text: str) -> set[str]:
    lower = str(text).lower()
    hints: set[str] = set()
    for pattern, tokens in FEATURE_PART_HINTS:
        if re.search(pattern, lower):
            hints.update(tokens)
    return hints


def _mentioned_controlled_parts(
    text: str,
    dictionary: BomPartDictionary,
    product_variant: str,
) -> list[str]:
    """BOM parts whose names or significant tokens appear in acceptance text."""
    lower = str(text).lower()
    if not lower.strip():
        return []

    mentioned: list[str] = []
    seen: set[str] = set()
    for entry in dictionary.entries_for_variant(product_variant):
        labels = [entry.final_part_key, entry.canonical_part_original, entry.part_name_en]
        hit = False
        for label in labels:
            if not label:
                continue
            if len(label) >= 5 and label.lower() in lower:
                hit = True
                break
            for token in _label_tokens(label):
                if token in lower:
                    hit = True
                    break
            if hit:
                break
        if hit and entry.final_part_key not in seen:
            seen.add(entry.final_part_key)
            mentioned.append(entry.final_part_key)
    return mentioned


def _distinctive_tokens(label: str) -> list[str]:
    return [t for t in _label_tokens(label) if t not in GENERIC_DRIFT_TOKENS and len(t) >= 4]


def _drift_score_for_entry(text: str, entry: Any) -> int:
    lower = text.lower()
    best = 0
    for label in (entry.final_part_key, entry.part_name_en, entry.canonical_part_original):
        if not label:
            continue
        if len(label) >= 8 and label.lower() in lower:
            return max(best, 4)
        tokens = _distinctive_tokens(label)
        if len(tokens) >= 2 and all(t in lower for t in tokens[:2]):
            best = max(best, len(tokens))
        for token in tokens:
            if len(token) >= 6 and token in lower:
                best = max(best, 2)
    if re.search(r"planetary\s+gear", lower) and "planetary" in entry.final_part_key.lower():
        best = max(best, 3)
    if re.search(r"gear\s+pins?", lower) and "planetary" in entry.final_part_key.lower():
        best = max(best, 3)
    if re.search(r"planetary\s+gear\s+pins?", lower) and "planetary" in entry.final_part_key.lower():
        best = max(best, 4)
    return best


def detect_context_drift(row: Any, dictionary: BomPartDictionary) -> ContextDriftResult:
    """
    Flag rows where acceptance text clearly references a different controlled part
    than assigned_part. Conservative: requires strong multi-token or full-name match.
    """
    assigned = _row_get(row, "part_name") or _row_get(row, "part")
    if not assigned or assigned == UNASSIGNED_REVIEW_REQUIRED:
        return ContextDriftResult(False, "", "")

    text = " ".join(
        filter(
            None,
            (
                _row_get(row, "acceptance_criteria_text"),
                _row_get(row, "raw_defect_criterion_text"),
                _row_get(row, "raw_row_text"),
            ),
        )
    ).strip()
    if not text:
        return ContextDriftResult(False, "", "")

    variant = _row_get(row, "product_variant")
    assigned_norm = normalize_part_key(assigned)
    best_part = ""
    best_score = 0

    for entry in dictionary.entries_for_variant(variant):
        if normalize_part_key(entry.final_part_key) == assigned_norm:
            continue
        score = _drift_score_for_entry(text, entry)
        if score > best_score:
            best_score = score
            best_part = entry.final_part_key

    hint_tokens = _feature_hint_tokens(text)
    if hint_tokens and best_score < 3:
        for entry in dictionary.entries_for_variant(variant):
            if normalize_part_key(entry.final_part_key) == assigned_norm:
                continue
            entry_tokens = set(_distinctive_tokens(entry.final_part_key)) | set(
                _distinctive_tokens(entry.part_name_en)
            )
            if hint_tokens & entry_tokens and len(hint_tokens & entry_tokens) >= 1:
                distinctive = hint_tokens & entry_tokens - GENERIC_DRIFT_TOKENS
                if distinctive:
                    score = len(distinctive) + 1
                    if score > best_score:
                        best_score = score
                        best_part = entry.final_part_key

    if best_score >= 3 and best_part:
        return ContextDriftResult(True, best_part, CONTEXT_DRIFT_EXCLUSION)
    return ContextDriftResult(False, "", "")


def detect_suspicious_part_assignment(
    acceptance_text: str,
    assigned_part: str,
    dictionary: BomPartDictionary,
    product_variant: str,
) -> str:
    """
    Return review note when acceptance text references a different controlled part
    than the assigned part (e.g. armature criteria under GEAR SHAFT).
    """
    if not acceptance_text or not assigned_part or assigned_part == UNASSIGNED_REVIEW_REQUIRED:
        return ""

    mentioned = _mentioned_controlled_parts(acceptance_text, dictionary, product_variant)
    hint_tokens = _feature_hint_tokens(acceptance_text)
    assigned_norm = normalize_part_key(assigned_part)
    if hint_tokens:
        for entry in dictionary.entries_for_variant(product_variant):
            entry_tokens = _label_tokens(entry.final_part_key) | _label_tokens(
                entry.canonical_part_original
            ) | _label_tokens(entry.part_name_en)
            if hint_tokens & entry_tokens:
                if entry.final_part_key not in mentioned:
                    mentioned.append(entry.final_part_key)
                if normalize_part_key(entry.final_part_key) != assigned_norm:
                    return (
                        f"Acceptance text feature terms suggest controlled part "
                        f"'{entry.final_part_key}' but row is assigned to '{assigned_part}'"
                    )

    if not mentioned:
        return ""

    other = [p for p in mentioned if normalize_part_key(p) != assigned_norm]
    if not other:
        return ""

    assigned_tokens = _label_tokens(assigned_part)
    text_tokens = _label_tokens(acceptance_text)
    assigned_overlap = len(assigned_tokens & text_tokens)

    best_other = other[0]
    best_overlap = 0
    for part in other:
        overlap = len(_label_tokens(part) & text_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_other = part

    if best_overlap >= 1 and best_overlap > assigned_overlap:
        return (
            f"Acceptance text references controlled part '{best_other}' "
            f"but row is assigned to '{assigned_part}'"
        )
    if len(other) >= 1 and assigned_overlap == 0 and best_overlap >= 1:
        return (
            f"Acceptance text references controlled part '{best_other}' "
            f"but row is assigned to '{assigned_part}'"
        )
    return ""
