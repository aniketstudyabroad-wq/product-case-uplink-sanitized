"""
Shared part-name and metadata validation for BOM and acceptance pipelines.
"""

from __future__ import annotations

import re

FORBIDDEN_PART_LABELS = {
    "part description",
    "description",
    "part",
    "component",
    "item",
    "benämning",
    "benamning",
    "bezeichnung",
    "corrosion",
    "wear",
    "damage",
    "deformation",
    "residue after cleaning",
    "acceptance criteria",
    "acceptance criterion",
    "repair methods",
    "repair method",
    "inspection",
    "criteria",
    "ok",
    "nok",
    "repair",
    "na",
    "n/a",
    "material loss",
    "pitting",
    "scratch",
    "dent",
    "created",
    "modified",
    "approved",
    "issued",
    "checked",
    "status",
    "foto",
    "photo",
    "picture",
    "image",
    "bild",
    "tool number",
    "document",
    "title",
    "revision",
    "rev",
    "pos",
    "position",
    "quantity",
    "qty",
    "material",
    "pass",
    "fail",
    "scrap",
    "visual control",
    "100% visual control",
    "measured by caliper",
    "controlled with caliper",
}

FORBIDDEN_SUBSTRINGS = (
    "rev.",
    "revision",
    "tool number",
    "visual control",
    "measured by caliper",
    "controlled with caliper",
    "100% visual",
    "part description",
    "acceptance criteria",
    "repair method",
    "inspection criteria",
    "document no",
    "document number",
)

METADATA_ROW_MARKERS = (
    "created",
    "modified",
    "approved",
    "issued",
    "checked",
    "tool number",
    "document",
    "revision",
    "rev.",
    "rev ",
    "status",
    "date",
    "author",
    "foto",
    "photo",
    "page ",
    "sheet ",
)


def normalize_part_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def is_forbidden_part_candidate(text: str) -> bool:
    raw = str(text).strip()
    if not raw:
        return True
    lower = raw.lower()
    if lower in FORBIDDEN_PART_LABELS:
        return True
    if any(sub in lower for sub in FORBIDDEN_SUBSTRINGS):
        return True
    if re.fullmatch(r"\d+[\.\)]?", raw):
        return True
    if re.fullmatch(r"\d+(\.\d+)+", raw):
        return True
    if re.fullmatch(r"\d+(\.\d+)?%?", raw):
        return True
    if re.fullmatch(r"\d+(\.\d+)?\s*mm", lower):
        return True
    if re.match(r"^rev\.?\s*\d+", lower):
        return True
    if re.match(r"^\d+\s*%", lower):
        return True
    if len(raw) <= 4 and raw.replace(".", "").isdigit():
        return True
    if lower in ("ok", "nok", "na", "n/a", "-", "—"):
        return True
    return False


REPAIR_ONLY_MARKERS = (
    "grinding",
    "cleaning",
    "milling",
    "thread repair",
    "surface homogenization",
    "polish",
    "repaint",
    "rework",
    "homogenization",
)

DEFECT_CATEGORY_LABELS = {
    "corrosion",
    "wear",
    "damage",
    "deformation",
    "mechanical damage",
    "material loss",
    "pitting",
    "crack",
    "cracks",
    "scratches",
}


def is_repair_only_text(text: str) -> bool:
    lower = str(text).strip().lower()
    if not lower:
        return False
    if any(m in lower for m in REPAIR_ONLY_MARKERS) and not any(
        x in lower for x in ("not allowed", "not acceptable", "must not", "shall not", "no ")
    ):
        return True
    return False


def is_defect_category_label(text: str) -> bool:
    """Single-word defect section headings — not acceptance criteria."""
    raw = str(text).strip()
    if not raw:
        return False
    lower = raw.lower()
    if lower in DEFECT_CATEGORY_LABELS:
        return True
    words = lower.split()
    if len(words) == 2 and words[0] in ("any", "excessive") and words[1] in DEFECT_CATEGORY_LABELS:
        return False
    return len(words) == 1 and lower in DEFECT_CATEGORY_LABELS


def is_bom_metadata_row(
    part_number: str,
    original: str,
    english: str,
    quantity: str = "",
) -> bool:
    """True when a BOM row is document metadata, not a real part."""
    combined = " ".join(x.strip().lower() for x in (part_number, original, english, quantity) if x.strip())
    if not combined:
        return True
    for field in (original, english):
        f = field.strip()
        if f and (len(f) > 100 or f.count(" ") > 14):
            return True
        if f and ("criteria no" in f.lower() or "criateria no" in f.lower()):
            return True
    if is_forbidden_part_candidate(original) and is_forbidden_part_candidate(english):
        return True
    if original and is_forbidden_part_candidate(original) and not english:
        return True
    if english and is_forbidden_part_candidate(english) and not original:
        return True
    for marker in METADATA_ROW_MARKERS:
        if marker in combined and not part_number.strip():
            return True
    if original.lower() in ("created", "modified", "approved") or english.lower() in (
        "created",
        "modified",
        "approved",
    ):
        return True
    return False


def sanitize_part_candidate(text: str) -> str:
    """Return cleaned candidate or empty string if forbidden."""
    raw = str(text).strip()
    if is_forbidden_part_candidate(raw):
        return ""
    return raw
