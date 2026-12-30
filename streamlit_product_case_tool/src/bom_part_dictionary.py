"""
BOM-controlled part dictionary and acceptance-row part assignment.
Uses English translated BOM column when available; no LLM translation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from src.acceptance_classifier import _cell_text, _classify_subheader, _forward_fill_sections, _header_text
from src.part_validation import (
    is_bom_metadata_row,
    is_forbidden_part_candidate,
    normalize_part_key,
    sanitize_part_candidate,
)

UNASSIGNED_REVIEW_REQUIRED = "UNASSIGNED_REVIEW_REQUIRED"

STRICT_FUZZY_THRESHOLD = 0.90

PartAssignmentMethod = Literal[
    "part_number",
    "bom_number",
    "original_name",
    "english_name",
    "fuzzy_original",
    "fuzzy_english",
    "inherited_context",
    "unassigned",
    "",
]

ENGLISH_HEADER_ALIASES = [
    "english description",
    "description english",
    "part description english",
    "translated description",
    "description translated",
    "benämning engelska",
    "benamning engelska",
    "name en",
    "description en",
    "part name en",
    "name english",
    "english",
    "engelsk",
]

@dataclass
class BomSheetColumnMap:
    section_row: int
    subheader_row: int
    data_start_row: int
    part_number_col: int | None = None
    bom_number_col: int | None = None
    original_desc_col: int | None = None
    english_desc_col: int | None = None
    quantity_col: int | None = None
    material_col: int | None = None
    parse_notes: list[str] = field(default_factory=list)


@dataclass
class BomPartEntry:
    product_variant: str
    part_number: str
    bom_number: str
    canonical_part_original: str
    part_name_en: str
    normalized_original: str
    normalized_en: str
    final_part_key: str
    source_file: str
    source_sheet: str
    source_row: int
    material: str = ""
    quantity: str = ""


@dataclass
class PartAssignmentResult:
    assigned_part: str
    part_number: str
    canonical_part_original: str
    part_name_en: str
    part_display_name_en: str
    method: str
    confidence: str
    note: str
    inherited_from_source_row: str = ""
    ambiguous_match_candidates: str = ""

    def __post_init__(self) -> None:
        if not self.part_display_name_en:
            self.part_display_name_en = self.part_name_en


def normalize_part_number(text: str) -> str:
    return re.sub(r"\s+", "", str(text).strip().upper())


def final_part_name(part_name_en: str, canonical_part_original: str) -> str:
    en = part_name_en.strip()
    orig = canonical_part_original.strip()
    return en if en else orig


def is_valid_controlled_part_name(text: str, allowed_keys: set[str] | None = None) -> bool:
    raw = str(text).strip()
    if not raw or is_forbidden_part_candidate(raw):
        return False
    if allowed_keys is not None and raw not in allowed_keys:
        return False
    return True


def _header_is_english(text: str) -> bool:
    h = _header_text(text)
    if not h:
        return False
    if h in ("en", "name en", "description en", "part name en"):
        return True
    if any(alias in h for alias in ENGLISH_HEADER_ALIASES):
        return True
    if re.search(r"\benglish\b", h) or re.search(r"\bengelsk", h) or "translated" in h:
        return True
    if "part description eng" in h or h.endswith(" eng") or " desc eng" in h:
        return True
    return False


def _header_is_bom_position(text: str) -> bool:
    h = _header_text(text)
    if not h:
        return False
    if any(
        token in h
        for token in (
            "nr in bom",
            "number in bom",
            "number in illustration",
            "number in illistration",
            "illustration number",
            "item in bom",
        )
    ):
        return True
    if "illustration" in h and "number" in h:
        return True
    return False


def _header_is_part_number(text: str) -> bool:
    h = _header_text(text)
    if not h:
        return False
    if "description" in h and "p/n" not in h and "part no" not in h:
        if not any(x in h for x in ("original p", "borg p", "p/n")):
            return False
    if h in ("item", "pos", "position", "nr", "no.", "no"):
        return True
    if any(x in h for x in ("p/n", "borg p/n", "original p/n", "original p")):
        return True
    return any(
        token in h
        for token in (
            "item no",
            "item number",
            "item nr",
            "part no",
            "part number",
            "part nr",
            "pos.",
            "bom no",
            "bom number",
        )
    )


def _header_is_original_desc(text: str) -> bool:
    if _header_is_english(text):
        return False
    h = _header_text(text)
    if not h:
        return False
    if "english" in h or "engelsk" in h or "translated" in h:
        return False
    if h in ("description", "rev.", "date:"):
        return False
    if h in ("benämning", "benamning", "bezeichnung"):
        return True
    if "part description pl" in h or "description pl" in h:
        return True
    return any(
        token in h
        for token in (
            "part name",
            "part desc",
            "component name",
            "bezeichnung",
            "benamning",
            "benämning",
        )
    )


def _header_is_quantity(text: str) -> bool:
    h = _header_text(text)
    return h in ("quantity", "qty", "q'ty", "amount", "antal")


def _header_is_material(text: str) -> bool:
    h = _header_text(text)
    return "material" in h or h in ("mat", "mat.")


def _row_has_bom_subheaders(row: list[object]) -> bool:
    for cell in row:
        h = _header_text(cell)
        if _header_is_part_number(h) or _header_is_original_desc(h) or _header_is_english(h):
            return True
        sub = _classify_subheader(h)
        if sub in ("part", "description"):
            return True
    return False


def _score_bom_header_row(row: list[object]) -> int:
    headers = [_header_text(c) for c in row]
    if not any(headers):
        return -1
    score = 0
    if any(h in ("rev.", "rev", "date:") for h in headers):
        score -= 4
    if any(h in ("created by", "approved by", "creation date", "approval date") for h in headers):
        score -= 6
    for h in headers:
        if not h:
            continue
        if _header_is_english(h):
            score += 5
        if "part description eng" in h:
            score += 5
        if _header_is_part_number(h) or _header_is_bom_position(h):
            score += 4
        if "part description pl" in h:
            score += 4
        if _header_is_original_desc(h):
            score += 3
        if _header_is_quantity(h):
            score += 2
        if _header_is_material(h):
            score += 1
    return score


def detect_bom_sheet_columns(matrix: list[list[object]]) -> BomSheetColumnMap | None:
    """Detect BOM columns including English translated description."""
    if not matrix:
        return None

    limit = min(len(matrix), 60)
    best_row = -1
    best_score = 0
    for r in range(limit):
        score = _score_bom_header_row(matrix[r])
        if score > best_score:
            best_score = score
            best_row = r

    if best_row < 0 or best_score < 4:
        return None

    header_row = best_row

    subheader_row = header_row + 1 if header_row + 1 < len(matrix) else header_row
    if subheader_row != header_row and not _row_has_bom_subheaders(matrix[subheader_row]):
        subheader_row = header_row

    sections = _forward_fill_sections(matrix[header_row]) if header_row != subheader_row else [""] * len(
        matrix[header_row]
    )
    header_cells = matrix[subheader_row]

    colmap = BomSheetColumnMap(
        section_row=header_row,
        subheader_row=subheader_row,
        data_start_row=subheader_row + 1,
    )

    for idx, cell in enumerate(header_cells):
        h = _header_text(cell)
        if not h:
            continue
        if colmap.bom_number_col is None and _header_is_bom_position(h):
            colmap.bom_number_col = idx
        elif colmap.part_number_col is None and _header_is_part_number(h):
            colmap.part_number_col = idx
        elif colmap.english_desc_col is None and _header_is_english(h):
            colmap.english_desc_col = idx
        elif colmap.original_desc_col is None and _header_is_original_desc(h):
            colmap.original_desc_col = idx
        elif colmap.part_number_col is None and h in ("item", "pos", "nr"):
            colmap.part_number_col = idx
        elif colmap.quantity_col is None and _header_is_quantity(h):
            colmap.quantity_col = idx
        elif colmap.material_col is None and _header_is_material(h):
            colmap.material_col = idx

    if colmap.original_desc_col is None:
        for idx, cell in enumerate(header_cells):
            h = _header_text(cell)
            if h in ("part", "component", "item") and colmap.original_desc_col is None:
                colmap.original_desc_col = idx

    if colmap.english_desc_col is not None:
        colmap.parse_notes.append(
            f"English column -> {colmap.english_desc_col + 1} "
            f"('{_cell_text(header_cells[colmap.english_desc_col])}')"
        )
    if colmap.original_desc_col is not None:
        colmap.parse_notes.append(
            f"Original description column -> {colmap.original_desc_col + 1} "
            f"('{_cell_text(header_cells[colmap.original_desc_col])}')"
        )
    if colmap.part_number_col is not None:
        colmap.parse_notes.append(
            f"Part number column -> {colmap.part_number_col + 1} "
            f"('{_cell_text(header_cells[colmap.part_number_col])}')"
        )
    if colmap.bom_number_col is not None:
        colmap.parse_notes.append(
            f"BOM position column -> {colmap.bom_number_col + 1} "
            f"('{_cell_text(header_cells[colmap.bom_number_col])}')"
        )

    if colmap.english_desc_col is None and colmap.original_desc_col is None:
        return None

    return colmap


def _fuzzy_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, normalize_part_key(a), normalize_part_key(b)).ratio()


@dataclass
class BomPartDictionary:
    entries: list[BomPartEntry]
    by_variant: dict[str, list[BomPartEntry]]
    english_column_detected: bool
    parse_notes: list[str]
    metadata_rows_removed: int = 0
    english_names_count: int = 0

    def entries_for_variant(self, variant: str) -> list[BomPartEntry]:
        return self.by_variant.get(variant, [])

    def allowed_part_keys(self) -> set[str]:
        return {e.final_part_key for e in self.entries}


def resolve_english_column_detected(
    bom_rows: list[Any],
    column_detection_notes: list[str],
    product_variant: str,
) -> bool:
    """True only when this variant's BOM has an English column with at least one value."""
    variant_notes = [n for n in column_detection_notes if product_variant in n]
    col_detected = any("English column" in n for n in variant_notes)
    has_values = any(str(getattr(r, "part_name_en", "")).strip() for r in bom_rows)
    return col_detected and has_values


def build_bom_part_dictionary(
    bom_rows: list[Any],
    parse_notes: list[str] | None = None,
    english_column_detected: bool = True,
) -> BomPartDictionary:
    entries: list[BomPartEntry] = []
    seen_keys: set[str] = set()
    metadata_removed = 0

    for row in bom_rows:
        variant = str(getattr(row, "product_variant", "")).strip()
        part_number = str(getattr(row, "part_number", "")).strip()
        bom_number = str(getattr(row, "bom_number", "")).strip()
        original = str(getattr(row, "canonical_part_original", "")).strip()
        english = str(getattr(row, "part_name_en", "")).strip()
        quantity = str(getattr(row, "quantity", "")).strip()
        if not original and not english:
            original = str(getattr(row, "part_name", "")).strip()

        if is_bom_metadata_row(part_number, original, english, quantity):
            metadata_removed += 1
            continue

        final_key = final_part_name(english, original)
        if not final_key or is_forbidden_part_candidate(final_key):
            metadata_removed += 1
            continue

        dedupe_key = f"{variant}\0{normalize_part_key(final_key)}"
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)

        entries.append(
            BomPartEntry(
                product_variant=variant,
                part_number=part_number,
                bom_number=bom_number,
                canonical_part_original=original,
                part_name_en=english,
                normalized_original=normalize_part_key(original),
                normalized_en=normalize_part_key(english),
                final_part_key=final_key,
                source_file=str(getattr(row, "source_file", "")),
                source_sheet=str(getattr(row, "source_sheet", "")),
                source_row=int(getattr(row, "source_row", 0)),
                material=str(getattr(row, "material", "")).strip(),
                quantity=str(getattr(row, "quantity", "")).strip(),
            )
        )

    by_variant: dict[str, list[BomPartEntry]] = {}
    for entry in entries:
        by_variant.setdefault(entry.product_variant, []).append(entry)

    en_count = sum(1 for e in entries if e.part_name_en)

    return BomPartDictionary(
        entries=entries,
        by_variant=by_variant,
        english_column_detected=english_column_detected,
        parse_notes=parse_notes or [],
        metadata_rows_removed=metadata_removed,
        english_names_count=en_count,
    )


def _assignment_from_entry(entry: BomPartEntry, method: str, confidence: str, note: str) -> PartAssignmentResult:
    return PartAssignmentResult(
        assigned_part=entry.final_part_key,
        part_number=entry.part_number,
        canonical_part_original=entry.canonical_part_original,
        part_name_en=entry.part_name_en,
        part_display_name_en=entry.part_name_en,
        method=method,
        confidence=confidence,
        note=note,
    )


def _unassigned(note: str) -> PartAssignmentResult:
    return PartAssignmentResult(
        assigned_part=UNASSIGNED_REVIEW_REQUIRED,
        part_number="",
        canonical_part_original="",
        part_name_en="",
        part_display_name_en="",
        method="unassigned",
        confidence="Low",
        note=note,
    )


def _match_part_number(
    entries: list[BomPartEntry],
    candidate: str,
    *,
    method: str,
    source_label: str,
) -> PartAssignmentResult | None:
    cand_num = normalize_part_number(candidate)
    if not cand_num:
        return None
    for entry in entries:
        for controlled in (entry.bom_number, entry.part_number):
            if controlled and normalize_part_number(controlled) == cand_num:
                return _assignment_from_entry(
                    entry,
                    method,
                    "High",
                    f"Matched controlled number '{controlled}' from {source_label}",
                )
    return None


def _ambiguous_fuzzy_matches(
    entries: list[BomPartEntry],
    candidate: str,
    *,
    use_english: bool,
) -> tuple[BomPartEntry | None, str]:
    """Return best fuzzy match or None when multiple candidates tie."""
    scored: list[tuple[float, BomPartEntry]] = []
    for entry in entries:
        label = entry.part_name_en if use_english else entry.canonical_part_original
        if not label:
            continue
        score = _fuzzy_ratio(candidate, label)
        if score >= STRICT_FUZZY_THRESHOLD:
            scored.append((score, entry))
    if not scored:
        return None, ""
    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_entry = scored[0]
    if len(scored) > 1 and abs(scored[0][0] - scored[1][0]) < 0.03:
        names = "; ".join(
            e.final_part_key for _, e in scored[:3]
        )
        return None, names
    return best_entry, ""


def assign_part_from_controlled_dictionary(
    raw_part_candidate: str,
    raw_row_text: str,
    bom_number: str,
    part_number: str,
    dictionary: BomPartDictionary,
    product_variant: str,
    *,
    inherited_controlled_part: str = "",
    inherited_from_source_row: str = "",
) -> PartAssignmentResult:
    """
    Assign final part from BOM-controlled dictionary only.
    Order: bom_number -> part_number -> exact original -> exact English ->
    fuzzy original -> fuzzy English -> inherited context -> unassigned.
    """
    entries = dictionary.entries_for_variant(product_variant)
    allowed = dictionary.allowed_part_keys()
    if not entries:
        return _unassigned("No BOM dictionary entries for this variant")

    if bom_number.strip():
        matched = _match_part_number(
            entries, bom_number, method="bom_number", source_label="bom_number"
        )
        if matched:
            return matched

    if part_number.strip():
        matched = _match_part_number(
            entries, part_number, method="part_number", source_label="part_number"
        )
        if matched:
            return matched

    candidates: list[tuple[str, str]] = []
    cleaned = sanitize_part_candidate(raw_part_candidate)
    if cleaned and not is_forbidden_part_candidate(cleaned):
        candidates.append((cleaned, "raw_part_candidate"))

    seen: set[str] = set()
    unique_candidates: list[tuple[str, str]] = []
    for value, label in candidates:
        key = normalize_part_key(value)
        if key and key not in seen:
            seen.add(key)
            unique_candidates.append((value, label))

    for candidate, source_label in unique_candidates:
        cand_norm = normalize_part_key(candidate)

        for entry in entries:
            if entry.normalized_original and entry.normalized_original == cand_norm:
                return _assignment_from_entry(
                    entry,
                    "original_name",
                    "High",
                    f"Exact match to canonical_part_original from {source_label}",
                )

        for entry in entries:
            if entry.normalized_en and entry.normalized_en == cand_norm:
                return _assignment_from_entry(
                    entry,
                    "english_name",
                    "High",
                    f"Exact match to part_display_name_en from {source_label}",
                )

        for entry in entries:
            if entry.final_part_key and normalize_part_key(entry.final_part_key) == cand_norm:
                method = "english_name" if entry.part_name_en else "original_name"
                return _assignment_from_entry(
                    entry,
                    method,
                    "High",
                    f"Exact match to final_part_key from {source_label}",
                )

        best_original, amb_orig = _ambiguous_fuzzy_matches(
            entries, candidate, use_english=False
        )
        if amb_orig:
            result = _unassigned(f"Ambiguous fuzzy original matches: {amb_orig}")
            result.ambiguous_match_candidates = amb_orig
            return result
        if best_original:
            return _assignment_from_entry(
                best_original,
                "fuzzy_original",
                "Medium",
                f"Fuzzy match to original from {source_label}",
            )

        best_en, amb_en = _ambiguous_fuzzy_matches(entries, candidate, use_english=True)
        if amb_en:
            result = _unassigned(f"Ambiguous fuzzy English matches: {amb_en}")
            result.ambiguous_match_candidates = amb_en
            return result
        if best_en:
            return _assignment_from_entry(
                best_en,
                "fuzzy_english",
                "Medium",
                f"Fuzzy match to English name from {source_label}",
            )

    inherited = sanitize_part_candidate(inherited_controlled_part)
    if inherited and inherited in allowed:
        for entry in entries:
            if entry.final_part_key == inherited:
                result = _assignment_from_entry(
                    entry,
                    "inherited_context",
                    "Medium",
                    "Inherited controlled part context from prior valid section",
                )
                result.inherited_from_source_row = inherited_from_source_row
                return result

    if not unique_candidates and not part_number.strip() and not bom_number.strip():
        return _unassigned("Forbidden or blank part candidate text")

    shown = unique_candidates[0][0] if unique_candidates else part_number or bom_number
    return _unassigned(f"No BOM match for candidate '{shown}'")


def assign_part_from_row(
    row: Any,
    dictionary: BomPartDictionary,
    *,
    inherited_controlled_part: str = "",
    inherited_from_source_row: str = "",
) -> PartAssignmentResult:
    """Shared assignment entry point for extracted acceptance rows."""
    from src.part_assignment_helpers import extract_part_number_from_text

    raw = str(getattr(row, "raw_part_candidate", "")).strip()
    if not raw:
        raw = str(getattr(row, "part_context", "")).strip()
    part_number = str(getattr(row, "part_number", "")).strip()
    bom_number = str(getattr(row, "bom_number", "")).strip()
    if not part_number:
        part_number = extract_part_number_from_text(raw)
    if not bom_number:
        bom_number = extract_part_number_from_text(str(getattr(row, "raw_row_text", "")))
    return assign_part_from_controlled_dictionary(
        raw,
        str(getattr(row, "raw_row_text", "")),
        bom_number,
        part_number,
        dictionary,
        str(getattr(row, "product_variant", "")),
        inherited_controlled_part=inherited_controlled_part,
        inherited_from_source_row=inherited_from_source_row,
    )


def assign_controlled_part(
    raw_part_candidate: str,
    dictionary: BomPartDictionary,
    product_variant: str,
) -> PartAssignmentResult:
    return assign_part_from_controlled_dictionary(
        raw_part_candidate,
        "",
        "",
        "",
        dictionary,
        product_variant,
    )


def assign_parts_to_acceptance_rows(
    acceptance_rows: list[Any],
    dictionary: BomPartDictionary,
) -> None:
    """Mutate acceptance rows in place with BOM-controlled part assignment."""
    for row in acceptance_rows:
        raw = str(getattr(row, "raw_part_candidate", "")).strip()
        if not raw:
            raw = str(getattr(row, "part_context", "")).strip()
        if not raw:
            raw = str(getattr(row, "part_name", "")).strip()

        setattr(row, "raw_part_candidate", raw)
        result = assign_part_from_controlled_dictionary(
            raw,
            str(getattr(row, "raw_row_text", "")),
            str(getattr(row, "bom_number", "")),
            str(getattr(row, "part_number", "")),
            dictionary,
            str(getattr(row, "product_variant", "")),
        )
        setattr(row, "part_name", result.assigned_part)
        setattr(row, "part", result.assigned_part)
        setattr(row, "part_number", result.part_number)
        setattr(row, "canonical_part_original", result.canonical_part_original)
        setattr(row, "part_display_name_en", result.part_display_name_en)
        setattr(row, "part_assignment_method", result.method)
        setattr(row, "part_assignment_confidence", result.confidence)
        setattr(row, "part_assignment_note", result.note)

        if result.assigned_part == UNASSIGNED_REVIEW_REQUIRED:
            setattr(row, "eligible_for_defect_state", False)
            setattr(row, "needs_review", "Yes")


def validate_bom_dictionary(dictionary: BomPartDictionary) -> list[str]:
    warnings: list[str] = []
    if not dictionary.english_column_detected:
        warnings.append("English BOM column was not detected in any BOM sheet.")
    en_count = sum(1 for e in dictionary.entries if e.part_name_en)
    if dictionary.entries and en_count == 0:
        warnings.append("Controlled part dictionary has zero part_name_en values.")
    if not dictionary.entries:
        warnings.append("Controlled BOM part dictionary is empty.")
    return warnings


def validate_assigned_parts(
    acceptance_rows: list[Any],
    dictionary: BomPartDictionary,
) -> list[str]:
    warnings: list[str] = []
    allowed_parts = {e.final_part_key for e in dictionary.entries}
    unassigned = 0
    forbidden_final = 0

    for row in acceptance_rows:
        part = str(getattr(row, "part_name", "")).strip()
        if part == UNASSIGNED_REVIEW_REQUIRED:
            unassigned += 1
            continue
        if is_forbidden_part_candidate(part):
            forbidden_final += 1
        elif allowed_parts and part not in allowed_parts:
            forbidden_final += 1

    if unassigned:
        warnings.append(f"{unassigned} acceptance row(s) remain UNASSIGNED_REVIEW_REQUIRED.")
    if forbidden_final:
        warnings.append(
            f"{forbidden_final} acceptance row(s) have a final part outside the controlled BOM dictionary."
        )
    return warnings


def bom_part_dictionary_to_dataframe(dictionary: BomPartDictionary):
    import pandas as pd

    columns = [
        "product_variant",
        "part_number",
        "canonical_part_original",
        "part_display_name_en",
        "final_part_key",
        "source_file",
        "source_sheet",
        "source_row",
        "material",
        "quantity",
    ]
    if not dictionary.entries:
        return pd.DataFrame(columns=columns)

    records = [
        {
            "product_variant": e.product_variant,
            "part_number": e.part_number,
            "canonical_part_original": e.canonical_part_original,
            "part_display_name_en": e.part_name_en,
            "final_part_key": e.final_part_key,
            "source_file": e.source_file,
            "source_sheet": e.source_sheet,
            "source_row": e.source_row,
            "material": e.material,
            "quantity": e.quantity,
        }
        for e in dictionary.entries
    ]
    return pd.DataFrame(records)[columns]


def part_assignment_audit_to_dataframe(acceptance_rows: list[Any]):
    import pandas as pd

    columns = [
        "source_file",
        "source_page",
        "source_row",
        "raw_part_candidate",
        "assigned_part",
        "part_number",
        "part_assignment_method",
        "part_assignment_confidence",
        "acceptance_criteria_text",
        "part_assignment_note",
        "inherited_from_source_row",
        "ambiguous_match_candidates",
    ]
    if not acceptance_rows:
        return pd.DataFrame(columns=columns)

    records = []
    for row in acceptance_rows:
        records.append(
            {
                "source_file": getattr(row, "source_file", ""),
                "source_page": getattr(row, "source_page", "") or getattr(row, "source_sheet", ""),
                "source_row": getattr(row, "source_row", ""),
                "raw_part_candidate": getattr(row, "raw_part_candidate", ""),
                "assigned_part": getattr(row, "part_name", ""),
                "part_number": getattr(row, "part_number", ""),
                "part_assignment_method": getattr(row, "part_assignment_method", ""),
                "part_assignment_confidence": getattr(row, "part_assignment_confidence", ""),
                "acceptance_criteria_text": getattr(row, "acceptance_criteria_text", "")
                or getattr(row, "raw_defect_criterion_text", ""),
                "part_assignment_note": getattr(row, "part_assignment_note", ""),
                "inherited_from_source_row": getattr(row, "inherited_from_source_row", ""),
                "ambiguous_match_candidates": getattr(row, "ambiguous_match_candidates", ""),
            }
        )
    return pd.DataFrame(records)[columns]


def count_assignments_by_method(acceptance_rows: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in acceptance_rows:
        method = str(getattr(row, "part_assignment_method", "")).strip() or "unassigned"
        counts[method] = counts.get(method, 0) + 1
    return counts


def controlled_parts_audit_to_dataframe(
    dictionary: BomPartDictionary,
    rejected_rows: list[dict[str, str]] | None = None,
) -> "pd.DataFrame":
    """Controlled BOM dictionary audit with accepted and rejected metadata rows."""
    import pandas as pd

    columns = [
        "part_number",
        "bom_number",
        "canonical_part_original",
        "part_display_name_en",
        "final_part_key",
        "source_file",
        "source_sheet",
        "source_row",
        "row_acceptance_status",
    ]
    records: list[dict[str, str]] = []
    for entry in dictionary.entries:
        records.append(
            {
                "part_number": entry.part_number,
                "bom_number": entry.bom_number or entry.part_number,
                "canonical_part_original": entry.canonical_part_original,
                "part_display_name_en": entry.part_name_en,
                "final_part_key": entry.final_part_key,
                "source_file": entry.source_file,
                "source_sheet": entry.source_sheet,
                "source_row": str(entry.source_row),
                "row_acceptance_status": "accepted",
            }
        )
    for row in rejected_rows or []:
        records.append(
            {
                "part_number": row.get("part_number", ""),
                "bom_number": row.get("bom_number", row.get("part_number", "")),
                "canonical_part_original": row.get("canonical_part_original", ""),
                "part_display_name_en": row.get("part_display_name_en", ""),
                "final_part_key": row.get("final_part_key", ""),
                "source_file": row.get("source_file", ""),
                "source_sheet": row.get("source_sheet", ""),
                "source_row": str(row.get("source_row", "")),
                "row_acceptance_status": row.get("row_acceptance_status", "rejected_metadata"),
            }
        )
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records)[columns]
