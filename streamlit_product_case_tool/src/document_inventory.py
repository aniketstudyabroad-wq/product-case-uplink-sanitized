"""
Phase 1: reman document ZIP inventory + acceptance criteria extraction.
Supports Excel, CSV, PDF, and DOCX acceptance files via semantic field detection.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from openpyxl import load_workbook

from src.acceptance_classifier import (
    classify_acceptance_row,
    detect_acceptance_sheet_columns,
    image_cell_present,
    update_part_context,
)
from src.acceptance_extraction_pipeline import (
    acceptance_criteria_rows_to_unified_dataframe,
    assign_and_finalize_acceptance_rows,
    collect_skipped_rows,
)
from src.semantic_field_mapper import (
    SemanticFieldAudit,
    detect_csv_semantic_fields,
    detect_excel_semantic_fields,
    is_revision_changelog_row,
    semantic_field_audit_from_map,
)

# TODO: add DOCX acceptance extraction (python-docx)
# TODO: map accepted criteria text to fixed defect attributes
# TODO: generate draft part_input_data.csv (see csv_generator.py)
# TODO: generate draft defect_state_mapping.csv (see csv_generator.py)
# TODO: allow user review/edit mappings
# TODO: export generated CSV bundle
# TODO: connect generated CSVs to framework runner (see framework_runner.py)

DocumentType = Literal[
    "Bill of Material",
    "Acceptance Criteria",
    "Cleaning Method",
    "End-of-Line Test",
    "Product Definition",
    "Other",
]

ExtractionConfidence = Literal["High", "Medium", "Low"]
ClassificationConfidence = Literal["High", "Medium", "Low"]

VARIANT_FOLDER_RE = re.compile(r"^(PD-|STR-)[\w.-]+$", re.IGNORECASE)

ACCEPTANCE_PATH_TERMS = [
    "acceptance criteria",
    "parts acceptance criteria",
    "inspection criteria",
    "acceptance",
    "criteria",
]

ACCEPTANCE_EXTRACT_EXTENSIONS = {".xlsx", ".xls", ".csv", ".pdf", ".docx"}

ExtractionStatus = Literal[
    "not_attempted",
    "extracted",
    "no_rows",
    "unsupported",
    "failed",
    "manual_review",
]


@dataclass
class ClassifiedZipFile:
    path: str
    file_name: str
    product_family: str | None
    product_variant: str | None
    detected_type: DocumentType
    confidence: ClassificationConfidence
    extension: str
    is_acceptance_criteria_candidate: bool = False
    extraction_supported: bool = False
    extraction_method: str = ""
    extraction_status: ExtractionStatus = "not_attempted"
    extraction_note: str = ""


@dataclass
class ProductVariantSummary:
    product_family: str
    product_variant: str
    file_count: int
    detected_document_types: list[str] = field(default_factory=list)


@dataclass
class DraftBomRow:
    product_variant: str
    source_file: str
    source_sheet: str
    source_row: int
    part_name: str
    quantity: str
    reuse_flag: str
    replace_flag: str
    function_test_flag: str
    acceptance_criteria_reference: str
    notes: str
    extraction_confidence: ExtractionConfidence
    part_number: str = ""
    bom_number: str = ""
    canonical_part_original: str = ""
    part_name_en: str = ""
    material: str = ""


@dataclass
class DraftAcceptanceRow:
    product_variant: str
    source_file: str
    source_sheet: str
    source_row: int
    part_name: str
    raw_defect_criterion_text: str
    accept_reject_wording: str
    inspection_method: str
    notes: str
    extraction_confidence: ExtractionConfidence
    part_context: str = ""
    row_classification: str = "Unknown / needs review"
    eligible_for_defect_state: bool = False
    acceptance_criteria_text: str = ""
    repair_method_text: str = ""
    inspection_method_text: str = ""
    ok_image_present: bool = False
    nok_image_present: bool = False
    repair_image_present: bool = False
    source_type: str = "excel_acceptance_criteria"
    source_page: str = ""
    extraction_method: str = "excel_openpyxl"
    needs_review: str = "Yes"
    extraction_note: str = ""
    raw_part_candidate: str = ""
    raw_row_text: str = ""
    bom_number: str = ""
    part_number: str = ""
    part: str = ""
    canonical_part_original: str = ""
    part_display_name_en: str = ""
    part_assignment_method: str = ""
    part_assignment_confidence: str = ""
    part_assignment_note: str = ""
    classification_confidence: str = ""
    classification_reason: str = ""
    row_status: str = ""
    notes_text: str = ""
    extraction_status: str = ""
    inherited_from_source_row: str = ""
    ambiguous_match_candidates: str = ""
    row_gate: str = ""
    context_drift_flag: str = "No"
    context_drift_candidate_part: str = ""
    context_consistency_status: str = ""
    explicit_subject_detected: str = ""
    context_consistency_reason: str = ""


@dataclass
class RemanInventoryResult:
    zip_files_detected: int
    total_zip_entries: int
    product_variants: list[ProductVariantSummary]
    files: list[ClassifiedZipFile]
    bom_rows: list[DraftBomRow]
    acceptance_rows: list[DraftAcceptanceRow]
    bom_files_detected: int
    acceptance_files_detected: int
    rows_needing_review: int
    parse_warnings: list[str]
    excel_acceptance_rows_extracted: int = 0
    pdf_acceptance_rows_extracted: int = 0
    pdf_acceptance_files_found: int = 0
    pdf_acceptance_files_not_extractable: int = 0
    pdf_files_requiring_manual_review: int = 0
    acceptance_pdf_files_detected: int = 0
    bom_column_detection_notes: list[str] = field(default_factory=list)
    bom_english_column_detected: bool = False
    semantic_field_audits: list[SemanticFieldAudit] = field(default_factory=list)
    skipped_rows: list[dict[str, str]] = field(default_factory=list)
    bom_metadata_rows_removed: int = 0
    bom_english_names_count: int = 0
    bom_rejected_audit_rows: list[dict[str, str]] = field(default_factory=list)
    acceptance_assigned_rows: int = 0
    acceptance_unassigned_rows: int = 0
    acceptance_inherited_rows: int = 0
    forbidden_candidates_blocked: int = 0
    docx_acceptance_rows_extracted: int = 0


def normalize_path(path: str) -> str:
    return path.replace("\\", "/")


def file_name_from_path(path: str) -> str:
    parts = normalize_path(path).split("/")
    return parts[-1] if parts else path


def extension_of(path: str) -> str:
    name = file_name_from_path(path).lower()
    dot = name.rfind(".")
    return name[dot:] if dot >= 0 else ""


def detect_variant_from_path(path: str) -> tuple[str | None, str | None]:
    parts = [p for p in normalize_path(path).split("/") if p]
    if len(parts) < 2:
        return None, None

    components_idx = next(
        (i for i, p in enumerate(parts) if p.lower() == "components"),
        -1,
    )
    if components_idx >= 0 and len(parts) > components_idx + 2:
        family = parts[components_idx + 1]
        variant = parts[components_idx + 2]
        if "." not in file_name_from_path(variant):
            return family, variant

    for i in range(len(parts) - 2, -1, -1):
        if VARIANT_FOLDER_RE.match(parts[i]):
            product_variant = parts[i]
            product_family = parts[i - 1] if i > 0 else "Unknown"
            return product_family, product_variant

    return None, None


def path_contains_product_definition_folder(path: str) -> bool:
    lower = normalize_path(path).lower()
    return (
        "product-definition" in lower
        or "product definition" in lower
        or "product_definition" in lower
    )


def filename_contains_variant(file_name: str, variant: str | None) -> bool:
    if not variant:
        return False
    fn = file_name.lower()
    v = variant.lower()
    if v in fn:
        return True
    compact = v.replace(".", "").replace("-", "")
    return len(compact) > 4 and compact in fn.replace(".", "").replace("-", "").replace("_", "").replace(" ", "")


def is_acceptance_criteria_candidate_path(path: str) -> bool:
    """True when filename/path suggests acceptance criteria content."""
    file_name = file_name_from_path(path).lower()
    path_lower = normalize_path(path).lower()
    combined = f"{path_lower} {file_name}"
    if "cleaning" in combined or "bill of material" in combined or "bom" in file_name:
        return False
    return any(term in combined for term in ACCEPTANCE_PATH_TERMS)


def _acceptance_extraction_support(ext: str) -> tuple[bool, str]:
    if ext == ".xlsx":
        return True, "excel_openpyxl"
    if ext == ".xls":
        return True, "excel_pandas"
    if ext == ".csv":
        return True, "csv_pandas"
    if ext == ".pdf":
        return True, "pymupdf_text"
    if ext == ".docx":
        return True, "python_docx"
    return False, ""


def enrich_classified_file(file: ClassifiedZipFile) -> ClassifiedZipFile:
    """Attach acceptance extraction metadata to a classified file record."""
    is_candidate = (
        file.detected_type == "Acceptance Criteria"
        or is_acceptance_criteria_candidate_path(file.path)
    )
    supported, method = _acceptance_extraction_support(file.extension)
    if is_candidate and file.extension not in ACCEPTANCE_EXTRACT_EXTENSIONS:
        supported = False
        method = ""
    note = ""
    status: ExtractionStatus = "not_attempted"
    if is_candidate and not supported:
        status = "unsupported"
        if file.extension == ".docx":
            note = "DOCX acceptance extraction uses table/paragraph heuristics; manual review required."
        else:
            note = f"Extension {file.extension} is not supported for acceptance extraction."
    return ClassifiedZipFile(
        path=file.path,
        file_name=file.file_name,
        product_family=file.product_family,
        product_variant=file.product_variant,
        detected_type=file.detected_type if not is_candidate else "Acceptance Criteria",
        confidence=file.confidence,
        extension=file.extension,
        is_acceptance_criteria_candidate=is_candidate,
        extraction_supported=supported,
        extraction_method=method,
        extraction_status=status,
        extraction_note=note,
    )


def classify_reman_file(
    path: str,
    product_variant: str | None,
) -> tuple[DocumentType, ClassificationConfidence]:
    file_name = file_name_from_path(path)
    n = file_name.lower()
    path_lower = normalize_path(path).lower()
    ext = extension_of(path)

    if "bom" in n or "bill of material" in n or "bill of material" in path_lower:
        strong = "bill of material" in n or "bom" in n
        return "Bill of Material", "High" if strong else "Medium"

    if is_acceptance_criteria_candidate_path(path):
        if "parts acceptance criteria" in path_lower or "parts acceptance criteria" in n:
            return "Acceptance Criteria", "High"
        if "acceptance criteria" in path_lower or "acceptance criteria" in n:
            return "Acceptance Criteria", "High"
        if "inspection criteria" in path_lower or "inspection criteria" in n:
            return "Acceptance Criteria", "High"
        if "acceptance" in n and "criteria" in n:
            return "Acceptance Criteria", "High"
        if "acceptance" in n or "criteria" in n:
            return "Acceptance Criteria", "Medium"
        return "Acceptance Criteria", "Low"

    if "cleaning" in n:
        return "Cleaning Method", "High"
    if (
        "eol" in n
        or "end of line" in n
        or "test parameters" in n
        or "end-of-line" in path_lower
    ):
        return "End-of-Line Test", "High"
    if (ext in (".docx", ".pdf")) and (
        path_contains_product_definition_folder(path)
        or filename_contains_variant(file_name, product_variant)
    ):
        return "Product Definition", "High"
    if ext in (".docx", ".pdf"):
        return "Product Definition", "Medium"

    return "Other", "Low"


def _cell_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_header(value: object) -> str:
    return _cell_str(value).lower().replace("  ", " ")


def _row_is_empty(row: list[object]) -> bool:
    return all(_cell_str(c) == "" for c in row)


def _find_header_row_index(matrix: list[list[object]], hints: list[str]) -> int:
    limit = min(len(matrix), 80)
    for r in range(limit):
        row = matrix[r]
        if not row or _row_is_empty(row):
            continue
        headers = [_normalize_header(c) for c in row]
        match_count = sum(
            1
            for h in headers
            if h and any(hint in h or h in hint for hint in hints)
        )
        has_part = any(
            h == k or h.startswith(f"{k} ")
            for h in headers
            for k in ("part", "component", "item", "no.", "no")
        )
        has_content = any(
            any(k in h for k in ("description", "quantity", "qty", "criterion", "acceptance", "defect", "reuse", "replace"))
            for h in headers
            if h
        )
        if match_count >= 2 or (has_part and has_content):
            return r
    return -1


def _build_column_map(header_row: list[object]) -> dict[str, int]:
    col_map: dict[str, int] = {}
    for idx, cell in enumerate(header_row):
        h = _normalize_header(cell)
        if h:
            col_map[h] = idx
    return col_map


def _pick_column(col_map: dict[str, int], aliases: list[str]) -> int | None:
    for alias in aliases:
        for header, idx in col_map.items():
            if header == alias or alias in header:
                return idx
    return None


def _get_cell(row: list[object], col: int | None) -> str:
    if col is None or col < 0:
        return ""
    return _cell_str(row[col]) if col < len(row) else ""


def _bom_row_confidence(row: dict[str, str]) -> ExtractionConfidence:
    if not row["part_name"]:
        return "Low"
    has_secondary = any(
        row[k]
        for k in (
            "quantity",
            "reuse_flag",
            "replace_flag",
            "acceptance_criteria_reference",
        )
    )
    return "High" if has_secondary else "Medium"


def _acceptance_row_confidence(
    part_name: str,
    raw_text: str,
    part_inferred: bool,
) -> ExtractionConfidence:
    if part_name and raw_text:
        return "High"
    if raw_text and part_inferred:
        return "Medium"
    if raw_text:
        return "Medium"
    return "Low"


def _sheet_to_matrix(workbook_path: io.BytesIO, sheet_name: str) -> list[list[object]]:
    wb = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        ws = wb[sheet_name]
        return [list(row) for row in ws.iter_rows(values_only=True)]
    finally:
        wb.close()


def extract_bom_rows_from_workbook_bytes(
    data: bytes,
    source_file: str,
    product_variant: str,
) -> tuple[list[DraftBomRow], list[str], bool, int, list[dict[str, str]]]:
    from src.bom_part_dictionary import detect_bom_sheet_columns, final_part_name
    from src.part_validation import is_bom_metadata_row, is_forbidden_part_candidate

    buffer = io.BytesIO(data)
    wb = load_workbook(buffer, read_only=True, data_only=True)
    rows: list[DraftBomRow] = []
    parse_notes: list[str] = []
    english_detected = False
    metadata_skipped = 0
    rejected_audit: list[dict[str, str]] = []

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            matrix = [list(r) for r in ws.iter_rows(values_only=True)]
            column_map = detect_bom_sheet_columns(matrix)
            if column_map is None:
                continue

            parse_notes.extend(
                [f"{source_file} / {sheet_name}: {note}" for note in column_map.parse_notes]
            )
            english_values_found = False

            for r in range(0, column_map.data_start_row):
                pre_row = matrix[r]
                if not pre_row or _row_is_empty(pre_row):
                    continue
                pre_original = _get_cell(pre_row, column_map.original_desc_col)
                pre_english = _get_cell(pre_row, column_map.english_desc_col)
                pre_number = _get_cell(pre_row, column_map.part_number_col)
                if is_bom_metadata_row(pre_number, pre_original, pre_english, ""):
                    rejected_audit.append(
                        {
                            "part_number": pre_number,
                            "bom_number": pre_number,
                            "canonical_part_original": pre_original,
                            "part_display_name_en": pre_english,
                            "final_part_key": "",
                            "source_file": source_file,
                            "source_sheet": sheet_name,
                            "source_row": str(r + 1),
                            "row_acceptance_status": "rejected_metadata",
                        }
                    )

            col_map = _build_column_map(matrix[column_map.subheader_row])
            reuse_col = _pick_column(col_map, ["reuse"])
            replace_col = _pick_column(col_map, ["replace", "replacement"])
            fn_test_col = _pick_column(col_map, ["function test", "functional test", "fct test"])
            ac_col = _pick_column(col_map, ["acceptance criteria", "acceptance", "ac reference"])
            notes_col = _pick_column(col_map, ["notes", "comment", "remarks"])

            for r in range(column_map.data_start_row, len(matrix)):
                row = matrix[r]
                if not row or _row_is_empty(row):
                    continue

                part_number = _get_cell(row, column_map.part_number_col)
                bom_number = _get_cell(row, column_map.bom_number_col)
                original = _get_cell(row, column_map.original_desc_col)
                english = _get_cell(row, column_map.english_desc_col)
                quantity = _get_cell(row, column_map.quantity_col)
                material = _get_cell(row, column_map.material_col)
                if english.strip():
                    english_values_found = True
                if is_bom_metadata_row(part_number, original, english, quantity):
                    metadata_skipped += 1
                    rejected_audit.append(
                        {
                            "part_number": part_number,
                            "bom_number": part_number,
                            "canonical_part_original": original,
                            "part_display_name_en": english,
                            "final_part_key": "",
                            "source_file": source_file,
                            "source_sheet": sheet_name,
                            "source_row": str(r + 1),
                            "row_acceptance_status": "rejected_metadata",
                        }
                    )
                    continue

                final_part = final_part_name(english, original)
                if not final_part or is_forbidden_part_candidate(final_part):
                    metadata_skipped += 1
                    rejected_audit.append(
                        {
                            "part_number": part_number,
                            "bom_number": part_number,
                            "canonical_part_original": original,
                            "part_display_name_en": english,
                            "final_part_key": final_part,
                            "source_file": source_file,
                            "source_sheet": sheet_name,
                            "source_row": str(r + 1),
                            "row_acceptance_status": "rejected_forbidden",
                        }
                    )
                    continue

                draft_data = {
                    "part_name": final_part,
                    "quantity": quantity,
                    "reuse_flag": _get_cell(row, reuse_col),
                    "replace_flag": _get_cell(row, replace_col),
                    "acceptance_criteria_reference": _get_cell(row, ac_col),
                }
                rows.append(
                    DraftBomRow(
                        product_variant=product_variant,
                        source_file=source_file,
                        source_sheet=sheet_name,
                        source_row=r + 1,
                        part_name=final_part,
                        quantity=quantity,
                        reuse_flag=draft_data["reuse_flag"],
                        replace_flag=draft_data["replace_flag"],
                        function_test_flag=_get_cell(row, fn_test_col),
                        acceptance_criteria_reference=draft_data["acceptance_criteria_reference"],
                        notes=_get_cell(row, notes_col),
                        extraction_confidence=_bom_row_confidence(draft_data),
                        part_number=part_number,
                        bom_number=bom_number,
                        canonical_part_original=original,
                        part_name_en=english,
                        material=material,
                    )
                )
            if column_map.english_desc_col is not None and english_values_found:
                english_detected = True
    finally:
        wb.close()

    return rows, parse_notes, english_detected, metadata_skipped, rejected_audit


def extract_acceptance_rows_from_workbook_bytes(
    data: bytes,
    source_file: str,
    product_variant: str,
    semantic_audits: list[SemanticFieldAudit] | None = None,
) -> list[DraftAcceptanceRow]:
    buffer = io.BytesIO(data)
    wb = load_workbook(buffer, read_only=True, data_only=True)
    rows: list[DraftAcceptanceRow] = []
    audits = semantic_audits if semantic_audits is not None else []

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            matrix = [list(r) for r in ws.iter_rows(values_only=True)]
            fieldmap = detect_excel_semantic_fields(matrix)
            if fieldmap is None or (
                fieldmap.acceptance_criteria_col is None
                and fieldmap.criteria_text_fallback_col is None
            ):
                continue

            audits.append(
                semantic_field_audit_from_map(source_file, sheet_name, fieldmap)
            )

            part_col = fieldmap.part_col
            acceptance_col = fieldmap.acceptance_criteria_col
            criteria_fallback_col = fieldmap.criteria_text_fallback_col
            repair_col = fieldmap.repair_method_col
            bom_col = fieldmap.bom_number_col
            ok_col = fieldmap.ok_image_col
            nok_col = fieldmap.nok_image_col
            repair_image_col = fieldmap.repair_image_col

            current_part_context = ""

            for r in range(fieldmap.data_start_row, len(matrix)):
                row = matrix[r]
                if not row or _row_is_empty(row):
                    continue
                if is_revision_changelog_row(row):
                    continue

                part_direct = _get_cell(row, part_col)
                acceptance_text = _get_cell(row, acceptance_col)
                if not acceptance_text.strip() and criteria_fallback_col is not None:
                    acceptance_text = _get_cell(row, criteria_fallback_col)
                repair_text = _get_cell(row, repair_col)
                if (
                    criteria_fallback_col is not None
                    and acceptance_col is None
                    and repair_col == criteria_fallback_col
                ):
                    repair_text = ""
                bom_number = _get_cell(row, bom_col)
                part_number_cell = _get_cell(row, fieldmap.part_number_col)
                raw_row_text = " | ".join(_cell_str(c) for c in row if _cell_str(c))

                ok_present = image_cell_present(row[ok_col]) if ok_col is not None and ok_col < len(row) else False
                nok_present = (
                    image_cell_present(row[nok_col]) if nok_col is not None and nok_col < len(row) else False
                )
                repair_image = (
                    image_cell_present(row[repair_image_col])
                    if repair_image_col is not None and repair_image_col < len(row)
                    else False
                )

                has_acceptance = bool(acceptance_text.strip())
                if not has_acceptance:
                    if part_direct:
                        current_part_context = part_direct
                    elif part_number_cell and part_direct:
                        current_part_context = part_direct
                    continue

                classified = classify_acceptance_row(
                    part_direct,
                    acceptance_text,
                    "",
                    "",
                    current_part_context,
                    repair_method_text=repair_text,
                )
                current_part_context = update_part_context(
                    current_part_context, classified, part_direct
                )

                raw_candidate = part_direct.strip()
                if not raw_candidate:
                    raw_candidate = current_part_context.strip()
                if not raw_candidate:
                    raw_candidate = classified.part_name.strip()
                part_inferred = (
                    not part_direct
                    and bool(current_part_context)
                    and bool(acceptance_text)
                )

                rows.append(
                    DraftAcceptanceRow(
                        product_variant=product_variant,
                        source_file=source_file,
                        source_sheet=sheet_name,
                        source_row=r + 1,
                        part_name="",
                        raw_part_candidate=raw_candidate,
                        raw_row_text=raw_row_text,
                        bom_number=bom_number,
                        part_number=part_number_cell,
                        raw_defect_criterion_text=acceptance_text,
                        accept_reject_wording="",
                        inspection_method="",
                        notes="",
                        extraction_confidence=_acceptance_row_confidence(
                            raw_candidate, acceptance_text, part_inferred
                        ),
                        part_context=classified.part_context,
                        row_classification=classified.row_classification,
                        eligible_for_defect_state=classified.eligible_for_defect_state,
                        acceptance_criteria_text=acceptance_text,
                        repair_method_text=repair_text,
                        ok_image_present=ok_present,
                        nok_image_present=nok_present,
                        repair_image_present=repair_image,
                        source_type="excel_acceptance_criteria",
                        source_page=sheet_name,
                        extraction_method="excel_openpyxl",
                        needs_review="Yes",
                        extraction_note="Extracted from Excel acceptance criteria sheet",
                        classification_confidence=classified.classification_confidence,
                        classification_reason=classified.classification_reason
                        or (classified.skip_reason or ""),
                    )
                )
    finally:
        wb.close()

    return rows


def extract_acceptance_rows_from_csv_bytes(
    data: bytes,
    source_file: str,
    product_variant: str,
    semantic_audits: list[SemanticFieldAudit] | None = None,
) -> list[DraftAcceptanceRow]:
    """Semantic CSV acceptance extraction."""
    buffer = io.BytesIO(data)
    try:
        df = pd.read_csv(buffer)
    except Exception:
        return []

    if df.empty:
        return []

    columns = [str(c) for c in df.columns]
    fieldmap = detect_csv_semantic_fields(columns)
    audits = semantic_audits if semantic_audits is not None else []
    audits.append(semantic_field_audit_from_map(source_file, "CSV", fieldmap))

    part_col = fieldmap.part_col
    acceptance_col = fieldmap.acceptance_criteria_col
    repair_col = fieldmap.repair_method_col
    bom_col = fieldmap.bom_number_col
    pn_col = fieldmap.part_number_col

    rows: list[DraftAcceptanceRow] = []
    for idx, record in df.iterrows():
        values = [str(record.get(c, "")).strip() for c in df.columns]
        raw_row_text = " | ".join(v for v in values if v)
        part = values[part_col].strip() if part_col is not None and part_col < len(values) else ""
        acceptance_text = (
            values[acceptance_col].strip() if acceptance_col is not None and acceptance_col < len(values) else ""
        )
        repair_text = values[repair_col].strip() if repair_col is not None and repair_col < len(values) else ""
        bom_number = values[bom_col].strip() if bom_col is not None and bom_col < len(values) else ""
        part_number = values[pn_col].strip() if pn_col is not None and pn_col < len(values) else ""

        if not acceptance_text:
            continue

        classified = classify_acceptance_row(
            part, acceptance_text, "", "", "", repair_method_text=repair_text
        )
        raw_candidate = part or classified.part_name
        rows.append(
            DraftAcceptanceRow(
                product_variant=product_variant,
                source_file=source_file,
                source_sheet="CSV",
                source_row=int(idx) + 2,
                part_name="",
                raw_part_candidate=raw_candidate,
                raw_row_text=raw_row_text,
                bom_number=bom_number,
                part_number=part_number,
                raw_defect_criterion_text=acceptance_text,
                accept_reject_wording="",
                inspection_method="",
                notes="",
                extraction_confidence=_acceptance_row_confidence(
                    classified.part_name or part, acceptance_text, False
                ),
                part_context=classified.part_context,
                row_classification=classified.row_classification,
                eligible_for_defect_state=classified.eligible_for_defect_state,
                acceptance_criteria_text=acceptance_text,
                repair_method_text=repair_text,
                source_type="csv_acceptance_criteria",
                source_page="",
                extraction_method="csv_pandas",
                needs_review="Yes",
                extraction_note="Extracted from CSV acceptance file",
                classification_confidence=classified.classification_confidence,
                classification_reason=classified.classification_reason or (classified.skip_reason or ""),
            )
        )
    return rows


def extract_acceptance_rows_from_xls_bytes(
    data: bytes,
    source_file: str,
    product_variant: str,
) -> list[DraftAcceptanceRow]:
    """Try legacy .xls extraction via pandas; falls back to empty on failure."""
    buffer = io.BytesIO(data)
    try:
        sheets = pd.read_excel(buffer, sheet_name=None, engine=None)
    except Exception:
        return []

    rows: list[DraftAcceptanceRow] = []
    for sheet_name, df in sheets.items():
        if df is None or df.empty:
            continue
        matrix = [list(df.columns)] + df.fillna("").astype(str).values.tolist()
        column_map = detect_acceptance_sheet_columns(matrix)
        if column_map is None:
            continue
        part_col = column_map.part_col
        acceptance_col = column_map.acceptance_criteria_desc_col
        repair_col = column_map.repair_method_desc_col
        current_part_context = ""
        for r in range(column_map.data_start_row, len(matrix)):
            row = matrix[r]
            part_direct = _get_cell(row, part_col)
            acceptance_text = _get_cell(row, acceptance_col)
            repair_text = _get_cell(row, repair_col)
            if not acceptance_text and not part_direct:
                continue
            classified = classify_acceptance_row(
                part_direct, acceptance_text, "", "", current_part_context
            )
            current_part_context = update_part_context(
                current_part_context, classified, part_direct
            )
            raw_candidate = part_direct.strip() if part_direct else current_part_context.strip()
            if not raw_candidate:
                raw_candidate = classified.part_name.strip()
            rows.append(
                DraftAcceptanceRow(
                    product_variant=product_variant,
                    source_file=source_file,
                    source_sheet=str(sheet_name),
                    source_row=r + 1,
                    part_name="",
                    raw_part_candidate=raw_candidate,
                    raw_defect_criterion_text=acceptance_text,
                    accept_reject_wording="",
                    inspection_method="",
                    notes="",
                    extraction_confidence=_acceptance_row_confidence(
                        classified.part_name, acceptance_text, False
                    ),
                    part_context=classified.part_context,
                    row_classification=classified.row_classification,
                    eligible_for_defect_state=classified.eligible_for_defect_state,
                    acceptance_criteria_text=acceptance_text,
                    repair_method_text=repair_text,
                    source_type="excel_acceptance_criteria",
                    source_page=str(sheet_name),
                    extraction_method="excel_pandas",
                    needs_review="Yes",
                    extraction_note="Extracted from legacy .xls acceptance file",
                )
            )
    return rows


def _external_dataframe_to_draft_rows(
    ext_df: pd.DataFrame,
    product_variant: str,
    source_file: str,
    source_type: str,
) -> list[DraftAcceptanceRow]:
    if ext_df is None or ext_df.empty:
        return []

    rows: list[DraftAcceptanceRow] = []
    for _, record in ext_df.iterrows():
        acceptance_text = str(record.get("acceptance_criteria_text", "")).strip()
        if not acceptance_text:
            continue
        part = str(record.get("part", "")).strip()
        repair_text = str(record.get("repair_method_text", "")).strip()
        raw_row_text = str(record.get("raw_row_text", "")).strip() or acceptance_text
        classified = classify_acceptance_row(
            part, acceptance_text, "", "", part, repair_method_text=repair_text
        )
        conf = str(record.get("extraction_confidence", "Low"))
        if conf not in ("High", "Medium", "Low"):
            conf = "Low"

        rows.append(
            DraftAcceptanceRow(
                product_variant=product_variant,
                source_file=source_file,
                source_sheet="",
                source_row=int(str(record.get("source_row", "0")) or 0),
                part_name="",
                raw_part_candidate=part or classified.part_name,
                raw_row_text=raw_row_text,
                raw_defect_criterion_text=acceptance_text,
                accept_reject_wording="",
                inspection_method="",
                notes="",
                extraction_confidence=conf,  # type: ignore[arg-type]
                part_context=part,
                row_classification=classified.row_classification,
                eligible_for_defect_state=classified.eligible_for_defect_state,
                acceptance_criteria_text=acceptance_text,
                repair_method_text=repair_text,
                source_type=source_type,
                source_page=str(record.get("source_page", "")),
                extraction_method=str(record.get("extraction_method", "pymupdf_text")),
                needs_review=str(record.get("needs_review", "Yes")),
                extraction_note=str(record.get("extraction_note", "")),
                classification_confidence=classified.classification_confidence,
                classification_reason=classified.classification_reason or (classified.skip_reason or ""),
            )
        )
    return rows


def _pdf_dataframe_to_draft_rows(
    pdf_df: pd.DataFrame,
    product_variant: str,
    source_file: str,
) -> list[DraftAcceptanceRow]:
    return _external_dataframe_to_draft_rows(
        pdf_df, product_variant, source_file, "pdf_acceptance_criteria"
    )


def acceptance_criteria_rows_to_dataframe(rows: list[DraftAcceptanceRow]) -> pd.DataFrame:
    """Unified acceptance criteria rows for Excel, PDF, CSV, and DOCX sources."""
    return acceptance_criteria_rows_to_unified_dataframe(rows)


def variant_acceptance_extraction_status(
    files: list[ClassifiedZipFile],
    acceptance_rows: list[DraftAcceptanceRow],
    variant: str,
) -> str:
    """Human-readable extraction completeness for a product variant."""
    variant_files = [
        f
        for f in files
        if (f.product_variant or "Unassigned") == variant and f.is_acceptance_criteria_candidate
    ]
    if not variant_files:
        return "No acceptance criteria files detected"

    variant_rows = [r for r in acceptance_rows if r.product_variant == variant]
    pdf_files = [f for f in variant_files if f.extension == ".pdf"]
    pdf_rows = [r for r in variant_rows if r.source_type == "pdf_acceptance_criteria"]

    if pdf_files and not pdf_rows:
        return "Acceptance criteria present but not machine-extracted"

    if variant_rows:
        return "Extracted"

    failed = [f for f in variant_files if f.extraction_status in ("no_rows", "failed", "manual_review")]
    if failed:
        return "Acceptance criteria present but not machine-extracted"

    return "No structured rows extracted"


def _build_variant_summaries(files: list[ClassifiedZipFile]) -> list[ProductVariantSummary]:
    summary_map: dict[str, ProductVariantSummary] = {}

    for f in files:
        family = f.product_family or "Unknown"
        variant = f.product_variant or "Unassigned"
        key = f"{family}\0{variant}"
        if key not in summary_map:
            summary_map[key] = ProductVariantSummary(
                product_family=family,
                product_variant=variant,
                file_count=0,
                detected_document_types=[],
            )
        entry = summary_map[key]
        entry.file_count += 1
        if f.detected_type not in entry.detected_document_types:
            entry.detected_document_types.append(f.detected_type)

    return sorted(
        summary_map.values(),
        key=lambda s: (s.product_family, s.product_variant),
    )


def _count_rows_needing_review(
    bom_rows: list[DraftBomRow],
    acceptance_rows: list[DraftAcceptanceRow],
) -> int:
    def needs_review(conf: ExtractionConfidence) -> bool:
        return conf in ("Low", "Medium")

    return sum(1 for r in bom_rows if needs_review(r.extraction_confidence)) + sum(
        1 for r in acceptance_rows if needs_review(r.extraction_confidence)
    )


def _acceptance_doc_stem(path: str) -> str:
    """Normalized document stem for matching Excel/PDF acceptance pairs."""
    name = file_name_from_path(path).lower()
    for ext in (".xlsx", ".xls", ".pdf", ".csv", ".docx"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return re.sub(r"[^a-z0-9]+", "", name)


def apply_excel_first_acceptance_selection(
    acceptance_rows: list[DraftAcceptanceRow],
    files: list[ClassifiedZipFile],
) -> tuple[list[DraftAcceptanceRow], list[str]]:
    """
    When Excel and PDF acceptance files share the same document stem for a variant,
    keep Excel rows as the primary mapping source and demote PDF rows to fallback/audit only.
    PDF is used only when no matching Excel rows were successfully extracted.
    """
    warnings: list[str] = []
    excel_success_by_variant: dict[str, set[str]] = {}

    for row in acceptance_rows:
        if row.source_type != "excel_acceptance_criteria":
            continue
        variant = row.product_variant or "Unassigned"
        excel_success_by_variant.setdefault(variant, set()).add(
            _acceptance_doc_stem(row.source_file)
        )

    for file in files:
        if (
            file.is_acceptance_criteria_candidate
            and file.extension == ".xlsx"
            and file.extraction_status == "extracted"
        ):
            variant = file.product_variant or "Unassigned"
            excel_success_by_variant.setdefault(variant, set()).add(_acceptance_doc_stem(file.path))

    if not excel_success_by_variant:
        return acceptance_rows, warnings

    filtered: list[DraftAcceptanceRow] = []
    demoted_pdf_rows = 0
    for row in acceptance_rows:
        if row.source_type != "pdf_acceptance_criteria":
            filtered.append(row)
            continue
        variant = row.product_variant or "Unassigned"
        stem = _acceptance_doc_stem(row.source_file)
        if stem in excel_success_by_variant.get(variant, set()):
            demoted_pdf_rows += 1
            note = row.extraction_note or ""
            row.extraction_note = (
                f"{note}; pdf_fallback_audit_only (Excel primary for same document)".strip("; ")
            )
            continue
        filtered.append(row)

    for file in files:
        if file.extension != ".pdf" or not file.is_acceptance_criteria_candidate:
            continue
        variant = file.product_variant or "Unassigned"
        stem = _acceptance_doc_stem(file.path)
        if stem in excel_success_by_variant.get(variant, set()):
            file.extraction_note = (
                f"{file.extraction_note}; Excel primary — PDF retained for audit/fallback only".strip("; ")
            )

    if demoted_pdf_rows:
        warnings.append(
            f"Excel-first source selection: {demoted_pdf_rows} PDF acceptance row(s) "
            "demoted to audit/fallback; structured Excel is the primary source."
        )
    return filtered, warnings


def _extract_acceptance_from_file(
    file: ClassifiedZipFile,
    data: bytes,
    variant: str,
    semantic_audits: list[SemanticFieldAudit],
) -> list[DraftAcceptanceRow]:
    if file.extension == ".xlsx":
        return extract_acceptance_rows_from_workbook_bytes(
            data, file.path, variant, semantic_audits
        )
    if file.extension == ".xls":
        return extract_acceptance_rows_from_xls_bytes(data, file.path, variant)
    if file.extension == ".csv":
        return extract_acceptance_rows_from_csv_bytes(
            data, file.path, variant, semantic_audits
        )
    if file.extension == ".pdf":
        from src.pdf_acceptance_extractor import extract_acceptance_from_pdf

        pdf_df = extract_acceptance_from_pdf(data, file.path, variant)
        semantic_audits.append(
            SemanticFieldAudit(
                source_file=file.path,
                source_sheet_or_page="PDF text layer",
                detected_part_field="inferred from headings",
                detected_acceptance_field="line-level signal detection",
                detected_repair_field="repair section markers",
                confidence="Low",
                notes="PDF acceptance file extracted as low-confidence text; manual review required",
            )
        )
        return _pdf_dataframe_to_draft_rows(pdf_df, variant, file.path)
    if file.extension == ".docx":
        from src.docx_acceptance_extractor import extract_acceptance_from_docx

        docx_df = extract_acceptance_from_docx(data, file.path, variant)
        semantic_audits.append(
            SemanticFieldAudit(
                source_file=file.path,
                source_sheet_or_page="DOCX tables/paragraphs",
                detected_part_field="semantic table headers",
                detected_acceptance_field="semantic table headers",
                detected_repair_field="semantic table headers",
                confidence="Medium",
                notes="DOCX extraction uses semantic headers; manual review required",
            )
        )
        return _external_dataframe_to_draft_rows(
            docx_df, variant, file.path, "docx_acceptance_criteria"
        )
    return []


def build_reman_inventory_from_zip_bytes(
    zip_name: str,
    zip_bytes: bytes,
) -> RemanInventoryResult:
    """Read one product ZIP and produce Phase 1 inventory + draft extraction tables."""
    files: list[ClassifiedZipFile] = []
    bom_rows: list[DraftBomRow] = []
    acceptance_rows: list[DraftAcceptanceRow] = []
    parse_warnings: list[str] = []
    bom_column_notes: list[str] = []
    bom_english_detected = False
    semantic_audits: list[SemanticFieldAudit] = []
    bom_metadata_skipped = 0
    bom_rejected_audit: list[dict[str, str]] = []
    total_zip_entries = 0

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile:
        return RemanInventoryResult(
            zip_files_detected=1,
            total_zip_entries=0,
            product_variants=[],
            files=[],
            bom_rows=[],
            acceptance_rows=[],
            bom_files_detected=0,
            acceptance_files_detected=0,
            rows_needing_review=0,
            parse_warnings=[f'Could not open ZIP "{zip_name}".'],
        )

    with zf:
        entries = [info for info in zf.infolist() if not info.is_dir()]
        total_zip_entries = len(entries)

        classified: list[ClassifiedZipFile] = []
        for info in entries:
            path = normalize_path(info.filename)
            family, variant = detect_variant_from_path(path)
            detected_type, confidence = classify_reman_file(path, variant)
            base = ClassifiedZipFile(
                path=path,
                file_name=file_name_from_path(path),
                product_family=family,
                product_variant=variant,
                detected_type=detected_type,
                confidence=confidence,
                extension=extension_of(path),
            )
            classified.append(enrich_classified_file(base))
        files.extend(classified)

        for file in classified:
            variant = file.product_variant or "Unassigned"
            source_file = file.path

            if file.detected_type == "Bill of Material" and file.extension == ".xlsx":
                try:
                    data = zf.read(file.path)
                    extracted_bom, notes, english_found, meta_skipped, rejected = (
                        extract_bom_rows_from_workbook_bytes(data, source_file, variant)
                    )
                    bom_rows.extend(extracted_bom)
                    bom_column_notes.extend(notes)
                    bom_english_detected = bom_english_detected or english_found
                    bom_metadata_skipped += meta_skipped
                    bom_rejected_audit.extend(rejected)
                except KeyError:
                    parse_warnings.append(f'Could not read "{source_file}" from ZIP.')
                except Exception:
                    parse_warnings.append(f'Could not parse BOM Excel "{source_file}".')
                continue

            if not file.is_acceptance_criteria_candidate:
                continue

            if not file.extraction_supported:
                file.extraction_status = "unsupported"
                continue

            try:
                data = zf.read(file.path)
            except KeyError:
                file.extraction_status = "failed"
                file.extraction_note = "Could not read file from ZIP."
                parse_warnings.append(f'Could not read "{source_file}" from ZIP.')
                continue

            try:
                extracted = _extract_acceptance_from_file(file, data, variant, semantic_audits)
                acceptance_rows.extend(extracted)
                if extracted:
                    file.extraction_status = "extracted"
                    file.extraction_note = f"Extracted {len(extracted)} acceptance row(s)."
                else:
                    file.extraction_status = "no_rows"
                    file.extraction_note = (
                        "No structured acceptance rows were extracted. Manual review required."
                    )
                    if file.extension == ".pdf":
                        parse_warnings.append(
                            f'PDF acceptance criteria file found ("{source_file}"), but no '
                            "structured acceptance rows were extracted. Manual review required."
                        )
                    else:
                        parse_warnings.append(
                            f'Acceptance file "{source_file}" produced zero extractable rows.'
                        )
            except Exception as exc:
                file.extraction_status = "failed"
                file.extraction_note = str(exc)
                parse_warnings.append(f'Could not parse acceptance file "{source_file}": {exc}')

    acceptance_rows, excel_first_warnings = apply_excel_first_acceptance_selection(
        acceptance_rows, classified
    )
    parse_warnings.extend(excel_first_warnings)

    pipeline = assign_and_finalize_acceptance_rows(
        acceptance_rows,
        bom_rows,
        bom_parse_notes=bom_column_notes,
        english_column_detected=bom_english_detected,
        semantic_audits=semantic_audits,
    )
    parse_warnings.extend(pipeline.parse_warnings)
    skipped_rows = collect_skipped_rows(acceptance_rows)
    bom_dictionary = pipeline.bom_dictionary

    bom_files_detected = sum(
        1
        for f in files
        if f.detected_type == "Bill of Material" and f.extension == ".xlsx"
    )
    acceptance_files_detected = sum(
        1
        for f in files
        if f.is_acceptance_criteria_candidate
        and f.extension in ACCEPTANCE_EXTRACT_EXTENSIONS
    )
    acceptance_pdf_files_detected = sum(
        1 for f in files if f.is_acceptance_criteria_candidate and f.extension == ".pdf"
    )
    pdf_acceptance_files_found = acceptance_pdf_files_detected
    pdf_acceptance_files_not_extractable = sum(
        1
        for f in files
        if f.is_acceptance_criteria_candidate
        and f.extension == ".pdf"
        and f.extraction_status in ("no_rows", "failed")
    )
    pdf_files_requiring_manual_review = sum(
        1
        for f in files
        if f.is_acceptance_criteria_candidate
        and f.extension == ".pdf"
        and f.extraction_status in ("no_rows", "failed", "manual_review", "unsupported")
    )
    excel_acceptance_rows_extracted = sum(
        1 for r in acceptance_rows if r.source_type == "excel_acceptance_criteria"
    )
    pdf_acceptance_rows_extracted = sum(
        1 for r in acceptance_rows if r.source_type == "pdf_acceptance_criteria"
    )
    docx_acceptance_rows_extracted = sum(
        1 for r in acceptance_rows if r.source_type == "docx_acceptance_criteria"
    )

    return RemanInventoryResult(
        zip_files_detected=1,
        total_zip_entries=total_zip_entries,
        product_variants=_build_variant_summaries(files),
        files=files,
        bom_rows=bom_rows,
        acceptance_rows=acceptance_rows,
        bom_files_detected=bom_files_detected,
        acceptance_files_detected=acceptance_files_detected,
        rows_needing_review=_count_rows_needing_review(bom_rows, acceptance_rows),
        parse_warnings=parse_warnings,
        excel_acceptance_rows_extracted=excel_acceptance_rows_extracted,
        pdf_acceptance_rows_extracted=pdf_acceptance_rows_extracted,
        pdf_acceptance_files_found=pdf_acceptance_files_found,
        pdf_acceptance_files_not_extractable=pdf_acceptance_files_not_extractable,
        pdf_files_requiring_manual_review=pdf_files_requiring_manual_review,
        acceptance_pdf_files_detected=acceptance_pdf_files_detected,
        bom_column_detection_notes=bom_column_notes,
        bom_english_column_detected=bom_english_detected,
        semantic_field_audits=semantic_audits,
        skipped_rows=skipped_rows,
        bom_metadata_rows_removed=bom_metadata_skipped
        + getattr(bom_dictionary, "metadata_rows_removed", 0),
        bom_english_names_count=getattr(bom_dictionary, "english_names_count", 0),
        bom_rejected_audit_rows=bom_rejected_audit,
        acceptance_assigned_rows=pipeline.assigned_rows,
        acceptance_unassigned_rows=pipeline.unassigned_rows,
        acceptance_inherited_rows=pipeline.inherited_context_rows,
        forbidden_candidates_blocked=pipeline.forbidden_candidates_blocked,
        docx_acceptance_rows_extracted=docx_acceptance_rows_extracted,
    )


def filter_inventory_by_variant(
    rows: list,
    selected_variant: str | None,
    unassigned_label: str = "Unassigned",
) -> list:
    if not selected_variant:
        return rows
    return [r for r in rows if getattr(r, "product_variant", unassigned_label) == selected_variant]


def filter_files_by_variant(
    files: list[ClassifiedZipFile],
    selected_variant: str | None,
) -> list[ClassifiedZipFile]:
    if not selected_variant:
        return files
    return [f for f in files if (f.product_variant or "Unassigned") == selected_variant]


def bom_rows_to_dataframe(rows: list[DraftBomRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "product_variant",
                "source_file",
                "source_sheet",
                "source_row",
                "part_number",
                "canonical_part_original",
                "part_name_en",
                "part_name",
                "quantity",
                "material",
                "reuse_flag",
                "replace_flag",
                "function_test_flag",
                "acceptance_criteria_reference",
                "notes",
                "extraction_confidence",
            ]
        )
    return pd.DataFrame([vars(r) for r in rows])


def acceptance_rows_to_dataframe(rows: list[DraftAcceptanceRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "product_variant",
                "source_file",
                "source_sheet",
                "source_row",
                "part_name",
                "raw_part_candidate",
                "part_number",
                "canonical_part_original",
                "part_assignment_method",
                "part_assignment_confidence",
                "part_assignment_note",
                "raw_defect_criterion_text",
                "acceptance_criteria_text",
                "repair_method_text",
                "accept_reject_wording",
                "inspection_method",
                "notes",
                "extraction_confidence",
                "part_context",
                "row_classification",
                "eligible_for_defect_state",
                "ok_image_present",
                "nok_image_present",
                "repair_image_present",
            ]
        )
    return pd.DataFrame([vars(r) for r in rows])


def classified_files_to_dataframe(files: list[ClassifiedZipFile]) -> pd.DataFrame:
    if not files:
        return pd.DataFrame(
            columns=[
                "path",
                "file_name",
                "product_family",
                "product_variant",
                "detected_type",
                "confidence",
                "extension",
                "is_acceptance_criteria_candidate",
                "extraction_supported",
                "extraction_method",
                "extraction_status",
                "extraction_note",
            ]
        )
    return pd.DataFrame([vars(f) for f in files])
