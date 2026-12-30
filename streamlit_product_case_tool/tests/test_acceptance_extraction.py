"""Regression tests for generalized acceptance criteria extraction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.acceptance_classifier import classify_acceptance_row
from src.acceptance_extraction_pipeline import compute_row_status
from src.bom_part_dictionary import (
    BomPartDictionary,
    BomPartEntry,
    assign_part_from_controlled_dictionary,
)
from src.defect_mapper import (
    derive_defect_state_label,
    derive_defect_states_from_criterion,
    is_acceptance_boundary_ambiguous,
    is_inspection_only_text,
    is_measurable_criterion,
)
from src.part_validation import (
    is_bom_metadata_row,
    is_defect_category_label,
    is_forbidden_part_candidate,
)
from src.document_inventory import DraftAcceptanceRow
from src.semantic_field_mapper import detect_excel_semantic_fields


def _dictionary() -> BomPartDictionary:
    entry = BomPartEntry(
        product_variant="PD-TEST",
        part_number="12345",
        bom_number="1.1",
        canonical_part_original="VINDING",
        part_name_en="Excitation winding",
        normalized_original="vinding",
        normalized_en="excitationwinding",
        final_part_key="Excitation winding",
        source_file="bom.xlsx",
        source_sheet="Sheet1",
        source_row=2,
    )
    return BomPartDictionary(entries=[entry], by_variant={"PD-TEST": [entry]}, english_column_detected=True, parse_notes=[])


def test_nr_in_bom_multilevel_acceptance_headers():
    matrix = [
        ["", "", "", "", "", "", "", "", "", ""],
        ["Nr in BoM", "Part description", "Acceptance Criteria", "", "", "", "", "", "", ""],
        ["", "", "OK", "", "", "NOK", "", "", "REPAIR", "Description"],
        ["1.1", "EXCITATION WINDING", "", "", "", "", "", "", "", "No crack allowed"],
        ["1.2", "POLE SHOE", "", "", "", "", "", "", "", "No pitting allowed"],
    ]
    fieldmap = detect_excel_semantic_fields(matrix)
    assert fieldmap is not None
    assert fieldmap.bom_number_col == 0
    assert fieldmap.part_col == 1
    assert fieldmap.criteria_text_fallback_col == 9
    assert fieldmap.repair_method_col == 9


def test_duplicate_description_parent_headers():
    matrix = [
        ["", "Acceptance Criteria", "", "Repair methods", ""],
        ["Part", "Description", "OK", "Description", "REPAIR"],
        ["EXCITATION WINDING", "No crack allowed", "img", "Polish surface", "img"],
    ]
    fieldmap = detect_excel_semantic_fields(matrix)
    assert fieldmap is not None
    assert fieldmap.acceptance_criteria_col == 1
    assert fieldmap.repair_method_col == 3
    assert fieldmap.duplicate_description_resolved is True


def test_uppercase_part_with_acceptance_not_skipped_after_assignment():
    classified = classify_acceptance_row(
        "EXCITATION WINDING",
        "No crack, pitting or deformation allowed.",
        "",
        "",
        "",
        controlled_part="Excitation winding",
    )
    assert classified.eligible_for_defect_state is True
    assert classified.row_classification == "Acceptance condition"


def test_forbidden_fake_parts_rejected():
    for fake in (
        "Corrosion",
        "Wear",
        "Damage",
        "1.00",
        "4.00",
        "6.01",
        "Created",
        "foto",
        "Rev. 08",
        "100% visual control",
        "Part description",
        "Tool number",
        "measured by caliper",
        "OK",
        "REPAIR",
    ):
        assert is_forbidden_part_candidate(fake)


def test_bom_metadata_row_created():
    assert is_bom_metadata_row("", "Created", "", "")


def test_defect_state_not_raw_sentence():
    raw = "No crack, pitting, deformation, material loss allowed."
    states = derive_defect_states_from_criterion(raw)
    assert states
    assert "crack present" in states
    label = derive_defect_state_label(raw)
    assert label != raw
    assert len(label) < len(raw)


def test_inspection_only_excluded():
    assert is_inspection_only_text("Measured by caliper")
    assert not derive_defect_states_from_criterion("Measured by caliper")


def test_controlled_dictionary_blocks_arbitrary_part_names():
    dictionary = _dictionary()
    result = assign_part_from_controlled_dictionary(
        "Corrosion",
        "",
        "",
        "",
        dictionary,
        "PD-TEST",
    )
    assert result.assigned_part == "UNASSIGNED_REVIEW_REQUIRED"

    result2 = assign_part_from_controlled_dictionary(
        "EXCITATION WINDING",
        "",
        "",
        "",
        dictionary,
        "PD-TEST",
    )
    assert result2.assigned_part == "Excitation winding"


def test_non_english_bom_english_column_preferred():
    dictionary = _dictionary()
    result = assign_part_from_controlled_dictionary(
        "VINDING",
        "",
        "",
        "",
        dictionary,
        "PD-TEST",
    )
    assert result.assigned_part == "Excitation winding"
    assert result.part_display_name_en == "Excitation winding"


def test_repair_method_only_row_status():
    row = DraftAcceptanceRow(
        product_variant="PD-TEST",
        source_file="test.xlsx",
        source_sheet="S1",
        source_row=5,
        part_name="Excitation winding",
        raw_defect_criterion_text="",
        accept_reject_wording="",
        inspection_method="",
        notes="",
        extraction_confidence="Medium",
        repair_method_text="Polish and repaint the surface.",
        acceptance_criteria_text="",
        row_classification="Unknown / needs review",
    )
    assert compute_row_status(row) == "repair_method_only"


def test_pdf_like_row_classification():
    classified = classify_acceptance_row(
        "PINION",
        "Maximum wear depth 0.2 mm allowed.",
        "",
        "",
        "PINION",
    )
    assert classified.eligible_for_defect_state is True


def test_csv_semantic_duplicate_description():
    from src.semantic_field_mapper import detect_csv_semantic_fields

    fieldmap = detect_csv_semantic_fields(
        ["Part", "Acceptance Criteria Description", "Repair Method Description"]
    )
    assert fieldmap.acceptance_criteria_col == 1
    assert fieldmap.repair_method_col == 2


def test_ready_for_mapping_status_after_pipeline_fields():
    row = DraftAcceptanceRow(
        product_variant="PD-TEST",
        source_file="test.xlsx",
        source_sheet="S1",
        source_row=10,
        part_name="Excitation winding",
        raw_defect_criterion_text="No crack allowed",
        accept_reject_wording="",
        inspection_method="",
        notes="",
        extraction_confidence="High",
        acceptance_criteria_text="No crack allowed",
        row_classification="Acceptance condition",
        eligible_for_defect_state=True,
        row_status="ready_for_mapping",
        needs_review="No",
        part_assignment_method="english_name",
        part_assignment_confidence="High",
    )
    assert compute_row_status(row) == "ready_for_mapping"


def test_defect_category_labels_not_acceptance_rows():
    for label in ("Corrosion", "Wear", "Damage", "deformation", "Mechanical damage"):
        assert is_defect_category_label(label)


def test_measurable_criterion_not_ambiguous():
    text = "2.1 Commutator diameter / 39,00mm +/- 0,05mm"
    assert is_measurable_criterion(text)
    assert not is_acceptance_boundary_ambiguous(text)


def test_bom_header_detects_english_column():
    from openpyxl import load_workbook
    import io
    import zipfile
    from src.bom_part_dictionary import detect_bom_sheet_columns

    zip_path = Path(
        r"c:\Users\user\Documents\Master Thesis\Lovabale\Components\Components\Starter.zip"
    )
    if not zip_path.exists():
        return
    z = zipfile.ZipFile(zip_path)
    name = "Starter/DOC-SAMPLE-001/PD2883399_Attachment_1_Bill Of Material Rev.03.xlsx"
    wb = load_workbook(io.BytesIO(z.read(name)), read_only=True, data_only=True)
    matrix = [list(r) for r in wb[wb.sheetnames[0]].iter_rows(values_only=True)]
    wb.close()
    z.close()
    colmap = detect_bom_sheet_columns(matrix)
    assert colmap is not None
    assert colmap.english_desc_col is not None
    assert colmap.part_number_col is not None


def test_bom_long_note_row_metadata():
    note = (
        "Brush number change from D01-1908-0005 to D01-1908-0006 "
        "for improved performance criteria no 12345"
    )
    assert is_bom_metadata_row("", note, "", "")


def test_forbidden_never_in_final_part_fields():
    """Regression: forbidden labels must not pass controlled-part validation."""
    from src.bom_part_dictionary import is_valid_controlled_part_name

    allowed = {"Excitation winding"}
    for forbidden in (
        "Created",
        "Part description",
        "1.00",
        "4.00",
        "6.01",
        "foto",
        "Rev. 08",
        "100% visual control",
        "Tool number",
        "corrosion",
        "wear",
        "damage",
        "deformation",
    ):
        assert is_forbidden_part_candidate(forbidden)
        assert not is_valid_controlled_part_name(forbidden, allowed)


def test_assist_rule_override_brush_cable_material():
    """Regression: previous brush cable residue maps to contamination_deposit."""
    from src.llm_defect_mapper import (
        DEFAULT_OLLAMA_MODEL,
        assist_rows_with_llm,
        try_assist_rule_override,
    )

    sentence = (
        "Material from the previous brush cable is not allowed on the bus bar "
        "of the excitation winding."
    )
    override = try_assist_rule_override(sentence)
    assert override is not None
    assert override["defect_attributes"] == ["contamination_deposit"]
    assert "foreign material" in override["suggested_defect_state"].lower()
    assert "broken_feature" not in override["defect_attributes"]

    results = assist_rows_with_llm(
        [{"part": "Excitation winding", "acceptance_criteria_text": sentence}],
        "Ollama local",
        DEFAULT_OLLAMA_MODEL,
        limit=1,
    )
    assert len(results) == 1
    row = results[0]
    assert row["assist_source"] == "rule_override"
    assert row["rule_override_applied"] == "Yes"
    assert row["llm_remain_review_only"] == "Yes"
    assert row["llm_suggested_attributes"] == "contamination_deposit"
    assert "broken_feature" not in row["llm_suggested_attributes"]


def test_assist_contradiction_replaces_broken_feature_for_contamination():
    from src.llm_defect_mapper import apply_assist_contradiction_check

    sentence = (
        "Material from the previous brush cable is not allowed on the bus bar "
        "of the excitation winding."
    )
    corrected, flagged, reason = apply_assist_contradiction_check(
        sentence,
        ["broken_feature"],
    )
    assert flagged is True
    assert corrected == ["contamination_deposit"]
    assert "broken_feature" in reason


def test_assist_prompt_includes_attribute_definitions():
    from src.llm_defect_mapper import build_llm_assist_prompt

    prompt = build_llm_assist_prompt(
        "Excitation winding",
        "Any corrosion is not allowed.",
        row_type="reject_condition",
    )
    assert "contamination_deposit" in prompt
    assert "foreign material" in prompt
    assert "reject_condition" in prompt


def test_row_type_reject_corrosion():
    from src.row_type_classifier import classify_row_type

    result = classify_row_type("Any corrosion is not allowed.")
    assert result.row_type == "reject_condition"
    assert result.automatic_mapping_allowed is True


def test_row_type_acceptance_boundary_scratches():
    from src.row_type_classifier import classify_row_type

    result = classify_row_type(
        "Scratches are acceptable as long as dimensions are not affected."
    )
    assert result.row_type == "acceptance_boundary"
    assert result.automatic_mapping_allowed is False
    assert result.exclusion_reason == "acceptable_boundary_requires_review"


def test_row_type_functional_insulation():
    from src.row_type_classifier import classify_row_type

    result = classify_row_type(
        "The coil need to meet the insulation resistance requirements as the OE."
    )
    assert result.row_type == "functional_test_requirement"
    assert result.automatic_mapping_allowed is False


def test_row_type_inspection_method():
    from src.row_type_classifier import classify_row_type

    result = classify_row_type("100% visual control")
    assert result.row_type == "inspection_method_only"
    assert result.automatic_mapping_allowed is False


def test_row_type_repair_method():
    from src.row_type_classifier import classify_row_type

    result = classify_row_type("Grinding and polishing of mating face.", row_status="repair_method_only")
    assert result.row_type == "repair_method_only"
    assert result.automatic_mapping_allowed is False


def test_row_type_direct_rejection_no_crack_allowed():
    from src.row_type_classifier import classify_row_type

    for text in (
        "No crack, pitting, deformation, material loss allowed.",
        "No crack, pitting, material loss allowed.",
        "No heat marks or existing of wear, crack, deformation are allowed.",
    ):
        result = classify_row_type(text)
        assert result.row_type == "reject_condition", text
        assert result.automatic_mapping_allowed is True


def test_row_type_conditional_acceptance_scratches():
    from src.row_type_classifier import classify_row_type

    for text in (
        "Smaller scratches, dents are acceptable as long as they do not touch mounting dimensions.",
        "Smaller scratches, dents are acceptable as long as they meet dimensionally the OE requirements.",
        "Scratches are acceptable as long as dimensions are not affected.",
    ):
        result = classify_row_type(text)
        assert result.row_type == "acceptance_boundary", text
        assert result.automatic_mapping_allowed is False


def test_row_type_inspection_method_extended():
    from src.row_type_classifier import classify_row_type

    for text in (
        "measured by caliper",
        "visual inspection should be done",
        "usage of automatic tester",
        "checked according to instruction",
    ):
        result = classify_row_type(text)
        assert result.row_type == "inspection_method_only", text


def test_row_type_multi_condition_split():
    from src.row_type_classifier import (
        classify_row_type,
        iter_mappable_subconditions,
        split_reject_subconditions,
    )

    text = (
        "Dark grey, contaminated, stained surface quality is not allowed. "
        "Surface must be homogeneous. "
        "Crack, serious deformation, loss of material is not acceptable. "
        "Contact surfaces must be free from any damage, deformation, or crack."
    )
    result = classify_row_type(text)
    assert result.row_type == "multi_condition_inspection"
    subs = split_reject_subconditions(text)
    assert len(subs) >= 3
    mappable = iter_mappable_subconditions(text, parent_row_id="parent|1")
    assert len(mappable) >= 3
    assert all(m.row_type == "reject_condition" for m in mappable)
    assert all(m.generated_from_multi_condition == "Yes" for m in mappable)


def test_row_type_brush_cable_reject():
    from src.row_type_classifier import classify_row_type

    result = classify_row_type(
        "Material from the previous brush cable is not allowed on the bus bar."
    )
    assert result.row_type == "reject_condition"


def test_multi_condition_crack_deformation_no_cross_pairing():
    from src.defect_mapper import (
        derive_defect_states_from_criterion,
        pair_defect_states_with_attributes,
        suggest_attributes,
    )

    text = "Any cracks and deformations are not allowed."
    states = derive_defect_states_from_criterion(text)
    attrs = suggest_attributes(text).suggested_attributes
    assert "crack present" in states
    assert "deformation present" in states
    pairs = pair_defect_states_with_attributes(states, attrs)
    pair_set = set(pairs)
    assert ("crack present", "crack_fracture") in pair_set
    assert ("deformation present", "deformation_distortion") in pair_set
    assert ("crack present", "deformation_distortion") not in pair_set
    assert ("deformation present", "crack_fracture") not in pair_set


def test_context_consistency_blocks_armature_on_gear_shaft():
    from src.context_consistency import check_context_consistency

    result = check_context_consistency(
        "Any armature wear is not acceptable.",
        "GEAR SHAFT",
    )
    assert result.status == "inconsistent"
    assert result.blocking is True
    assert result.explicit_subject_detected == "armature"


def test_context_consistency_blocks_coil_on_solenoid_cap():
    from src.context_consistency import check_context_consistency

    result = check_context_consistency(
        "The coil must meet insulation resistance requirements.",
        "SOLENOID CAP",
    )
    assert result.status == "inconsistent"
    assert result.blocking is True
    assert "coil" in result.explicit_subject_detected


def test_context_consistency_blocks_field_coil_on_brush_holder():
    from src.context_consistency import check_context_consistency

    result = check_context_consistency(
        "Field coil winding damage is not allowed.",
        "BRUSH HOLDER",
    )
    assert result.status == "inconsistent"
    assert result.blocking is True
    assert "field coil" in result.explicit_subject_detected.lower()


def test_excel_first_demotes_matching_pdf_rows():
    from src.document_inventory import (
        DraftAcceptanceRow,
        ClassifiedZipFile,
        apply_excel_first_acceptance_selection,
    )

    excel_row = DraftAcceptanceRow(
        product_variant="DOC-SAMPLE-001",
        source_file="Starter/DOC-SAMPLE-001/PD2883399_Attachment_2_Parts_Acceptance_Criteria Rev.08.xlsx",
        source_sheet="Acceptance Criteria",
        source_row=5,
        part_name="ARMATURE",
        raw_defect_criterion_text="No crack allowed",
        accept_reject_wording="",
        inspection_method="",
        notes="",
        extraction_confidence="High",
        source_type="excel_acceptance_criteria",
        acceptance_criteria_text="No crack allowed",
    )
    pdf_row = DraftAcceptanceRow(
        product_variant="DOC-SAMPLE-001",
        source_file="Starter/DOC-SAMPLE-001/PD2883399_Attachment_2_Parts_Acceptance_Criteria Rev.08.pdf",
        source_sheet="",
        source_row=5,
        part_name="ARMATURE",
        raw_defect_criterion_text="No crack allowed",
        accept_reject_wording="",
        inspection_method="",
        notes="",
        extraction_confidence="Low",
        source_type="pdf_acceptance_criteria",
        acceptance_criteria_text="No crack allowed",
    )
    pdf_file = ClassifiedZipFile(
        path=pdf_row.source_file,
        file_name="PD2883399_Attachment_2_Parts_Acceptance_Criteria Rev.08.pdf",
        product_family="Starter",
        product_variant="DOC-SAMPLE-001",
        detected_type="Acceptance Criteria",
        confidence="High",
        extension=".pdf",
        is_acceptance_criteria_candidate=True,
        extraction_supported=True,
        extraction_method="pymupdf_text",
        extraction_status="extracted",
    )
    filtered, warnings = apply_excel_first_acceptance_selection(
        [excel_row, pdf_row],
        [pdf_file],
    )
    assert len(filtered) == 1
    assert filtered[0].source_type == "excel_acceptance_criteria"
    assert any("Excel-first" in w for w in warnings)


def test_wide_acceptance_table_detects_description_column_not_failure_mode():
    """PD2883399-style workbook: criteria text in Description col, not Failure mode col."""
    matrix = [
        ["Created by", "Author", "Rev. 08"],
        ["Rev.", "Date", "Description"],
        ["1", "2019-07-26", "Created"],
        ["5", "2020-12-23", "Point 8.01 : added information about damages"],
        [
            "Part description",
            "Original p/n",
            "Acceptance Criteria no. / Failure mode",
            "Parts Acceptance Criteria",
            "",
            "",
            "",
            "",
            "Comments",
            "Repair methods",
        ],
        ["", "", "", "Picture", "", "", "", "Description", "", "Description", "Picture"],
        ["Armature", "D01-M106X45071", "1.0"],
        [
            "",
            "Residue after cleaning Corrosion",
            "1.02",
            "",
            "",
            "",
            "",
            "Any corrosion is not allowed",
            "",
            "Polish if needed",
        ],
        [
            "",
            "Corrosion Deformation",
            "6.01",
            "",
            "",
            "",
            "",
            "Any corrosion is not allowed\nSlide deformation after corrosion is acceptable.",
            "",
            "",
        ],
    ]
    fieldmap = detect_excel_semantic_fields(matrix)
    assert fieldmap is not None
    assert fieldmap.part_col == 0
    assert fieldmap.acceptance_criteria_col == 7
    assert fieldmap.failure_mode_col == 1
    assert fieldmap.criteria_no_col == 2
    assert fieldmap.data_start_row == 6
    assert fieldmap.source_selected_reason == "wide_acceptance_table_header_detected"
