"""Regenerate Phase 2 draft outputs for a product variant from a ZIP file."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.acceptance_extraction_pipeline import count_rows_by_status
from src.bom_part_dictionary import (
    build_bom_part_dictionary,
    count_assignments_by_method,
    resolve_english_column_detected,
)
from src.csv_generator import generate_phase2_drafts, save_phase2_drafts_to_outputs
from src.document_inventory import build_reman_inventory_from_zip_bytes, filter_inventory_by_variant
from src.part_validation import is_forbidden_part_candidate


def _row_type_counts(df) -> dict[str, int]:
    if df is None or df.empty or "row_type" not in df.columns:
        return {}
    subset = df
    if "generated_from_multi_condition" in df.columns:
        subset = df[df["generated_from_multi_condition"].astype(str).str.strip() != "Yes"]
    return {
        str(k): int(v)
        for k, v in subset["row_type"].astype(str).value_counts().items()
        if str(k).strip()
    }


def main(zip_path: Path, variant: str) -> None:
    data = zip_path.read_bytes()
    inventory = build_reman_inventory_from_zip_bytes(zip_path.name, data)
    bom_rows = filter_inventory_by_variant(inventory.bom_rows, variant)
    acceptance_rows = filter_inventory_by_variant(inventory.acceptance_rows, variant)
    rejected = [
        r
        for r in inventory.bom_rejected_audit_rows
        if variant in r.get("source_file", "")
    ]
    english_column_detected = resolve_english_column_detected(
        bom_rows,
        inventory.bom_column_detection_notes,
        variant,
    )
    dictionary = build_bom_part_dictionary(
        bom_rows,
        parse_notes=inventory.bom_column_detection_notes,
        english_column_detected=english_column_detected,
    )

    phase2 = generate_phase2_drafts(
        bom_rows,
        acceptance_rows,
        bom_dictionary=dictionary,
        bom_rejected_rows=rejected,
        english_column_detected=english_column_detected,
    )
    safe = variant.replace(".", "_")
    written = save_phase2_drafts_to_outputs(phase2, ROOT / "outputs", safe)

    assignment = count_assignments_by_method(acceptance_rows)
    gates = count_rows_by_status(acceptance_rows)
    total = len(acceptance_rows)
    unassigned = assignment.get("unassigned", 0)

    forbidden_in_final: list[str] = []
    for df, col in (
        (phase2.part_input_df, "part"),
        (phase2.defect_mapping_df, "part"),
        (phase2.audit_df, "extracted_part"),
    ):
        if df is not None and not df.empty and col in df.columns:
            for p in df[col].astype(str):
                p = p.strip()
                if p and is_forbidden_part_candidate(p):
                    forbidden_in_final.append(p)

    mea = phase2.mapping_export_audit_df
    row_type_dist = _row_type_counts(mea)
    reject_mapped = 0
    boundary_excluded = 0
    functional_excluded = 0
    multi_excluded = 0
    multi_split = 0
    if mea is not None and not mea.empty and "row_type" in mea.columns:
        boundary_excluded = int((mea["row_type"].astype(str) == "acceptance_boundary").sum())
        functional_excluded = int(
            (mea["row_type"].astype(str) == "functional_test_requirement").sum()
        )
        multi_excluded = int((mea["row_type"].astype(str) == "multi_condition_inspection").sum())
        if "generated_from_multi_condition" in mea.columns:
            multi_split = int(
                (mea["generated_from_multi_condition"].astype(str).str.strip() == "Yes").sum()
            )
        if "exported_to_mapping" in mea.columns:
            reject_mapped = int(
                (
                    (mea["row_type"].astype(str) == "reject_condition")
                    & (mea["exported_to_mapping"].astype(str).str.strip() == "Yes")
                ).sum()
            )

    print("=== Regeneration report ===")
    print(f"ZIP: {zip_path}")
    print(f"Variant: {variant}")
    print("Changed/written files:")
    for p in written:
        print(f"  - {p}")
    print(f"Row type distribution: {row_type_dist}")
    print(f"reject_condition rows mapped (exported): {reject_mapped}")
    print(f"acceptance_boundary rows excluded: {boundary_excluded}")
    print(f"functional_test_requirement rows excluded: {functional_excluded}")
    print(f"multi_condition_inspection rows excluded: {multi_excluded}")
    print(f"multi_condition subconditions split: {multi_split}")
    print(f"Final mapping row count: {phase2.mapping_rows}")
    print(f"ready_for_mapping rows: {gates.get('ready_for_mapping', 0)}")
    print(f"Unassigned: {unassigned} / {total} ({unassigned / total:.0%})" if total else "Unassigned: 0")
    print("Validation table:")
    print(phase2.validation_df.to_string(index=False))
    print(f"Forbidden final parts remain: {sorted(set(forbidden_in_final)) or 'none'}")


if __name__ == "__main__":
    zip_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        r"c:\Users\user\Documents\Master Thesis\Lovabale\Components\Components\Starter.zip"
    )
    product_variant = sys.argv[2] if len(sys.argv) > 2 else "DOC-SAMPLE-001"
    main(zip_file, product_variant)
