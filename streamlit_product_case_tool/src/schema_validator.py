"""
Framework CSV schema validation (Phase 2+).
Phase 1 does not validate user uploads against execution-ready CSVs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

# TODO: validate generated part_input_data.csv against REQUIRED_SCHEMA
# TODO: validate generated defect_state_mapping.csv and defect_attribute vocabulary
# TODO: validate vat_process_input.csv when product VAT data is available

REQUIRED_SCHEMA: dict[str, list[str]] = {
    "part_input_data.csv": [
        "part",
        "mass_m_kg",
        "new_replacement_mass_kg",
        "baseline_virgin_feedstock_kg",
        "recycling_recovery_rate",
        "unrecoverable_eol_fraction",
        "new_subpart_replacement_cost",
        "currency",
    ],
    "defect_state_mapping.csv": [
        "part",
        "defect_state",
        "defect_attribute",
        "output",
    ],
    "vat_process_input.csv": [
        "vat",
        "vat_class",
        "currency",
        "vat_process_cost",
        "virgin_material_input_factor_of_m",
        "fixed_material_input_kg",
        "process_waste_factor_of_m",
        "fixed_process_waste_kg",
        "material_input_counts_as_v",
        "cost_confidence",
        "source_note",
    ],
}

KEY_COLUMNS: dict[str, list[str]] = {
    "part_input_data.csv": ["part"],
    "defect_state_mapping.csv": ["part", "defect_state", "defect_attribute", "output"],
    "vat_process_input.csv": ["vat"],
}

FIXED_DEFECT_ATTRIBUTES = {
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
}

ValidationStatus = Literal["pass", "warning", "fail"]


@dataclass
class ValidationRow:
    file: str
    detected: bool
    required: list[str]
    missing: list[str]
    empty_columns: list[str]
    blank_key_columns: list[str]
    status: ValidationStatus


def validate_csv_dataframe(
    file_name: str,
    df: pd.DataFrame,
) -> ValidationRow:
    """Validate a single CSV against REQUIRED_SCHEMA and KEY_COLUMNS."""
    required = REQUIRED_SCHEMA.get(file_name, [])
    key_cols = KEY_COLUMNS.get(file_name, [])

    if not required:
        return ValidationRow(
            file=file_name,
            detected=True,
            required=[],
            missing=[],
            empty_columns=[],
            blank_key_columns=[],
            status="warning",
        )

    headers = [str(c).strip() for c in df.columns]
    header_set = {h.lower() for h in headers}
    missing = [c for c in required if c.lower() not in header_set]

    empty_columns: list[str] = []
    for col in required:
        match = next((h for h in headers if h.lower() == col.lower()), None)
        if match and match in df.columns:
            if df[match].astype(str).str.strip().eq("").all():
                empty_columns.append(col)

    blank_key: list[str] = []
    for col in key_cols:
        match = next((h for h in headers if h.lower() == col.lower()), None)
        if match and match in df.columns:
            if df[match].astype(str).str.strip().eq("").any():
                blank_key.append(col)

    if missing or blank_key:
        status: ValidationStatus = "fail"
    elif empty_columns:
        status = "warning"
    else:
        status = "pass"

    return ValidationRow(
        file=file_name,
        detected=True,
        required=required,
        missing=missing,
        empty_columns=empty_columns,
        blank_key_columns=blank_key,
        status=status,
    )


def validate_unknown_defect_attributes(df: pd.DataFrame) -> list[str]:
    """Return defect_attribute values not in FIXED_DEFECT_ATTRIBUTES."""
    if "defect_attribute" not in df.columns:
        return []
    unknown: list[str] = []
    for val in df["defect_attribute"].astype(str).str.strip().unique():
        if not val or val.lower() == "nan":
            continue
        if val not in FIXED_DEFECT_ATTRIBUTES:
            unknown.append(val)
    return unknown


PHASE2_PART_INPUT_COLUMNS = [
    "part",
    "material",
    "mass_m_kg",
    "new_replacement_mass_kg",
    "baseline_virgin_feedstock_kg",
    "recycling_recovery_rate",
    "unrecoverable_eol_fraction",
    "new_subpart_replacement_cost",
    "currency",
    "data_quality",
    "notes",
]

PHASE2_DEFECT_MAPPING_COLUMNS = [
    "part",
    "defect_state",
    "defect_attribute",
    "output",
    "notes",
]

VALID_OUTPUT_VALUES = {"Yes", "No"}


@dataclass
class Phase2ValidationSummary:
    overall: ValidationStatus
    checks: list[dict[str, str]]


def _columns_present(df: pd.DataFrame, required: list[str]) -> list[str]:
    header_set = {str(c).strip().lower() for c in df.columns}
    return [c for c in required if c.lower() not in header_set]


def validate_phase2_draft_part_input(df: pd.DataFrame) -> tuple[ValidationStatus, list[dict[str, str]]]:
    checks: list[dict[str, str]] = []
    missing = _columns_present(df, PHASE2_PART_INPUT_COLUMNS)
    if missing:
        checks.append({"check": "part_input required columns", "status": "Fail", "detail": f"Missing: {', '.join(missing)}"})
        return "fail", checks
    checks.append({"check": "part_input required columns", "status": "Pass", "detail": "All columns present."})

    if df.empty:
        checks.append({"check": "part_input row count", "status": "Warning", "detail": "No parts generated."})
        return "warning", checks

    blank_parts = df["part"].astype(str).str.strip().eq("").sum()
    if blank_parts:
        checks.append({"check": "part_input blank part", "status": "Fail", "detail": f"{blank_parts} blank part value(s)."})
        return "fail", checks
    checks.append({"check": "part_input blank part", "status": "Pass", "detail": "All parts named."})

    return "pass", checks


def validate_phase2_draft_defect_mapping(
    df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> tuple[ValidationStatus, list[dict[str, str]]]:
    checks: list[dict[str, str]] = []
    missing = _columns_present(df, PHASE2_DEFECT_MAPPING_COLUMNS)
    if missing:
        checks.append({"check": "defect_mapping required columns", "status": "Fail", "detail": f"Missing: {', '.join(missing)}"})
        return "fail", checks
    checks.append({"check": "defect_mapping required columns", "status": "Pass", "detail": "All columns present."})

    if df.empty:
        checks.append({"check": "defect_mapping row count", "status": "Warning", "detail": "No mapping rows generated."})
        return "warning", checks

    unknown = validate_unknown_defect_attributes(df)
    if unknown:
        checks.append(
            {
                "check": "defect_attribute vocabulary",
                "status": "Fail",
                "detail": f"Non-framework attributes: {', '.join(unknown)}",
            }
        )
        return "fail", checks
    checks.append({"check": "defect_attribute vocabulary", "status": "Pass", "detail": "Fixed vocabulary only."})

    bad_output = df[~df["output"].astype(str).str.strip().isin(VALID_OUTPUT_VALUES)]
    if not bad_output.empty:
        checks.append({"check": "output Yes/No only", "status": "Fail", "detail": f"{len(bad_output)} invalid output value(s)."})
        return "fail", checks
    checks.append({"check": "output Yes/No only", "status": "Pass", "detail": "All output values are Yes or No."})

    blank_parts = df["part"].astype(str).str.strip().eq("")
    if blank_parts.any():
        flagged = 0
        if not audit_df.empty and "needs_review" in audit_df.columns:
            flagged = int((audit_df["needs_review"] == "Yes").sum())
        status: ValidationStatus = "warning"
        detail = f"{int(blank_parts.sum())} mapping row(s) with blank part."
        if flagged:
            detail += f" {flagged} audit row(s) flagged for review."
        checks.append({"check": "blank part in defect_mapping", "status": "Warning", "detail": detail})
        return status, checks
    checks.append({"check": "blank part in defect_mapping", "status": "Pass", "detail": "No blank parts."})

    return "pass", checks


def validate_phase2_drafts(
    part_input_df: pd.DataFrame,
    defect_mapping_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> Phase2ValidationSummary:
    """Validate generated Phase 2 draft CSVs. Returns Pass / Warning / Fail."""
    all_checks: list[dict[str, str]] = []
    statuses: list[ValidationStatus] = []

    pi_status, pi_checks = validate_phase2_draft_part_input(part_input_df)
    statuses.append(pi_status)
    all_checks.extend(pi_checks)

    dm_status, dm_checks = validate_phase2_draft_defect_mapping(defect_mapping_df, audit_df)
    statuses.append(dm_status)
    all_checks.extend(dm_checks)

    if "fail" in statuses:
        overall: ValidationStatus = "fail"
    elif "warning" in statuses:
        overall = "warning"
    else:
        overall = "pass"

    return Phase2ValidationSummary(overall=overall, checks=all_checks)


def load_framework_master_dir(master_dir: Path) -> dict[str, pd.DataFrame]:
    """Load framework master CSVs from data/framework_master/ (optional Phase 2)."""
    tables: dict[str, pd.DataFrame] = {}
    if not master_dir.is_dir():
        return tables
    for path in sorted(master_dir.glob("*.csv")):
        try:
            tables[path.name] = pd.read_csv(path)
        except Exception:
            continue
    return tables
