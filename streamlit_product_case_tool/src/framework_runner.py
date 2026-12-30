"""
Python framework model runner (Phase 3+).
Phase 1 does not execute the circular strategy evaluation model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

# TODO: connect approved_defect_state_mapping.csv to framework runner
# TODO: generate final part_input_data.csv after economic fields are reviewed
# TODO: run model only after review validation passes
# TODO: add optional LLM-assisted suggestions for pending rows (mapping_review.py)
# TODO: export execution-ready CSV bundle and scenario results

FRAMEWORK_MASTER_FILES = [
    "vat_capabilities.csv",
    "vat_mapping_attributes.csv",
    "decision_variable_mapping.csv",
    "vat_implementation_feasibility.csv",
    "strategy_utility_assumptions.csv",
]

RunStatus = Literal["not_run", "missing_inputs", "success", "error"]


@dataclass
class FrameworkRunResult:
    status: RunStatus
    message: str
    scenario_rows: pd.DataFrame | None = None


def load_framework_master(master_dir: Path) -> dict[str, pd.DataFrame]:
    """Load fixed framework master CSVs from data/framework_master/."""
    tables: dict[str, pd.DataFrame] = {}
    for name in FRAMEWORK_MASTER_FILES:
        path = master_dir / name
        if path.is_file():
            tables[name] = pd.read_csv(path)
    return tables


def run_framework_model(
    _case_csv_dir: Path,
    _master_dir: Path,
) -> FrameworkRunResult:
    """
    Execute the product-case transfer / circular strategy framework.

    Not available in Phase 1.
    """
    # TODO: implement model invocation (equivalent to product-case-transfer-runner in Lovable app)
    return FrameworkRunResult(
        status="not_run",
        message="Framework model execution is disabled in Phase 1. Upload and review draft tables only.",
    )
