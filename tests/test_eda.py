"""Tests ensuring the Phase 2 EDA notebook executes top-to-bottom without errors."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_eda_notebook_runs_top_to_bottom() -> None:
    """Execute all code cells in notebooks/01_eda.ipynb sequentially."""
    nb_path = PROJECT_ROOT / "notebooks" / "01_eda.ipynb"
    assert nb_path.exists(), "Missing notebooks/01_eda.ipynb."

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            exec(compile(code, f"01_eda_cell_{idx}", "exec"), namespace)

    summary_path = PROJECT_ROOT / "data" / "processed" / "eda_summary.json"
    assert summary_path.exists(), "Expected eda_summary.json to be written by notebook."
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "stl" in summary and "regime_by_year" in summary and "flow_vs_census_by_year" in summary

    for fig_name in [
        "eda_stl_decomposition.png",
        "eda_regime_comparison.png",
        "eda_acf_and_flow_reconciliation.png",
    ]:
        assert (PROJECT_ROOT / "reports" / "figures" / fig_name).exists(), f"Missing {fig_name}"
