#!/usr/bin/env python3
"""Hardware-free contracts for the Site-A O100 training notebook."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/sitea_o100_fit_retrain_validate_20260821.ipynb"
SUMMARY_TOOL = ROOT / "tools/summarize_o100_offline_retrain.py"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    assert notebook["nbformat"] == 4
    assert notebook["cells"][0]["cell_type"] == "markdown"
    parameter_cells = [
        cell for cell in notebook["cells"]
        if "parameters" in cell.get("metadata", {}).get("tags", [])]
    assert len(parameter_cells) == 1

    source = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"])
    for required in (
            "sitea_4.0m_o100_20260821_v1",
            "c_online100_manifest.json",
            "analyze_phase1_online100.py",
            "summarize_o100_offline_retrain.py",
            "/home/cv_test/torch_env/bin/python3",
            "/home/cv_test/yolo_env/bin/python3",
            "RUN_DIAGNOSTIC_RETRAIN"):
        assert required in source
    for forbidden in ("ros2 run", "cmd_vel", "sac_stationary"):
        assert forbidden not in source

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell.get("source", [])),
                    f"{NOTEBOOK}:cell{index}", "exec")
            assert len("".join(cell.get("source", []))) < 2400

    spec = importlib.util.spec_from_file_location("summary_tool", SUMMARY_TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    rewards = np.linspace(-1.0, 0.0, 100)
    first = module.train_val_baseline(rewards, seed=42, val_ratio=0.2)
    second = module.train_val_baseline(rewards, seed=42, val_ratio=0.2)
    assert np.isfinite(first) and first > 0 and first == second
    print("PASS: Site-A O100 training notebook contracts")


if __name__ == "__main__":
    main()
