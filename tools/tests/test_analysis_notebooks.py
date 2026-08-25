#!/usr/bin/env python3
"""Analysis notebooks are concise, executable records—not motion controllers."""

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def check(name, imports):
    path = os.path.join(ROOT, "notebooks", name)
    notebook = json.load(open(path))
    cells = notebook["cells"]
    assert cells[0]["cell_type"] == "markdown"
    assert any("parameters" in c.get("metadata", {}).get("tags", []) for c in cells)
    source = "\n".join("".join(c.get("source", [])) for c in cells)
    for symbol in imports:
        assert symbol in source
    assert "ros2 run" not in source and "cmd_vel" not in source
    assert all(len("".join(c.get("source", []))) < 2400 for c in cells)
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(c.get("execution_count") is not None for c in code)
    assert any(c.get("outputs") for c in code)


def main():
    check("lidar_matched_validation.ipynb", ["lidar_preflight", "lidar_trial_analysis"])
    check("melon_main_experiment.ipynb", ["melon_protocol", "g2_analyze"])
    print("PASS: executed analysis notebook contracts")


if __name__ == "__main__":
    main()
