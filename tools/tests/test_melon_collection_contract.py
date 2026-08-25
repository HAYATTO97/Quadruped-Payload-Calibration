#!/usr/bin/env python3
"""Contract tests for the eight-level, 120-valid-transition collection."""

import ast
import csv
import json
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from melon_session_monitor import (  # noqa: E402
    acknowledge_load,
    audit_stats,
    initialize_state,
    load_levels,
)


def _write_stats(path, rows):
    fields = ["trial_uid", "reason", "d_lat_rms", "true_mass_kg"]
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    schedule = os.path.join(
        ROOT, "experiments", "melon_202608", "generated", "training_levels.csv")
    levels = load_levels(schedule)
    assert len(levels) == 8
    assert all(level.required_valid == 15 for level in levels)
    assert levels[0].true_mass_kg == 9.0
    assert all("8" not in level.melon_ids for level in levels)

    # Logging/oracle-only mass must never become a policy observation feature.
    source = open(os.path.join(ROOT, "payload_rl", "payload_rl", "sac_calibrator.py"),
                  encoding="utf-8").read()
    module = ast.parse(source)
    get_obs = next(node for node in ast.walk(module)
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == "_get_obs")
    obs_names = {node.attr for node in ast.walk(get_obs) if isinstance(node, ast.Attribute)}
    assert "_true_mass_kg" not in obs_names
    assert {"_offset_x", "_offset_y", "_payload_mass"} <= obs_names

    with tempfile.TemporaryDirectory() as tmp:
        state_path = os.path.join(tmp, "state.json")
        state = initialize_state(schedule, state_path)
        try:
            acknowledge_load(state, levels[1], "SS_WAIT_RETURN")
            raise AssertionError("next level must wait for previous completion")
        except ValueError as exc:
            assert "L0" in str(exc)
        state["completed_levels"] = [0]
        try:
            acknowledge_load(state, levels[1], "SS_STANDSTILL")
            raise AssertionError("load changes outside WAIT_RETURN must fail")
        except ValueError as exc:
            assert "WAIT_RETURN" in str(exc)

        state = acknowledge_load(state, levels[1], "SS_WAIT_RETURN")
        assert state["acknowledged_level"] == 1
        assert abs(state["acknowledged_true_mass_kg"] - 9.2734) < 1e-9

        rows = [
            {"trial_uid": str(i), "reason": "success", "d_lat_rms": "0.02",
             "true_mass_kg": "9.2734"}
            for i in range(1, 15)
        ]
        # Attempts with invalid metrics or wrong acknowledged mass do not count.
        rows += [
            {"trial_uid": "15", "reason": "marker_lost", "d_lat_rms": "nan",
             "true_mass_kg": "9.2734"},
            {"trial_uid": "16", "reason": "success", "d_lat_rms": "0.02",
             "true_mass_kg": "9.0000"},
        ]
        stats = os.path.join(tmp, "stats.csv")
        _write_stats(stats, rows)
        report = audit_stats(state, levels[1], [stats])
        assert report.valid_count == 14 and not report.complete

        rows.append({"trial_uid": "17", "reason": "success", "d_lat_rms": "0.03",
                     "true_mass_kg": "9.2734"})
        _write_stats(stats, rows)
        report = audit_stats(state, levels[1], [stats])
        assert report.valid_count == 15 and report.complete

        # Resume must be tied to the exact schedule bytes.
        altered = os.path.join(tmp, "altered.csv")
        with open(schedule, encoding="utf-8") as src, open(altered, "w") as dst:
            dst.write(src.read().replace("15\n", "16\n", 1))
        try:
            initialize_state(altered, state_path)
            raise AssertionError("schedule mismatch must be fatal")
        except ValueError as exc:
            assert "mismatch" in str(exc).lower()

    launcher = open(os.path.join(ROOT, "scripts", "s2_melon_collect.sh"),
                    encoding="utf-8").read()
    assert "ss_eval_schedule" in launcher and "C,C,C,C,C" in launcher
    assert "eval_mode:=false" in launcher
    assert "ss_buffer_success_only:=true" in launcher
    assert "melon_session_monitor.py" in launcher
    assert 'LEVEL" -eq 0' in launcher and 'resume:="$RESUME"' in launcher
    print("PASS: melon collection contract")


if __name__ == "__main__":
    main()
