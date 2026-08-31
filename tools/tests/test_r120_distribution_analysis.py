#!/usr/bin/env python3
"""Holdout-safe R120 pre-training distribution report tests."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "payload_rl"))

from payload_rl.collection_integrity import ActionSchedule

SPEC = importlib.util.spec_from_file_location(
    "analyze_r120_distribution", ROOT / "tools" / "analyze_r120_distribution.py")
assert SPEC and SPEC.loader
ANALYZE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZE)


def make_fixture(tmp_path: Path) -> Path:
    result = tmp_path / "r120_fixture"
    (result / "buffer").mkdir(parents=True)
    (result / "checkpoints").mkdir()
    (result / "20260828" / "stats").mkdir(parents=True)
    (result / "20260828" / "log").mkdir()

    schedule = ActionSchedule(20260826, 0.04, 0.06, 2.0, 180)
    censored = {39: "crash_unresolved", 87: "marker_lost"}
    ledger_lines = []
    retained = []
    for draw in range(122):
        action = schedule.draw(draw).astype(np.float32).astype(float).tolist()
        common = {
            "draw_index": draw,
            "trial_idx": draw + 1,
            "trial_uid": draw + 1,
            "condition": "",
            "requested": action,
            "mismatch": [],
        }
        ledger_lines.append(json.dumps({**common, "phase": "pending", "outcome": "pending",
                                        "commanded": None, "apply_ok": None, "note": ""}))
        outcome = censored.get(draw, "retained")
        final = {**common, "phase": "final", "outcome": outcome,
                 "commanded": action if outcome != "crash_unresolved" else None,
                 "apply_ok": True if outcome != "crash_unresolved" else None,
                 "note": "fixture censor" if outcome != "retained" else ""}
        ledger_lines.append(json.dumps(final))
        if outcome == "retained":
            retained.append(final)
    (result / "censor_ledger.jsonl").write_text("\n".join(ledger_lines) + "\n")

    actions = np.asarray([row["commanded"] for row in retained], dtype=np.float32)
    dlat = np.full(120, 0.1, dtype=np.float32)
    dlat[0] = 0.55
    rewards = (-14.0 * dlat.astype(np.float64) ** 2
               - 0.5 * np.abs(actions.astype(np.float64)).sum(axis=1)
               - 100.0 * np.maximum(0.0, dlat.astype(np.float64) - 0.25) ** 2).astype(np.float32)
    rewards[0] -= 10.0
    # H sentinel proves no H outcome value is serialized into pre-training artifacts.
    rewards[96:] = np.float32(987654.0)
    states = np.zeros((120, 32), dtype=np.float32)
    np.savez(result / "buffer" / "replay_buffer.npz",
             states=states, actions=actions, rewards=rewards, next_states=states,
             dones=np.ones(120, dtype=bool), d_laterals=dlat)

    stats_path = result / "20260828" / "stats" / "training_stats_fixture.csv"
    with stats_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["trial_uid"])
        writer.writeheader()
        for row in retained:
            writer.writerow({"trial_uid": row["trial_uid"]})

    reasons = np.full(120, "stationary_trial", dtype="<U32")
    reasons[0] = "d_lateral_limit"
    np.savez(result / "20260828" / "log" / "step_transitions_fixture.npz",
             action=actions, reward=rewards, d_lateral=dlat,
             terminal=np.ones(120, dtype=bool), end_reason=reasons,
             ep_id=np.arange(1, 121, dtype=np.int32))

    event_path = result / "20260828" / "log" / "sac_fixture.csv"
    with event_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["event", "detail"])
        writer.writeheader()
        for row in retained:
            writer.writerow({"event": "SS_REF_REFRESH",
                             "detail": f"trial={row['trial_uid']} uid={row['trial_uid']}"})
        # marker_lost reached refresh; crash_unresolved did not.
        writer.writerow({"event": "SS_REF_REFRESH", "detail": "trial=88 uid=88"})
        writer.writerow({"event": "SS_DLAT_SETTLE_ABORT", "detail": "trial=1 max_run=3"})
        # S sentinel must never appear in P terminal semantics.
        writer.writerow({"event": "SS_DLAT_SETTLE_ABORT", "detail": "trial=74 max_run=3"})
    with event_path.open("ab") as fh:
        fh.write(b"\x00" * 17)

    verdict = {
        "valid_transitions": 120,
        "planned_valid_trials": 120,
        "attempted": 122,
        "attempt_cap": 180,
        "incomplete_for_training": False,
        "verdict": "complete",
        "action_schedule": schedule.provenance(),
    }
    (result / "session_verdict.json").write_text(json.dumps(verdict))
    (result / "stationary_session_state.json").write_text(json.dumps({"done": True}))
    (result / "checkpoints" / "meta.json").write_text(json.dumps({
        "total_episodes": 120, "total_steps": 120,
    }))
    return result


def expect_analysis_error(call, needle: str) -> None:
    try:
        call()
    except ANALYZE.AnalysisError as exc:
        assert needle in str(exc), (needle, str(exc))
    else:
        raise AssertionError(f"AnalysisError가 발생하지 않았다: {needle}")


def test_report_masks_s_and_h_outcomes() -> None:
    with tempfile.TemporaryDirectory(prefix="r120_dist_test_") as directory:
        tmp_path = Path(directory)
        old = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = str(tmp_path / "mpl")
        try:
            result = make_fixture(tmp_path)
            out = tmp_path / "report"
            summary = ANALYZE.generate(result, out)
        finally:
            if old is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = old

        assert summary["integrity"]["valid_transitions"] == 120
        assert summary["P_outcomes"]["n"] == 72
        assert summary["P_outcomes"]["non_cliff"]["n"] == 71
        assert summary["P_outcomes"]["terminal_semantics"]["settle_max_abs"]["trial_uids"] == [1]
        assert summary["P_outcomes"]["terminal_semantics"]["live_instantaneous"]["n"] == 0
        assert summary["session_discontinuity"]["ref_refresh_event_count"] == 121
        assert summary["session_discontinuity"]["between_retained_indices"] == [38, 39]
        assert summary["embargo"]["S"].startswith("outcomes_sealed")
        assert summary["embargo"]["H"].startswith("outcomes_sealed")
        assert len((out / "behavior_actions.csv").read_text().splitlines()) == 121
        assert len((out / "p_outcomes.csv").read_text().splitlines()) == 73
        assert len((out / "censored_attempts.csv").read_text().splitlines()) == 3
        assert (out / "action_distribution.png").stat().st_size > 10_000
        assert (out / "p_outcome_distribution.png").stat().st_size > 10_000

        safe_text = (out / "summary.json").read_text() + (out / "summary.md").read_text() \
            + (out / "p_outcomes.csv").read_text()
        assert "987654" not in safe_text
        assert "trial=74" not in safe_text
        for axis in ANALYZE.AXES:
            row = summary["behavior_actions"]["retained_120"]["per_axis"][axis]
            null = row["uniform_reference"]["finite_sample"]
            assert null["sd_95"][0] <= row["descriptive"]["sd"] <= null["sd_95"][1]
            assert null["entropy_95"][0] <= row["normalized_bin_entropy"] <= null["entropy_95"][1]


def test_histogram_fails_closed_on_out_of_box_action() -> None:
    actions = np.zeros((120, 3), dtype=float)
    actions[0, 0] = 0.041
    expect_analysis_error(
        lambda: ANALYZE.action_summary(actions, np.asarray([0.04, 0.06, 2.0])),
        "histogram 합",
    )


def test_incomplete_verdict_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="r120_dist_test_") as directory:
        result = make_fixture(Path(directory))
        path = result / "session_verdict.json"
        verdict = json.loads(path.read_text())
        verdict["incomplete_for_training"] = True
        verdict["verdict"] = "incomplete"
        path.write_text(json.dumps(verdict))
        expect_analysis_error(lambda: ANALYZE.load_session(result), "complete")


def test_schedule_mismatch_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="r120_dist_test_") as directory:
        result = make_fixture(Path(directory))
        path = result / "censor_ledger.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        final_zero = next(row for row in rows
                          if row["phase"] == "final" and row["draw_index"] == 0)
        final_zero["requested"][1] += 0.001
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        expect_analysis_error(lambda: ANALYZE.load_session(result), "고정 행동표")


def main() -> None:
    test_report_masks_s_and_h_outcomes()
    test_histogram_fails_closed_on_out_of_box_action()
    test_incomplete_verdict_fails_closed()
    test_schedule_mismatch_fails_closed()
    print("PASS: R120 holdout-safe distribution analysis")


if __name__ == "__main__":
    main()
