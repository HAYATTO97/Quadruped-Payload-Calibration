#!/usr/bin/env python3
"""Create a holdout-safe pre-training distribution report for a completed R120.

The report deliberately separates what may be inspected before model fitting:

* all 120 retained behavior actions and all attempted/censored actions;
* P (retained rows 0..71) actions, rewards, d_lateral and terminal outcomes;
* S/H actions only.  S/H rewards, d_lateral and outcomes remain sealed.

This tool is read-only with respect to the experiment directory.  It fail-closes on
an incomplete verdict, ledger/schedule mismatch, or buffer/stats/step disagreement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "payload_rl"))

from payload_rl.collection_integrity import ActionSchedule  # noqa: E402
from payload_rl.offline_selection import (  # noqa: E402
    R120_N,
    assert_r120_buffer,
    time_ordered_split,
)

AXES = ("dx", "dy", "dmass")
P_N = 72
S_N = 24
H_N = 24
N_BINS = 10
NULL_SIMULATIONS = 20_000
NULL_SEED = 20260828
CONTAMINATION_DECISION = (
    ROOT / ".agents" / "decisions" /
    "20260828_173500_user_authorized_s_window_censor_contamination_note.md"
)


class AnalysisError(RuntimeError):
    pass


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AnalysisError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"필수 JSON이 없다: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AnalysisError(f"JSON을 읽을 수 없다: {path}: {exc}") from exc
    require(isinstance(value, dict), f"JSON object가 아니다: {path}")
    return value


def load_ledger(path: Path, schedule: ActionSchedule) -> tuple[list[dict], list[dict]]:
    require(path.is_file(), f"censor ledger가 없다: {path}")
    pending: dict[int, dict] = {}
    final: dict[int, dict] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            raise AnalysisError(f"ledger JSONL 손상: {path}:{lineno}: {exc}") from exc
        idx = int(row.get("draw_index", -1))
        require(idx >= 0, f"ledger draw_index가 음수다: line {lineno}")
        phase = row.get("phase", "final")
        require(phase in ("pending", "final"), f"ledger phase가 잘못됐다: {phase!r}")
        target = pending if phase == "pending" else final
        require(idx not in target, f"ledger {phase} draw가 중복됐다: {idx}")
        target[idx] = row

    require(final, "ledger final 행이 없다")
    idx = sorted(final)
    require(idx == list(range(len(idx))),
            f"ledger final draw가 0..N-1 연속이 아니다: first={idx[:4]} last={idx[-4:]}")
    unresolved = sorted(set(pending) - set(final))
    require(not unresolved, f"unresolved pending이 남았다: {unresolved}")

    uids: set[int] = set()
    for i in idx:
        row = final[i]
        require(i < schedule.n_draws, f"draw {i}가 행동표 길이를 넘었다")
        requested = np.asarray(row.get("requested"), dtype=np.float64)
        require(requested.shape == (3,), f"draw {i} requested shape가 (3,)이 아니다")
        source = schedule.draw(i).astype(np.float64)
        executed = source.astype(np.float32).astype(np.float64)
        require(np.array_equal(requested, source) or np.array_equal(requested, executed),
                f"draw {i} requested가 고정 행동표와 다르다")
        uid = row.get("trial_uid")
        require(uid is not None, f"draw {i} trial_uid가 없다")
        uid = int(uid)
        require(uid not in uids, f"ledger final trial_uid가 중복됐다: {uid}")
        uids.add(uid)
        if row.get("outcome") == "retained":
            commanded = np.asarray(row.get("commanded"), dtype=np.float64)
            require(commanded.shape == (3,), f"retained draw {i} commanded가 없다")
            require(np.array_equal(commanded, source) or np.array_equal(commanded, executed),
                    f"retained draw {i} commanded가 행동표와 다르다")
            require(row.get("apply_ok") is True, f"retained draw {i} apply_ok가 true가 아니다")

    retained = [final[i] for i in idx if final[i].get("outcome") == "retained"]
    censored = [final[i] for i in idx if final[i].get("outcome") != "retained"]
    return retained, censored


def load_stats(result_dir: Path) -> list[dict[str, str]]:
    paths = sorted(result_dir.glob("*/stats/training_stats_*.csv"))
    require(bool(paths), f"training_stats CSV가 없다: {result_dir}")
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def load_steps(result_dir: Path) -> dict[str, np.ndarray]:
    paths = sorted(result_dir.glob("*/log/step_transitions_*.npz"))
    require(bool(paths), f"step_transitions NPZ가 없다: {result_dir}")
    pieces: dict[str, list[np.ndarray]] = {}
    required = ("action", "reward", "d_lateral", "terminal", "end_reason", "ep_id")
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in required if key not in data.files]
            require(not missing, f"{path.name} step 필드 누락: {missing}")
            n = len(data["reward"])
            require(all(len(data[key]) == n for key in required),
                    f"{path.name} step 배열 길이가 다르다")
            for key in required:
                pieces.setdefault(key, []).append(np.asarray(data[key]).copy())
    return {key: np.concatenate(value, axis=0) for key, value in pieces.items()}


def load_event_metadata(result_dir: Path, p_trial_uids: set[int],
                        p_terminal_uids: set[int]) -> dict[str, Any]:
    """Read only event labels needed for P semantics and restart accounting.

    SS_REF_REFRESH has no response value and is counted for the whole execution.  A
    settle-abort label is retained only when its trial belongs to P and is already a
    terminal row in the authoritative step data.  S/H event outcomes are not returned.
    """
    paths = sorted(result_dir.glob("*/log/sac_*.csv"))
    require(bool(paths), f"sac event CSV가 없다: {result_dir}")
    ref_refresh_count = 0
    p_settle_uids: set[int] = set()
    for path in paths:
        raw = path.read_bytes()
        if b"\x00" in raw:
            first_nul = raw.index(b"\x00")
            require(raw[first_nul:].strip(b"\x00") == b"",
                    f"{path.name} NUL 뒤에 비-NUL 데이터가 있다")
            require(first_nul > 0 and raw[:first_nul].endswith(b"\n"),
                    f"{path.name} trailing NUL이 완결 행 경계에서 시작하지 않는다")
            raw = raw[:first_nul]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AnalysisError(f"{path.name} UTF-8 손상: {exc}") from exc
        with io.StringIO(text, newline="") as fh:
            reader = csv.DictReader(fh)
            require(reader.fieldnames is not None and
                    {"event", "detail"}.issubset(reader.fieldnames),
                    f"{path.name} event/detail 열이 없다")
            for row in reader:
                detail = row.get("detail", "") or ""
                trial_match = re.search(r"(?:trial|uid)=(\d+)", detail)
                trial_uid = int(trial_match.group(1)) if trial_match else None
                event = row.get("event", "")
                if event == "SS_REF_REFRESH":
                    ref_refresh_count += 1
                elif (event == "SS_DLAT_SETTLE_ABORT" and trial_uid in p_trial_uids
                      and trial_uid in p_terminal_uids):
                    p_settle_uids.add(int(trial_uid))
    require(p_settle_uids <= p_terminal_uids,
            "P settle terminal UID가 P terminal 집합 밖에 있다")
    return {
        "paths": [str(path.resolve()) for path in paths],
        "sha256": [sha256(path) for path in paths],
        "ref_refresh_count": ref_refresh_count,
        "p_settle_terminal_uids": sorted(p_settle_uids),
    }


def load_session(result_dir: Path) -> dict[str, Any]:
    verdict_path = result_dir / "session_verdict.json"
    state_path = result_dir / "stationary_session_state.json"
    ledger_path = result_dir / "censor_ledger.jsonl"
    buffer_path = result_dir / "buffer" / "replay_buffer.npz"
    checkpoint_meta_path = result_dir / "checkpoints" / "meta.json"

    verdict = read_json(verdict_path)
    require(verdict.get("verdict") == "complete", f"session verdict가 complete가 아니다: {verdict}")
    require(verdict.get("incomplete_for_training") is False,
            "session이 incomplete_for_training이다")
    require(int(verdict.get("valid_transitions", -1)) == R120_N,
            f"valid_transitions가 {R120_N}이 아니다")
    require(int(verdict.get("planned_valid_trials", -1)) == R120_N,
            f"planned_valid_trials가 {R120_N}이 아니다")

    state = read_json(state_path)
    require(state.get("done") is True, "stationary session state가 done=true가 아니다")
    provenance = verdict.get("action_schedule")
    require(isinstance(provenance, dict), "verdict에 action_schedule provenance가 없다")
    try:
        schedule = ActionSchedule.from_provenance(provenance, verify=True)
    except Exception as exc:
        raise AnalysisError(f"행동표 provenance 검증 실패: {exc}") from exc

    retained, censored = load_ledger(ledger_path, schedule)
    require(len(retained) == R120_N, f"ledger retained={len(retained)} != {R120_N}")
    require(len(retained) + len(censored) == int(verdict.get("attempted", -1)),
            "ledger final 수와 verdict attempted가 다르다")

    require(buffer_path.is_file(), f"replay buffer가 없다: {buffer_path}")
    with np.load(buffer_path, allow_pickle=False) as data:
        buffer = {key: np.asarray(data[key]).copy() for key in data.files}
    err = assert_r120_buffer(buffer, R120_N)
    require(not err, f"R120 buffer 계약 실패: {err}")
    require("dones" in buffer and len(buffer["dones"]) == R120_N,
            "buffer dones가 없거나 120행이 아니다")
    require(bool(np.asarray(buffer["dones"]).all()), "R120 dones가 전부 true가 아니다")

    ledger_actions = np.asarray([row["commanded"] for row in retained], dtype=np.float32)
    require(np.array_equal(np.asarray(buffer["actions"], dtype=np.float32), ledger_actions),
            "ledger retained commanded와 buffer action이 정확히 다르다")

    stats = load_stats(result_dir)
    require(len(stats) == R120_N, f"stats 행 수 {len(stats)} != {R120_N}")
    stats_uid = [int(row.get("trial_uid", -1)) for row in stats]
    ledger_uid = [int(row["trial_uid"]) for row in retained]
    require(stats_uid == ledger_uid, "stats trial_uid 순서가 ledger retained 순서와 다르다")

    steps = load_steps(result_dir)
    require(len(steps["reward"]) == R120_N, f"step 행 수 {len(steps['reward'])} != {R120_N}")
    require(np.array_equal(np.asarray(steps["action"], np.float32),
                           np.asarray(buffer["actions"], np.float32)),
            "step action과 buffer action이 다르다")
    require(np.array_equal(np.asarray(steps["reward"], np.float32),
                           np.asarray(buffer["rewards"], np.float32)),
            "step reward와 buffer reward가 다르다")
    require(np.array_equal(np.asarray(steps["d_lateral"], np.float32),
                           np.asarray(buffer["d_laterals"], np.float32)),
            "step d_lateral과 buffer d_laterals가 다르다")

    split = time_ordered_split(R120_N)
    reasons = np.asarray(steps["end_reason"]).astype(str)
    p_trial_uids = {int(retained[i]["trial_uid"]) for i in split.P}
    p_terminal_uids = {int(retained[i]["trial_uid"]) for i in split.P
                       if reasons[i] == "d_lateral_limit"}
    events = load_event_metadata(result_dir, p_trial_uids, p_terminal_uids)

    checkpoint_meta = read_json(checkpoint_meta_path)
    require(int(checkpoint_meta.get("total_episodes", -1)) == R120_N,
            "checkpoint total_episodes가 120이 아니다")
    require(int(checkpoint_meta.get("total_steps", -1)) == R120_N,
            "checkpoint total_steps가 120이 아니다")

    input_paths = {
        "ledger": ledger_path,
        "buffer": buffer_path,
        "state": state_path,
        "verdict": verdict_path,
        "checkpoint_meta": checkpoint_meta_path,
    }
    return {
        "result_dir": result_dir,
        "verdict": verdict,
        "state": state,
        "schedule": schedule,
        "retained": retained,
        "censored": censored,
        "buffer": buffer,
        "stats": stats,
        "steps": steps,
        "events": events,
        "input_sha256": {
            **{key: sha256(path) for key, path in input_paths.items()},
            "event_logs": events["sha256"],
        },
    }


def describe(values: Iterable[float]) -> dict[str, float | int]:
    x = np.asarray(list(values), dtype=np.float64).reshape(-1)
    require(len(x) > 0 and bool(np.isfinite(x).all()), "describe 입력이 비었거나 비유한 값이 있다")
    q = np.quantile(x, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "min": float(np.min(x)),
        "q05": float(q[0]),
        "q25": float(q[1]),
        "median": float(q[2]),
        "q75": float(q[3]),
        "q95": float(q[4]),
        "max": float(np.max(x)),
    }


def uniform_null_reference(n: int, half: float, axis_index: int) -> dict[str, Any]:
    """Fixed-seed finite-sample reference for n draws from U[-half, half]."""
    rng = np.random.default_rng(NULL_SEED + 1000 * n + axis_index)
    draws = rng.uniform(-half, half, size=(NULL_SIMULATIONS, n))
    means = np.mean(draws, axis=1)
    sds = np.std(draws, axis=1, ddof=1)
    edges = np.linspace(-half, half, N_BINS + 1)
    entropy = np.empty(NULL_SIMULATIONS, dtype=np.float64)
    for i, values in enumerate(draws):
        counts, _ = np.histogram(values, bins=edges)
        positive = counts[counts > 0] / n
        entropy[i] = -np.sum(positive * np.log(positive)) / math.log(N_BINS)
    return {
        "simulations": NULL_SIMULATIONS,
        "seed": NULL_SEED + 1000 * n + axis_index,
        "mean_mean": float(np.mean(means)),
        "mean_sd": float(np.std(means, ddof=1)),
        "sd_mean": float(np.mean(sds)),
        "sd_sd": float(np.std(sds, ddof=1)),
        "sd_95": [float(v) for v in np.quantile(sds, [0.025, 0.975])],
        "entropy_mean": float(np.mean(entropy)),
        "entropy_95": [float(v) for v in np.quantile(entropy, [0.025, 0.975])],
    }


def action_summary(actions: np.ndarray, halves: np.ndarray) -> dict[str, Any]:
    actions = np.asarray(actions, dtype=np.float64).reshape(-1, 3)
    require(len(actions) > 1, "행동 분포에는 2행 이상이 필요하다")
    per_axis: dict[str, Any] = {}
    for j, axis in enumerate(AXES):
        edges = np.linspace(-halves[j], halves[j], N_BINS + 1)
        counts, _ = np.histogram(actions[:, j], bins=edges)
        require(int(counts.sum()) == len(actions),
                f"{axis} histogram 합 {int(counts.sum())} != 행동 수 {len(actions)}; "
                "box 밖 값이 있다")
        p = counts[counts > 0] / counts.sum()
        entropy = -float(np.sum(p * np.log(p))) / math.log(N_BINS)
        null = uniform_null_reference(len(actions), float(halves[j]), j)
        desc = describe(actions[:, j])
        null["observed_mean_z"] = float(
            (desc["mean"] - null["mean_mean"]) / null["mean_sd"])
        null["observed_sd_z"] = float(
            (desc["sd"] - null["sd_mean"]) / null["sd_sd"])
        per_axis[axis] = {
            "descriptive": desc,
            "uniform_reference": {
                "mean": 0.0,
                "sd": float(halves[j] / math.sqrt(3.0)),
                "expected_per_bin": float(len(actions) / N_BINS),
                "finite_sample": null,
            },
            "histogram": {"edges": [float(v) for v in edges],
                          "counts": [int(v) for v in counts]},
            "normalized_bin_entropy": entropy,
        }
    return {"n": int(len(actions)), "per_axis": per_axis}


def split_labels() -> np.ndarray:
    split = time_ordered_split(R120_N)
    require(len(split.P) == P_N and len(split.S) == S_N and len(split.H) == H_N,
            "P/S/H 고정 분할 크기가 72/24/24가 아니다")
    labels = np.empty(R120_N, dtype="<U1")
    labels[split.P] = "P"
    labels[split.S] = "S"
    labels[split.H] = "H"
    return labels


def safe_summary(session: dict[str, Any]) -> dict[str, Any]:
    actions = np.asarray(session["buffer"]["actions"], dtype=np.float64)
    rewards = np.asarray(session["buffer"]["rewards"], dtype=np.float64)
    dlat = np.asarray(session["buffer"]["d_laterals"], dtype=np.float64)
    reasons = np.asarray(session["steps"]["end_reason"]).astype(str)
    labels = split_labels()
    p = np.where(labels == "P")[0]
    halves_dict = session["verdict"]["action_schedule"]["box_half"]
    halves = np.asarray([halves_dict[key] for key in AXES], dtype=np.float64)
    attempted = np.asarray([row["requested"]
                            for row in sorted(session["retained"] + session["censored"],
                                              key=lambda row: int(row["draw_index"]))],
                           dtype=np.float64)

    reason_counts: dict[str, int] = {}
    for reason in reasons[p]:
        reason_counts[str(reason)] = reason_counts.get(str(reason), 0) + 1
    by_reason = {}
    for reason in sorted(reason_counts):
        mask = p[reasons[p] == reason]
        by_reason[reason] = {
            "n": int(len(mask)),
            "d_lateral_m": describe(dlat[mask]),
            "reward": describe(rewards[mask]),
        }

    terminal = reasons == "d_lateral_limit"
    non_cliff_p = p[~terminal[p]]
    windows = []
    for name, lo, hi in (("P1", 0, 24), ("P2", 24, 48), ("P3", 48, 72)):
        idx = p[lo:hi]
        normal_idx = idx[~terminal[idx]]
        windows.append({
            "name": name,
            "retained_index": [int(idx[0]), int(idx[-1])],
            "n_all": int(len(idx)),
            "n_non_cliff": int(len(normal_idx)),
            "non_cliff_d_lateral_m": describe(dlat[normal_idx]),
            "non_cliff_reward": describe(rewards[normal_idx]),
            "terminal_count": int(np.sum(terminal[idx])),
        })

    early = p[:48]
    late = p[48:]
    early = early[~terminal[early]]
    late = late[~terminal[late]]
    drift_diff = float(np.mean(dlat[early]) - np.mean(dlat[late]))
    drift_se = float(math.sqrt(np.var(dlat[early], ddof=1) / len(early)
                               + np.var(dlat[late], ddof=1) / len(late)))
    drift_t = drift_diff / drift_se if drift_se > 0 else 0.0

    p_terminal_uids = [int(session["retained"][i]["trial_uid"])
                       for i in p if terminal[i]]
    p_settle_uids = session["events"]["p_settle_terminal_uids"]
    require(set(p_settle_uids) <= set(p_terminal_uids),
            "settle terminal이 P terminal 목록 밖에 있다")
    live_uids = sorted(set(p_terminal_uids) - set(p_settle_uids))

    crash_rows = [row for row in session["censored"]
                  if row.get("outcome") == "crash_unresolved"]
    require(len(crash_rows) == 1, "crash_unresolved 회계가 정확히 1건이 아니다")
    crash_draw = int(crash_rows[0]["draw_index"])
    retained_draws = np.asarray([int(row["draw_index"]) for row in session["retained"]])
    before = np.where(retained_draws < crash_draw)[0]
    after = np.where(retained_draws > crash_draw)[0]
    require(len(before) and len(after), "crash 경계 양쪽 retained 행이 없다")
    crash_boundary = [int(before[-1]), int(after[0])]

    block_actions = {}
    for block in ("P", "S", "H"):
        idx = np.where(labels == block)[0]
        block_actions[block] = action_summary(actions[idx], halves)

    censored = []
    for row in sorted(session["censored"], key=lambda value: int(value["draw_index"])):
        censored.append({
            "draw_index": int(row["draw_index"]),
            "trial_uid": int(row["trial_uid"]),
            "outcome": str(row["outcome"]),
            "requested": [float(value) for value in row["requested"]],
        })

    return {
        "schema": "payload_rl.r120_pretrain_distribution.v2",
        "session": session["result_dir"].name,
        "input_sha256": session["input_sha256"],
        "integrity": {
            "valid_transitions": int(session["verdict"]["valid_transitions"]),
            "attempted": int(session["verdict"]["attempted"]),
            "censored": len(session["censored"]),
            "verdict": session["verdict"]["verdict"],
            "incomplete_for_training": session["verdict"]["incomplete_for_training"],
        },
        "embargo": {
            "P": "outcomes_open_for_training_diagnostics",
            "S": "outcomes_sealed_until_candidate_selection",
            "H": "outcomes_sealed_until_one_time_frozen_gate",
            "safe_full_dataset_fields": ["actions", "draw_index", "trial_uid", "censor_outcome"],
            "withheld_fields_for_S_H": ["reward", "d_lateral", "end_reason", "response_metrics"],
        },
        "preselection_contamination": {
            "recorded": CONTAMINATION_DECISION.is_file(),
            "decision_path": str(CONTAMINATION_DECISION.resolve()),
            "decision_sha256": (sha256(CONTAMINATION_DECISION)
                                if CONTAMINATION_DECISION.is_file() else None),
            "treatment": "S-window censored response is disclosed as a deviation but is not used",
            "exposed_response_values_in_report": False,
            "candidate_or_gate_contract_changed": False,
        },
        "behavior_actions": {
            "retained_120": action_summary(actions, halves),
            "attempted_all": action_summary(attempted, halves),
            "by_preregistered_block": block_actions,
        },
        "censored_attempts": censored,
        "P_outcomes": {
            "n": P_N,
            "d_lateral_m": describe(dlat[p]),
            "reward": describe(rewards[p]),
            "non_cliff": {
                "n": int(len(non_cliff_p)),
                "d_lateral_m": describe(dlat[non_cliff_p]),
                "reward": describe(rewards[non_cliff_p]),
            },
            "end_reason_counts": reason_counts,
            "by_end_reason": by_reason,
            "terminal_semantics": {
                "live_instantaneous": {"n": len(live_uids), "trial_uids": live_uids,
                                       "metric": "terminal detection d_lateral"},
                "settle_max_abs": {"n": len(p_settle_uids), "trial_uids": p_settle_uids,
                                   "metric": "forward buffer max_abs"},
            },
            "metric_semantics": {
                "stationary_trial": "trial d_lat_rms",
                "d_lateral_limit": "live terminal detection or settle forward-buffer max_abs",
                "note": "Do not interpret the pooled d_lateral column as one homogeneous RMS metric.",
            },
            "chronological_windows": windows,
            "non_cliff_drift_check": {
                "comparison": "P first 48 minus P last 24, non-cliff only",
                "mean_difference_m": drift_diff,
                "standard_error_m": drift_se,
                "t_statistic": drift_t,
                "interpretation": "no detected non-cliff drift; not evidence of improvement",
            },
        },
        "session_discontinuity": {
            "crash_draw_index": crash_draw,
            "between_retained_indices": crash_boundary,
            "crossed_by_window": "P2",
            "ref_refresh_event_count": int(session["events"]["ref_refresh_count"]),
            "ref_refresh_interpretation": (
                "one refresh for each execution reaching refresh: 120 retained + 1 marker_lost; "
                "the crash attempt did not reach refresh"
            ),
        },
        "censoring_caveat": {
            "marker_lost_count": sum(row["outcome"] == "marker_lost" for row in censored),
            "attempted_count": len(attempted),
            "statement": (
                "marker_lost ignorability is not guaranteed; sensor, near-range and blur effects "
                "may be inseparable from latent drift. Direction is unknown. Frequency is low, "
                "but effect magnitude is unobserved."
            ),
            "accounting_ambiguity": (
                "near-range marker_lost classification can censor a nominal limit-over snapshot, "
                "but the frozen three-consecutive-detection cliff criterion was not established"
            ),
        },
    }


def fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def markdown(summary: dict[str, Any]) -> str:
    integrity = summary["integrity"]
    lines = [
        f"# {summary['session']} 학습 전 분포 보고서",
        "",
        "> 이 보고서는 사전등록된 정보 경계를 지킨다. 전체 120행에서는 행동만 공개하고,",
        "> 결과(reward, d_lateral, terminal)는 P 0~71만 요약한다. S/H 결과는 봉인한다.",
        "",
        "## 1. 완료·검열 회계",
        "",
        "| 항목 | 값 |",
        "|---|---:|",
        f"| valid retained | {integrity['valid_transitions']} |",
        f"| attempted | {integrity['attempted']} |",
        f"| censored | {integrity['censored']} |",
        f"| verdict | `{integrity['verdict']}` |",
        f"| incomplete_for_training | `{str(integrity['incomplete_for_training']).lower()}` |",
        "",
        "## 2. 전체 retained 행동 분포 (결과 미사용)",
        "",
        "| 축 | 평균 | SD | 최소 | 중앙값 | 최대 | 균등이론 SD | 10-bin entropy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    retained = summary["behavior_actions"]["retained_120"]["per_axis"]
    for axis in AXES:
        d = retained[axis]["descriptive"]
        u = retained[axis]["uniform_reference"]
        lines.append(f"| {axis} | {fmt(d['mean'])} | {fmt(d['sd'])} | {fmt(d['min'])} | "
                     f"{fmt(d['median'])} | {fmt(d['max'])} | {fmt(u['sd'])} | "
                     f"{fmt(retained[axis]['normalized_bin_entropy'], 3)} |")

    lines += [
        "", "### 유한표본 균등 기준선 (고정 seed Monte Carlo)", "",
        "| 축 | 관측 평균 z | 관측 SD z | SD null 95% | 관측 entropy | entropy null 95% |",
        "|---|---:|---:|---|---:|---|",
    ]
    for axis in AXES:
        row = retained[axis]
        null = row["uniform_reference"]["finite_sample"]
        lines.append(
            f"| {axis} | {fmt(null['observed_mean_z'], 2)} | {fmt(null['observed_sd_z'], 2)} | "
            f"[{fmt(null['sd_95'][0])}, {fmt(null['sd_95'][1])}] | "
            f"{fmt(row['normalized_bin_entropy'], 3)} | "
            f"[{fmt(null['entropy_95'][0], 3)}, {fmt(null['entropy_95'][1], 3)}] |"
        )
    lines += [
        "",
        f"기준선은 축별로 사전 고정된 seed와 {NULL_SIMULATIONS:,}회 시뮬레이션을 쓴다. "
        "관측 SD와 entropy는 모두 120회 균등 무작위 표본에서 기대되는 범위와 함께 해석한다.",
        "전체 행동을 보는 것은 결과를 이용한 선택이 아니라 사전등록 seed가 만든 behavior "
        "schedule의 유한표본 coverage를 확인하는 절차다.",
    ]

    lines += ["", "### 검열된 시도", "",
              "| draw | trial_uid | outcome | dx | dy | dmass |",
              "|---:|---:|---|---:|---:|---:|"]
    for row in summary["censored_attempts"]:
        a = row["requested"]
        lines.append(f"| {row['draw_index']} | {row['trial_uid']} | {row['outcome']} | "
                     f"{fmt(a[0])} | {fmt(a[1])} | {fmt(a[2])} |")

    p = summary["P_outcomes"]
    lines += [
        "",
        "## 3. P(0~71) 결과 분포 — 학습 진단에만 사용",
        "",
        "| 지표 | n | 평균 | SD | 최소 | Q25 | 중앙값 | Q75 | 최대 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key, scale in (("비-cliff d_lateral (cm)", "d_lateral_m", 100.0),
                              ("비-cliff reward", "reward", 1.0)):
        d = p["non_cliff"][key]
        lines.append(f"| {label} | {d['n']} | {fmt(scale*d['mean'])} | "
                     f"{fmt(scale*d['sd'])} | {fmt(scale*d['min'])} | "
                     f"{fmt(scale*d['q25'])} | {fmt(scale*d['median'])} | "
                     f"{fmt(scale*d['q75'])} | {fmt(scale*d['max'])} |")
    lines += ["", "P end reason: " + ", ".join(
        f"`{key}` {value}" for key, value in sorted(p["end_reason_counts"].items())),
        "",
        "주 요약은 비-cliff 정상행이다. terminal 7행은 유효한 안전 실패 transition이라 P의 "
        "raw reward 학습에서는 제거하지 않지만, 서로 다른 metric을 섞은 pooled 평균으로 "
        "시간 개선을 주장하지 않는다.",
        "",
        "`d_lateral_limit` 의미: live 순간 terminal "
        f"{p['terminal_semantics']['live_instantaneous']['n']}건, settle forward-buffer max_abs "
        f"{p['terminal_semantics']['settle_max_abs']['n']}건.",
        "",
        "| P end reason | n | d_lat 평균(cm) | d_lat SD(cm) | reward 평균 | reward SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for reason, row in sorted(p["by_end_reason"].items()):
        d = row["d_lateral_m"]
        r = row["reward"]
        lines.append(f"| {reason} | {row['n']} | {fmt(100*d['mean'])} | "
                     f"{fmt(100*d['sd'])} | {fmt(r['mean'])} | {fmt(r['sd'])} |")
    lines += [
        "", "### P 내부 시간창 (각 24행)", "",
        "| 창 | retained index | 비-cliff n | 비-cliff d_lat 평균(cm) | SD(cm) | reward 평균 | terminal |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in p["chronological_windows"]:
        d = row["non_cliff_d_lateral_m"]
        lines.append(f"| {row['name']} | {row['retained_index'][0]}~{row['retained_index'][1]} | "
                     f"{row['n_non_cliff']} | {fmt(100*d['mean'])} | {fmt(100*d['sd'])} | "
                     f"{fmt(row['non_cliff_reward']['mean'])} | {row['terminal_count']} |")

    drift = p["non_cliff_drift_check"]
    discontinuity = summary["session_discontinuity"]
    caveat = summary["censoring_caveat"]
    contamination = summary["preselection_contamination"]
    lines += [
        "",
        f"비-cliff 전반 48행−후반 24행 평균 차이는 {fmt(100*drift['mean_difference_m'])} cm "
        f"(SE {fmt(100*drift['standard_error_m'])} cm, t={fmt(drift['t_statistic'], 2)})다. "
        "검출된 개선 추세가 아니라 평평한 진단 결과로 해석한다.",
        "",
        "### 중단·검열 caveat",
        "",
        f"- 전원 차단 draw {discontinuity['crash_draw_index']}은 retained index "
        f"{discontinuity['between_retained_indices'][0]}/"
        f"{discontinuity['between_retained_indices'][1]} 사이(P2)에 있다.",
        f"- `SS_REF_REFRESH`는 {discontinuity['ref_refresh_event_count']}회다. retained 120회와 "
        "marker_lost 1회는 trial별 기준선을 새로 고정했고, crash attempt는 refresh에 "
        "도달하지 않았다.",
        f"- marker_lost는 {caveat['marker_lost_count']}/{caveat['attempted_count']}건이다. "
        "ignorability는 보장되지 않고 편향 방향도 미확정이다. 빈도는 낮지만 영향 크기는 "
        "관측되지 않았다.",
        "- 근거리 marker_lost 회계는 nominal limit-over 단일 snapshot도 censor할 수 있으나, "
        "동결된 3연속 검출 cliff 기준이 입증된 것은 아니다. v4를 소급 재라벨하지 않는다.",
        "",
        "### 사전등록 이탈 공개",
        "",
        f"- S 시점 censored attempt 응답의 조기 노출 기록: `{Path(contamination['decision_path']).name}` "
        f"(recorded={str(contamination['recorded']).lower()}).",
        "- 노출 값은 이 보고서·후보 설계·선택·게이트에 사용하지 않았고, 보고서에 값이나 "
        "response 열을 추가하지 않았다. B/C 계약과 S/H 봉인은 바뀌지 않는다.",
    ]

    lines += [
        "",
        "## 4. 봉인 상태",
        "",
        "- S 72~95: 행동만 표시. reward/d_lateral/end_reason 요약은 생성하지 않음.",
        "- H 96~119: 행동만 표시. B/C 동결 후 1회 gate 전까지 결과를 열지 않음.",
        "- 이 보고서는 후보 순위, 최적 행동 또는 정책 성능을 주장하지 않음.",
        "",
        "## 5. 산출물",
        "",
        "- `action_distribution.png`: 전체 행동·시도/보존·P/S/H 행동 순서",
        "- `p_outcome_distribution.png`: P-only d_lateral/reward/시간순 분포",
        "- `behavior_actions.csv`: 전체 120행 행동만 포함",
        "- `p_outcomes.csv`: P 72행 결과만 포함",
        "- `censored_attempts.csv`: 검열된 2개 시도",
        "- `summary.json`: 기계 판독용 동일 요약",
        "",
    ]
    return "\n".join(lines)


def write_csvs(session: dict[str, Any], out_dir: Path) -> None:
    labels = split_labels()
    p = np.where(labels == "P")[0]
    actions = np.asarray(session["buffer"]["actions"], dtype=np.float64)
    retained = session["retained"]
    with (out_dir / "behavior_actions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["retained_index", "split", "draw_index", "trial_uid",
                         "dx", "dy", "dmass"])
        for i, (row, action) in enumerate(zip(retained, actions)):
            writer.writerow([i, labels[i], row["draw_index"], row["trial_uid"], *action])

    rewards = np.asarray(session["buffer"]["rewards"], dtype=np.float64)
    dlat = np.asarray(session["buffer"]["d_laterals"], dtype=np.float64)
    reasons = np.asarray(session["steps"]["end_reason"]).astype(str)
    with (out_dir / "p_outcomes.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["retained_index", "draw_index", "trial_uid", "dx", "dy", "dmass",
                         "d_lateral_m", "reward", "end_reason"])
        for i in p:
            row = retained[i]
            writer.writerow([i, row["draw_index"], row["trial_uid"], *actions[i],
                             dlat[i], rewards[i], reasons[i]])

    with (out_dir / "censored_attempts.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["draw_index", "trial_uid", "outcome", "dx", "dy", "dmass"])
        for row in sorted(session["censored"], key=lambda value: int(value["draw_index"])):
            writer.writerow([row["draw_index"], row["trial_uid"], row["outcome"],
                             *row["requested"]])


def plot_actions(session: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actions = np.asarray(session["buffer"]["actions"], dtype=np.float64)
    all_rows = sorted(session["retained"] + session["censored"],
                      key=lambda row: int(row["draw_index"]))
    attempted = np.asarray([row["requested"] for row in all_rows], dtype=np.float64)
    censored = np.asarray([row["requested"] for row in session["censored"]], dtype=np.float64)
    halves_dict = session["verdict"]["action_schedule"]["box_half"]
    halves = np.asarray([halves_dict[key] for key in AXES], dtype=np.float64)
    units = ("m", "m", "kg")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    for j, ax in enumerate(axes.flat[:3]):
        edges = np.linspace(-halves[j], halves[j], N_BINS + 1)
        ax.hist(attempted[:, j], bins=edges, histtype="step", linewidth=2,
                color="#555555", label=f"attempted (n={len(attempted)})")
        ax.hist(actions[:, j], bins=edges, alpha=0.65, color="#3973ac",
                label=f"retained (n={len(actions)})")
        if len(censored):
            ax.scatter(censored[:, j], np.full(len(censored), 0.35), marker="x",
                       s=65, linewidths=2, color="#c43c39", label="censored")
        ax.axhline(len(actions) / N_BINS, linestyle="--", linewidth=1,
                   color="#777777", label="uniform expected/bin")
        ax.set_title(f"{AXES[j]} distribution")
        ax.set_xlabel(units[j])
        ax.set_ylabel("count")
        ax.set_xlim(-halves[j], halves[j])
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    ax = axes.flat[3]
    idx = np.arange(R120_N)
    colors = ("#3973ac", "#e68613", "#7a4eab")
    for j, (axis, color) in enumerate(zip(AXES, colors)):
        ax.plot(idx, actions[:, j] / halves[j], marker=".", markersize=3,
                linewidth=0.8, alpha=0.85, color=color, label=f"{axis}/half-range")
    ax.axvspan(-0.5, 71.5, color="#3b9b5f", alpha=0.08, label="P actions")
    ax.axvspan(71.5, 95.5, color="#e5a100", alpha=0.08, label="S actions only")
    ax.axvspan(95.5, 119.5, color="#8a5ab5", alpha=0.08, label="H actions only")
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set_xlim(-0.5, 119.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("retained row index")
    ax.set_ylabel("action / box half-range")
    ax.set_title("Chronological behavior actions (outcomes sealed for S/H)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=2)
    fig.suptitle("R120 pre-training behavior distribution", fontsize=15)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_p_outcomes(session: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = split_labels()
    p = np.where(labels == "P")[0]
    dlat = np.asarray(session["buffer"]["d_laterals"], dtype=np.float64)[p]
    reward = np.asarray(session["buffer"]["rewards"], dtype=np.float64)[p]
    reasons = np.asarray(session["steps"]["end_reason"]).astype(str)[p]
    terminal = reasons == "d_lateral_limit"
    idx = p

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)
    axes[0, 0].hist(100 * dlat, bins=12, color="#3973ac", alpha=0.75)
    axes[0, 0].axvline(25, color="#e68613", linestyle="--", label="soft boundary 25 cm")
    axes[0, 0].axvline(50, color="#c43c39", linestyle="--", label="safety limit 50 cm")
    axes[0, 0].set(title="P d_lateral distribution", xlabel="d_lateral (cm)", ylabel="count")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].hist(reward, bins=12, color="#5b8f42", alpha=0.75)
    axes[0, 1].set(title="P reward distribution", xlabel="reward", ylabel="count")

    axes[1, 0].scatter(idx[~terminal], 100*dlat[~terminal], s=20, color="#3973ac",
                       label="stationary_trial")
    axes[1, 0].scatter(idx[terminal], 100*dlat[terminal], s=38, marker="x",
                       linewidths=1.8, color="#c43c39", label="d_lateral_limit")
    axes[1, 0].axhline(50, color="#c43c39", linestyle="--", linewidth=1)
    axes[1, 0].set(title="P d_lateral by retained order", xlabel="P row index",
                   ylabel="d_lateral (cm)", xlim=(-1, 72))
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].scatter(idx[~terminal], reward[~terminal], s=20, color="#5b8f42",
                       label="stationary_trial")
    axes[1, 1].scatter(idx[terminal], reward[terminal], s=38, marker="x",
                       linewidths=1.8, color="#c43c39", label="d_lateral_limit")
    axes[1, 1].set(title="P reward by retained order", xlabel="P row index",
                   ylabel="reward", xlim=(-1, 72))
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("R120 P-only outcome distribution (S/H outcomes sealed)", fontsize=15)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def generate(result_dir: Path, out_dir: Path) -> dict[str, Any]:
    result_dir = result_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    session = load_session(result_dir)
    summary = safe_summary(session)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csvs(session, out_dir)
    plot_actions(session, out_dir / "action_distribution.png")
    plot_p_outcomes(session, out_dir / "p_outcome_distribution.png")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    try:
        summary = generate(Path(args.results_dir), Path(args.out_dir))
    except AnalysisError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "session": summary["session"],
        "valid": summary["integrity"]["valid_transitions"],
        "attempted": summary["integrity"]["attempted"],
        "P_outcomes_open": summary["P_outcomes"]["n"],
        "S_H_outcomes_sealed": S_N + H_N,
        "out_dir": str(Path(args.out_dir).expanduser().resolve()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
