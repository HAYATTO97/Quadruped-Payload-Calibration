#!/usr/bin/env python3
"""`tools/analyze_exploratory_c.py` 계약 검증 (사전등록 v3 §6·§8-5).

검사 항목
  1. 정상 — 알려진 효과를 넣으면 두 대조가 그 값을 회복하고, 민감도 3판이 함께 나온다
  2. **완전 블록 문턱** — 6개 미만이면 주 대조를 보고하지 않는다 (부 대조는 낸다)
  3. **rank/estimability guard** — 팔이 통째로 빠지거나 자유도가 없으면 fail-closed
  4. **부 대조는 유의성 판정을 하지 않는다** (`significant` 필드 없음, underpowered 표시)
  5. truncated 포함/제외 두 판이 실제로 다른 표본을 쓴다
  6. 다른 프로토콜 행(A/B/C 등)은 읽지 않는다
  7. 원자적 publish + provenance(도구 hash·사전등록 hash·입력 hash)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
TOOL = os.path.join(PROJ, "tools", "analyze_exploratory_c.py")
PY_BIN = sys.executable
COLS = ["trial_uid", "condition", "block_idx", "reason", "d_lat_bias", "fwd_truncated",
        "run_id", "segment_id", "cell_id"]
# 사전등록 예상값 (cm) — 팔별 참값을 이걸로 만든다
TRUE_CM = {"A1": 8.638388, "A2": 9.652875, "A3": 0.0}
MANIFEST = "ab" * 32

sys.path.insert(0, os.path.join(PROJ, "payload_rl"))
from payload_rl import exploratory_c as EXPC  # noqa: E402


def write_stats(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def make_session(*, abort_after=None, censors=None, noise_cm=0.0, truncated=(),
                 seed=3, extra_stats_rows=(), run_id="run-1", resume_at=()):
    """동결 30-cell 을 SEQUENCE 순서로 실행한 **정합 세션** — stats 행과 event
    스트림을 같이 만든다 (event 가 회계 정본이므로 둘은 어긋나면 안 된다).

    abort_after: {block: k} — 그 블록에서 k 개 채택 후 다음 cell 이 2회 검열돼
                 블록 중단 (k=0..2). 그 블록은 불완전해진다.
    censors:     {pos: [reason,...]} — 채택 전의 검열 시도(각 1회, stay).
    truncated:   (block, arm) 쌍 — 그 분석행의 fwd_truncated=1.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    abort_after = dict(abort_after or {})
    censors = {k: list(v) for k, v in (censors or {}).items()}
    rows, recs = [], []
    counters = {"ev": 0, "uid": 0, "sseq": 0, "seg": 1}
    resume_at = set(resume_at)              # 이 pos 직전에 프로세스 재개(새 segment)

    def seg_id():
        return f"seg-{counters['seg']}"

    def add_event(kind, **fields):
        counters["ev"] += 1
        counters["sseq"] += 1
        rec = {"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": run_id,
               "segment_id": seg_id(), "event_seq": counters["ev"],
               "segment_seq": counters["sseq"], "ts": 0.0}
        rec.update(fields)
        recs.append(rec)

    def header(resumes):
        counters["sseq"] = 0
        add_event("session_header", resumes_segment_id=resumes,
                  prereg_sha256=EXPC.PREREG_SHA256,
                  sequence_sha256=EXPC.SEQUENCE_SHA256,
                  contract_manifest_sha256=MANIFEST,
                  eval_ckpt_sha256=EXPC.CKPT_SHA256)

    def ident(pos):
        counters["uid"] += 1
        return {"sched_pos": pos, "block": pos // 3 + 1,
                "arm": EXPC.SEQUENCE[pos], "condition": EXPC.SEQUENCE[pos],
                "trial_idx": counters["uid"], "trial_uid": counters["uid"]}

    def stats_row(i, pos, reason, bias="", truncated_flag=""):
        return {"trial_uid": i["trial_uid"], "condition": i["arm"],
                "block_idx": i["block"], "reason": reason, "d_lat_bias": bias,
                "fwd_truncated": truncated_flag, "run_id": run_id,
                "segment_id": seg_id(), "cell_id": pos}

    header(None)
    pos = 0
    while pos < EXPC.N_CELLS:
        if pos in resume_at:
            prev = seg_id()
            counters["seg"] += 1
            header(prev)
            resume_at.discard(pos)
        block = pos // 3 + 1
        pos_in_block = pos % 3
        arm = EXPC.SEQUENCE[pos]
        if abort_after.get(block) == pos_in_block:
            # 이 cell 이 2회 연속 검열 → 블록 중단
            for streak, (transition, nxt) in enumerate(
                    (("stay", pos), ("abort_block", EXPC.block_end(pos))), 1):
                i = ident(pos)
                add_event("trial_open", **i)
                add_event("trial_final", reason_or_outcome="sensor_stall",
                          adopted=False, transition=transition, next_pos=nxt,
                          censor_streak_after=streak, stats_written=True,
                          phase="standstill", commanded=None, apply_ok=None, **i)
                rows.append(stats_row(i, pos, "sensor_stall"))
            pos = EXPC.block_end(pos)
            continue
        streak = 0
        for reason in censors.get(pos, []):
            streak += 1
            i = ident(pos)
            add_event("trial_open", **i)
            add_event("trial_final", reason_or_outcome=reason, adopted=False,
                      transition="stay", next_pos=pos, censor_streak_after=streak,
                      stats_written=True, phase="standstill",
                      commanded=None, apply_ok=None, **i)
            stats_reason = (reason + "_SS_FORWARD"
                            if reason in ("user_discard",) else reason)
            rows.append(stats_row(i, pos, stats_reason))
        i = ident(pos)
        add_event("trial_open", **i)
        add_event("action_pending", raw=[0.0, 0.0, 0.0], expected=[0.0, 0.0, 0.0],
                  target=[0.0, 0.0, 8.0], **i)
        add_event("trial_final", reason_or_outcome="success", adopted=True,
                  transition="advance_one", next_pos=pos + 1,
                  censor_streak_after=0, stats_written=True, phase="post_action",
                  commanded=[0.0, 0.0, 0.0], apply_ok=True, **i)
        block_effect = 0.5 * (block - 1)
        bias_cm = TRUE_CM[arm] + block_effect + (
            float(rng.normal(0, noise_cm)) if noise_cm else 0.0)
        rows.append(stats_row(i, pos, "success", f"{bias_cm / 100.0:.6f}",
                              1 if (block, arm) in truncated else 0))
        pos += 1
    add_event("session_end", incomplete=False, final_pos=EXPC.N_CELLS, verdict="")
    rows.extend(extra_stats_rows)
    return rows, recs


def write_session(td, *, stats_name="s.csv", **kw):
    rows, recs = make_session(**kw)
    stats = os.path.join(td, stats_name)
    write_stats(stats, rows)
    events = os.path.join(td, "expc_events.jsonl")
    with open(events, "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in recs))
    return stats, events


def run(stats_paths, out, *extra, events=None, manifest=MANIFEST, protocol="expc_c_v3"):
    cmd = [PY_BIN, TOOL, "--out", out,
           "--events", events, "--manifest-sha256", manifest]
    if protocol:
        cmd += ["--protocol", protocol]
    for p in stats_paths:
        cmd += ["--stats", p]
    return subprocess.run(cmd + list(extra), capture_output=True, text=True)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ────────────────────────────────────────────────────────────────────────── 1
def test_recovers_known_contrasts_and_reports_three_variants():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.load(open(out))

        assert set(rep["variants"]) == {"primary_all_rows", "sens_exclude_truncated",
                                        "sens_complete_blocks_only"}
        v = rep["variants"]["primary_all_rows"]
        assert v["fit"]["available"] is True
        assert v["blocks"]["n_complete_blocks"] == 10

        # 잡음 0 이므로 대조가 참값과 정확히 맞아야 한다
        prim = v["contrasts"]["primary"]
        sec = v["contrasts"]["secondary"]
        want_prim = 0.5 * TRUE_CM["A1"] + 0.5 * TRUE_CM["A2"] - TRUE_CM["A3"]
        want_sec = TRUE_CM["A1"] - TRUE_CM["A2"]
        # 픽스처가 bias 를 미터 6자리로 쓰므로(=1e-4 cm 해상도) 그보다 느슨하게 본다
        assert abs(prim["estimate_cm"] - want_prim) < 1e-3, prim
        assert abs(sec["estimate_cm"] - want_sec) < 1e-3, sec
        # 블록 효과(0.5 cm/블록)가 대조를 오염시키지 않았다
        assert abs(prim["estimate_cm"] - 9.145631) < 1e-3


# ────────────────────────────────────────────────────────────────────────── 2
def test_primary_contrast_is_withheld_below_six_complete_blocks():
    with tempfile.TemporaryDirectory() as td:
        # 5 완전 블록 + 5 중단 블록 (block 6..10 이 각기 다른 지점에서 중단)
        stats, events = write_session(
            td, abort_after={6: 1, 7: 2, 8: 0, 9: 1, 10: 2})
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode == 0, r.stdout + r.stderr
        v = json.load(open(out))["variants"]["primary_all_rows"]

        assert v["blocks"]["n_complete_blocks"] == 5
        prim = v["contrasts"]["primary"]
        assert prim["available"] is False
        assert "완전 블록 5 < 6" in prim["reason"]
        # 부 대조는 문턱의 대상이 아니다
        assert v["contrasts"]["secondary"]["available"] is True


def test_six_complete_blocks_is_enough():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(
            td, abort_after={7: 0, 8: 0, 9: 0, 10: 0})
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode == 0, r.stdout + r.stderr
        v = json.load(open(out))["variants"]["primary_all_rows"]
        assert v["blocks"]["n_complete_blocks"] == 6
        assert v["contrasts"]["primary"]["available"] is True


# ────────────────────────────────────────────────────────────────────────── 3
def _tool_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("analyze_expc", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fn_rows(*, arms=("A1", "A2", "A3"), blocks=range(1, 11)):
    rows = []
    for b in blocks:
        for a in arms:
            rows.append({"arm": a, "block": b,
                         "bias": (TRUE_CM[a] + 0.5 * (b - 1)) / 100.0,
                         "truncated": False, "trial_uid": len(rows) + 1,
                         "kind": "analyzed", "reason": "success"})
    return rows


def test_missing_arm_and_no_dof_are_fail_closed():
    """rank/estimability guard — 유효 이벤트 스트림으로는 못 만드는 퇴화 사례라
    `analyze()` 함수 수준에서 검증한다 (CLI 는 event 결속이 먼저 거른다)."""
    mod = _tool_module()
    # (a) 팔 하나가 통째로 빠졌다
    v = mod.analyze(_fn_rows(arms=("A1", "A2")), "결손 팔")
    assert v["fit"]["available"] is False
    assert "관측이 없는 팔" in v["fit"]["reason"]
    for name in ("primary", "secondary"):
        assert v["contrasts"][name]["available"] is False

    # (b) 자유도가 없다 (블록 1개)
    v = mod.analyze(_fn_rows(blocks=[1]), "자유도 없음")
    assert v["fit"]["available"] is False
    assert "자유도" in v["fit"]["reason"] or "rank" in v["fit"]["reason"]


# ────────────────────────────────────────────────────────────────────────── 4
def test_secondary_never_claims_significance():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td, noise_cm=0.5)
        out = os.path.join(td, "a.json")
        assert run([stats], out, events=events).returncode == 0
        rep = json.load(open(out))
        sec = rep["variants"]["primary_all_rows"]["contrasts"]["secondary"]
        # 판정 금지는 **부 대조에만** 적용된다 — 주 대조는 v3 §6 이 판정을 요구한다
        assert "significant" not in json.dumps(sec, ensure_ascii=False)
        assert sec["underpowered"] is True
        assert "382" in sec["note"]
        assert "ci95_cm" in sec and len(sec["ci95_cm"]) == 2


# ────────────────────────────────────────────────────────────────────────── 5
def test_truncated_sensitivity_uses_a_different_sample():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td, truncated=((1, "A1"), (2, "A1")))
        out = os.path.join(td, "a.json")
        assert run([stats], out, events=events).returncode == 0
        rep = json.load(open(out))
        assert rep["truncated_rows"] == 2
        all_n = rep["variants"]["primary_all_rows"]["fit"]["n"]
        ex_n = rep["variants"]["sens_exclude_truncated"]["fit"]["n"]
        assert all_n == 30 and ex_n == 28, (all_n, ex_n)


# ────────────────────────────────────────────────────────────────────────── 6
def test_other_protocol_rows_are_ignored():
    with tempfile.TemporaryDirectory() as td:
        extra = [{"trial_uid": 900 + i, "condition": c, "block_idx": 1,
                  "reason": "success", "d_lat_bias": "-9.9", "fwd_truncated": 0,
                  "run_id": "other", "segment_id": "x", "cell_id": 0}
                 for i, c in enumerate(("A", "B", "C", "Y0"))]
        stats, events = write_session(td, extra_stats_rows=extra)
        out = os.path.join(td, "a.json")
        assert run([stats], out, events=events).returncode == 0
        rep = json.load(open(out))
        assert rep["rows_total"] == 30, "다른 프로토콜 행이 섞였다"
        prim = rep["variants"]["primary_all_rows"]["contrasts"]["primary"]
        assert abs(prim["estimate_cm"] - 9.145631) < 1e-3


# ────────────────────────────────────────────────────────────────────────── 7
def test_provenance_and_atomic_publish():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td)
        out = os.path.join(td, "sub", "a.json")
        assert run([stats], out, events=events).returncode == 0
        rep = json.load(open(out))
        assert rep["tool_source_sha256"] == sha256_of(TOOL)
        assert rep["events"]["sha256"] == sha256_of(events)
        assert rep["events"]["manifest_sha256"] == MANIFEST
        assert rep["events"]["n_adopted_finals"] == 30
        assert rep["prereg_sha256"] == \
            "7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c"
        assert rep["inputs"][0]["sha256"] == sha256_of(stats)
        assert not [f for f in os.listdir(os.path.dirname(out)) if f.endswith(".tmp")]


def make_rows(n_blocks=10, *, seed=3, noise_cm=0.0, drop=(), truncated=()):
    """CSV 손상 케이스 전용의 **단순 행 생성기** — 이벤트와 짝을 맞추지 않는다.
    (정합 세션은 `make_session`/`write_session` 을 쓸 것.)"""
    import numpy as np
    rng = np.random.default_rng(seed)
    rows, uid = [], 1
    for b in range(1, n_blocks + 1):
        block_effect = 0.5 * (b - 1)
        for arm in ("A1", "A2", "A3"):
            if (b, arm) in drop:
                continue
            bias_cm = TRUE_CM[arm] + block_effect + (
                float(rng.normal(0, noise_cm)) if noise_cm else 0.0)
            rows.append({"trial_uid": uid, "condition": arm, "block_idx": b,
                         "reason": "success", "d_lat_bias": f"{bias_cm / 100.0:.6f}",
                         "fwd_truncated": 1 if (b, arm) in truncated else 0,
                         "run_id": "run-1", "segment_id": "seg-1", "cell_id": uid - 1})
            uid += 1
    return rows


# ────────────────────────────────────────────── 8 (F3) 입력 결속 fail-closed
def test_malformed_sessions_are_refused():
    """Codex F3 반례 — 예전 판은 이런 CSV 를 정상 분석으로 채택했다."""
    import copy

    def expect_fail(rows, needle, label):
        with tempfile.TemporaryDirectory() as td:
            _, events = write_session(td, stats_name="ignore.csv")
            stats = os.path.join(td, "s.csv")
            write_stats(stats, rows)
            out = os.path.join(td, "a.json")
            r = run([stats], out, events=events)
            msg = r.stdout + r.stderr
            assert r.returncode != 0, f"{label}: 통과했다"
            assert needle in msg, f"{label}: 사유가 다르다 — {msg[:200]}"
            assert not os.path.exists(out), f"{label}: 산출물을 썼다"

    # (a) 동결 범위 밖 block
    rows = make_rows(n_blocks=3)
    for r in rows:
        r["block_idx"] += 19                      # 20..22
    expect_fail(rows, "밖 block", "범위 밖 block")

    # (b) 중복 trial_uid
    rows = make_rows(n_blocks=4)
    rows[1]["trial_uid"] = rows[0]["trial_uid"]
    expect_fail(rows, "trial_uid 가 중복", "중복 uid")

    # (c) 같은 (block, arm) 에 분석행 둘
    rows = make_rows(n_blocks=4)
    dup = copy.deepcopy(rows[0]); dup["trial_uid"] = 9999
    expect_fail(rows + [dup], "cell 에 **분석행**이 둘", "중복 cell")

    # (d) fwd_truncated 열이 비었다 (09-01 이전 세션)
    rows = make_rows(n_blocks=4)
    rows[2]["fwd_truncated"] = ""
    expect_fail(rows, "fwd_truncated", "빈 truncated")

    # (e) 동결 스케줄에 없는 cell 조합
    rows = [r for r in make_rows(n_blocks=10)
            if not (r["block_idx"] == 1 and r["condition"] == "A1")]
    rows.append({"trial_uid": 5000, "condition": "A1", "block_idx": 11,
                 "reason": "success", "d_lat_bias": "0.05", "fwd_truncated": 0,
                 "run_id": "run-1", "segment_id": "seg-1", "cell_id": 30})
    expect_fail(rows, "밖 block", "동결 밖 block 11")


def test_missing_truncated_column_is_refused():
    with tempfile.TemporaryDirectory() as td:
        stats = os.path.join(td, "s.csv")
        rows = make_rows(n_blocks=4)
        with open(stats, "w", newline="") as fh:
            cols = [c for c in COLS if c != "fwd_truncated"]
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        _, events = write_session(td, stats_name="ignore.csv")
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "필수 열이 없다" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


# ────────────────────────────────────────────── 9 (F6) 주 대조 판정
def test_primary_has_a_prespecified_decision_and_secondary_does_not():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td, noise_cm=0.5)
        out = os.path.join(td, "a.json")
        assert run([stats], out, events=events).returncode == 0
        c = json.load(open(out))["variants"]["primary_all_rows"]["contrasts"]
        prim, sec = c["primary"], c["secondary"]

        # 주 대조: 양측 p 와 alpha .05 판정이 있어야 한다 (v3 §6)
        assert "p_two_sided" in prim and 0.0 <= prim["p_two_sided"] <= 1.0
        assert prim["alpha"] == 0.05
        assert prim["decision"] in ("reject_null", "fail_to_reject")
        assert isinstance(prim["ci_excludes_zero"], bool)
        # 예상 효과가 9.1 cm 이고 잡음 0.5 cm 이므로 기각돼야 한다
        assert prim["decision"] == "reject_null"

        # 부 대조: 판정 필드가 아예 없어야 한다
        for key in ("p_two_sided", "decision", "alpha", "ci_excludes_zero"):
            assert key not in sec, f"부 대조에 판정 필드 {key} 가 생겼다"
        assert sec["underpowered"] is True


# ────────────────────────────────────── 10 (R3) 숫자형·reason 강제
def test_fractional_ids_and_unknown_reason_are_refused():
    """Codex R3 — `int(fnum('1.5'))` 가 조용히 1 로 잘렸고 reason 은 검사조차 없었다."""
    def expect_fail(mutate, needle, label):
        with tempfile.TemporaryDirectory() as td:
            _, events = write_session(td, stats_name="ignore.csv")
            stats = os.path.join(td, "s.csv")
            rows = make_rows(n_blocks=4)
            mutate(rows)
            write_stats(stats, rows)
            out = os.path.join(td, "a.json")
            r = run([stats], out, events=events)
            msg = r.stdout + r.stderr
            assert r.returncode != 0, f"{label}: 통과했다"
            assert needle in msg, f"{label}: 사유가 다르다 — {msg[:200]}"
            assert not os.path.exists(out)

    expect_fail(lambda rows: rows[0].update(trial_uid="1.5"),
                "trial_uid 이 정수가 아니다", "소수 uid")
    expect_fail(lambda rows: rows[0].update(block_idx="1.5"),
                "block_idx 이 정수가 아니다", "소수 block")
    expect_fail(lambda rows: rows[0].update(reason="totally_invalid_reason"),
                "분류할 수 없는 reason", "미등록 reason")
    expect_fail(lambda rows: rows[0].update(trial_uid="0"),
                "양의 정수", "uid 0")


# ────────────────────────────────────── 11 (R4) 프로토콜이 허용한 재시도
def test_valid_discard_then_same_cell_success_is_accepted():
    """Codex R4 — `discard_current_trial()` 은 스케줄을 소비하지 않는다.

    같은 cell 에 검열 시도 + 성공행이 함께 오는 것은 v3 §7 이 허용한 정상 자료다.
    예전 판은 이것을 "중복 cell" 로 거부했다.
    """
    with tempfile.TemporaryDirectory() as td:
        # 블록 1 의 A1 cell(SEQUENCE pos 2)에 폐기 1회 후 성공 — 이벤트도 함께 만든다
        a1_pos = list(EXPC.SEQUENCE[:3]).index("A1")
        stats, events = write_session(td, censors={a1_pos: ["user_discard"]})
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.load(open(out))

        assert rep["rows_total"] == 31
        assert rep["rows_analyzed"] == 30
        assert rep["rows_censored_attempts"] == 1
        assert rep["retries_per_cell"] == {"1:A1": 1}
        # 검열 시도가 분석을 오염시키지 않는다
        prim = rep["variants"]["primary_all_rows"]["contrasts"]["primary"]
        assert abs(prim["estimate_cm"] - 9.145631) < 1e-3
        assert rep["variants"]["primary_all_rows"]["fit"]["n"] == 30


def test_retry_beyond_contract_with_a_success_row_is_refused():
    """한 cell 에서 계약(2회)만큼 검열됐으면 블록이 중단됐어야 한다."""
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session()
        for i in range(2):
            rows.append({"trial_uid": 6000 + i, "condition": "A1", "block_idx": 1,
                         "reason": "low_frames_forward", "d_lat_bias": "",
                         "fwd_truncated": "", "run_id": "run-1",
                         "segment_id": "seg-1", "cell_id": 2})
        stats = os.path.join(td, "s.csv")
        write_stats(stats, rows)
        events = os.path.join(td, "expc_events.jsonl")
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "검열 시도가 계약" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


# ──────────────────────────────── 12 event 권위 — fail-closed (Codex `173909`)
def test_unended_or_incomplete_journal_is_refused():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td)
        recs = [json.loads(x) for x in open(events).read().splitlines()]
        out = os.path.join(td, "a.json")

        # (a) session_end 가 없다 (크래시/진행 중)
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs[:-1]))
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "종결되지 않았다" in (r.stdout + r.stderr)

        # (b) incomplete 종결
        end = dict(recs[-1], incomplete=True, verdict="fall:roll")
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs[:-1]))
            fh.write(json.dumps(end) + "\n")
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "incomplete 로 종결" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


def test_corrupt_journal_or_wrong_manifest_is_refused():
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td)
        out = os.path.join(td, "a.json")

        r = run([stats], out, events=events, manifest="cd" * 32)
        assert r.returncode != 0 and "재생 실패" in (r.stdout + r.stderr)

        raw = open(events).read()
        with open(events, "w") as fh:
            fh.write(raw[:-1])                   # partial write
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "partial write" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


def test_event_stats_binding_is_bijective():
    # (a) 채택 final 의 분석행이 빠졌다 (측정행 유실)
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session()
        rows = [r for r in rows if r["trial_uid"] != 1]
        stats = os.path.join(td, "s.csv")
        write_stats(stats, rows)
        events = os.path.join(td, "expc_events.jsonl")
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "분석행이 없다" in (r.stdout + r.stderr)

    # (b) event 에 없는 분석행 (중단된 블록의 cell 을 위조)
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session(abort_after={10: 0})
        forged_arm = EXPC.SEQUENCE[28]            # 중단 이후 미실행 cell (행 자체가 없다)
        rows.append({"trial_uid": 7777, "condition": forged_arm, "block_idx": 10,
                     "reason": "success", "d_lat_bias": "0.05", "fwd_truncated": 0,
                     "run_id": "run-1", "segment_id": "seg-1", "cell_id": 28})
        stats = os.path.join(td, "s.csv")
        write_stats(stats, rows)
        events = os.path.join(td, "expc_events.jsonl")
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "event 에 없는 stats 분석행" in (r.stdout + r.stderr)

    # (c) event 가 stats_written 을 주장한 검열의 stats 행이 없다
    with tempfile.TemporaryDirectory() as td:
        a1_pos = list(EXPC.SEQUENCE[:3]).index("A1")
        rows, recs = make_session(censors={a1_pos: ["sensor_stall"]})
        rows = [r for r in rows if r["reason"] != "sensor_stall"]
        stats = os.path.join(td, "s.csv")
        write_stats(stats, rows)
        events = os.path.join(td, "expc_events.jsonl")
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "측정 증거 유실" in (r.stdout + r.stderr)


def _write_pair(td, rows, recs):
    stats = os.path.join(td, "s.csv")
    write_stats(stats, rows)
    events = os.path.join(td, "expc_events.jsonl")
    with open(events, "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in recs))
    return stats, events


def test_adopted_outcome_must_match_event_final():
    """Codex `175720` 주입 1 — event 는 success, stats 는 d_lateral_limit 인데
    분석이 계속됐다. 채택 3종은 exact 일치."""
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session()
        rows[0]["reason"] = "d_lateral_limit"          # uid 1 의 outcome 만 바꾼다
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "다른 결과를 주장" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


def test_censor_reason_must_bind_to_event_final_with_narrow_canonical_map():
    """Codex `175720` 주입 2 — event sensor_stall, stats low_frames_reference."""
    a1_pos = list(EXPC.SEQUENCE[:3]).index("A1")
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session(censors={a1_pos: ["sensor_stall"]})
        for row in rows:
            if row["reason"] == "sensor_stall":
                row["reason"] = "low_frames_reference"
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "결속되지 않는다" in (r.stdout + r.stderr)
        assert not os.path.exists(out)

    # 허용된 canonical 표기: event user_discard ↔ stats user_discard_SS_<활성 state>
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session(censors={a1_pos: ["user_discard"]})
        stats, events = _write_pair(td, rows, recs)     # 생성기는 user_discard_SS_FORWARD
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode == 0, r.stdout + r.stderr

    # 광범위 prefix 는 받지 않는다 — 알려지지 않은 state suffix 는 거부
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session(censors={a1_pos: ["user_discard"]})
        for row in rows:
            if row["reason"].startswith("user_discard_"):
                row["reason"] = "user_discard_SS_BOGUS"
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "결속되지 않는다" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


# ─────────────────────────────── 13 F5 identity 결속 (Codex `20260902_134422`)
def test_resumed_segment_identity_binds_per_trial():
    """재개된 실행 — segment 2 의 trial 행은 segment 2 로 기록돼야 한다."""
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session(resume_at=(15,))
        segs = {r["segment_id"] for r in rows}
        assert segs == {"seg-1", "seg-2"}
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode == 0, r.stdout + r.stderr
        assert json.load(open(out))["events"]["n_adopted_finals"] == 30

        # 같은 세션인데 segment 를 바꿔 적은 행 하나 → 거부
        for row in rows:
            if row["cell_id"] == 20:
                row["segment_id"] = "seg-1"
        stats, events = _write_pair(td, rows, recs)
        r = run([stats], out + ".2", events=events)
        assert r.returncode != 0 and "segment" in (r.stdout + r.stderr)
        assert not os.path.exists(out + ".2")


def test_foreign_run_csv_with_same_uid_and_cell_is_refused():
    """다른 run 의 CSV(같은 uid·cell·outcome)가 섞이면 run_id 로 잡는다."""
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session()
        other, _ = make_session(run_id="run-OTHER")
        rows[3] = other[3]                          # uid·cell·outcome 전부 동일, run 만 다름
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "다른 run_id" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


def test_wrong_cell_id_and_missing_identity_columns_are_refused():
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session()
        rows[5]["cell_id"] = 29                     # uid/block/arm 은 맞고 pos 만 위조
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "cell_id" in (r.stdout + r.stderr)
        assert not os.path.exists(out)

    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session()
        stats = os.path.join(td, "s.csv")
        with open(stats, "w", newline="") as fh:
            cols = [c for c in COLS if c not in ("run_id", "segment_id", "cell_id")]
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        events = os.path.join(td, "expc_events.jsonl")
        with open(events, "w") as fh:
            fh.write("".join(json.dumps(r) + "\n" for r in recs))
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0 and "필수 열이 없다" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


def test_stats_written_false_censor_is_rejected_upstream_by_replay():
    """`stats_written=false` 인 검열 final 은 **재생기 규칙**(회계 전이는 stats 필수)이
    먼저 거부한다 — 그래서 완결 실행에서 "false 인데 행이 있다" 는 모순은 bind 까지
    오지 못한다. bind 의 동일 검사는 방어선일 뿐임을 이 회귀가 문서화한다."""
    a1_pos = list(EXPC.SEQUENCE[:3]).index("A1")
    with tempfile.TemporaryDirectory() as td:
        rows, recs = make_session(censors={a1_pos: ["sensor_stall"]})
        for rec in recs:
            if rec["kind"] == "trial_final" and rec["reason_or_outcome"] == "sensor_stall":
                rec["stats_written"] = False
        stats, events = _write_pair(td, rows, recs)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events)
        assert r.returncode != 0
        assert "stats_written=False 인데 회계 전이" in (r.stdout + r.stderr)
        assert not os.path.exists(out)


def test_protocol_must_be_explicit_without_manifest():
    """모호성 거부 — --manifest 도 --protocol 도 없으면 추정하지 않는다."""
    with tempfile.TemporaryDirectory() as td:
        stats, events = write_session(td)
        out = os.path.join(td, "a.json")
        r = run([stats], out, events=events, protocol=None)
        assert r.returncode != 0 and "프로토콜을 추정하지 않는다" in (r.stdout + r.stderr)
        assert not os.path.exists(out)
