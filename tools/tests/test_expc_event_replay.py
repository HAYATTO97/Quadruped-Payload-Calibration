#!/usr/bin/env python3
"""`EXPC.replay_events()` — 단일 이벤트 권위의 재생·검증 회귀.

설계: Codex `20260901_150813`(방향) + `153658`(run/segment·전역 seq·pre-append 재생)
+ `161252`(trial_open·phase·apply_ok/commanded 결속·조기 complete 금지·hash 강제).
runtime resume 과 분석기가 이 함수 하나를 쓴다.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "payload_rl"))

from payload_rl import exploratory_c as EXPC  # noqa: E402

MANIFEST = "ab" * 32          # 64자리 소문자 hex


class _Stream:
    """정상 흐름을 만들고, 케이스마다 한 군데만 비틀 수 있는 빌더."""

    def __init__(self, run="run-1"):
        self.run = run
        self.ev = 0
        self.seg = None
        self.sseq = 0
        self.recs = []

    def _base(self, kind, **over):
        self.ev += 1
        self.sseq += 1
        rec = {"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": self.run,
               "segment_id": self.seg, "event_seq": self.ev,
               "segment_seq": self.sseq, "ts": 0.0}
        rec.update(over)
        self.recs.append(rec)
        return rec

    def header(self, seg="seg-1", resumes=None, **over):
        prev = self.seg
        self.seg = seg
        self.sseq = 0
        rec = {"prereg_sha256": EXPC.PREREG_SHA256,
               "sequence_sha256": EXPC.SEQUENCE_SHA256,
               "contract_manifest_sha256": MANIFEST,
               "eval_ckpt_sha256": EXPC.CKPT_SHA256,
               "resumes_segment_id": prev if resumes == "auto" else resumes}
        rec.update(over)
        return self._base("session_header", segment_id=seg, **rec)

    def _identity(self, pos, uid):
        return {"sched_pos": pos, "block": pos // 3 + 1, "arm": EXPC.SEQUENCE[pos],
                "condition": EXPC.SEQUENCE[pos], "trial_idx": uid, "trial_uid": uid}

    def open(self, pos, uid, **over):
        rec = self._identity(pos, uid)
        rec.update(over)
        return self._base("trial_open", **rec)

    def pending(self, pos, uid, **over):
        rec = self._identity(pos, uid)
        rec.update({"raw": [0.0, 0.0, 0.0], "expected": [0.01, -0.02, 0.5],
                    "target": [0.01, -0.02, 8.5]})
        rec.update(over)
        return self._base("action_pending", **rec)

    def final(self, pos, uid, reason, transition, next_pos, streak_after,
              adopted=None, commanded="auto", apply_ok=True, phase="post_action",
              **over):
        rec = self._identity(pos, uid)
        rec.update({"reason_or_outcome": reason, "transition": transition,
                    "next_pos": next_pos, "censor_streak_after": streak_after,
                    "adopted": (reason in EXPC.ADOPTED_OUTCOMES
                                if adopted is None else adopted),
                    "commanded": ([0.01, -0.02, 0.5] if commanded == "auto"
                                  else commanded),
                    "apply_ok": apply_ok, "stats_written": True, "phase": phase})
        rec.update(over)
        return self._base("trial_final", **rec)

    def pre_final(self, pos, uid, reason, transition, next_pos, streak_after,
                  phase="trial_start", **over):
        """pending 없는 pre-decide 검열 final."""
        return self.final(pos, uid, reason, transition, next_pos, streak_after,
                          adopted=False, commanded=None, apply_ok=None,
                          phase=phase, **over)

    def cell(self, pos, uid, reason="success"):
        self.open(pos, uid)
        self.pending(pos, uid)
        self.final(pos, uid, reason, "advance_one", pos + 1, 0)

    def end(self, incomplete=False, final_pos=0, verdict="", **over):
        rec = {"incomplete": incomplete, "final_pos": final_pos, "verdict": verdict}
        rec.update(over)
        return self._base("session_end", **rec)

    def replay(self, manifest=MANIFEST, **kw):
        return EXPC.replay_events(self.recs, manifest_sha256=manifest, **kw)


def _happy(n=2):
    s = _Stream()
    s.header()
    for p in range(n):
        s.cell(p, p + 1)
    return s


def test_happy_path_resume_chain_and_full_completion():
    s = _happy(2)
    st, err = s.replay()
    assert err == "" and st["pos"] == 2 and st["last_uid"] == 2
    assert st["event_seq"] == 7 and not st["ended"]

    s.header(seg="seg-2", resumes="auto")
    s.cell(2, 3, "d_lateral_limit")
    st, err = s.replay()
    assert err == "" and st["pos"] == 3 and st["segment_id"] == "seg-2"

    for p in range(3, EXPC.N_CELLS):
        s.cell(p, p + 1)
    s.end(incomplete=False, final_pos=EXPC.N_CELLS)
    st, err = s.replay()
    assert err == "" and st["ended"] and not st["incomplete"]


def test_early_complete_is_rejected():
    """Codex 주입 1 — cell 하나 뒤 complete 주장이 통과했다."""
    s = _happy(1)
    s.end(incomplete=False, final_pos=1)
    st, err = s.replay()
    assert "complete 인데 pos" in err


def test_incomplete_end_requires_verdict():
    s = _happy(1)
    s.end(incomplete=True, final_pos=1, verdict="")
    st, err = s.replay()
    assert "verdict 가 없다" in err

    s = _happy(1)
    s.end(incomplete=True, final_pos=1, verdict="user_abort:SS_STANDSTILL")
    st, err = s.replay()
    assert err == "" and st["incomplete"]


def test_adopted_requires_apply_ok_and_commanded_matching_expected():
    """Codex 주입 2 — apply_ok=False·commanded=None 인 채택이 통과했다."""
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "success", "advance_one", 2, 0, apply_ok=False)
    st, err = s.replay()
    assert "apply_ok=False 는 비채택 apply_action_failed" in err

    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "success", "advance_one", 2, 0, commanded=None)
    st, err = s.replay()
    assert "commanded 가 없다" in err

    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "success", "advance_one", 2, 0, commanded=[0.5, -0.02, 0.5])
    st, err = s.replay()
    assert "expected 와 다른데" in err


def test_pending_less_final_cannot_claim_post_action():
    """Codex 주입 3 — pending 없는 apply_action_failed 가 위상 구분 없이 통과했다."""
    s = _happy(1)
    s.open(1, 2)
    s.final(1, 2, "apply_action_failed", "stay", 1, 1, adopted=False,
            commanded=None, apply_ok=None, phase="post_action")
    st, err = s.replay()
    assert "phase 는" in err

    # trial 시작 set-param 실패는 정당한 pre-decide apply_action_failed 다
    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "apply_action_failed", "stay", 1, 1, phase="trial_start")
    st, err = s.replay()
    assert err == "" and st["pos"] == 1 and st["streak"] == 1


def test_header_hashes_are_pinned_and_hex64():
    """Codex 주입 4 — 8자리 가짜 hash 가 통과했다. pin + hex64 강제."""
    s = _happy(1)
    s.recs[0]["prereg_sha256"] = "p" * 8
    st, err = s.replay()
    assert "hex" in err

    s = _happy(1)
    s.recs[0]["prereg_sha256"] = "0" * 64
    st, err = s.replay()
    assert "prereg_sha256 이 동결값과" in err

    s = _happy(1)
    st, err = s.replay(manifest="1" * 64)     # 호출자 pin 과 다른 파일 hash
    assert "호출자 pin 과 다르다" in err

    st, err = _happy(1).replay(manifest="짧다")
    assert "호출자 오류" in err


def test_open_trial_is_the_durable_start_evidence():
    """trial_open 이 없으면 open 직후 죽은 프로세스가 journal 을 깨끗해 보이게
    만들어 같은 cell 을 조용히 재시도한다 (Codex `161252` 2)."""
    # open 만 있고 final 이 없다 = 크래시 — EOF fail-closed
    s = _happy(1)
    s.open(1, 2)
    st, err = s.replay()
    assert "final 없는 물리 trial" in err and "명시적 처분" in err

    # open + pending 후 크래시 — 적용됐을 수 있는 행동
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    st, err = s.replay()
    assert "적용됐을 수 있는 행동" in err

    # open 없이 pending / final
    s = _happy(1)
    s.pending(1, 2)
    st, err = s.replay()
    assert "trial_open 없이" in err

    # open 중첩 / uid 역행 / open 위 header
    s = _happy(1)
    s.open(1, 2)
    s.open(1, 3)
    st, err = s.replay()
    assert "또 trial_open" in err

    s = _happy(1)
    s.open(1, 1)
    st, err = s.replay()
    assert "단조가 아니다" in err

    s = _happy(1)
    s.open(1, 2)
    s.header(seg="seg-2", resumes="auto")
    st, err = s.replay()
    assert "미해결 trial" in err


def test_censor_stay_then_abort_block_accounting():
    s = _Stream()
    s.header()
    s.open(0, 1)
    s.pre_final(0, 1, "low_frames_reference", "stay", 0, 1, phase="standstill")
    s.open(0, 2)
    s.pending(0, 2)
    s.final(0, 2, "sensor_stall", "abort_block", 3, 2, adopted=False)
    st, err = s.replay()
    assert err == "" and st["pos"] == 3 and st["streak"] == 0


def test_fall_end_incomplete_flow_and_streak_preservation():
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "fall_roll_35deg", "end_incomplete", 1, 0, adopted=False)
    st, err = s.replay()
    assert "session_end 가 없다" in err, "crash window 가 조용히 통과했다"

    s.end(incomplete=True, final_pos=1, verdict="fall:roll")
    st, err = s.replay()
    assert err == "" and st["ended"] and st["incomplete"]

    # end_incomplete 는 현재 streak 를 보존·검증한다 (지우면 회계가 사라진다)
    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "sensor_stall", "stay", 1, 1, phase="standstill")
    s.open(1, 3)
    s.final(1, 3, "user_abort_SS_STANDSTILL", "end_incomplete", 1, 0,
            adopted=False, commanded=None, apply_ok=None, phase="trial_start")
    st, err = s.replay()
    assert "censor_streak_after 0 ≠ 재생 1" in err

    # complete 주장 금지
    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "user_abort_SS_STANDSTILL", "end_incomplete", 1, 0)
    s.end(incomplete=False, final_pos=1)
    st, err = s.replay()
    assert "complete 를 주장" in err


def test_identity_and_order_violations():
    s = _Stream()
    s.seg = "seg-1"
    s.open(0, 1)
    st, err = s.replay()
    assert "session_header 가 아니다" in err

    def _mut(mutate, needle):
        s = _happy(2)
        mutate(s)
        st, err = s.replay()
        assert needle in err, f"기대 오류 {needle!r} 가 없다: {err!r}"

    _mut(lambda s: s.recs[1].update(event_seq=99), "전역 단조")
    _mut(lambda s: s.recs[2].update(segment_seq=99), "segment_seq 단조")
    _mut(lambda s: s.recs[2].update(run_id="run-2"), "run_id 가 갈라졌다")
    _mut(lambda s: s.recs[2].update(segment_id="유령"), "현재 segment")
    _mut(lambda s: s.recs[1].update(arm="A2", condition="A2"), "동결표와 다르다")
    _mut(lambda s: s.recs[1].update(block=9), "block")
    _mut(lambda s: s.recs[4].update(sched_pos=5), "재생 위치")
    _mut(lambda s: s.recs[3].update(stats_written="yes"), "stats_written")
    _mut(lambda s: s.recs[3].update(adopted="yes"), "adopted 가 bool")


def test_pending_binding_violations():
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.pending(1, 2)
    st, err = s.replay()
    assert "또 pending" in err

    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.recs[-1]["trial_uid"] = 9
    st, err = s.replay()
    assert "결속되지 않는다" in err

    # pending 뒤 final 의 apply_ok 누락 / commanded 손상
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "sensor_stall", "stay", 1, 1, adopted=False, apply_ok=None)
    st, err = s.replay()
    assert "boolean apply_ok" in err

    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "sensor_stall", "stay", 1, 1)
    s.recs[-1]["commanded"] = [0.0, 0.0, 0.0]
    st, err = s.replay()
    assert "commanded 가 있다" in err


def test_segment_chain_violations():
    s = _happy(1)
    s.header(seg="seg-1", resumes="auto")
    st, err = s.replay()
    assert "재사용" in err

    s = _happy(1)
    s.header(seg="seg-2", resumes="엉뚱한것")
    st, err = s.replay()
    assert "체인이 끊겼다" in err

    s = _Stream()
    s.header(resumes="이상함")
    st, err = s.replay()
    assert "null 이어야" in err


def test_transition_accounting_violations():
    def _one(fin_kw, needle):
        s = _happy(1)
        s.open(1, 2)
        s.pending(1, 2)
        base = dict(reason="success", transition="advance_one", next_pos=2,
                    streak_after=0)
        base.update(fin_kw)
        s.final(1, 2, base.pop("reason"), base.pop("transition"),
                base.pop("next_pos"), base.pop("streak_after"), **base)
        st, err = s.replay()
        assert needle in err, f"{needle!r} not in {err!r}"

    _one(dict(transition="stay", next_pos=1), "advance_one")
    _one(dict(streak_after=1), "0 이어야")
    _one(dict(reason="sensor_stall", adopted=False, transition="stay",
              next_pos=1, streak_after=2), "censor_streak_after")
    _one(dict(reason="made_up", adopted=False, transition="stay",
              next_pos=1, streak_after=1), "검열 사유가 아니다")
    # lidar outcome 은 adopted 를 주장해도 marker-only 계약이 거부한다
    _one(dict(reason="lidar_stop_success", adopted=True), "채택 outcome 이 아니다")

    # 한도 도달인데 stay / abort 목적지 오류
    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "sensor_stall", "stay", 1, 1)
    s.open(1, 3)
    s.pre_final(1, 3, "sensor_stall", "stay", 1, 2)
    st, err = s.replay()
    assert "abort_block" in err

    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "sensor_stall", "stay", 1, 1)
    s.open(1, 3)
    s.pre_final(1, 3, "sensor_stall", "abort_block", 7, 2)
    st, err = s.replay()
    assert "블록 끝" in err


def test_session_end_violations():
    s = _happy(1)
    s.end(final_pos=9, incomplete=True, verdict="v")
    st, err = s.replay()
    assert "final_pos" in err

    s = _happy(1)
    s.end(final_pos=1, incomplete=True, verdict="v")
    s.open(1, 2)
    st, err = s.replay()
    assert "session_end 뒤에" in err

    s = _happy(1)
    s.end(final_pos=1, incomplete="yes")
    st, err = s.replay()
    assert "bool 이 아니다" in err

    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.end(final_pos=1, incomplete=True, verdict="v")
    st, err = s.replay()
    assert "open trial 인 채" in err


# ── Codex `20260901_162749` 의 4 신규 주입 — 이름 붙은 회귀 ──────────────────

def test_stats_written_false_cannot_transition_accounting():
    """주입 1 — stats 없는 채택이 cell 을 소비했다. stay/abort_block 도 마찬가지다."""
    for reason, transition, next_pos, streak in (
            ("success", "advance_one", 2, 0),
            ("sensor_stall", "stay", 1, 1),):
        s = _happy(1)
        s.open(1, 2)
        s.pending(1, 2)
        s.final(1, 2, reason, transition, next_pos, streak,
                adopted=(reason == "success"), stats_written=False)
        st, err = s.replay()
        assert "stats_written=False 인데 회계 전이" in err, (reason, err)

    # stats 실패의 유일한 출구 — integrity 사유의 end_incomplete + session_end
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "integrity_stats_write_failed", "end_incomplete", 1, 0,
            adopted=False, stats_written=False)
    s.end(incomplete=True, final_pos=1, verdict="integrity:stats")
    st, err = s.replay()
    assert err == "" and st["incomplete"]

    # `other` 로 뭉개고 계속 가는 것은 여전히 금지다 (end_incomplete 사유 아님)
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "other", "end_incomplete", 1, 0, adopted=False,
            stats_written=False)
    st, err = s.replay()
    assert "end_incomplete 사유가 아니다" in err


def test_post_action_censor_must_keep_commanded_provenance():
    """주입 2 — apply_ok=True 검열이 commanded 를 버리고 통과했다."""
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "low_frames_forward", "stay", 1, 1, adopted=False,
            commanded=None, apply_ok=True)
    st, err = s.replay()
    assert "commanded 가 없다" in err and "provenance" in err


def test_apply_failure_must_be_named_apply_action_failed():
    """주입 3 — apply_ok=False 가 다른 검열 사유로 위장해 통과했다."""
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "low_frames_forward", "stay", 1, 1, adopted=False,
            commanded=None, apply_ok=False)
    st, err = s.replay()
    assert "apply_ok=False 는 비채택 apply_action_failed" in err

    # 정당한 형태는 통과한다
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "apply_action_failed", "stay", 1, 1, adopted=False,
            commanded=None, apply_ok=False)
    st, err = s.replay()
    assert err == "" and st["streak"] == 1

    # commanded ≠ expected 는 apply_action_failed 로만 보고할 수 있다
    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "sensor_stall", "stay", 1, 1, adopted=False,
            commanded=[0.9, -0.02, 0.5], apply_ok=True)
    st, err = s.replay()
    assert "apply_action_failed 가 아니다" in err

    s = _happy(1)
    s.open(1, 2)
    s.pending(1, 2)
    s.final(1, 2, "apply_action_failed", "stay", 1, 1, adopted=False,
            commanded=[0.9, -0.02, 0.5], apply_ok=True)
    st, err = s.replay()
    assert err == ""


def test_post_only_marker_reasons_cannot_claim_pre_decide():
    """주입 4 — pending 없는 marker_lost_skip 이 phase=standstill 로 통과했다."""
    for reason in EXPC.POST_ONLY_REASONS:
        s = _happy(1)
        s.open(1, 2)
        s.pre_final(1, 2, reason, "stay", 1, 1, phase="standstill")
        st, err = s.replay()
        assert "post-only 사유" in err, (reason, err)

    # 이중 위상 사유는 과일반화하지 않는다 — pre-decide sensor_stall 은 여전히 정당
    s = _happy(1)
    s.open(1, 2)
    s.pre_final(1, 2, "sensor_stall", "stay", 1, 1, phase="standstill")
    st, err = s.replay()
    assert err == ""


def test_header_ckpt_sha_is_pinned_to_the_frozen_checkpoint():
    """Codex `141059` F1 — header 가 실제 로드한 ckpt sha 를 들고, 동결값과 달라야 거부."""
    s = _happy(1)
    s.recs[0]["eval_ckpt_sha256"] = "0" * 64
    st, err = s.replay()
    assert "eval_ckpt_sha256 이 동결 checkpoint 와" in err

    s = _happy(1)
    del s.recs[0]["eval_ckpt_sha256"]
    st, err = s.replay()
    assert "eval_ckpt_sha256" in err and "hex" in err
