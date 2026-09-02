#!/usr/bin/env python3
"""offset_y sweep 계약: 정책 미호출, 수준 매핑, 블록 크기, 기존 A/B/C 무영향.

노드를 띄우지 않고 FSM 의 순수 메서드만 검사한다 (하드웨어 불필요).
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.stationary_fsm import StationarySession                      # noqa: E402


class FakeLogger:
    def info(self, *a, **k): pass
    def warn(self, *a, **k): pass
    def error(self, *a, **k): pass


class FakeNode:
    # 2026-08-25 배선: 노드가 시행별 검열 원장을 기록한다.
    #   이 fake 는 호출만 모아둔다 (원장 파일은 쓰지 않는다).
    def record_attempt(self, outcome, *, trial_idx=0, condition=None,
                       commanded=None, apply_ok=None, note=""):
        self.attempts = getattr(self, "attempts", [])
        self.attempts.append((outcome, trial_idx, note))

    def ensure_collection_provenance(self):
        return ""

    def action_schedule_provenance(self):
        return {}

    """_p() 만 제공하는 최소 대역."""

    def __init__(self, params):
        self._params = params

    def _p(self, name):
        if name not in self._params:
            raise KeyError(name)
        return self._params[name]

    def get_logger(self):
        return FakeLogger()


def fsm(**overrides):
    params = {
        "ss_eval_schedule": "",
        "ss_expc_protocol": "",
        "ss_eval_sweep_y": [],
        "ss_eval_offsets_a": [0.0, 0.0, 8.0],
        "ss_eval_offsets_b": [0.0, -0.04, 8.0],
        "init_offset_x": 0.0, "init_offset_y": 0.0, "payload_mass": 8.0,
        "ss_melon_model_path": "", "ss_melon_baseline_kg": 9.0,
        "ss_warmup_trials": 0,
    }
    params.update(overrides)
    obj = StationarySession.__new__(StationarySession)
    obj.node = FakeNode(params)
    return obj


LEVELS = [-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]


def main():
    # ── sweep off: 기존 동작이 그대로여야 한다 ──
    f = fsm()
    assert f._sweep_levels() == []
    assert f._sweep_index("A") is None and f._sweep_index("C") is None
    assert f._sweep_index("") is None and f._sweep_index("YY") is None
    assert f._condition_offsets("A") == (0.0, 0.0, 8.0)
    assert f._condition_offsets("B") == (0.0, -0.04, 8.0)
    assert f._condition_uses_policy("C") is True
    assert f._condition_uses_policy("A") is False
    assert f._condition_uses_policy("B") is False
    f2 = fsm(ss_eval_schedule="A,B,C")
    assert f2._schedule_block_size() == 3
    f3 = fsm(ss_eval_schedule="A,P,O,C")
    assert f3._schedule_block_size() == 4, f3._schedule_block_size()

    # ── sweep on ──
    sched = ",".join(f"Y{i}" for i in range(10))
    s = fsm(ss_eval_sweep_y=LEVELS, ss_eval_schedule=sched)
    assert s._sweep_levels() == LEVELS
    for i in range(10):
        assert s._sweep_index(f"Y{i}") == i
    # 수준 매핑: y 만 sweep 값, x·mass 는 조건 A 와 동일
    for i, y in enumerate(LEVELS):
        ox, oy, om = s._condition_offsets(f"Y{i}")
        assert ox == 0.0, f"Y{i} 의 x 가 {ox}"
        assert abs(oy - y) < 1e-12, f"Y{i} → {oy}, 기대 {y}"
        assert om == 8.0, f"Y{i} 의 mass 가 {om}"
    # ★ 핵심: sweep 은 정책을 호출하지 않는다
    for i in range(10):
        assert s._condition_uses_policy(f"Y{i}") is False, \
            f"Y{i} 가 정책 조건으로 판정됐다 — 08-10 설계 결함이 재발한다"
    # 블록 크기 = 수준 수
    assert s._schedule_block_size() == 10, s._schedule_block_size()

    # sweep 라벨과 A/B/C 를 섞으면 sweep 전용 블록 크기를 쓰지 않는다
    mixed = fsm(ss_eval_sweep_y=LEVELS, ss_eval_schedule="Y0,A,Y1")
    assert mixed._schedule_block_size() == 3, mixed._schedule_block_size()

    # ── fail-closed: 목록 없이 Y 라벨을 쓰면 거부 ──
    bare = fsm(ss_eval_schedule="Y0,Y1")
    try:
        bare._condition_offsets("Y0")
        raise AssertionError("sweep 목록 없이 Y0 이 통과했다")
    except ValueError as exc:
        assert "ss_eval_sweep_y" in str(exc), exc
    # 범위 밖 인덱스도 거부
    try:
        s._condition_offsets("Y10")
        raise AssertionError("범위 밖 인덱스가 통과했다")
    except ValueError as exc:
        assert "범위를 벗어난다" in str(exc), exc

    # ── 스케줄 생성기 계약 ──
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from make_sweep_y_schedule import build, verify
    sch = build(LEVELS, 10, 20260820)
    stats = verify(sch, LEVELS, 10)
    assert stats["slots"] == 100 and stats["per_level"] == 10
    # 각 블록에 각 수준이 정확히 1회
    for b in range(10):
        block = sch[b * 10:(b + 1) * 10]
        assert sorted(block) == sorted(f"Y{i}" for i in range(10)), block
    # 결정성
    assert build(LEVELS, 10, 20260820) == sch
    assert build(LEVELS, 10, 20260821) != sch
    # 불균형은 거부
    try:
        verify(sch[:-1], LEVELS, 10)
        raise AssertionError("칸 수 부족이 통과했다")
    except ValueError:
        pass
    # 모든 라벨이 sweep 인덱스로 해석된다
    for label in set(sch):
        assert s._sweep_index(label) is not None, label
        assert 0 <= s._sweep_index(label) < len(LEVELS)

    print("PASS: offset_y sweep 계약 (정책 미호출·수준 매핑·블록·기존 A/B/C 무영향)")


if __name__ == "__main__":
    main()
