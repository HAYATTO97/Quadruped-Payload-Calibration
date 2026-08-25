#!/usr/bin/env python3
"""sequence-v2 balanced panel: 위치 균형·#8 차단·결정성·transition 슬롯 수."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_protocol import load_registry                      # noqa: E402
from payload_rl.melon_sequence import (PANEL_SIZE, STEPS_PER_SEQUENCE,   # noqa: E402
                                       build_schedule, cyclic_panel,
                                       position_counts, schedule_sha256,
                                       valid_transition_slots, verify_schedule)

GRID = [-0.06, -0.03, 0.0, 0.03, 0.06]
LIMITS = dict(sequence_start_y=0.0, delta_y_limit=0.08, cumulative_y_limit=0.16)


def build(repeats, seed=20260820, grid=None):
    reg = load_registry(os.path.join(ROOT, "experiments", "melon_202608", "melons.json"))
    rows = build_schedule(reg.masses_g, reg.baseline_kg,
                          target_grid=grid or GRID, panel_repeats=repeats,
                          seed=seed, training_ids=reg.training_ids, **LIMITS)
    verify_schedule(rows, panel_repeats=repeats,
                    training_ids=reg.training_ids, **LIMITS)
    return reg, rows


def main():
    # ── 14 sequence panel 구조 ──
    panel = cyclic_panel()
    assert len(panel) == PANEL_SIZE == 14, len(panel)
    assert len(set(panel)) == 14, "14개 순서가 서로 달라야 한다"
    for position in range(7):
        # cyclic 7개 안에서 각 위치에 7개 참외가 모두 한 번씩
        assert len({order[position] for order in panel[:7]}) == 7
        assert len({order[position] for order in panel[7:]}) == 7

    reg, rows = build(1)
    assert len(rows) == 14 * STEPS_PER_SEQUENCE == 112, len(rows)
    assert valid_transition_slots(rows) == 112

    # ── 각 참외가 각 추가 위치에 정확히 2회 ──
    counts = position_counts(rows)
    for melon in reg.training_ids:
        for step_idx in range(1, 8):
            assert counts[(melon, step_idx)] == 2, (melon, step_idx, counts.get((melon, step_idx)))
    assert set(counts.values()) == {2}

    # ── #8 training leakage 차단 ──
    assert all(r.added_melon_id != "8" for r in rows)
    assert all("8" not in r.cumulative_melon_ids for r in rows)
    try:
        build_schedule(reg.masses_g, reg.baseline_kg, target_grid=GRID,
                       panel_repeats=1, training_ids=("1", "2", "8"), **LIMITS)
        raise AssertionError("#8 을 training_ids 에 넣었는데 통과했다")
    except ValueError as exc:
        assert "validation 전용" in str(exc), exc

    # ── step 구조와 done ──
    first = [r for r in rows if r.sequence_id == 1]
    assert [r.step_idx for r in first] == list(range(8))
    assert [r.sequence_done for r in first] == [False] * 7 + [True]
    assert first[0].added_melon_id == "" and first[0].cumulative_melon_ids == ()
    assert abs(first[0].logged_true_mass_kg - reg.baseline_kg) < 1e-9
    assert len(first[7].cumulative_melon_ids) == 7
    assert abs(first[7].logged_true_mass_kg
               - (reg.baseline_kg + 2137.4 / 1000.0)) < 1e-6, first[7].logged_true_mass_kg

    # ── 누적 질량이 단조 증가하고 added_mass_g 와 정합 ──
    for sid in {r.sequence_id for r in rows}:
        steps = sorted([r for r in rows if r.sequence_id == sid], key=lambda r: r.step_idx)
        for prev, cur in zip(steps, steps[1:]):
            delta = cur.logged_true_mass_kg - prev.logged_true_mass_kg
            assert abs(delta - cur.added_mass_g / 1000.0) < 1e-6, (sid, cur.step_idx)
            assert delta > 0

    # ── 결정성: 같은 seed → 같은 해시, 다른 seed → 다른 배치 ──
    digest = schedule_sha256(rows)
    _, again = build(1)
    assert schedule_sha256(again) == digest
    _, other = build(1, seed=20260821)
    assert schedule_sha256(other) != digest, "seed 가 달라도 같은 해시가 나왔다"
    assert len(digest) == 64

    # ── 28 sequence = 정확히 224 slot, 위치별 4회 ──
    reg2, big = build(2)
    assert len(big) == 224, len(big)
    assert valid_transition_slots(big) == 224
    assert len({r.sequence_id for r in big}) == 28
    assert set(position_counts(big).values()) == {4}
    assert {r.panel_repeat for r in big} == {1, 2}

    # ── target grid 가 delta 한계를 넘지 않는지 (verify_schedule 이 이미 검사) ──
    for sid in {r.sequence_id for r in big}:
        steps = sorted([r for r in big if r.sequence_id == sid], key=lambda r: r.step_idx)
        current = LIMITS["sequence_start_y"]
        for step in steps:
            assert abs(step.behavior_target_y - current) <= LIMITS["delta_y_limit"] + 1e-12
            assert abs(step.behavior_target_y) <= LIMITS["cumulative_y_limit"] + 1e-12
            assert step.behavior_target_y in GRID
            current = step.behavior_target_y

    # ── grid 간격이 delta 한계보다 넓으면 fail-closed ──
    try:
        build(1, grid=[-0.5, 0.5])
        raise AssertionError("도달 불가한 grid 인데 통과했다")
    except ValueError as exc:
        assert "cumulative_y_limit" in str(exc) or "도달 가능한" in str(exc), exc

    # ── step 별 grid 도수 균형 (최대 1 차이) ──
    for step_idx in range(8):
        at_step = [r.behavior_target_y for r in big if r.step_idx == step_idx]
        used = [at_step.count(v) for v in GRID]
        assert max(used) - min(used) <= 1, (step_idx, used)

    print("PASS: melon sequence-v2 schedule "
          f"(14→112, 28→224, sha={digest[:12]})")


if __name__ == "__main__":
    main()
