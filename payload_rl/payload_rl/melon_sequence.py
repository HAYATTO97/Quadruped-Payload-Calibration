#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""participant melon sequence-v2 schedule — balanced 14-sequence panel.

배포와 같은 흐름을 그대로 재현한다: 빈 바구니(L0)에서 시작해 training 참외 #1~#7 을
하나씩 얹는 8 step 이 **하나의 episode** 다. step 0~6 은 done=False, step 7 만 True 다.

왜 balanced panel 인가 — 고정 `1→2→…→7` 순서를 여러 번 반복하면 transition 은 늘지만
서로 다른 누적 무게는 L0~L7 의 8개뿐이라 "보지 못한 참외 무게" 일반화 근거가 안 된다
(worklog 2026-08-20 13:48). 7개 cyclic order 와 그 역순 7개를 짝지으면 **각 참외가 각
추가 위치에 정확히 2회** 등장해 누적 무게 조합이 훨씬 다양해진다.

참외 #8 은 validation 전용이라 어떤 training schedule 에도 들어가지 않는다.

behavior_target_y 는 **이 모듈이 정하지 않는다.** 안전 관련 값이라 config/승인 artifact 로
받고, 없으면 fail-closed 로 거부한다. 대신 받은 grid 를 (step_idx × level) 로 균형 배치하고
step 간 이동이 delta_y 한계 안인지 **생성 시점에 정적으로 검증**한다 — 모든 step 이 성공하면
step k 의 current_y 는 step k-1 의 target_y 이므로 오프라인에서 확인할 수 있다.
"""

from dataclasses import dataclass, asdict
import hashlib
import json
import random
from typing import Dict, List, Mapping, Sequence, Tuple

TRAINING_IDS: Tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7")
VALIDATION_ONLY_ID = "8"
STEPS_PER_SEQUENCE = 8          # L0 + 참외 7개 누적
PANEL_SIZE = 14                 # cyclic 7 + reverse 7
SCHEMA = "payload_rl.melon_sequence_schedule.v2"


@dataclass(frozen=True)
class SequenceStep:
    sequence_id: int
    panel_repeat: int
    step_idx: int
    added_melon_id: str            # step 0 은 "" (빈 바구니)
    cumulative_melon_ids: Tuple[str, ...]
    added_mass_g: float
    logged_true_mass_kg: float
    behavior_target_y: float
    sequence_done: bool

    def as_row(self) -> Dict[str, object]:
        row = asdict(self)
        row["cumulative_melon_ids"] = "+".join(self.cumulative_melon_ids) or "empty"
        row["added_melon_id"] = self.added_melon_id or "none"
        return row


def cyclic_panel(training_ids: Sequence[str] = TRAINING_IDS) -> List[Tuple[str, ...]]:
    """7개 cyclic order + 각각의 역순 = 14개 추가 순서.

    cyclic order 7개만으로도 "각 참외가 각 위치에 정확히 1회" 인 라틴방진이고,
    역순 7개도 같은 성질을 가지므로 합치면 정확히 2회가 된다.
    """
    ids = tuple(training_ids)
    n = len(ids)
    if VALIDATION_ONLY_ID in ids:
        raise ValueError(f"참외 #{VALIDATION_ONLY_ID} 는 validation 전용이라 "
                         "training schedule 에 들어갈 수 없다")
    if len(set(ids)) != n:
        raise ValueError("training 참외 ID 가 중복이다")
    forward = [tuple(ids[(start + j) % n] for j in range(n)) for start in range(n)]
    return forward + [tuple(reversed(order)) for order in forward]


def _reachable(grid: Sequence[float], current: float, delta_limit: float) -> List[int]:
    return [j for j, value in enumerate(grid)
            if abs(value - current) <= delta_limit + 1e-12]


def _capacities(n: int, n_levels: int, rotate: int) -> List[int]:
    """N 개를 level 수로 최대한 고르게 나눈다. 나머지 배분은 step 마다 회전시킨다."""
    base, extra = divmod(n, n_levels)
    caps = [base] * n_levels
    for k in range(extra):
        caps[(rotate + k) % n_levels] += 1
    return caps


def _match_column(allowed: List[List[int]], caps: List[int],
                  order: List[int]) -> List[int] | None:
    """sequence → level 완전 배정을 찾는다 (용량 있는 이분 매칭, Kuhn).

    column 단위로 풀어야 per-step 도수를 **정확히** 맞출 수 있다. sequence 단위 greedy 는
    도달 가능성 제약 때문에 뒤쪽에서 막혀 도수가 어긋난다.
    """
    slots: List[int] = []
    for level, cap in enumerate(caps):
        slots.extend([level] * cap)
    slot_owner: List[int] = [-1] * len(slots)

    def try_assign(seq: int, seen: List[bool]) -> bool:
        for slot, level in enumerate(slots):
            if seen[slot] or level not in allowed[seq]:
                continue
            seen[slot] = True
            if slot_owner[slot] == -1 or try_assign(slot_owner[slot], seen):
                slot_owner[slot] = seq
                return True
        return False

    for seq in order:
        if not try_assign(seq, [False] * len(slots)):
            return None
    result = [-1] * len(allowed)
    for slot, seq in enumerate(slot_owner):
        if seq != -1:
            result[seq] = slots[slot]
    if any(v == -1 for v in result):
        return None
    return result


def _assign_targets(n_sequences: int, grid: Sequence[float], *,
                    sequence_start_y: float, delta_y_limit: float,
                    cumulative_y_limit: float, seed: int) -> List[List[float]]:
    """(step_idx x grid level) 도수를 정확히 균형시키고 step 간 이동 가능성을 보장한다.

    step 마다 "이 step 에서 각 level 을 몇 번 쓸지"를 먼저 정하고(capacities), 각 sequence 의
    직전 level 에서 도달 가능한 level 로만 배정한다. 배정이 불가능하면 fail-closed 다 —
    grid 간격을 좁히거나 delta_y_limit 을 올려야 한다는 뜻이다.
    """
    if not grid:
        raise ValueError("behavior_target_y grid 가 비어 있다")
    if any(abs(v) > cumulative_y_limit + 1e-12 for v in grid):
        raise ValueError(f"grid 값이 cumulative_y_limit({cumulative_y_limit}) 밖이다: "
                         f"{[v for v in grid if abs(v) > cumulative_y_limit]}")
    rng = random.Random(seed)
    current = [float(sequence_start_y)] * n_sequences
    plans: List[List[float]] = [[] for _ in range(n_sequences)]
    for step_idx in range(STEPS_PER_SEQUENCE):
        allowed = [_reachable(grid, current[i], delta_y_limit)
                   for i in range(n_sequences)]
        for i, options in enumerate(allowed):
            if not options:
                raise ValueError(
                    f"step {step_idx}, sequence {i}: current_y={current[i]:+.4f} 에서 "
                    f"delta_y_limit={delta_y_limit} 로 도달 가능한 grid level 이 없다. "
                    "grid 간격을 좁히거나 delta_y_limit 을 올려야 한다 (fail-closed)")
            rng.shuffle(options)
        order = list(range(n_sequences))
        rng.shuffle(order)
        assignment = None
        for rotate in range(len(grid)):
            assignment = _match_column(
                allowed, _capacities(n_sequences, len(grid), step_idx + rotate), order)
            if assignment is not None:
                break
        if assignment is None:
            raise ValueError(
                f"step {step_idx}: 도달 가능성 제약 아래에서 균형 배정을 찾지 못했다 "
                "(fail-closed). grid 간격을 좁히거나 delta_y_limit 을 올려야 한다")
        for i, level in enumerate(assignment):
            current[i] = grid[level]
            plans[i].append(current[i])
    return plans


def build_schedule(masses_g: Mapping[str, float], baseline_kg: float, *,
                   target_grid: Sequence[float], sequence_start_y: float,
                   delta_y_limit: float, cumulative_y_limit: float,
                   panel_repeats: int = 1, seed: int = 20260820,
                   training_ids: Sequence[str] = TRAINING_IDS) -> List[SequenceStep]:
    """balanced panel 을 panel_repeats 회 반복한 sequence-v2 schedule."""
    if panel_repeats < 1:
        raise ValueError("panel_repeats 는 1 이상이어야 한다")
    orders = cyclic_panel(training_ids)
    missing = [i for i in training_ids if str(i) not in masses_g]
    if missing:
        raise ValueError(f"질량이 없는 참외 ID: {missing}")
    n_sequences = len(orders) * panel_repeats
    plans = _assign_targets(n_sequences, target_grid,
                            sequence_start_y=sequence_start_y,
                            delta_y_limit=delta_y_limit,
                            cumulative_y_limit=cumulative_y_limit, seed=seed)
    rows: List[SequenceStep] = []
    sequence_id = 0
    for repeat in range(1, panel_repeats + 1):
        for order in orders:
            plan = plans[sequence_id]
            sequence_id += 1
            for step_idx in range(STEPS_PER_SEQUENCE):
                cumulative = tuple(order[:step_idx])
                added_id = order[step_idx - 1] if step_idx else ""
                added_g = float(masses_g[added_id]) if added_id else 0.0
                total_g = sum(float(masses_g[i]) for i in cumulative)
                rows.append(SequenceStep(
                    sequence_id=sequence_id, panel_repeat=repeat,
                    step_idx=step_idx, added_melon_id=added_id,
                    cumulative_melon_ids=cumulative, added_mass_g=added_g,
                    logged_true_mass_kg=round(baseline_kg + total_g / 1000.0, 6),
                    behavior_target_y=plan[step_idx],
                    sequence_done=(step_idx == STEPS_PER_SEQUENCE - 1)))
    return rows


def position_counts(rows: Sequence[SequenceStep]) -> Dict[Tuple[str, int], int]:
    """(참외 ID, 추가 위치) 별 등장 횟수. 위치는 step_idx 1~7 이다."""
    counts: Dict[Tuple[str, int], int] = {}
    for row in rows:
        if row.added_melon_id:
            key = (row.added_melon_id, row.step_idx)
            counts[key] = counts.get(key, 0) + 1
    return counts


def valid_transition_slots(rows: Sequence[SequenceStep]) -> int:
    """schedule 이 정의하는 valid transition 수. abort/실패는 여기 포함되지 않는다."""
    return len(rows)


def schedule_sha256(rows: Sequence[SequenceStep]) -> str:
    """행 내용만으로 정해지는 해시. manifest·buffer·resume 이 같은 값을 참조한다."""
    payload = json.dumps([r.as_row() for r in rows], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_schedule(rows: Sequence[SequenceStep], *, panel_repeats: int,
                    sequence_start_y: float, delta_y_limit: float,
                    cumulative_y_limit: float,
                    training_ids: Sequence[str] = TRAINING_IDS) -> None:
    """생성물이 설계 계약을 지키는지 확인한다. 위반은 예외 — fail-closed 다."""
    expected_sequences = PANEL_SIZE * panel_repeats
    expected_rows = expected_sequences * STEPS_PER_SEQUENCE
    if len(rows) != expected_rows:
        raise ValueError(f"행 수가 {len(rows)} — {expected_rows} 이어야 한다")
    if any(VALIDATION_ONLY_ID == r.added_melon_id for r in rows):
        raise ValueError(f"참외 #{VALIDATION_ONLY_ID} 가 training schedule 에 들어갔다")
    if any(VALIDATION_ONLY_ID in r.cumulative_melon_ids for r in rows):
        raise ValueError(f"참외 #{VALIDATION_ONLY_ID} 가 누적 적재에 들어갔다")
    counts = position_counts(rows)
    for melon in training_ids:
        for step_idx in range(1, STEPS_PER_SEQUENCE):
            got = counts.get((str(melon), step_idx), 0)
            if got != 2 * panel_repeats:
                raise ValueError(f"참외 {melon} 이 위치 {step_idx} 에 {got}회 "
                                 f"— {2 * panel_repeats}회 이어야 한다")
    by_sequence: Dict[int, List[SequenceStep]] = {}
    for row in rows:
        by_sequence.setdefault(row.sequence_id, []).append(row)
    for sid, steps in by_sequence.items():
        steps = sorted(steps, key=lambda r: r.step_idx)
        if [s.step_idx for s in steps] != list(range(STEPS_PER_SEQUENCE)):
            raise ValueError(f"sequence {sid} 의 step_idx 가 0..7 이 아니다")
        if [s.sequence_done for s in steps] != [False] * 7 + [True]:
            raise ValueError(f"sequence {sid} 의 done 이 step 0~6 False / 7 True 가 아니다")
        if len({s.added_melon_id for s in steps if s.added_melon_id}) != len(training_ids):
            raise ValueError(f"sequence {sid} 가 training 참외 전부를 쓰지 않는다")
        current = sequence_start_y
        for step in steps:
            move = abs(step.behavior_target_y - current)
            if move > delta_y_limit + 1e-12:
                raise ValueError(
                    f"sequence {sid} step {step.step_idx}: 이동 {move:.4f} 가 "
                    f"delta_y_limit {delta_y_limit} 초과")
            if abs(step.behavior_target_y) > cumulative_y_limit + 1e-12:
                raise ValueError(
                    f"sequence {sid} step {step.step_idx}: target_y "
                    f"{step.behavior_target_y:+.4f} 가 cumulative_y_limit 초과")
            current = step.behavior_target_y
