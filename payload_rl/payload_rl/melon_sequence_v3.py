#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v3 schedule — DEV 8×9(Williams N=8) / MIXED 4 order 직접 생성 2×2 / UNSEEN N=8 Williams 부분행 4.

계약 §3·§7 + amendment `melon_sequence_v3_amendment_20260908.md` §3~§6 (사용자 확정 2026-09-08: DEV 8 / TEST1 4 / TEST2 4,
MIXED = DEV+TEST1 12개 13 step, UNSEEN = TEST1+TEST2 8개 9 step, 평가 88 pair-stage). 구 역할 D10/TU/TX 는 폐기(manifest alias 만).
MIXED 순서는 Williams 부분행이 아니라 군내 seed 순열 → 군 연결로 직접 생성한다. 팔(B/G/C) 실행 순서는 위치 균형으로 배정한다.
어느 평가 schedule 도 "균형 설계" 가 아니며 pair-stage 는 독립 표본이 아니다(manifest 에 명시). 짝수 N 의 Williams square 한 장은 (i) 각 개체가 각 위치에 1회(라틴), (ii) 모든 ordered
first-order carryover pair (i→j) 가 정확히 1회 등장한다. 홀수 N 은 한 장으로 불가능하므로 기본은 거부하고,
명시적으로 `allow_odd_double_square=True` 를 주면 square + 역순 square(각 pair 2회) 를 쓴다.

behavior_target_y 는 **이 모듈이 정하지 않는다**. 승인된 grid 와 절대 범위를 config 로 받고, 없으면 거부한다.
target 은 (step × level) 도수를 균형시키되 step 간 이동이 `delta_y_limit` 안이고 절대 범위 안인지 생성 시점에
정적으로 검증한다(v2 `_assign_targets` 와 같은 원리, step 수·비대칭 절대 범위를 파라미터화).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import csv
import hashlib
import json
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from payload_rl.melon_registry_v3 import (RegistryError, RegistryV3, SplitV3,
                                          canonical_sha256)

SCHEMA = "payload_rl.melon_sequence_schedule.v3"
DEV_COUNT, TEST1_COUNT, TEST2_COUNT = 8, 4, 4
DEV_STEPS = DEV_COUNT + 1               # L0 + 8 = 9
MIXED_STEPS = DEV_COUNT + TEST1_COUNT + 1   # L0 + 12 = 13
UNSEEN_STEPS = TEST1_COUNT + TEST2_COUNT + 1  # L0 + 8 = 9
MIXED_ORDERS = 4                        # {dev_first, test_first} × {BC, CB}
UNSEEN_ORDERS = 4                       # Williams N=8 정방에서 seed 로 4행
ROLE_DEV, ROLE_MIXED, ROLE_UNSEEN = "DEV", "MIXED", "UNSEEN"
ROLES = (ROLE_DEV, ROLE_MIXED, ROLE_UNSEEN)
LEGACY_ROLE_ALIAS = {ROLE_DEV: "D10", ROLE_MIXED: "TX", ROLE_UNSEEN: "TU"}   # 구 문서 대응용 — 코드 분기에 쓰지 않는다
GROUP_ORDERS = ("dev_first", "test_first")
ARMS_DEFAULT = ("B", "G", "C")          # 사용자 결정 2026-09-08 (a): 고정 A3 / GP 탐욕 / SAC+BC. 순서 문자열 예 "BGC"
PAIR_ORDERS = ("BC", "CB")              # 2팔 호환 표기(arms=("B","C") 일 때)
LABEL_EXTRAP, LABEL_COUNT = "mass_extrapolation", "count_composition_generalization"
NOT_INDEPENDENT_NOTE = ("pair-stage 는 같은 개체·순서 안에 중첩된 반복이며 독립 표본이 아니다; "
                        "4 order 는 균형 설계(Williams 전체) 가 아니다 — 순서별 paired 결과와 제한을 함께 보고한다")


class ScheduleError(ValueError):
    """schedule 계약 위반. 파일을 쓰지 않는다."""


# ── Williams ───────────────────────────────────────────────────────────────────
def williams_square(n: int, *, allow_odd_double_square: bool = False) -> List[Tuple[int, ...]]:
    if n < 2:
        raise ScheduleError("N 은 2 이상이어야 한다")
    if n % 2 == 1 and not allow_odd_double_square:
        raise ScheduleError(f"N={n} 은 홀수 — 단일 Williams square 로 1차 carryover 균형이 불가능하다. "
                            "allow_odd_double_square=True 로 double-square(각 pair 2회) 를 명시해야 한다")
    row = [0]
    lo, hi = 1, n - 1
    while len(row) < n:
        row.append(lo)
        lo += 1
        if len(row) < n:
            row.append(hi)
            hi -= 1
    square = [tuple((x + s) % n for x in row) for s in range(n)]
    if n % 2 == 1:
        square = square + [tuple(reversed(r)) for r in square]
    verify_williams(square, n)
    return square


def verify_williams(square: Sequence[Sequence[int]], n: int) -> Dict[str, object]:
    """라틴(위치 균형) + ordered adjacent pair 계수. 짝수: 각 1회 / 홀수 double: 각 2회."""
    rows = [tuple(r) for r in square]
    expected_rows = n if n % 2 == 0 else 2 * n
    if len(rows) != expected_rows or any(len(r) != n for r in rows):
        raise ScheduleError(f"square 크기가 {len(rows)}×? — {expected_rows}×{n} 이어야 한다")
    pos: Dict[Tuple[int, int], int] = {}
    pairs: Dict[Tuple[int, int], int] = {}
    for r in rows:
        if sorted(r) != list(range(n)):
            raise ScheduleError(f"row {r} 가 0..{n-1} 의 순열이 아니다")
        for p, t in enumerate(r):
            pos[(t, p)] = pos.get((t, p), 0) + 1
        for k in range(n - 1):
            pairs[(r[k], r[k + 1])] = pairs.get((r[k], r[k + 1]), 0) + 1
    per_pos = expected_rows // n
    if any(pos.get((t, p), 0) != per_pos for t in range(n) for p in range(n)):
        raise ScheduleError("위치 균형 실패 — 어떤 개체가 어떤 위치에 기대 횟수만큼 나오지 않는다")
    expected_pair = 1 if n % 2 == 0 else 2
    all_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    bad = [p for p in all_pairs if pairs.get(p, 0) != expected_pair]
    if bad:
        raise ScheduleError(f"1차 carryover 균형 실패 — {len(bad)}개 ordered pair 의 계수가 {expected_pair} 가 아니다")
    return {"n": n, "rows": len(rows), "per_position": per_pos, "per_ordered_pair": expected_pair}


def orders_from_square(square: Sequence[Sequence[int]], ids: Sequence[str],
                       order_seed: int) -> List[Tuple[str, ...]]:
    """square 행 → ID 순서. 개체→기호 배정과 행 실행 순서를 seed 로 무작위화한다(균형 성질은 불변)."""
    ids = list(ids)
    rng = random.Random(int(order_seed))
    symbols = list(range(len(ids)))
    rng.shuffle(symbols)                        # 기호 k ↦ ids[symbols[k]]
    rows = [tuple(ids[symbols[t]] for t in r) for r in square]
    rng.shuffle(rows)
    return rows


# ── 행동 범위 ───────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ResidualBoundsV3:
    """비대칭 절대 범위 + step residual 한계. clip 하지 않는다 — 위반은 거부·기록."""
    delta_y_limit: float
    absolute_y_min: float
    absolute_y_max: float

    def __post_init__(self):
        if not self.absolute_y_min < self.absolute_y_max:
            raise ScheduleError("absolute_y_min < absolute_y_max 여야 한다")
        if not self.delta_y_limit > 0:
            raise ScheduleError("delta_y_limit 은 양수여야 한다")
        if self.delta_y_limit > self.absolute_y_max - self.absolute_y_min:
            raise ScheduleError("delta_y_limit 이 절대 범위 폭보다 크다 — 한 step 으로 범위를 넘을 수 있다")

    def check(self, current_y: float, delta_y: float) -> Tuple[bool, str, float]:
        post = float(current_y) + float(delta_y)
        if delta_y != delta_y:
            return False, "delta_y is NaN", post
        if abs(delta_y) > self.delta_y_limit + 1e-12:
            return False, f"|delta_y| {abs(delta_y):.4f} > delta_y_limit {self.delta_y_limit}", post
        if post < self.absolute_y_min - 1e-12 or post > self.absolute_y_max + 1e-12:
            return False, (f"post_y {post:+.4f} outside [{self.absolute_y_min:+.4f}, "
                           f"{self.absolute_y_max:+.4f}]"), post
        return True, "ok", post

    def contains(self, y: float) -> bool:
        return self.absolute_y_min - 1e-12 <= y <= self.absolute_y_max + 1e-12

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# ── target 균형 배정 (v2 원리, step 수 파라미터화) ────────────────────────────────
def _reachable(grid, current, bounds: ResidualBoundsV3):
    return [j for j, v in enumerate(grid) if bounds.check(current, v - current)[0]]


def _capacities(n, n_levels, rotate):
    base, extra = divmod(n, n_levels)
    caps = [base] * n_levels
    for k in range(extra):
        caps[(rotate + k) % n_levels] += 1
    return caps


def _match_column(allowed, caps, order):
    slots = []
    for level, cap in enumerate(caps):
        slots.extend([level] * cap)
    owner = [-1] * len(slots)

    def try_assign(seq, seen):
        for slot, level in enumerate(slots):
            if seen[slot] or level not in allowed[seq]:
                continue
            seen[slot] = True
            if owner[slot] == -1 or try_assign(owner[slot], seen):
                owner[slot] = seq
                return True
        return False
    for seq in order:
        if not try_assign(seq, [False] * len(slots)):
            return None
    result = [-1] * len(allowed)
    for slot, seq in enumerate(owner):
        if seq != -1:
            result[seq] = slots[slot]
    return None if any(v == -1 for v in result) else result


def assign_targets(n_sequences: int, n_steps: int, grid: Sequence[float], *,
                   start_y: float, bounds: ResidualBoundsV3, seed: int) -> List[List[float]]:
    """(step × level) 도수 균형 + step 간 도달 가능성. 불가능하면 fail-closed."""
    if not grid:
        raise ScheduleError("behavior_target_y_grid 가 비어 있다 (fail-closed)")
    grid = tuple(sorted(float(v) for v in grid))
    if len(set(grid)) != len(grid):
        raise ScheduleError("grid 에 중복 값이 있다")
    out = [g for g in grid if not bounds.contains(g)]
    if out:
        raise ScheduleError(f"grid 값이 절대 범위 밖이다: {out}")
    if not bounds.contains(start_y):
        raise ScheduleError(f"start_y(anchor) {start_y:+.4f} 가 절대 범위 밖이다")
    rng = random.Random(int(seed))
    current = [float(start_y)] * n_sequences
    plans: List[List[float]] = [[] for _ in range(n_sequences)]
    for step in range(n_steps):
        allowed = [_reachable(grid, current[i], bounds) for i in range(n_sequences)]
        for i, opts in enumerate(allowed):
            if not opts:
                raise ScheduleError(f"step {step}, sequence {i}: current_y={current[i]:+.4f} 에서 도달 가능한 "
                                    "grid level 이 없다 — grid 간격을 좁히거나 delta_y_limit 을 올려야 한다")
            rng.shuffle(opts)
        order = list(range(n_sequences))
        rng.shuffle(order)
        assignment = None
        # 1차: 전체 level 에 대한 정확 균형. 2차: 이 step 에서 **도달 가능한 level 집합**에 대한 균형
        # (anchor 근처의 초기 step 은 delta_y_limit 때문에 전체 grid 에 닿을 수 없다 — 그때 전체 균형을
        # 강요하면 어떤 grid 도 통과하지 못한다). 도달 불가 level 은 그 step 에 배정하지 않는다.
        reachable_union = sorted({lv for opts in allowed for lv in opts})
        for levels in (list(range(len(grid))), reachable_union):
            caps_template = levels
            for rotate in range(len(caps_template)):
                caps_sub = _capacities(n_sequences, len(caps_template), step + rotate)
                caps = [0] * len(grid)
                for lv, c in zip(caps_template, caps_sub):
                    caps[lv] = c
                assignment = _match_column(allowed, caps, order)
                if assignment is not None:
                    break
            if assignment is not None:
                break
        if assignment is None:
            raise ScheduleError(f"step {step}: 도달 가능 level 안에서도 균형 배정 불가 (fail-closed)")
        for i, level in enumerate(assignment):
            current[i] = grid[level]
            plans[i].append(current[i])
    return plans


def target_balance_report(rows: Sequence["SequenceStepV3"]) -> Dict[str, object]:
    """(step × level) 실제 도수와 step 별 균형 여부 — manifest 에 그대로 기록한다."""
    from collections import Counter
    hist: Dict[int, Dict[str, int]] = {}
    for r in rows:
        if r.behavior_target_y is None:
            continue
        hist.setdefault(r.step_idx, Counter())[f"{r.behavior_target_y:+.4f}"] += 1
    per_step = []
    for step in sorted(hist):
        counts = hist[step]
        per_step.append({"step_idx": step, "levels_used": len(counts),
                         "max_minus_min": max(counts.values()) - min(counts.values()),
                         "counts": dict(sorted(counts.items()))})
    return {"per_step": per_step,
            "all_steps_within_one": all(p["max_minus_min"] <= 1 for p in per_step),
            "note": "초기 step 은 anchor 에서 delta_y_limit 안의 level 만 쓸 수 있어 전체 grid 균형이 아닐 수 있다"}


# ── schedule 행 ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SequenceStepV3:
    role: str                       # DEV | MIXED | UNSEEN
    panel_id: int
    sequence_id: int
    order_idx: int
    step_idx: int
    added_melon_id: str             # step 0 은 ""
    cumulative_melon_ids: Tuple[str, ...]
    added_mass_g: float
    cumulative_added_mass_g: float
    logged_total_mass_kg: float     # base_true_mass + cumulative added (base 미계량이면 cumulative added 만; manifest logged_total_mass_semantics)
    behavior_target_y: Optional[float]   # DEV 만; 평가 schedule 은 None
    sequence_done: bool
    pair_order: str = ""            # MIXED/UNSEEN: "BC" | "CB"
    mass_label: str = ""            # 평가 schedule: step 단위 — 누적 실질량 > DEV 총질량 이면 mass_extrapolation
    group_order: str = ""           # MIXED 만: dev_first | test_first

    def as_row(self) -> Dict[str, object]:
        row = asdict(self)
        row["cumulative_melon_ids"] = "+".join(self.cumulative_melon_ids) or "empty"
        row["added_melon_id"] = self.added_melon_id or "none"
        return row


@dataclass(frozen=True)
class ScheduleConfig:
    anchor_y: float
    behavior_grid: Tuple[float, ...]
    bounds: ResidualBoundsV3
    base_true_mass_kg: Optional[float]        # None = 미계량(사용자 결정 2026-09-09) → logged_total_mass_kg 는 추가 질량만
    max_melon_count: int
    max_added_mass_kg: Optional[float]        # None = 상한 미검사
    max_total_logged_mass_kg: Optional[float]
    arms: Tuple[str, ...] = ARMS_DEFAULT      # 평가 팔 집합(순서 문자열의 글자). B 필수
    mass_caps_enforced: bool = True           # config physical.mass_caps_enforced 그대로 — false 면 cap 값이 있어도 검사하지 않는다(Codex 17:55 R1)


def mass_label(cumulative_added_g: float, dev_total_g: float) -> str:
    """step 단위 라벨(amendment §5): 그 step 의 누적 실적재 질량(채택값 합) 이 DEV 8개 총질량을 넘으면 외삽."""
    return LABEL_EXTRAP if float(cumulative_added_g) > float(dev_total_g) + 1e-9 else LABEL_COUNT


def _rows_for_order(role, panel_id, sequence_id, order_idx, order_ids, reg, cfg, targets,
                    pair_order="", dev_total_g=None, group_order=""):
    rows = []
    n_steps = len(order_ids) + 1
    if n_steps - 1 > cfg.max_melon_count:
        raise ScheduleError(f"{role}: 참외 {n_steps - 1}개 > max_melon_count {cfg.max_melon_count}")
    for step in range(n_steps):
        cumulative = tuple(order_ids[:step])
        added_id = order_ids[step - 1] if step else ""
        added_g = reg.melons[added_id].mass_g if added_id else 0.0
        cum_g = reg.mass_g(cumulative)
        total_kg = round((cfg.base_true_mass_kg or 0.0) + cum_g / 1000.0, 6)      # base 미계량이면 추가 질량만(manifest 에 명시)
        if cfg.mass_caps_enforced and cfg.max_added_mass_kg is not None and cum_g / 1000.0 > cfg.max_added_mass_kg + 1e-9:
            raise ScheduleError(f"{role} step {step}: 추가 질량 {cum_g/1000:.3f} kg > max_added_mass_kg")
        if cfg.mass_caps_enforced and cfg.max_total_logged_mass_kg is not None and total_kg > cfg.max_total_logged_mass_kg + 1e-9:
            raise ScheduleError(f"{role} step {step}: 총질량 {total_kg:.3f} kg > max_total_logged_mass_kg")
        rows.append(SequenceStepV3(
            role=role, panel_id=panel_id, sequence_id=sequence_id, order_idx=order_idx, step_idx=step,
            added_melon_id=added_id, cumulative_melon_ids=cumulative, added_mass_g=float(added_g),
            cumulative_added_mass_g=float(cum_g), logged_total_mass_kg=total_kg,
            behavior_target_y=(float(targets[step]) if targets is not None else None),
            sequence_done=(step == n_steps - 1), pair_order=pair_order,
            mass_label=(mass_label(cum_g, dev_total_g) if dev_total_g is not None else ""), group_order=group_order))
    return rows


def build_dev_schedule(reg: RegistryV3, split: SplitV3, cfg: ScheduleConfig, *,
                       order_seed: int, target_seed: int, panel_repeats: int = 1) -> List[SequenceStepV3]:
    """DEV: N=8 Williams 단일 정방 × repeats, 9 step, target 균형 배정(도달 가능 level 내) + coverage 게이트.
    첫 block = 72 transition, 두 번째 block(144) 은 무결성·셀 완전성 트리거로만."""
    if panel_repeats < 1 or panel_repeats > 2:
        raise ScheduleError("panel_repeats 는 1(72) 또는 2(144, 상한) 만 허용한다")
    if len(split.dev_ids) != DEV_COUNT:
        raise ScheduleError(f"DEV 개체 수 {len(split.dev_ids)} != {DEV_COUNT}")
    square = williams_square(DEV_COUNT)
    all_rows: List[SequenceStepV3] = []
    seq_id = 0
    for rep in range(1, panel_repeats + 1):
        orders = orders_from_square(square, split.dev_ids, order_seed + (rep - 1))
        plans = assign_targets(len(orders), DEV_STEPS, cfg.behavior_grid, start_y=cfg.anchor_y,
                               bounds=cfg.bounds, seed=target_seed + (rep - 1))
        for oi, order in enumerate(orders):
            seq_id += 1
            all_rows.extend(_rows_for_order(ROLE_DEV, rep, seq_id, oi, order, reg, cfg, plans[oi]))
    # 행동 coverage 게이트: 승인된 grid 의 모든 level 이 실제로 등장해야 한다(amendment §3 조건부 승인의 검사 지점).
    used = {round(r.behavior_target_y, 9) for r in all_rows}
    missing = [g for g in cfg.behavior_grid if round(float(g), 9) not in used]
    if missing:
        raise ScheduleError(f"behavior grid coverage 실패 — schedule 에 등장하지 않는 level {missing}. "
                            "delta_y_limit 이 grid 간격보다 작거나 anchor 에서 도달 불가 (fail-closed)")
    return all_rows


def arm_orders(n: int, arms: Sequence[str], seed: int) -> List[str]:
    """n 개 order 에 배정할 팔 실행 순서 문자열. 2팔: BC/CB 반반. 3팔 이상: 순환 배열(각 팔이 각 위치에 1회) 을 먼저 채우고
    남는 자리는 나머지 순열에서 seed 로 뽑는다 → **위치 균형**(각 팔이 각 위치에 ≥1회) 이며 완전 순열 균형은 아니다(manifest 에 명시)."""
    arms = tuple(arms)
    if len(set(arms)) != len(arms) or len(arms) < 2 or "B" not in arms:
        raise ScheduleError(f"arms 는 중복 없는 2개 이상이고 B 를 포함해야 한다 ({arms})")
    rng = random.Random(int(seed))
    k = len(arms)
    if k == 2:
        if n % 2:
            raise ScheduleError("2팔 균형에는 짝수 order 수가 필요하다")
        lst = ["".join(arms)] * (n // 2) + ["".join(reversed(arms))] * (n // 2)
        rng.shuffle(lst)
        return lst
    cyclic = ["".join(arms[(i + r) % k] for i in range(k)) for r in range(k)]
    import itertools
    others = ["".join(p) for p in itertools.permutations(arms) if "".join(p) not in cyclic]
    out: List[str] = []
    while len(out) < n:
        block = list(cyclic)
        rng.shuffle(block)
        out.extend(block)
    out = out[:n]
    # 순환 3개가 다 들어가지 못하는 n(<k) 이면 위치 균형이 성립하지 않으므로 거부
    if n < k:
        raise ScheduleError(f"{k}팔 위치 균형에는 order 가 {k}개 이상 필요하다 ({n})")
    # 남는 자리(n mod k 개) 는 순환 대신 나머지 순열로 채워 다양성을 준다(위치 균형은 순환 블록이 이미 보장)
    extra = n % k
    if extra:
        picks = rng.sample(others, extra) if len(others) >= extra else [rng.choice(others) for _ in range(extra)]
        out[-extra:] = picks
    return out


def _pair_orders(n: int, seed: int) -> List[str]:          # 2팔 호환
    return arm_orders(n, ("B", "C"), seed)


def mixed_orders(split: SplitV3, perm_seed: int, arms: Optional[Sequence[str]] = None) -> List[Tuple[str, Tuple[str, ...], str]]:
    """MIXED 4 order 직접 생성: (group_order, ids, pair_order). 군내 seed 순열 → 군 연결, 2×2 완전 교차.
    Williams 부분행을 쓰지 않는 이유: 무작위 ID 매핑에서는 dev-first/test-first 후보 존재가 보장되지 않고 직접 생성이 단순하다."""
    if len(split.dev_ids) != DEV_COUNT or len(split.test1_ids) != TEST1_COUNT:
        raise ScheduleError("MIXED 는 DEV 8 + TEST1 4 가 필요하다")
    rng = random.Random(int(perm_seed))
    arms = tuple(arms) if arms is not None else ARMS_DEFAULT
    orders_a = arm_orders(MIXED_ORDERS, arms, int(perm_seed) + 11)      # 위치 균형 팔 순서 4개
    groups = [GROUP_ORDERS[0], GROUP_ORDERS[1]] * (MIXED_ORDERS // 2)     # dev_first 2 · test_first 2
    rng.shuffle(groups)
    # 같은 군에 같은 팔 순서가 두 번 가지 않게(각 군이 서로 다른 순서 2개) 배정
    cells = list(zip(groups, orders_a))
    if any(len({p for g2, p in cells if g2 == g}) < 2 for g in GROUP_ORDERS):
        cells = list(zip(sorted(groups), orders_a))                      # 결정론적 대안 배정
    out = []
    for g, p in cells:
        dev = list(split.dev_ids); t1 = list(split.test1_ids)
        rng.shuffle(dev); rng.shuffle(t1)
        ids = tuple(dev + t1) if g == "dev_first" else tuple(t1 + dev)
        out.append((g, ids, p))
    return out


def build_mixed_schedule(reg: RegistryV3, split: SplitV3, cfg: ScheduleConfig, *, perm_seed: int) -> List[SequenceStepV3]:
    """MIXED: DEV8 + TEST1 4 = 12개, 13 step, 4 order(2×2). step 단위 mass 라벨. 개체 수 ≤ max_melon_count 검사."""
    n_ids = DEV_COUNT + TEST1_COUNT
    if n_ids > cfg.max_melon_count:
        raise ScheduleError(f"MIXED {n_ids}개 > max_melon_count {cfg.max_melon_count} — 운용 가정(12) 을 담지 못한다")
    dev_total = float(split.mass_summary["dev_total_added_g"])
    rows: List[SequenceStepV3] = []
    for oi, (g, ids, p) in enumerate(mixed_orders(split, perm_seed, cfg.arms)):
        rows.extend(_rows_for_order(ROLE_MIXED, 1, oi + 1, oi, ids, reg, cfg, None, pair_order=p,
                                    dev_total_g=dev_total, group_order=g))
    return rows


def build_unseen_schedule(reg: RegistryV3, split: SplitV3, cfg: ScheduleConfig, *, row_seed: int) -> List[SequenceStepV3]:
    """UNSEEN: TEST1 + TEST2 = 8개, 9 step. N=8 Williams 정방을 seed 로 매핑·셔플한 뒤 앞 4행. BC/CB 2:2.
    부분행이라 전체 균형이 아니다(manifest 에 명시)."""
    ids = split.unseen_ids
    if len(ids) != TEST1_COUNT + TEST2_COUNT:
        raise ScheduleError("UNSEEN 은 TEST1 4 + TEST2 4 가 필요하다")
    orders = orders_from_square(williams_square(len(ids)), ids, row_seed)[:UNSEEN_ORDERS]
    pairs = arm_orders(UNSEEN_ORDERS, cfg.arms, int(row_seed) + 1)
    dev_total = float(split.mass_summary["dev_total_added_g"])
    rows: List[SequenceStepV3] = []
    for oi, order in enumerate(orders):
        rows.extend(_rows_for_order(ROLE_UNSEEN, 1, oi + 1, oi, order, reg, cfg, None, pair_order=pairs[oi],
                                    dev_total_g=dev_total))
    return rows


# ── 직렬화 ─────────────────────────────────────────────────────────────────────
def schedule_payload(rows: Sequence[SequenceStepV3]) -> List[Dict[str, object]]:
    return [r.as_row() for r in rows]


def schedule_sha256(rows: Sequence[SequenceStepV3]) -> str:
    return canonical_sha256(schedule_payload(rows))


def schedule_manifest(rows: Sequence[SequenceStepV3], *, split: SplitV3, cfg: ScheduleConfig,
                      seeds: Mapping[str, object], role: str) -> Dict[str, object]:
    if role not in ROLES:
        raise ScheduleError(f"role 은 {ROLES} 중 하나 ({role!r})")
    n_seq = len({r.sequence_id for r in rows})
    if role == ROLE_DEV:
        williams = dict(verify_williams(williams_square(DEV_COUNT), DEV_COUNT), balanced=True, generation="williams_full")
    elif role == ROLE_MIXED:
        williams = {"n": DEV_COUNT + TEST1_COUNT, "rows_used": n_seq, "balanced": False,
                    "generation": "direct_group_concat_2x2", "crossing": "group_order 2:2 × arm order(위치 균형); 팔 순서 6가지의 완전 교차는 아님"}
    else:
        williams = {"n": TEST1_COUNT + TEST2_COUNT, "rows_used": n_seq, "balanced": False,
                    "generation": "williams_partial_rows", "note": "N=8 정방 8행 중 seed 선택 4행 — 전체 균형 아님"}
    from collections import Counter
    labels = Counter(r.mass_label for r in rows if r.mass_label)
    pair_stages = len(rows) if role != ROLE_DEV else 0
    n_arms = len(cfg.arms)
    firsts = sorted({r.sequence_id: r.pair_order for r in rows if r.pair_order}.items())
    arm_orders_by_sequence = {str(sid): order for sid, order in firsts}
    position_counts = {a: [sum(1 for _, o in firsts if len(o) > pos and o[pos] == a) for pos in range(n_arms)] for a in cfg.arms}
    return {"schema": SCHEMA, "role": role, "legacy_role_alias": LEGACY_ROLE_ALIAS[role],
            "arms": list(cfg.arms), "planned_runs": pair_stages * n_arms,
            "arm_order_balance": ("full_permutation" if n_arms == 2 else "position_balanced_not_full_permutation"),
            "arm_orders_by_sequence": arm_orders_by_sequence,
            "arm_position_counts": position_counts,
            "arm_position_counts_note": "행=팔, 열=실행 위치(0 부터). 3팔·4 order 는 완전 순열 균형이 아니라 위치 균형(각 셀 ≥1) 이다",
            "n_rows": len(rows), "n_sequences": n_seq,
            "steps_per_sequence": len(rows) // max(n_seq, 1),
            "schedule_sha256": schedule_sha256(rows), "split_sha256": split.manifest()["split_sha256"],
            "registry_sha256": split.registry_sha256, "seeds": dict(seeds),
            "anchor_y": cfg.anchor_y, "behavior_grid": list(cfg.behavior_grid),
            "bounds": cfg.bounds.as_dict(), "base_true_mass_kg": cfg.base_true_mass_kg,
            "logged_total_mass_semantics": ("base_true_mass + cumulative_added" if cfg.base_true_mass_kg is not None else "cumulative_added_only (base not measured — user decision 2026-09-09)"),
            "mass_caps_enforced": bool(cfg.mass_caps_enforced),
            "max_melon_count": cfg.max_melon_count,
            "williams": williams,
            "target_balance": (target_balance_report(rows) if role == ROLE_DEV else None),
            "mass_label_counts": dict(labels), "mass_label_rule": "per step: cumulative adopted mass > DEV total mass",
            "pair_stages": pair_stages, "planned_bc_runs": 2 * pair_stages,
            "group_order_counts": dict(Counter(r.group_order for r in rows if r.step_idx == 0 and r.group_order)),
            "pair_order_counts": dict(Counter(r.pair_order for r in rows if r.step_idx == 0 and r.pair_order)),
            "not_independent_samples_note": NOT_INDEPENDENT_NOTE if role != ROLE_DEV else ""}


def write_schedule_csv(rows: Sequence[SequenceStepV3], path: str) -> str:
    payload = schedule_payload(rows)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(payload[0].keys()))
        w.writeheader()
        w.writerows(payload)
    return path


def read_schedule_csv(path: str) -> List[SequenceStepV3]:
    rows: List[SequenceStepV3] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            bt = r["behavior_target_y"]
            rows.append(SequenceStepV3(
                role=r["role"], panel_id=int(r["panel_id"]), sequence_id=int(r["sequence_id"]),
                order_idx=int(r["order_idx"]), step_idx=int(r["step_idx"]),
                added_melon_id=("" if r["added_melon_id"] == "none" else r["added_melon_id"]),
                cumulative_melon_ids=tuple() if r["cumulative_melon_ids"] == "empty"
                else tuple(r["cumulative_melon_ids"].split("+")),
                added_mass_g=float(r["added_mass_g"]), cumulative_added_mass_g=float(r["cumulative_added_mass_g"]),
                logged_total_mass_kg=float(r["logged_total_mass_kg"]),
                behavior_target_y=(None if bt in ("", "None") else float(bt)),
                sequence_done=(r["sequence_done"] in ("True", "true", "1")),
                pair_order=r.get("pair_order", ""), mass_label=r.get("mass_label", ""), group_order=r.get("group_order", "")))
    return rows
