"""수집 세션의 **계약 provenance** 를 만든다 (ROS 의존 없는 순수 함수).

왜 별 모듈인가 (2026-08-24)
--------------------------
예전 `meta.json` 은 진행 상태(episodes/steps/offset/mass/timestamp)만 남겨서 **어떤 탐색
상자·warmup 경계·보상 계약으로 모은 자료인지 세션 산출물만 보고 확인할 수 없었다.**
축별 상자(x ±0.04 / y ±0.06)를 쓰기 시작하면 실제 문제가 된다 — buffer 만 보고는 축 비대칭
여부도, warmup 경계도, 보상 입력이 rms 인지 bias 인지도 복원할 수 없다.

계약 조립을 `sac_calibrator` 밖으로 뺀 이유는 두 가지다.
1. `sac_calibrator` 는 ROS 노드라 import 자체가 rclpy·LiDAR 모듈을 끌고 온다. 계약 값을
   **실제로 검사**하는 테스트를 쓰려면 그 의존이 없어야 한다(정적 문자열 검색으로는
   2026-08-24 의 커밋 사고 같은 실제 깨짐을 못 잡는다).
2. 계약은 노드 상태가 아니라 **파라미터의 함수**다. 순수 함수가 맞는 모양이다.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

# `best.pt` 는 val critic MSE 로 갱신된다. 그 기준은 2026-08-11 에 폐기됐고 2026-08-19 에
# **상수예측보다 나쁜** ckpt 를 골라낸 전력이 있다. 수집 중에도 계속 쓰이므로 승격 금지를
# 산출물에 남긴다.
BEST_PT_SELECTION = "val_critic_mse (DEPRECATED — do not promote)"

# stationary_fsm 이 `compute_reward` 에 넘기는 값. 2026-08-24 사용자 결정으로 유지된다
# (endpoint/drift 로 바꾸는 것은 약 7 mm 목표 변경이라 사전등록 사항이다).
REWARD_INPUT = "d_lat_rms"

# behavior 는 **상수가 아니라 계산값**이다 (2026-08-24 R120 결정). 예전엔
# "random(1..warmup) + online_policy(warmup+1..)" 로 고정돼 있어서 **전량 random 세션을
# 표현할 수 없었다** — warmup_steps >= ss_n_trials 면 정책이 한 번도 행동하지 않는다.
BEHAVIOR_UNIFORM_RANDOM = "uniform_random"
BEHAVIOR_MIXED = "random(1..warmup) + online_policy(warmup+1..)"

# 그리고 warmup 만으로는 "수집 중 SAC 학습 없음" 이 성립하지 않는다. `_do_sac_updates()` 는
# `updates_per_step` 회 돌고 `n < max(batch_size, learning_starts)` 일 때만 건너뛴다 —
# **warmup_steps 와 독립**이다. 그래서 두 조건을 함께 본다.
STAGE_OFFLINE_AFTER = "offline_after_collection"
STAGE_ONLINE_DURING = "online_during_collection"


def online_updates_enabled(updates_per_step, learning_starts, batch_size,
                           planned_trials) -> bool:
    """수집 중 그래디언트 갱신이 **일어날 수 있는가**.

    `_do_sac_updates()` 의 두 게이트를 그대로 옮긴 것이다 —
    ① `updates_per_step <= 0` 이면 루프가 안 돈다
    ② 버퍼가 `max(batch_size, learning_starts)` 에 못 닿으면 조기 반환한다.
    계획 시행수가 그 문턱보다 작으면 갱신이 물리적으로 불가능하다.
    """
    if updates_per_step is None or int(updates_per_step) <= 0:
        return False
    thr = max(int(batch_size or 0), int(learning_starts or 0))
    if planned_trials is None:
        return True                      # 알 수 없으면 보수적으로 "가능" 으로 본다
    return int(planned_trials) >= thr


def build_session_contract(
    p: Callable[[str], Any],
    delta_ranges: Optional[Sequence[float]] = None,
    entropy_coords: Optional[str] = None,
) -> dict:
    """`meta.json` 에 넣을 계약 dict 를 만든다.

    Args:
        p: 파라미터 조회 callable (`sac_calibrator` 의 `self._p`). 이름을 받아 값을 준다.
        delta_ranges: `(dx, dy, dmass)` half-range. 해석 실패 시 `None` 을 주면 세 값이
            `None` 으로 남는다 — **계약을 못 남기는 것이 저장을 죽이는 것보다 낫다.**
        entropy_coords: agent 의 목적함수 좌표계. 없으면 `None`.

    Returns:
        JSON 직렬화 가능한 dict. 값이 없으면 키를 빼지 않고 `None` 을 남긴다 —
        키 부재와 값 부재를 구분해야 사후 분석이 "기록 안 됨" 을 알 수 있다.
    """
    dx, dy, dm = (delta_ranges if delta_ranges is not None else (None, None, None))

    def num(key: str, cast=float):
        try:
            return cast(p(key))
        except Exception:
            return None

    _warm = num("warmup_steps", int)
    _trials = num("ss_n_trials", int)
    _batch = num("batch_size", int)
    _ls = num("learning_starts", int)
    _ups = num("updates_per_step", int)
    # warmup 이 계획 시행수 이상이면 정책이 한 번도 행동하지 않는다 = 전량 무작위
    _all_random = (_warm is not None and _trials is not None and _warm >= _trials)
    _behavior = BEHAVIOR_UNIFORM_RANDOM if _all_random else BEHAVIOR_MIXED
    _online = online_updates_enabled(_ups, _ls, _batch, _trials)

    return {
        # ── 탐색 상자 (이번에 바뀐 것) ──
        "delta_x_range_m": None if dx is None else float(dx),
        "delta_y_range_m": None if dy is None else float(dy),
        "delta_mass_range_kg": None if dm is None else float(dm),
        # ── 수집 계약 ──
        "warmup_steps": _warm,
        "ss_n_trials": _trials,
        "planned_valid_trials": _trials,
        "reset_offset_each_trial": bool(p("ss_reset_offset_each_trial")),
        # ── behavior·학습 단계 (계산값) ──
        "collection_behavior": _behavior,
        "behavior": _behavior,                 # 구 키 유지 (하위 호환)
        "batch_size": _batch,
        "learning_starts": _ls,
        "updates_per_step": _ups,
        "online_updates_enabled": _online,
        "training_stage": (STAGE_ONLINE_DURING if _online else STAGE_OFFLINE_AFTER),
        # ── 보상 계약 ──
        "reward_input": REWARD_INPUT,
        "reward_alpha": num("reward_alpha"),
        "reward_beta": num("reward_beta"),
        "soft_d_lateral_m": num("soft_d_lateral_m"),
        "reward_boundary": num("reward_boundary"),
        "max_d_lateral_m": num("max_d_lateral_m"),
        # ── 계측·목적함수 ──
        "lateral_source": str(p("lateral_source")),
        "entropy_coords": entropy_coords,
        # ── 승격 금지 표시 ──
        "best_pt_selection": BEST_PT_SELECTION,
    }
