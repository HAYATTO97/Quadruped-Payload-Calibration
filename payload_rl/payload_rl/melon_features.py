#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 정책의 저차원 상태 selector 와 정규화.

"저차원"은 원본을 버린다는 뜻이 아니다 (worklog 2026-08-20 14:20). raw 35D 는 audit 와
후속 분석을 위해 buffer·로그에 **전부** 보존하고, 정책이 보는 feature 만 줄인다.

raw 35D 구성 (payload_rl.mdp OBS_KEYS + ACTION_KEYS, K=1):
    0      roll_deg
    1      pitch_deg
    2-4    gyro x/y/z
    5-16   joint position 0-11
    17-28  joint velocity 0-11
    29     offset_x          (참외 모드에서 고정 → 정책 입력 제외)
    30     offset_y          (residual 의 출발점 → **필수 포함**)
    31     payload_mass      (declared, 고정 → 정책 입력 제외)
    32-34  padding action    (항상 0 → 제외)

정책 입력에서 **반드시 제외**하는 것: true mass, 참외 ID, sequence ID, step index,
trial index, 운영자가 입력한 적재 정보. 이들은 raw 35D 에 애초에 없지만, metadata 에서
실수로 흘러드는 것을 막기 위해 `FORBIDDEN_POLICY_KEYS` 로 명시하고 계약 테스트로 잠근다.

proprio feature 선정은 **G2 결과와 사전 물리 기준으로 확정**한다. reward 를 보고 반복
선택하지 않는다. G2 산출물(`payload_rl.g2_report.v1`)이 없으면 fail-closed 로 거부한다 —
고정-payload 에서 만든 state14 mask 를 재사용하지 않기 위한 것이기도 하다.
"""

from dataclasses import dataclass
import json
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

RAW_STATE_DIM = 35
OFFSET_Y_INDEX = 30
PROPRIO_INDICES: Tuple[int, ...] = tuple(range(29))   # G2 의 p0..p28 과 1:1

# 참외 모드에서 정책 입력으로 절대 쓰지 않는 raw 인덱스
EXCLUDED_RAW_INDICES: Tuple[int, ...] = (29, 31, 32, 33, 34)

# metadata → 정책 입력으로 흘러들면 안 되는 키 (계약 테스트가 검사한다)
FORBIDDEN_POLICY_KEYS: Tuple[str, ...] = (
    "true_mass_kg", "logged_true_mass_kg", "added_mass_g",
    "added_melon_id", "cumulative_melon_ids", "melon_ids", "melon_id",
    "sequence_id", "step_idx", "trial_idx", "trial_uid", "panel_repeat",
    "operator_load_input", "load_id",
)

G2_SCHEMA = "payload_rl.g2_report.v1"
SCHEMA = "payload_rl.melon_feature_spec.v2"

# G2 가 자체 gate 에 쓰는 기준과 동일하게 둔다 (tools/g2_analyze.py).
DEFAULT_EFFECT_MIN = 0.8
DEFAULT_STABLE_MIN = 6


class FeatureSpecError(ValueError):
    """feature 계약 위반. 수집·학습을 시작하지 않는다."""


@dataclass(frozen=True)
class FeatureSpec:
    """정책이 보는 상태의 정의. raw 인덱스로만 표현해 추적 가능하게 둔다."""
    indices: Tuple[int, ...]
    names: Tuple[str, ...]
    g2_source: str
    g2_effect_min: float
    g2_stable_min: int

    def __post_init__(self):
        if OFFSET_Y_INDEX not in self.indices:
            raise FeatureSpecError("현재 offset_y(30) 는 residual 의 출발점이라 필수다")
        bad = sorted(set(self.indices) & set(EXCLUDED_RAW_INDICES))
        if bad:
            raise FeatureSpecError(f"정책 입력에 제외 대상 인덱스가 있다: {bad}")
        if len(set(self.indices)) != len(self.indices):
            raise FeatureSpecError("feature 인덱스가 중복이다")
        if any(not 0 <= i < RAW_STATE_DIM for i in self.indices):
            raise FeatureSpecError(f"인덱스가 0..{RAW_STATE_DIM - 1} 밖이다")
        if len(self.names) != len(self.indices):
            raise FeatureSpecError("names 와 indices 길이가 다르다")

    @property
    def dim(self) -> int:
        return len(self.indices)

    def select(self, raw_states: np.ndarray) -> np.ndarray:
        """raw 35D (N,35) 또는 (35,) → 정책 상태."""
        arr = np.asarray(raw_states, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        if arr.shape[1] != RAW_STATE_DIM:
            raise FeatureSpecError(f"raw 상태 차원이 {arr.shape[1]} — {RAW_STATE_DIM} 이어야 한다")
        out = arr[:, list(self.indices)]
        return out[0] if squeeze else out

    def meta(self) -> Dict[str, object]:
        return {
            "schema": SCHEMA,
            "policy_state_dim": self.dim,
            "raw_state_dim": RAW_STATE_DIM,
            "feature_indices": list(self.indices),
            "feature_names": list(self.names),
            "offset_y_index": OFFSET_Y_INDEX,
            "excluded_raw_indices": list(EXCLUDED_RAW_INDICES),
            "forbidden_policy_keys": list(FORBIDDEN_POLICY_KEYS),
            "g2_source": self.g2_source,
            "g2_effect_min": self.g2_effect_min,
            "g2_stable_min": self.g2_stable_min,
        }


def load_g2_report(path: str) -> Mapping[str, object]:
    with open(path, encoding="utf-8") as stream:
        report = json.load(stream)
    if report.get("schema") != G2_SCHEMA:
        raise FeatureSpecError(f"G2 schema 가 {report.get('schema')} — {G2_SCHEMA} 이어야 한다")
    if not report.get("passed"):
        raise FeatureSpecError(
            "G2 가 통과하지 않았다 — 자세 관측이 적재를 구분한다는 근거 없이 "
            "참외 정책 상태를 정할 수 없다 (fail-closed)")
    if len(report.get("effects", [])) != len(PROPRIO_INDICES):
        raise FeatureSpecError(f"G2 effects 길이가 {len(PROPRIO_INDICES)} 이어야 한다")
    return report


def spec_from_g2(report_path: str, *, effect_min: float = DEFAULT_EFFECT_MIN,
                 stable_min: int = DEFAULT_STABLE_MIN,
                 obs_names: Sequence[str] | None = None) -> FeatureSpec:
    """G2 에서 하중 민감도가 확인된 proprio feature + 현재 offset_y.

    기준은 g2_analyze 의 feature gate 와 같다: |effect| >= effect_min 이고
    부호가 stable_min 회 이상 일관. reward 를 보지 않으므로 사후 선택이 아니다.
    """
    report = load_g2_report(report_path)
    effects = [float(v) for v in report["effects"]]
    stable = [int(v) for v in report["stable_signs"]]
    chosen = [i for i in PROPRIO_INDICES
              if abs(effects[i]) >= effect_min and stable[i] >= stable_min
              and np.isfinite(effects[i])]
    if not chosen:
        raise FeatureSpecError(
            f"G2 에서 |effect|>={effect_min}, stable>={stable_min} 인 proprio feature 가 "
            "없다 — 하중 민감 채널 없이 정책 상태를 만들지 않는다 (fail-closed)")
    names = list(obs_names) if obs_names else [f"p{i}" for i in PROPRIO_INDICES]
    indices = tuple(chosen) + (OFFSET_Y_INDEX,)
    labels = tuple(names[i] for i in chosen) + ("offset_y",)
    return FeatureSpec(indices=indices, names=labels,
                       g2_source=report_path, g2_effect_min=effect_min,
                       g2_stable_min=stable_min)


@dataclass(frozen=True)
class PolicyNormalizer:
    """정책 상태 정규화. **training fold 통계로만** fit 한다.

    validation sequence 통계를 쓰면 grouped CV 가 새는데, 그건 적재량 일반화 주장을
    그대로 무너뜨린다. fit 은 항상 인덱스를 명시해 호출하게 만들었다.
    """
    mean: Tuple[float, ...]
    std: Tuple[float, ...]
    fit_rows: int
    fit_sequence_ids: Tuple[int, ...]

    @classmethod
    def fit(cls, policy_states: np.ndarray, sequence_ids: Sequence[int],
            train_rows: Sequence[int], *, eps: float = 1e-6) -> "PolicyNormalizer":
        arr = np.asarray(policy_states, dtype=np.float64)
        rows = np.asarray(list(train_rows), dtype=int)
        if rows.size == 0:
            raise FeatureSpecError("training fold 가 비어 있다")
        subset = arr[rows]
        std = subset.std(axis=0)
        return cls(mean=tuple(subset.mean(axis=0).tolist()),
                   std=tuple(np.where(std > eps, std, 1.0).tolist()),
                   fit_rows=int(rows.size),
                   fit_sequence_ids=tuple(sorted({int(sequence_ids[i]) for i in rows})))

    def apply(self, policy_states: np.ndarray) -> np.ndarray:
        arr = np.asarray(policy_states, dtype=np.float32)
        return ((arr - np.asarray(self.mean, dtype=np.float32))
                / np.asarray(self.std, dtype=np.float32)).astype(np.float32)

    def meta(self) -> Dict[str, object]:
        return {"mean": list(self.mean), "std": list(self.std),
                "fit_rows": self.fit_rows,
                "fit_sequence_ids": list(self.fit_sequence_ids)}


def assert_no_forbidden_keys(payload: Mapping[str, object]) -> None:
    """정책 입력으로 넘기는 dict 에 금지 키가 없는지 확인한다."""
    leaked = sorted(set(payload) & set(FORBIDDEN_POLICY_KEYS))
    if leaked:
        raise FeatureSpecError(
            f"정책 입력에 금지 키가 들어왔다: {leaked}. true mass·참외 ID·sequence/step "
            "index 는 metadata 에만 남기고 정책 상태에는 절대 넣지 않는다")
