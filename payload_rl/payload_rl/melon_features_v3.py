#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 actor feature 계약 — 배포 가능 proprioception + carried_y 만. Marker/거리/bin/질량/ID/인덱스 금지.

계약 §5. v2 `melon_features.py` 의 인덱스 규칙(raw 35D, offset_y=30 필수, 29/31/32-34 제외)을 그대로 쓰되
금지 목록을 **이름 패턴**으로 확장하고, checkpoint/manifest loader 가 교집합을 fail-closed 검사한다.

fallback: G2-v3(D10 전용) 리포트가 없으면 (roll, pitch, carried_y) 를 쓰고 `fallback_used=True` 를
manifest 에 남긴다. fallback 은 실험을 막지 않지만 숨기지도 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

from payload_rl.melon_features import (EXCLUDED_RAW_INDICES, OFFSET_Y_INDEX,      # noqa: F401
                                       PROPRIO_INDICES, RAW_STATE_DIM,
                                       PolicyNormalizer)

SCHEMA = "payload_rl.melon_feature_spec.v3"
G2_SCHEMA_V3 = "payload_rl.g2_report.v3"

# 명시 금지 키 (v2 목록 + Marker/거리/bin/reward/outcome 계열)
FORBIDDEN_POLICY_KEYS_V3: Tuple[str, ...] = (
    "true_mass_kg", "logged_true_mass_kg", "logged_total_mass_kg", "added_mass_g", "cumulative_added_mass_g",
    "added_melon_id", "cumulative_melon_ids", "melon_ids", "melon_id", "melon_count", "n_melons",
    "sequence_id", "step_idx", "trial_idx", "trial_uid", "panel_id", "panel_repeat", "order_idx",
    "operator_load_input", "load_id", "pair_order", "mass_label", "group_order",
    "load_ack", "load_ack_kst", "load_ack_wall_kst", "load_ack_monotonic", "request_id", "resumes_request_id", "operator_input",
    "d_lateral", "d_lateral_raw", "d_lat", "d_lat_rms", "d_lat_bias", "signed_bias", "marker_distance",
    "distance_to_marker", "marker_range", "spatial_bin", "progress_bin", "frame_idx",
    "reward", "raw_reward", "return", "outcome", "terminal", "sequence_done", "success", "reason",
)
# 부분 문자열 패턴 (대소문자 무시) — 이름이 조금 달라도 걸리게
FORBIDDEN_SUBSTRINGS: Tuple[str, ...] = (
    "true_mass", "added_mass", "total_mass", "melon", "sequence_id", "step_idx", "trial", "panel", "order_idx",
    "load_id", "load_ack", "request_id", "operator_input", "mass_label", "group_order", "d_lat", "lateral", "marker", "distance", "range", "_bin", "bin_", "reward", "return",
    "outcome", "terminal", "done", "success",
)
# 배포 가능 proprio 이름 (mdp.OBS_KEYS 0..28) 은 허용 — 위 패턴에 걸리지 않는다 (roll/pitch/gyro/jp/jv)
FALLBACK_INDICES: Tuple[int, ...] = (0, 1, OFFSET_Y_INDEX)
FALLBACK_NAMES: Tuple[str, ...] = ("roll_deg", "pitch_deg", "carried_y")


class FeatureSpecV3Error(ValueError):
    """actor 입력 계약 위반 — 수집·학습·로드를 시작하지 않는다."""


def is_forbidden_key(name: str) -> bool:
    n = str(name).strip().lower()
    if n in {k.lower() for k in FORBIDDEN_POLICY_KEYS_V3}:
        return True
    if n in ("carried_y", "offset_y"):
        return False
    return any(s in n for s in FORBIDDEN_SUBSTRINGS)


def forbidden_in(names: Iterable[str]) -> Tuple[str, ...]:
    return tuple(sorted({str(n) for n in names if is_forbidden_key(n)}))


@dataclass(frozen=True)
class FeatureSpecV3:
    indices: Tuple[int, ...]
    names: Tuple[str, ...]
    source: str                    # "g2_v3" | "fallback"
    g2_source: str = ""
    fallback_used: bool = False

    def __post_init__(self):
        if OFFSET_Y_INDEX not in self.indices:
            raise FeatureSpecV3Error("carried_y(raw 30) 는 residual 의 출발점이라 필수다")
        bad = sorted(set(self.indices) & set(EXCLUDED_RAW_INDICES))
        if bad:
            raise FeatureSpecV3Error(f"정책 입력에 제외 대상 raw 인덱스가 있다: {bad} (x/declared mass/padding)")
        if len(set(self.indices)) != len(self.indices):
            raise FeatureSpecV3Error("feature 인덱스가 중복이다")
        if any(not 0 <= i < RAW_STATE_DIM for i in self.indices):
            raise FeatureSpecV3Error(f"인덱스가 0..{RAW_STATE_DIM - 1} 밖이다")
        if len(self.names) != len(self.indices):
            raise FeatureSpecV3Error("names/indices 길이가 다르다")
        leaked = forbidden_in(self.names)
        if leaked:
            raise FeatureSpecV3Error(f"actor feature 이름에 금지 키가 있다: {leaked}")
        if self.source not in ("g2_v3", "fallback"):
            raise FeatureSpecV3Error(f"source 는 g2_v3|fallback ({self.source!r})")
        if (self.source == "fallback") != bool(self.fallback_used):
            raise FeatureSpecV3Error("fallback_used 플래그와 source 가 모순이다")

    @property
    def dim(self) -> int:
        return len(self.indices)

    def select(self, raw_states: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_states, dtype=np.float32)
        squeeze = arr.ndim == 1
        if squeeze:
            arr = arr[None, :]
        if arr.shape[1] != RAW_STATE_DIM:
            raise FeatureSpecV3Error(f"raw 상태 차원이 {arr.shape[1]} — {RAW_STATE_DIM} 이어야 한다")
        out = arr[:, list(self.indices)]
        return out[0] if squeeze else out

    def meta(self) -> Dict[str, object]:
        return {"schema": SCHEMA, "policy_state_dim": self.dim, "raw_state_dim": RAW_STATE_DIM,
                "feature_indices": list(self.indices), "feature_names": list(self.names),
                "carried_y_index": OFFSET_Y_INDEX, "excluded_raw_indices": list(EXCLUDED_RAW_INDICES),
                "forbidden_policy_keys": list(FORBIDDEN_POLICY_KEYS_V3),
                "forbidden_substrings": list(FORBIDDEN_SUBSTRINGS),
                "source": self.source, "g2_source": self.g2_source, "fallback_used": self.fallback_used}


def fallback_spec() -> FeatureSpecV3:
    return FeatureSpecV3(indices=FALLBACK_INDICES, names=FALLBACK_NAMES, source="fallback", fallback_used=True)


def spec_from_g2_v3(report_path: str, *, effect_min: float = 0.8, stable_min: int = 6,
                    obs_names: Sequence[str] | None = None) -> FeatureSpecV3:
    """G2-v3 리포트(D10 전용) 에서 하중 민감 proprio 를 고른다. D10 아닌 자료·미통과는 거부."""
    with open(report_path, encoding="utf-8") as fh:
        report = json.load(fh)
    if report.get("schema") != G2_SCHEMA_V3:
        raise FeatureSpecV3Error(f"G2 schema 가 {report.get('schema')!r} — {G2_SCHEMA_V3} 이어야 한다")
    if not report.get("dev_only"):
        raise FeatureSpecV3Error("G2-v3 는 D10 만으로 만든 리포트여야 한다 (dev_only=true)")
    if not report.get("passed"):
        raise FeatureSpecV3Error("G2-v3 미통과 — 하중 민감 채널 근거 없이 actor 상태를 정하지 않는다")
    effects = [float(v) for v in report.get("effects", [])]
    stable = [int(v) for v in report.get("stable_signs", [])]
    if len(effects) != len(PROPRIO_INDICES) or len(stable) != len(PROPRIO_INDICES):
        raise FeatureSpecV3Error(f"effects/stable_signs 길이가 {len(PROPRIO_INDICES)} 이어야 한다")
    chosen = [i for i in PROPRIO_INDICES
              if np.isfinite(effects[i]) and abs(effects[i]) >= effect_min and stable[i] >= stable_min]
    if not chosen:
        raise FeatureSpecV3Error("G2-v3 기준을 넘는 proprio 가 없다 — fallback 을 명시적으로 선택해야 한다")
    names = list(obs_names) if obs_names else [f"p{i}" for i in PROPRIO_INDICES]
    return FeatureSpecV3(indices=tuple(chosen) + (OFFSET_Y_INDEX,),
                         names=tuple(names[i] for i in chosen) + ("carried_y",),
                         source="g2_v3", g2_source=report_path, fallback_used=False)


def assert_actor_manifest_clean(manifest: Mapping[str, object]) -> FeatureSpecV3:
    """checkpoint/ensemble manifest 의 actor 입력이 계약을 지키는지. loader 가 로드 전에 부른다."""
    feats = manifest.get("features")
    if not isinstance(feats, Mapping):
        raise FeatureSpecV3Error("manifest 에 features 가 없다 — actor 입력을 검증할 수 없어 로드하지 않는다")
    if feats.get("schema") != SCHEMA:
        raise FeatureSpecV3Error(f"features.schema 가 {feats.get('schema')!r} — {SCHEMA} 이어야 한다")
    names = tuple(str(n) for n in feats.get("feature_names", ()))
    indices = tuple(int(i) for i in feats.get("feature_indices", ()))
    leaked = forbidden_in(names)
    if leaked:
        raise FeatureSpecV3Error(f"manifest actor feature 에 금지 키: {leaked} — 로드 거부")
    for key in feats.keys():
        if key not in ("feature_names", "forbidden_policy_keys", "forbidden_substrings") and is_forbidden_key(key):
            raise FeatureSpecV3Error(f"manifest features 에 금지 메타 키가 섞여 있다: {key}")
    spec = FeatureSpecV3(indices=indices, names=names, source=str(feats.get("source", "")),
                         g2_source=str(feats.get("g2_source", "")), fallback_used=bool(feats.get("fallback_used", False)))
    return spec


def assert_policy_input_clean(payload: Mapping[str, object]) -> None:
    leaked = forbidden_in(payload.keys())
    if leaked:
        raise FeatureSpecV3Error(f"정책 입력에 금지 키가 들어왔다: {leaked}")
