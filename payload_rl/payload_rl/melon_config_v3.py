#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v3 config 스키마·로더·READY 게이트.

계약 §4·§12: 다음 **물리값**은 코드가 만들지 않는다. 비어 있으면 schedule 생성·collector·evaluator·
`--check` 가 모두 실패해야 한다(READY=NO, nonzero). 사람이 별도 승인 artifact 로 채운다.

  fixed_b_anchor_y + provenance(path, sha256) · behavior_target_y_grid · absolute_y_min/max · delta_y_limit
  · max_melon_count · max_added_mass_kg · max_total_logged_mass_kg · logging_base_true_mass_kg
  · hard_abort_roll_deg · hard_abort_pitch_deg · imu_stale_s · commissioning manifest(path, sha256)

비물리 설계값(seed, gamma, 계수 이름)은 여기서 기본을 선언하되 manifest 에 그대로 기록한다.
v2 config(`melon_sequence_v2.yaml`) 는 읽지 않는다 — 8-step/7+1 상수와 0.08/0.16 한계의 암묵 상속을 막는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "payload_rl.melon_sequence_config.v3"

# (dotted key, 설명) — 하나라도 비어 있으면 READY=NO
PHYSICAL_REQUIRED: Tuple[Tuple[str, str], ...] = (
    ("physical.fixed_b_anchor_y", "Fixed-B y anchor (고정무게 결과에서 별도 승인)"),
    ("physical.fixed_b_provenance.path", "Fixed-B provenance artifact 경로"),
    ("physical.fixed_b_provenance.sha256", "Fixed-B provenance artifact sha256"),
    ("physical.behavior_target_y_grid", "승인된 absolute behavior target y grid"),
    ("physical.absolute_y_min", "절대 y 하한 (certified 안쪽, 참외 하중용)"),
    ("physical.absolute_y_max", "절대 y 상한"),
    ("physical.delta_y_limit", "한 step residual |delta_y| 상한"),
    ("physical.max_melon_count", "바구니 최대 개수 (사용자 진술 13·운용 가정 12 — commissioning artifact 로 승인)"),
    ("physical.mass_caps_enforced", "질량 상한 검사 여부(bool) — true 면 max_added/max_total/기준 실하중 필수, false 면 셋을 비워 둘 수 있다(사용자 결정 2026-09-09: 이번 실험은 미검사)"),
    ("physical.hard_abort_roll_deg", "보행 hard abort roll"),
    ("physical.hard_abort_pitch_deg", "보행 hard abort pitch"),
    ("physical.imu_stale_s", "IMU stale 허용 초 (초과 = fail-closed abort)"),
    ("physical.commissioning_manifest.path", "DEV 실하중 staged commissioning manifest 경로"),
    ("physical.commissioning_manifest.sha256", "commissioning manifest sha256"),
    ("physical.marker_stale_s", "Marker 검출 stale 허용 초 (실측 검출 간격 분포로 승인; 임의 확정 금지)"),
    ("physical.min_marker_frames_forward", "forward 구간 최소 유효 Marker 프레임 수 (승인값)"),
    ("physical.max_d_lateral_m", "forward 중 Marker 측방 이탈 한계 (m) — 지속 초과 = 행동 원인 terminal(−50, 주행 후 판정) (승인값; 고정무게 0.5 상속 금지)"),
    ("physical.lateral_departure_consecutive_frames", "지속 이탈 판정 K: |d_lateral| > 한계 연속 검출 프레임 수 (승인값)"),
    ("physical.lateral_departure_min_duration_s", "지속 이탈 판정 T: |d_lateral| > 한계 지속 초 (승인값; K 또는 T 중 하나 충족 시 terminal)"),
)
# 방법 결정(사용자) — 비어 있으면 collector/trainer 가 시작하지 않는다. 기본값을 코드가 고르지 않는다.
METHOD_REQUIRED: Tuple[Tuple[str, str], ...] = (
    ("design.reward.kind", "reward 식 선택: bias_abs | rms2 | legacy (Codex 15:48 HOLD — 사용자 결정)"),
)
REWARD_KINDS = ("bias_abs", "rms2", "legacy")
# amendment 2026-09-08 §7: 적재 확인 입력 = 라벨의 두 자리 번호(사용자 확정), L0 빈 바구니 = "00"(구현 제안). 빈 입력은 항상 무효.
LOAD_ACK_L0_CODE = "00"
DEV_COUNT_REQUIRED = 8            # max_melon_count 게이트 기준 = dev_count (MIXED 12 는 schedule 생성에서 별도 검사)
ARMS_ALLOWED = ("B", "G", "C")
DESIGN_REQUIRED = ("split_seed", "dev_order_seed", "dev_target_seed", "mixed_perm_seed", "unseen_row_seed", "arms", "corridor_half_width_m",
                   "gamma_primary", "gamma_sensitivity", "seeds", "fixed_offset_x", "fixed_declared_mass_kg",
                   "rl_term_scale", "bc_loss_coef", "hidden", "steps", "batch_size", "safety_penalty_reward", "dev_panel_repeats")
DEV_PANEL_REPEATS_PINNED = 1          # DEV = Williams N=8 × 1 = 72 transition (사전등록·C/G 정의). 다른 값은 v3 계약 밖(Codex 2026-09-09 R5)
DESIGN_DEPRECATED = ("d10_order_seed", "d10_target_seed", "tu_panel_seeds", "tx_panel_seed", "tx_extra_dev_ids")


def load_ack_code(melon_id: str) -> str:
    """M07 → "07"; 빈 ID(L0) → "00". 운영자가 이 문자열을 그대로 입력해야 ACK 다."""
    mid = str(melon_id or "").strip()
    if not mid:
        return LOAD_ACK_L0_CODE
    if len(mid) != 3 or mid[0] != "M" or not mid[1:].isdigit() or mid[1:] == LOAD_ACK_L0_CODE:
        raise ConfigError(f"참외 ID 형식이 M01~M16 이 아니다: {melon_id!r}")
    return mid[1:]


class ConfigError(ValueError):
    """config 계약 위반 또는 READY=NO 상태에서의 실행 시도."""


def _get(d: Mapping[str, Any], dotted: str):
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _is_empty(v) -> bool:
    if v is None:
        return True
    if isinstance(v, str) and not v.strip():
        return True
    if isinstance(v, (list, tuple)) and len(v) == 0:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    return False


@dataclass(frozen=True)
class ReadyReport:
    ready: bool
    missing: Tuple[Tuple[str, str], ...]
    present: Tuple[str, ...]

    def lines(self) -> List[str]:
        out = [f"READY={'YES' if self.ready else 'NO'}"]
        for key, why in self.missing:
            out.append(f"  MISSING {key} — {why}")
        return out


@dataclass(frozen=True)
class ConfigV3:
    raw: Mapping[str, Any]
    path: str
    sha256: str

    # ── 접근자 ───────────────────────────────────────────────────────────
    def get(self, dotted: str, default=None):
        v = _get(self.raw, dotted)
        return default if v is None else v

    def physical(self, name: str):
        v = _get(self.raw, f"physical.{name}")
        if _is_empty(v):
            raise ConfigError(f"물리값 physical.{name} 이 비어 있다 — READY=NO. 승인 artifact 로 채워야 한다")
        return v

    MASS_CAP_FIELDS = (("physical.logging_base_true_mass_kg", "기록용 기준 실하중(참외 없음)"),
                       ("physical.max_added_mass_kg", "추가 질량 상한"), ("physical.max_total_logged_mass_kg", "기록 총질량 상한"))

    def mass_caps_enforced(self) -> bool:
        v = _get(self.raw, "physical.mass_caps_enforced")
        if not isinstance(v, bool):
            raise ConfigError(f"physical.mass_caps_enforced 는 true/false 여야 한다 ({v!r}) — 질량 상한을 검사할지는 사용자 결정 항목")
        return v

    def ready_report(self) -> ReadyReport:
        missing, present = [], []
        required = list(PHYSICAL_REQUIRED + METHOD_REQUIRED)
        caps_flag = _get(self.raw, "physical.mass_caps_enforced")
        if caps_flag is True:
            required += list(self.MASS_CAP_FIELDS)
        for key, why in required:
            v = _get(self.raw, key)
            (missing if _is_empty(v) else present).append((key, why) if _is_empty(v) else key)
        return ReadyReport(ready=not missing, missing=tuple(missing), present=tuple(present))

    def core_sha256(self) -> str:
        return core_sha256_of_raw(self.raw)

    def reward_spec_dict(self) -> Dict[str, Any]:
        """design.reward — kind 가 비어 있으면 ConfigError (기본값 없음). legacy 는 계수 4개 필수."""
        r = dict(self.design.get("reward") or {})
        kind = r.get("kind")
        if _is_empty(kind):
            raise ConfigError("design.reward.kind 이 비어 있다 — reward 식은 사용자 결정 항목이며 코드가 기본값을 고르지 않는다")
        if kind not in REWARD_KINDS:
            raise ConfigError(f"design.reward.kind={kind!r} — {REWARD_KINDS} 중 하나여야 한다")
        if kind == "legacy":
            for k in ("alpha", "beta", "soft_rms_m", "boundary_coeff"):
                if _is_empty(r.get(k)):
                    raise ConfigError(f"design.reward.{k} 이 비어 있다 — legacy 식은 계수 4개 승인이 필요하다")
        return r

    def require_ready(self, purpose: str) -> None:
        rep = self.ready_report()
        if not rep.ready:
            raise ConfigError(f"{purpose}: READY=NO — 빈 물리값 {len(rep.missing)}개: "
                              + ", ".join(k for k, _ in rep.missing))
        self.validate_physical()

    def validate_physical(self) -> None:
        """값이 있을 때의 정합성 (있어도 서로 모순이면 거부)."""
        p = self.raw.get("physical", {})
        ymin, ymax = float(p["absolute_y_min"]), float(p["absolute_y_max"])
        dl = float(p["delta_y_limit"])
        if not ymin < ymax:
            raise ConfigError(f"absolute_y_min({ymin}) < absolute_y_max({ymax}) 이어야 한다")
        if not dl > 0 or dl > (ymax - ymin):
            raise ConfigError(f"delta_y_limit({dl}) 은 0 보다 크고 절대 범위 폭({ymax - ymin}) 이하여야 한다")
        anchor = float(p["fixed_b_anchor_y"])
        if not ymin <= anchor <= ymax:
            raise ConfigError(f"fixed_b_anchor_y({anchor}) 가 절대 범위 [{ymin}, {ymax}] 밖이다")
        grid = [float(v) for v in p["behavior_target_y_grid"]]
        if len(set(grid)) != len(grid):
            raise ConfigError("behavior_target_y_grid 에 중복 값이 있다")
        bad = [g for g in grid if not ymin <= g <= ymax]
        if bad:
            raise ConfigError(f"behavior grid 값이 절대 범위 밖이다: {bad}")
        if int(p["max_melon_count"]) < DEV_COUNT_REQUIRED:
            raise ConfigError(f"max_melon_count 는 DEV 개체 수 {DEV_COUNT_REQUIRED} 이상이어야 한다 (MIXED 12 는 schedule 생성 시 검사)")
        for k in ("hard_abort_roll_deg", "hard_abort_pitch_deg", "imu_stale_s", "marker_stale_s", "min_marker_frames_forward",
                  "max_d_lateral_m", "lateral_departure_min_duration_s"):
            v = float(p[k])
            if not math.isfinite(v) or v <= 0:
                raise ConfigError(f"physical.{k} 는 유한한 양수여야 한다 ({v})")
        enforced = self.mass_caps_enforced()
        for k in ("max_added_mass_kg", "max_total_logged_mass_kg", "logging_base_true_mass_kg"):
            v = p.get(k)
            if _is_empty(v):
                if enforced:
                    raise ConfigError(f"physical.{k} 가 비어 있는데 mass_caps_enforced=true 다")
                continue
            if not math.isfinite(float(v)) or float(v) <= 0:
                raise ConfigError(f"physical.{k} 는 유한한 양수여야 한다 ({v})")
        kf = p["lateral_departure_consecutive_frames"]
        if isinstance(kf, bool) or float(kf) != int(kf) or int(kf) < 1:
            raise ConfigError(f"physical.lateral_departure_consecutive_frames 는 1 이상 정수여야 한다 ({kf!r})")
        if enforced:
            base, added, total = float(p["logging_base_true_mass_kg"]), float(p["max_added_mass_kg"]), float(p["max_total_logged_mass_kg"])
            if base + added > total + 1e-9:
                raise ConfigError(f"logging_base_true_mass_kg({base}) + max_added_mass_kg({added}) = {base + added:.3f} > max_total_logged_mass_kg({total}) — 질량 상한 정합 위반")
        cw = self.design.get("corridor_half_width_m")
        if _is_empty(cw) or not math.isfinite(float(cw)) or float(cw) <= 0:
            raise ConfigError(f"design.corridor_half_width_m 는 유한한 양수여야 한다 ({cw!r}) — 분석 보조 지표(통로 반폭 초과율) 기준")
        for art in ("fixed_b_provenance", "commissioning_manifest"):
            sha = str(p[art]["sha256"])
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise ConfigError(f"physical.{art}.sha256 이 64 hex 가 아니다")

    # ── 자주 쓰는 설계값 ─────────────────────────────────────────────────
    @property
    def design(self) -> Mapping[str, Any]:
        return self.raw.get("design", {})

    def manifest(self) -> Dict[str, object]:
        rep = self.ready_report()
        return {"schema": SCHEMA, "config_path": self.path, "config_sha256": self.sha256,
                "ready": rep.ready, "missing_physical": [k for k, _ in rep.missing],
                "design": dict(self.design)}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def core_sha256_of_raw(raw: Mapping[str, Any]) -> str:
    """commissioning 결합용 config 지문 — `physical.commissioning_manifest` 를 비운 canonical JSON 의 sha256.
    commissioning manifest 는 config 에 자기 sha 가 기입되기 **전** 에 만들어지므로 전체 config sha 로는 묶을 수 없다(순환).
    이 지문은 나머지 물리값·설계값이 commissioning 시점과 같음을 뜻한다(Codex 2026-09-09 runner R2 명세)."""
    d = json.loads(json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str))
    if isinstance(d.get("physical"), dict):
        d["physical"]["commissioning_manifest"] = {"path": "", "sha256": ""}
    return hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()



def optional_physical_float(p, key: str):
    v = p.get(key)
    return None if v is None or (isinstance(v, str) and not v.strip()) else float(v)


def load_config_v3(path: str) -> ConfigV3:
    import yaml  # 지연 import — 순수 로직 테스트가 yaml 없이도 dict 로 만들 수 있게
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return config_from_dict(raw, path=path, sha256=_sha256_file(path))


def config_from_dict(raw: Mapping[str, Any], *, path: str = "<dict>", sha256: str = "") -> ConfigV3:
    if raw.get("schema") != SCHEMA:
        raise ConfigError(f"config schema 가 {raw.get('schema')!r} — {SCHEMA} 이어야 한다")
    if "physical" not in raw or "design" not in raw:
        raise ConfigError("config 에 physical 과 design 섹션이 모두 있어야 한다")
    d = raw["design"]
    for k in DESIGN_REQUIRED:
        if k not in d:
            raise ConfigError(f"design.{k} 가 없다 — 설계값도 암묵 상속하지 않는다")
    stale = [k for k in DESIGN_DEPRECATED if k in d]
    if stale:
        raise ConfigError(f"design 에 폐기된 키가 있다 {stale} — amendment 2026-09-08 이후 D10/T-U/T-X 설정은 쓰지 않는다")
    if float(d["gamma_primary"]) <= 0 or float(d["gamma_primary"]) >= 1:
        raise ConfigError("design.gamma_primary 는 (0,1) 이어야 한다")
    if int(d["dev_panel_repeats"]) != DEV_PANEL_REPEATS_PINNED:
        raise ConfigError(f"design.dev_panel_repeats 는 {DEV_PANEL_REPEATS_PINNED} 로 pin 돼 있다(DEV 72 transition) — {d['dev_panel_repeats']!r} 는 v3 계약 밖")
    arms = tuple(str(x) for x in d["arms"])
    if len(set(arms)) != len(arms) or not set(arms) <= set(ARMS_ALLOWED) or "B" not in arms or "C" not in arms:
        raise ConfigError(f"design.arms 는 {ARMS_ALLOWED} 의 부분집합(중복 없음) 이고 B 와 C 를 포함해야 한다 ({arms})")
    for k in ("dev_order_seed", "dev_target_seed", "mixed_perm_seed", "unseen_row_seed", "split_seed"):
        if not isinstance(d[k], int) or isinstance(d[k], bool):
            raise ConfigError(f"design.{k} 는 정수 seed 여야 한다 ({d[k]!r}) — 결과를 보기 전에 고정")
    if list(d["seeds"]) != sorted(set(int(s) for s in d["seeds"])) or len(d["seeds"]) != 5:
        raise ConfigError("design.seeds 는 서로 다른 정수 5개(정렬) 여야 한다")
    if float(d["fixed_declared_mass_kg"]) != 8.0 or float(d["fixed_offset_x"]) != 0.0:
        raise ConfigError("v3 는 선언 mass 8.0 · x 0.0 고정이다 (계약 §1)")
    return ConfigV3(raw=raw, path=path, sha256=sha256 or hashlib.sha256(
        json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest())
