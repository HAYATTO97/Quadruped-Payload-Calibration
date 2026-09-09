#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v3 실행 세션 조립·실행 루프 (ROS 무관 — adapter 는 주입).

amendment 2026-09-08 §7·§8 + Codex 검토 잔여 항목(runner 의 마지막 ACK 선택/FSM 복원/중복 실행 차단, 검증된 registry/split 지문→provenance 배선).

경계:
- 물리값은 config(READY=YES) 에서만 온다. 여기서 만들지 않는다.
- registry 는 load 로, split 은 `verify_split_manifest` 로, schedule 은 CSV 실제 hash 와 manifest 로 **검증한 뒤** 그 지문을 provenance 에 넣는다.
- 재개: 완료(sequence_end) 된 sequence 는 건너뛴다. 중단된 sequence 는 운영자가 (a) L0 부터 재시작 또는 (b) 마지막 소비 step 의 다음 step 부터
  계속(FSM carried_y·step 복원 + resume ACK) 을 **명시적으로** 고른다. pending 이 남아 있으면 자동 소비하지 않고 `--discard-pending` 없이는 시작하지 않는다.
- 이 모듈은 rclpy 를 import 하지 않는다. 실제 어댑터는 tools/run_melon_v3.py 가 만든다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import hashlib
import json
import os
import socket
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from payload_rl.melon_buffer import DurableTransitionLog, MelonReplayBufferV2
from payload_rl.melon_collect_v3 import (LEDGER_NAME, EventLedgerV3, MelonCollectorV3, CollectionConfigV3,
                                          PendingJournalV3, RewardSpec, load_ack_valid_for)
from payload_rl.melon_config_v3 import ConfigError, ConfigV3, optional_physical_float
from payload_rl.melon_eval_v3 import PairedEvaluatorV3
from payload_rl.melon_features_v3 import FeatureSpecV3, fallback_spec, spec_from_g2_v3
from payload_rl.melon_registry_v3 import (RegistryError, RegistryV3, SplitV3, load_registry_v3, sha256_file,
                                          verify_split_manifest)
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired, Phase
from payload_rl.melon_sequence_v3 import (ROLE_DEV, ROLE_MIXED, ROLE_UNSEEN, ROLES, ResidualBoundsV3, ScheduleConfig, SequenceStepV3,
                                          build_dev_schedule, build_mixed_schedule, build_unseen_schedule, read_schedule_csv,
                                          schedule_sha256)

RUNNER_SCHEMA = "payload_rl.melon_runner_session.v3"
BUFFER_NAME = "dev_buffer_v3.npz"
TRANSITIONS_NAME = "transitions_v3.jsonl"
LOCK_NAME = "runner.lock"
FIXED_B_REC_ROWS = 72                 # A3 = R120 REC72-all signed-bias 회귀 영점(연결 분석 §1)


class RunnerContractError(RuntimeError):
    """세션 조립 계약 위반 — 어댑터를 만들거나 로봇에 명령을 보내기 **전에** 거부한다."""


@dataclass(frozen=True)
class VerifiedInputs:
    cfg: ConfigV3
    reg: RegistryV3
    split: SplitV3
    rows: Tuple[SequenceStepV3, ...]
    role: str
    schedule_path: str
    schedule_sha256: str                       # CSV **행** canonical hash — manifest·buffer·원장의 schedule identity
    schedule_manifest: Mapping[str, object]
    schedule_manifest_sha256: str
    schedule_file_sha256: str = ""             # CSV **파일** sha256 — 런처/preflight/승인 문자열의 identity (sha256sum 과 같다)

    def provenance(self) -> Dict[str, str]:
        p = self.cfg.raw["physical"]
        return {"config_sha256": self.cfg.sha256, "registry_sha256": self.split.registry_sha256,
                "split_sha256": self.split.manifest()["split_sha256"], "schedule_sha256": self.schedule_sha256,
                "schedule_file_sha256": self.schedule_file_sha256, "config_core_sha256": self.cfg.core_sha256(),
                "schedule_manifest_sha256": self.schedule_manifest_sha256,
                "fixed_b_provenance_sha256": str(p["fixed_b_provenance"]["sha256"]),
                "commissioning_manifest_sha256": str(p["commissioning_manifest"]["sha256"]),
                "registry_source_sha256": self.reg.source_sha256}


def verify_inputs(*, config: ConfigV3, registry_path: str, split_path: str, schedule_path: str,
                  schedule_manifest_path: str, role: str, claimed_schedule_sha256: str = "") -> VerifiedInputs:
    """모든 입력을 서로 대조한다. 하나라도 어긋나면 RunnerContractError — 어떤 장치 객체도 만들지 않는다."""
    config.require_ready("runner")
    if role not in ROLES:
        raise RunnerContractError(f"role 은 {ROLES} 중 하나 ({role!r})")
    reg = load_registry_v3(registry_path)
    with open(split_path, encoding="utf-8") as fh:
        split = verify_split_manifest(json.load(fh), reg)
    if split.seed != int(config.design["split_seed"]):
        raise RunnerContractError(f"split seed {split.seed} 가 config design.split_seed {config.design['split_seed']} 와 다르다")
    rows = tuple(read_schedule_csv(schedule_path))
    if not rows:
        raise RunnerContractError("schedule 이 비어 있다")
    actual = schedule_sha256(rows)
    file_sha = sha256_file(schedule_path)
    # identity 계약(Codex 2026-09-09 runner R1): 런처·preflight·승인 문자열은 **CSV 파일 sha**(sha256sum) 하나만 쓴다.
    # 행 hash 는 manifest/buffer/원장의 identity 다. 둘 중 아무거나 허용하던 모호함은 제거.
    if claimed_schedule_sha256 and claimed_schedule_sha256 != file_sha:
        raise RunnerContractError(f"주장한 schedule sha {claimed_schedule_sha256[:12]} 가 CSV 파일 sha {file_sha[:12]} 와 다르다 "
                                  f"(행 hash {actual[:12]} 는 승인 identity 가 아니다 — sha256sum 값을 넣는다)")
    verify_fixed_b_artifact(config)
    verify_commissioning_artifact(config, split, rows)
    roles = {r.role for r in rows}
    if roles != {role}:
        raise RunnerContractError(f"schedule 의 role {sorted(roles)} 이 --role {role} 과 다르다")
    with open(schedule_manifest_path, encoding="utf-8") as fh:
        man = json.load(fh)
    man_sha = sha256_file(schedule_manifest_path)
    problems = []
    if man.get("schedule_sha256") != actual:
        problems.append("manifest.schedule_sha256 ≠ CSV 행 hash")
    if man.get("split_sha256") != split.manifest()["split_sha256"]:
        problems.append("manifest.split_sha256 ≠ 검증된 split")
    if man.get("registry_sha256") != split.registry_sha256:
        problems.append("manifest.registry_sha256 ≠ 검증된 registry")
    if man.get("role") != role:
        problems.append(f"manifest.role {man.get('role')!r} ≠ {role}")
    if man.get("config_sha256") and man.get("config_sha256") != config.sha256:
        problems.append("manifest.config_sha256 ≠ 현재 config (schedule 을 만든 config 와 다르다)")
    p = config.raw["physical"]
    if int(man.get("max_melon_count", -1)) != int(p["max_melon_count"]):
        problems.append("manifest.max_melon_count ≠ config")
    if abs(float(man.get("anchor_y", 1e9)) - float(p["fixed_b_anchor_y"])) > 1e-12:
        problems.append("manifest.anchor_y ≠ config fixed_b_anchor_y")
    ids = {m for r in rows for m in r.cumulative_melon_ids}
    if not ids <= set(reg.melons):
        problems.append("schedule 에 registry 에 없는 참외 ID")
    for r in rows:
        if r.added_melon_id and abs(reg.melons[r.added_melon_id].mass_g - r.added_mass_g) > 1e-6:
            problems.append(f"{r.added_melon_id} 채택 질량이 schedule 과 다르다 (registry 가 바뀌었다)")
            break
    if problems:
        raise RunnerContractError("입력 대조 실패: " + "; ".join(problems))
    # Codex R3: 자기일관적 CSV+manifest 만으로는 승인 seed·target 균형·결정론 생성 계약을 보증하지 못한다 → 검증된 config/registry/split/seed 로
    # 같은 role 의 schedule 을 다시 만들어 행 hash 가 정확히 같아야 한다(target/order/pair_order/arms/seed 변조 전부 잡힌다).
    if role == ROLE_DEV and len(rows) != 72 * int(config.design["dev_panel_repeats"]):
        raise RunnerContractError(f"DEV schedule 행 수 {len(rows)} ≠ 72 × dev_panel_repeats({config.design['dev_panel_repeats']}) — DEV 72 pin")
    regen_sha = regenerate_schedule_sha256(config, reg, split, role, seeds=dict(man.get("seeds") or {}))
    if regen_sha != actual:
        raise RunnerContractError(f"schedule 행 hash {actual[:12]} 가 승인 config/registry/split/seed 로 결정론적 재생성한 값 {regen_sha[:12]} 과 다르다 — "
                                  "target/order/팔 순서/seed 가 바뀌었거나 다른 생성기 산출이다")
    return VerifiedInputs(cfg=config, reg=reg, split=split, rows=rows, role=role, schedule_path=schedule_path,
                          schedule_sha256=actual, schedule_manifest=man, schedule_manifest_sha256=man_sha, schedule_file_sha256=file_sha)


def _resolve_artifact_path(path: str, config_path: str) -> str:
    cands = [path]
    if not os.path.isabs(path):
        if config_path and config_path != "<dict>":
            cands.append(os.path.join(os.path.dirname(os.path.abspath(config_path)), path))
        cands.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path))
    for c in cands:
        if os.path.isfile(c):
            return c
    raise RunnerContractError(f"artifact 파일이 없다: {path} (시도: {cands})")


def verify_fixed_b_artifact(config: ConfigV3) -> Dict[str, object]:
    """Fixed-B provenance artifact(p_bias_recovered.json) 를 실제로 열어 대조(Codex R2): 파일 sha == config 선언, JSON,
    `sensitivity.recovered_all_frames.root` == fixed_b_anchor_y. 문자열만 복사하던 것을 검증으로 바꾼다."""
    p = config.raw["physical"]
    art = p["fixed_b_provenance"]
    path = _resolve_artifact_path(str(art["path"]), config.path)
    file_sha = sha256_file(path)
    if file_sha != str(art["sha256"]):
        raise RunnerContractError(f"fixed_b_provenance 파일 sha {file_sha[:12]} ≠ config 선언 {str(art['sha256'])[:12]} — artifact 가 바뀌었거나 선언이 틀렸다")
    # 실제 artifact(recover_p_bias/2.0.0) 스키마: sensitivity.recovered_all_frames.{y_star_m, kind='root', n=72, available}
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        rec = doc["sensitivity"]["recovered_all_frames"]
        y_star = float(rec["y_star_m"]); kind = str(rec.get("kind", "")); n = int(rec.get("n", -1))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RunnerContractError(f"fixed_b_provenance artifact 를 해석할 수 없다({exc}) — sensitivity.recovered_all_frames.y_star_m/kind/n 이 필요하다")
    if kind != "root":
        raise RunnerContractError(f"fixed_b_provenance 의 recovered_all_frames.kind={kind!r} — 'root'(회귀 영점) 이어야 한다(다른 종류의 y* 는 anchor 로 쓰지 않는다)")
    if rec.get("available") is not True:
        raise RunnerContractError(f"fixed_b_provenance 의 recovered_all_frames.available 이 True 가 아니다({rec.get('available')!r}) — 누락도 거부")
    if n != FIXED_B_REC_ROWS:
        raise RunnerContractError(f"fixed_b_provenance 의 recovered_all_frames.n={n} — REC72 회귀(n={FIXED_B_REC_ROWS}) 가 아니면 A3 anchor 근거가 아니다")
    if abs(y_star - float(p["fixed_b_anchor_y"])) > 1e-9:
        raise RunnerContractError(f"fixed_b_anchor_y {float(p['fixed_b_anchor_y']):+.9f} ≠ artifact y_star_m {y_star:+.9f}")
    return {"path": path, "sha256": file_sha, "y_star_m": y_star, "kind": kind, "n": n}


def verify_commissioning_artifact(config: ConfigV3, split: SplitV3, rows: Sequence[SequenceStepV3]) -> Dict[str, object]:
    """commissioning manifest 를 실제로 열어 대조(Codex R2 명세): 파일 sha == config 선언 · schema · 본문 hash · verdict=pass ·
    registry/split 지문 == 현재 · config 결합 = **core sha**(commissioning 필드 제외; 전체 sha 는 순환) · 단계 적재 최대 개수 ≥ schedule 최대 적재 수."""
    p = config.raw["physical"]
    art = p["commissioning_manifest"]
    path = _resolve_artifact_path(str(art["path"]), config.path)
    file_sha = sha256_file(path)
    if file_sha != str(art["sha256"]):
        raise RunnerContractError(f"commissioning_manifest 파일 sha {file_sha[:12]} ≠ config 선언 {str(art['sha256'])[:12]}")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("schema") != "payload_rl.melon_commissioning_manifest.v3":
        raise RunnerContractError(f"commissioning manifest schema {doc.get('schema')!r}")
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    if hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != doc.get("manifest_sha256"):
        raise RunnerContractError("commissioning manifest 본문 hash 불일치 — 변조/부분 수정")
    if doc.get("verdict") != "pass":
        raise RunnerContractError(f"commissioning verdict {doc.get('verdict')!r} — pass 가 아니면 이동하지 않는다")
    if doc.get("registry_sha256") != split.registry_sha256 or doc.get("split_sha256") != split.manifest()["split_sha256"]:
        raise RunnerContractError("commissioning manifest 의 registry/split 지문이 현재 입력과 다르다")
    if doc.get("config_sha256") != config.core_sha256():
        raise RunnerContractError("commissioning manifest 의 config 결합(core sha, commissioning 필드 제외) 이 현재 config 와 다르다 — "
                                  "물리값/설계값이 commissioning 뒤에 바뀌었다(melon_commissioning_v3.py --config 로 다시 기록)")
    stages = doc.get("stages") or []
    if not stages or int(stages[0].get("n_melons", -1)) != 0:
        raise RunnerContractError("commissioning stages 가 없거나 첫 stage 가 빈 바구니(0) 가 아니다")
    # Codex 2026-09-09 재검토 R6: verdict=pass 만으로는 부족 — 단계 관측값이 승인 config 와 정합해야 한다. 이것은 형식·정합 검사이며 물리 안전 증명이 아니다.
    import math as _m
    req = ("n_melons", "total_added_g", "y", "max_roll_deg", "max_pitch_deg")
    prev_n, prev_g = -1, -1.0
    for i, st in enumerate(stages):
        for k in req:
            v = st.get(k)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not _m.isfinite(float(v)):
                raise RunnerContractError(f"commissioning stage {i} 의 {k} 가 유한 수치가 아니다: {v!r}")
        if float(st["n_melons"]) != int(st["n_melons"]):
            raise RunnerContractError(f"commissioning stage {i}: n_melons {st['n_melons']!r} 가 정수가 아니다")
        n, g, y = int(st["n_melons"]), float(st["total_added_g"]), float(st["y"])
        if float(st["max_roll_deg"]) < 0 or float(st["max_pitch_deg"]) < 0:
            raise RunnerContractError(f"commissioning stage {i}: max_roll/pitch 는 비음수 최대값이어야 한다({st['max_roll_deg']}/{st['max_pitch_deg']})")
        if i == 0 and g != 0.0:
            raise RunnerContractError(f"commissioning L0 stage 의 total_added_g 는 0 이어야 한다({g})")
        caps = config.mass_caps_enforced()
        if caps and float(p["logging_base_true_mass_kg"]) + g / 1000.0 > float(p["max_total_logged_mass_kg"]) + 1e-9:
            raise RunnerContractError(f"commissioning stage {i}: 기준 실하중 {p['logging_base_true_mass_kg']} kg + 추가 {g / 1000.0:.3f} kg > max_total_logged_mass_kg {p['max_total_logged_mass_kg']}")
        if n <= prev_n:
            raise RunnerContractError(f"commissioning stage {i}: n_melons {n} 이 단조 증가하지 않는다")
        if g < 0 or g < prev_g:
            raise RunnerContractError(f"commissioning stage {i}: total_added_g {g} 가 음수이거나 감소한다")
        if n > int(p["max_melon_count"]):
            raise RunnerContractError(f"commissioning stage {i}: n_melons {n} > max_melon_count {p['max_melon_count']}")
        if caps and g > float(p["max_added_mass_kg"]) * 1000.0 + 1e-6:
            raise RunnerContractError(f"commissioning stage {i}: total_added_g {g} > max_added_mass_kg {p['max_added_mass_kg']} kg")
        if not (float(p["absolute_y_min"]) - 1e-9 <= y <= float(p["absolute_y_max"]) + 1e-9):
            raise RunnerContractError(f"commissioning stage {i}: y {y:+.4f} 가 승인 절대 범위 [{p['absolute_y_min']}, {p['absolute_y_max']}] 밖")
        if float(st["max_roll_deg"]) >= float(p["hard_abort_roll_deg"]) or float(st["max_pitch_deg"]) >= float(p["hard_abort_pitch_deg"]):
            raise RunnerContractError(f"commissioning stage {i}: 관측 roll/pitch {st['max_roll_deg']}/{st['max_pitch_deg']}° 가 abort 문턱 "
                                      f"{p['hard_abort_roll_deg']}/{p['hard_abort_pitch_deg']}° 이상 — pass 판정과 모순")
        prev_n, prev_g = n, g
    max_comm = max(int(st["n_melons"]) for st in stages)
    max_sched = max(len(r.cumulative_melon_ids) for r in rows)
    if max_comm < max_sched:
        raise RunnerContractError(f"commissioning 최대 적재 {max_comm}개 < schedule 최대 적재 {max_sched}개 — 점검하지 않은 하중으로 이동하지 않는다")
    return {"path": path, "sha256": file_sha, "max_n_melons": max_comm, "n_stages": len(stages),
            "limits": "형식·정합 검사만 — 사용자 실측/승인과 물리 안전 검증을 대체하지 않는다"}


def schedule_config_from(config: ConfigV3) -> ScheduleConfig:
    p = config.raw["physical"]
    bounds = ResidualBoundsV3(float(p["delta_y_limit"]), float(p["absolute_y_min"]), float(p["absolute_y_max"]))
    return ScheduleConfig(anchor_y=float(p["fixed_b_anchor_y"]), behavior_grid=tuple(float(v) for v in p["behavior_target_y_grid"]),
                          bounds=bounds, base_true_mass_kg=optional_physical_float(p, "logging_base_true_mass_kg"), max_melon_count=int(p["max_melon_count"]),
                          max_added_mass_kg=optional_physical_float(p, "max_added_mass_kg"), max_total_logged_mass_kg=optional_physical_float(p, "max_total_logged_mass_kg"),
                          mass_caps_enforced=config.mass_caps_enforced(),
                          arms=tuple(str(a) for a in config.design["arms"]))


def regenerate_schedule_sha256(config: ConfigV3, reg: RegistryV3, split: SplitV3, role: str, *, seeds: Mapping[str, object]) -> str:
    """승인 config 의 seed 로 role 별 schedule 을 결정론적으로 다시 만들고 행 hash 를 돌려준다(Codex R3 완전 검증기)."""
    sc = schedule_config_from(config)
    d = config.design
    if role == ROLE_DEV:
        pinned = int(d["dev_panel_repeats"])
        if int(seeds.get("panel_repeats", pinned)) != pinned:
            raise RunnerContractError(f"manifest seeds.panel_repeats {seeds.get('panel_repeats')} ≠ config dev_panel_repeats {pinned} — DEV 72 pin 밖")
        rows = build_dev_schedule(reg, split, sc, order_seed=int(d["dev_order_seed"]), target_seed=int(d["dev_target_seed"]), panel_repeats=pinned)
    elif role == ROLE_MIXED:
        rows = build_mixed_schedule(reg, split, sc, perm_seed=int(d["mixed_perm_seed"]))
    else:
        rows = build_unseen_schedule(reg, split, sc, row_seed=int(d["unseen_row_seed"]))
    return schedule_sha256(rows)


def collection_config(v: VerifiedInputs) -> CollectionConfigV3:
    p = v.cfg.raw["physical"]
    bounds = ResidualBoundsV3(float(p["delta_y_limit"]), float(p["absolute_y_min"]), float(p["absolute_y_max"]))
    return CollectionConfigV3(bounds=bounds, anchor_y=float(p["fixed_b_anchor_y"]),
                              fixed_offset_x=float(v.cfg.design["fixed_offset_x"]),
                              fixed_declared_mass_kg=float(v.cfg.design["fixed_declared_mass_kg"]),
                              safe_return_neutral_y=float(p["fixed_b_anchor_y"]), schedule_sha256=v.schedule_sha256,
                              hard_abort_roll_deg=float(p["hard_abort_roll_deg"]), hard_abort_pitch_deg=float(p["hard_abort_pitch_deg"]),
                              imu_stale_s=float(p["imu_stale_s"]), min_marker_frames_forward=int(p["min_marker_frames_forward"]),
                              marker_stale_s=float(p["marker_stale_s"]), max_d_lateral_m=float(p["max_d_lateral_m"]),
                              lateral_departure_consecutive_frames=int(p["lateral_departure_consecutive_frames"]),
                              lateral_departure_min_duration_s=float(p["lateral_departure_min_duration_s"]),
                              corridor_half_width_m=float(v.cfg.design["corridor_half_width_m"]),
                              safety_penalty_reward=float(v.cfg.design["safety_penalty_reward"]), provenance=v.provenance())


def feature_spec(v: VerifiedInputs) -> FeatureSpecV3:
    g2 = str(v.cfg.design.get("g2_report_path") or "").strip()
    return spec_from_g2_v3(g2) if g2 else fallback_spec()


# ── 중복 실행 차단 ─────────────────────────────────────────────────────────────
def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (TypeError, ValueError, OverflowError):
        return False
    return True


class RunnerLock:
    """result_dir 당 runner 하나 — 같은 원장·pending·durable log 에 두 프로세스가 동시에 쓰는 것을 막는다(Codex 잔여 항목 '중복 실행 차단').

    규칙: `runner.lock` 을 O_EXCL 로 만든다. 이미 있으면 (a) 같은 호스트에서 그 pid 가 살아 있으면 **거부**,
    (b) 다른 호스트가 쓴 것이면 살았는지 알 수 없으므로 **거부**(운영자가 확인 후 파일을 지운다),
    (c) 같은 호스트에서 pid 가 죽어 있으면 stale 로 보고 교체하되 교체 사실을 원장에 남길 수 있게 `replaced_stale` 에 보관한다.
    잠금은 실행 루프(run_dev_collection / run_paired_eval) 동안만 잡고 finally 에서 푼다 — 같은 프로세스가 순차로 재개하는 것은 막지 않는다.
    """

    def __init__(self, result_dir: str, run_id: str):
        self.path = os.path.join(result_dir, LOCK_NAME)
        self.run_id = run_id
        self.held = False
        self.replaced_stale: Optional[Dict[str, object]] = None

    def _payload(self) -> Dict[str, object]:
        return {"pid": os.getpid(), "run_id": self.run_id, "host": socket.gethostname(),
                "started_wall_kst": _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=9))).isoformat(timespec="seconds")}

    def _read(self) -> Optional[Dict[str, object]]:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {"pid": None, "run_id": None, "host": None, "unreadable": True}

    def acquire(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        for _attempt in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                other = self._read()
                if other is None:
                    continue                                  # 사이에 사라졌다 — 다시 시도
                same_host = other.get("host") == socket.gethostname()
                if other.get("unreadable") or not same_host:
                    raise RunnerContractError(
                        f"runner.lock 이 있고 상태를 확인할 수 없다({other}) — 다른 호스트/손상. 운영자가 확인한 뒤 {self.path} 를 지워야 시작한다")
                if _pid_alive(other.get("pid")):
                    raise RunnerContractError(
                        f"같은 result_dir 에 runner 가 이미 실행 중이다(pid {other.get('pid')}, run_id {other.get('run_id')}, "
                        f"{other.get('started_wall_kst')}) — 중복 실행을 시작하지 않는다")
                self.replaced_stale = dict(other)
                try:
                    os.unlink(self.path)
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._payload(), fh, ensure_ascii=False)
                fh.flush(); os.fsync(fh.fileno())
            self.held = True
            return
        raise RunnerContractError(f"runner.lock 을 잡지 못했다: {self.path}")

    def release(self) -> None:
        if not self.held:
            return
        cur = self._read()
        if cur and cur.get("pid") == os.getpid() and cur.get("run_id") == self.run_id:
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
        self.held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


@dataclass
class SessionV3:
    inputs: VerifiedInputs
    ccfg: CollectionConfigV3
    result_dir: str
    collector: MelonCollectorV3
    buffer: MelonReplayBufferV2
    ledger: EventLedgerV3
    journal: PendingJournalV3
    run_id: str
    spec: FeatureSpecV3
    lock: "RunnerLock" = None       # type: ignore[assignment]  # build_session 이 채운다; 실행 루프가 잡고 푼다

    def _note_lock_takeover(self) -> None:
        if self.lock is not None and self.lock.replaced_stale is not None:
            self.ledger.append("runner_lock_replaced_stale", previous=self.lock.replaced_stale, run_id=self.run_id)
            self.lock.replaced_stale = None


def build_session(v: VerifiedInputs, *, adapter, result_dir: str, run_id: str, policy: Optional[Callable] = None,
                  discard_pending_reason: str = "", policies: Optional[Mapping[str, Callable]] = None) -> SessionV3:
    """adapter 는 이미 만들어진 객체(ROS 또는 테스트 fake). pending 처리 규칙을 먼저 적용한다."""
    os.makedirs(result_dir, exist_ok=True)
    ccfg = collection_config(v)
    spec = feature_spec(v)
    journal = PendingJournalV3(result_dir)
    pending = journal.read()
    if pending is not None:
        if not discard_pending_reason:
            raise RunnerContractError(
                f"pending transition 이 남아 있다(seq {pending.sequence_id} step {pending.step_idx}) — 자동 소비하지 않는다. "
                "운영자가 사유와 함께 --discard-pending 을 주면 폐기하고 그 step 은 미소비로 다시 돈다")
        journal.discard_invalid(f"runner:{discard_pending_reason}")
    ledger = EventLedgerV3(os.path.join(result_dir, LEDGER_NAME))
    buffer = MelonReplayBufferV2(spec.dim, ccfg.schedule_sha256)
    durable = DurableTransitionLog(os.path.join(result_dir, TRANSITIONS_NAME))
    reward = RewardSpec.from_config_dict(v.cfg.reward_spec_dict())
    col = MelonCollectorV3(adapter, ccfg, spec, buffer, journal, ledger, durable, policy=policy, reward_spec=reward, policies=policies)
    return SessionV3(inputs=v, ccfg=ccfg, result_dir=result_dir, collector=col, buffer=buffer, ledger=ledger,
                     journal=journal, run_id=run_id, spec=spec, lock=RunnerLock(result_dir, run_id))


# ── 재개 상태 ─────────────────────────────────────────────────────────────────
@dataclass
class SequenceProgress:
    sequence_id: int
    opened: bool = False
    ended: bool = False
    failed: bool = False
    last_consumed_step: int = -1
    last_post_y: Optional[float] = None
    stored: int = 0
    open_terminal_step: int = -1       # safety_terminal(stored) 이 기록됐지만 sequence_end 가 없는 상태(Codex 09-09 13:03 Blocker B)
    detected_uncommitted: Optional[Dict[str, object]] = None   # safety_terminal_detected 뒤 committed 원장이 없는 상태(2-phase, Codex 14:01 R4)
    committed_eval_terminal_unclosed: Optional[Dict[str, object]] = None   # 마지막 것(호환); 전체 목록은 eval_terminals_unclosed
    eval_terminals_unclosed: List[Dict[str, object]] = field(default_factory=list)   # order 안 미종결 committed 평가 terminal **전부**(Codex 16:10 R1: 팔별 복수 가능)


def progress_from_ledger(recs: Sequence[Mapping[str, object]], *, schedule_sha256: str) -> Dict[int, SequenceProgress]:
    """원장에서 sequence 별 진행 상태. 다른 schedule 의 원장이면 거부(중복 실행·혼입 차단)."""
    out: Dict[int, SequenceProgress] = {}
    cur_run = ""
    for r in recs:
        k = r.get("kind")
        if k == "session_header":
            cur_run = str(r.get("run_id", ""))
        if k == "session_header" and r.get("schedule_sha256") not in (None, schedule_sha256):
            raise RunnerContractError(f"결과 디렉터리의 원장은 다른 schedule({str(r.get('schedule_sha256'))[:12]}) 의 것이다 — 같은 디렉터리에 섞지 않는다")
        sid = r.get("sequence_id")
        if sid is None:
            continue
        pr = out.setdefault(int(sid), SequenceProgress(int(sid)))
        if k == "sequence_open":
            pr.opened, pr.ended, pr.failed = True, False, False
            pr.last_consumed_step, pr.last_post_y, pr.stored, pr.open_terminal_step, pr.detected_uncommitted = -1, None, 0, -1, None
            pr.committed_eval_terminal_unclosed = None
            pr.eval_terminals_unclosed = []
        elif k == "attempt_abandoned":
            pr.detected_uncommitted, pr.open_terminal_step, pr.committed_eval_terminal_unclosed = None, -1, None
            pr.eval_terminals_unclosed = []
            pr.opened, pr.last_consumed_step, pr.last_post_y, pr.stored = False, -1, None, 0
        elif k == "safety_terminal_detected":
            pr.detected_uncommitted = {"step_idx": int(r["step_idx"]), "trial_uid": int(r.get("trial_uid", -1)), "store": bool(r.get("store", True)), "run_id": cur_run,
                                       "terminal_kind": r.get("terminal_kind", "posture"), "reason": r.get("reason"), "condition": r.get("condition"),
                                       "penalty": r.get("penalty"), "departure_stats": r.get("departure_stats")}
        elif k == "safety_terminal":
            pr.detected_uncommitted = None
            if r.get("stored"):
                pr.open_terminal_step = int(r["step_idx"])
            else:                                            # 평가 terminal(store=False): durable 없음 — order 종료 전까지 **전부** 보존(팔별 복수 가능)
                ct = {"step_idx": int(r["step_idx"]), "condition": r.get("condition"), "terminal_kind": r.get("terminal_kind", "posture"),
                      "trial_uid": r.get("trial_uid"), "run_id": cur_run}
                pr.committed_eval_terminal_unclosed = ct
                pr.eval_terminals_unclosed.append(ct)
        elif k == "action_applied":
            pr._pending_post = r.get("post_y")            # type: ignore[attr-defined]
        elif k == "step_final" and r.get("consumed"):
            pr.last_consumed_step = max(pr.last_consumed_step, int(r["step_idx"]))
            pr.last_post_y = getattr(pr, "_pending_post", pr.last_post_y)
            pr.stored += 1 if r.get("stored") else 0
        elif k == "sequence_end":
            pr.ended, pr.failed = True, bool(r.get("failed"))
            pr.committed_eval_terminal_unclosed, pr.eval_terminals_unclosed = None, []
    return out


def restore_fsm_for_continue(col: MelonCollectorV3, first: SequenceStepV3, n_steps: int, *, condition: str,
                             resume_step: int, carried_y: float):
    """중단된 sequence 를 resume_step 부터 계속: FSM 을 APPLY_CARRIED 상태로 복원(다음 run_step 이 carried 를 재적용)."""
    if not col.config.bounds.contains(carried_y):
        raise RunnerContractError(f"복원할 carried_y {carried_y:+.4f} 가 절대 범위 밖이다")
    fsm = col.new_fsm(first.sequence_id, n_steps, condition=condition)      # new_fsm 이 이미 sequence 시작 상태(APPLY_CARRIED) 로 둔다
    if fsm.phase is not Phase.APPLY_CARRIED:
        fsm.reset_sequence_start()
    fsm.step_idx = int(resume_step)
    fsm.carried_y = float(carried_y)
    fsm._pre_step_y = float(carried_y)
    fsm.consumed_steps = int(resume_step)
    fsm.stored_transitions = int(resume_step)
    fsm.phase = Phase.APPLY_CARRIED
    fsm._log("runner_restore_for_continue", step_idx=int(resume_step), carried_y=float(carried_y))
    return fsm


def resume_ack_for_step(col: MelonCollectorV3, step: SequenceStepV3, recs: Sequence[Mapping[str, object]]) -> Dict[str, object]:
    """재개 지점의 적재 확인: 원장에 이 (seq, step) 의 마지막 ACK 가 있으면 그것을 참조하는 resume ACK, 없으면 일반 load ACK(L0 는 l0)."""
    last = None
    for r in recs:
        if r.get("kind") == "melon_load_ack" and int(r.get("sequence_id", -1)) == step.sequence_id and int(r.get("step_idx", -1)) == step.step_idx:
            last = r
    if last is not None:
        return col.request_load_ack(step, kind="resume", resumes_request_id=str(last["request_id"]))
    return col.request_load_ack(step, kind=("l0" if step.step_idx == 0 else "load"))


# ── 실행 루프 ─────────────────────────────────────────────────────────────────
def _blocked_state(pr: Optional[SequenceProgress], result_dir: str, recs: Sequence[Mapping[str, object]], n_steps: int) -> Optional[Dict[str, object]]:
    """포기 가능한 차단 상태만 돌려준다: (a) detected-only terminal 에 durable 증거 없음, (b) 열린 terminal 의 prefix/uid 증거 불완전,
    (c) 소비 prefix durable 결손(continue 불가). 그 외(정상 중단·미시작·복구 가능) 는 None."""
    if pr is None or not pr.opened:
        return None
    if pr.detected_uncommitted is not None and pr.open_terminal_step < 0:
        t = int(pr.detected_uncommitted["step_idx"])
        ev = durable_evidence_for_sequence(result_dir, recs, pr.sequence_id, n_steps=t + 1, include_detected=True)
        if str(t) not in ev["trial_uids"]:
            return {"state": "detected_terminal_without_durable", "step_idx": t, "evidence": {k: ev[k] for k in ("n_matched", "missing_steps")}}
        if not ev["complete"]:
            return {"state": "detected_terminal_prefix_incomplete", "step_idx": t, "evidence": {k: ev[k] for k in ("n_matched", "missing_steps")}}
        return None
    if pr.open_terminal_step >= 0:
        t = pr.open_terminal_step
        ev = durable_evidence_for_sequence(result_dir, recs, pr.sequence_id, n_steps=t + 1)
        if not ev["complete"] or pr.stored != t:
            return {"state": "open_terminal_evidence_incomplete", "step_idx": t, "evidence": {k: ev[k] for k in ("n_matched", "missing_steps")}}
        return None
    if pr.last_consumed_step >= 0:
        ev = durable_evidence_for_sequence(result_dir, recs, pr.sequence_id, n_steps=pr.last_consumed_step + 1)
        if not ev["complete"]:
            return {"state": "consumed_prefix_durable_incomplete", "step_idx": pr.last_consumed_step, "evidence": {k: ev[k] for k in ("n_matched", "missing_steps")}}
    return None


def run_dev_collection(s: SessionV3, *, confirm: Callable[[str], bool], stop_after: Optional[int] = None,
                       abandon: Optional[Mapping[int, str]] = None) -> Dict[str, object]:
    """DEV 수집: sequence 순서대로. 재개 규칙 적용. stop_after 는 테스트/부분 세션용(처리한 sequence 수).
    abandon: {sequence_id: 사유} — 사용자 결정(2026-09-09) 복구 규약 (1): 차단 상태(증거 없는/불완전한 terminal) 의 시도를 **명시적으로 포기**하고
    원장 `attempt_abandoned` 를 남긴 뒤 L0 재시작한다. 차단 상태가 아닌 sequence 에 대한 포기는 거부한다."""
    v = s.inputs
    col = s.collector
    abandon = dict(abandon or {})
    s.lock.acquire()                                              # 중복 실행 차단 — 원장에 손대기 전에
    try:
        recs = EventLedgerV3.replay(s.ledger.path)
        progress = progress_from_ledger(recs, schedule_sha256=s.ccfg.schedule_sha256)
        col.open_session(run_id=s.run_id, role=v.role, n_rows=len(v.rows))
        s._note_lock_takeover()
    except BaseException:
        s.lock.release()
        raise
    seq_ids = sorted({r.sequence_id for r in v.rows})
    done, skipped, restarted, continued, finalized, abandoned = [], [], [], [], [], []
    processed = 0
    try:
        # 포기 지시는 루프 전에 전부 검증한다(차단 상태의 시도에만 허용; 종결됨·정상 중단·미시작·없는 sequence 는 거부)
        blocked_states: Dict[int, Dict[str, object]] = {}
        for sid in abandon:
            if sid not in seq_ids:
                raise RunnerContractError(f"--abandon-attempt 의 sequence {sid} 가 schedule 에 없다")
            pr = progress.get(sid)
            if pr is not None and pr.ended:
                raise RunnerContractError(f"sequence {sid} 는 이미 종결됐다 — 포기 대상이 아니다(포기는 차단 상태의 시도에만)")
            blocked = _blocked_state(pr, s.result_dir, recs, len([r for r in v.rows if r.sequence_id == sid]))
            if blocked is None:
                raise RunnerContractError(f"sequence {sid} 는 차단 상태가 아니다(정상 중단/미시작) — --abandon-attempt 는 증거 없는·불완전한 terminal 시도에만 쓴다")
            blocked_states[sid] = blocked
        for sid in seq_ids:
            steps = [r for r in v.rows if r.sequence_id == sid]
            pr = progress.get(sid)
            if pr is not None and pr.ended:
                skipped.append(sid)
                continue
            if sid in abandon:
                blocked = blocked_states[sid]
                if not bool(confirm(f"sequence {sid} 시도를 공식 포기({abandon[sid]!r}; 차단 상태 {blocked['state']}) 하고 참외를 모두 빼고 L0 부터 재시작할까? (N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"sequence {sid} 포기 미확인 — 중단")
                col.ledger.append("attempt_abandoned", role=steps[0].role, sequence_id=sid, reason=str(abandon[sid]), run_id=s.run_id,
                                  blocked_state=blocked, policy="user_decision_20260909_recovery_contract_1")
                abandoned.append(sid); restarted.append(sid)
                col.run_sequence(steps)
                done.append(sid)
                processed += 1
                if stop_after is not None and processed >= stop_after:
                    break
                continue
            if pr is not None and pr.opened and pr.detected_uncommitted is not None and pr.open_terminal_step < 0:
                # 2-phase 복구(Codex 14:01 R4): detected 뒤 committed 원장이 없다. durable 에 현재 시도의 (run_id, trial_uid) −50 행이 있으면
                # 운영자 확인 뒤 committed 원장을 복구하고(아래 open terminal 종결로 이어짐), 없으면 자동 재실행 금지·차단(복구 규약은 사용자 결정 항목).
                det = pr.detected_uncommitted
                t = int(det["step_idx"])
                evidence = durable_evidence_for_sequence(s.result_dir, recs, sid, n_steps=t + 1, include_detected=True)
                if str(t) not in evidence["trial_uids"]:
                    raise OperatorConfirmationRequired(
                        f"sequence {sid} step {t} 의 안전 terminal 이 detected 만 기록되고 **같은 (run_id {det['run_id']}, trial_uid {det['trial_uid']})** 의 durable −50 행이 없다"
                        "(원장 commit 도 없음) — 자동 재실행/종결하지 않는다. 공식 포기·L0 재시작은 --abandon-attempt {sid}:<사유> 로만(원장 attempt_abandoned)")
                if not bool(confirm(f"sequence {sid} step {t}: 안전 terminal 이 detected 뒤 commit 기록 전에 중단됐다. durable −50 행(trial_uid {det['trial_uid']}) 이 있어 "
                                    "commit 원장을 복구할까? (N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"sequence {sid} terminal commit 복구 미확인 — 중단")
                col.ledger.append("safety_terminal", role=steps[0].role, sequence_id=sid, step_idx=t, condition=det.get("condition"),
                                  reason=det.get("reason"), terminal_kind=det.get("terminal_kind", "posture"), departure_stats=det.get("departure_stats"),
                                  penalty=det.get("penalty"), trial_uid=int(det["trial_uid"]), committed=True, recovered_by_runner=True,
                                  origin_run_id=det.get("run_id"), recovered_in_run_id=s.run_id,
                                  stored=True, terminal=True, is_censor=False, remaining_steps_structurally_unavailable=True)
                pr.open_terminal_step, pr.detected_uncommitted = t, None
                recs = EventLedgerV3.replay(s.ledger.path)
            if pr is not None and pr.opened and pr.open_terminal_step >= 0:
                # Blocker B: 안전 terminal 이 기록됐는데 종결이 없다(terminal 직후 durable/종결 기록 실패). 자동 재실행 금지 —
                # durable 에 −50 행이 있으면 운영자 확인 뒤 failed=true 로 종결해 penalty 를 보존, 없으면 명시적 복구 결정 요구.
                t = pr.open_terminal_step
                # Codex 13:31: terminal 행만이 아니라 **현재 시도의 소비 prefix 0..t 전체** 가 durable 과 일치해야 종결할 수 있다
                evidence = durable_evidence_for_sequence(s.result_dir, recs, sid, n_steps=t + 1)
                matched_steps = sorted(int(k) for k in evidence["trial_uids"])
                if str(t) not in evidence["trial_uids"]:
                    raise OperatorConfirmationRequired(
                        f"sequence {sid} step {t} 의 안전 terminal 이 원장에 있지만 durable log 에 −50 행이 없다 — 자동 재실행/종결하지 않는다. "
                        "복구 규약(이 시도를 공식 포기하고 L0 재시작하는 감사 가능한 CLI/원장 절차) 은 아직 없다 — 사용자 결정 항목")
                if not evidence["complete"] or pr.stored != t or matched_steps != list(range(t + 1)):
                    raise OperatorConfirmationRequired(
                        f"sequence {sid} 안전 terminal(step {t}) 앞 소비 prefix 증거가 불완전하다(원장 stored {pr.stored}/{t}, durable 일치 {matched_steps}, "
                        f"누락 {evidence['missing_steps']}) — 결손 성공행을 완료로 승격하지 않는다. 복구 규약은 사용자 결정 항목")
                if not bool(confirm(f"sequence {sid} 는 step {t} 에서 안전 terminal(저장됨) 뒤 종결 기록 없이 중단됐다. failed=true 로 종결해 penalty 행을 보존할까? (N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"sequence {sid} 안전 terminal 종결 미확인 — 중단")
                col.ledger.append("sequence_end", role=steps[0].role, sequence_id=sid, condition="BEHAVIOR", stored_transitions=t + 1,
                                  failed=True, finalized_by_runner=True,
                                  finalize_evidence={"reason": "open_safety_terminal", "terminal_step": t, "durable_matched": evidence["n_matched"],
                                                     "durable_trial_uids": evidence["trial_uids"], "prefix_verified": list(range(t + 1))})
                finalized.append(sid)
                continue
            if pr is not None and pr.opened and pr.last_consumed_step >= 0:
                k = pr.last_consumed_step
                if k >= len(steps) - 1:
                    # Codex R5: 모든 step 이 소비됐지만 sequence_end 가 없다 — 자동 skip 하면 보고는 complete 인데 채택표(sequence_end 필요) 는 비어
                    # buffer 와 모순된다. durable 증거(step 수만큼 stored) 가 있고 운영자가 확인하면 runner 가 명시적으로 종결한다.
                    evidence = durable_evidence_for_sequence(s.result_dir, recs, sid, n_steps=len(steps))
                    if pr.stored != len(steps) or not evidence["complete"]:
                        raise OperatorConfirmationRequired(
                            f"sequence {sid} 는 마지막 step 까지 소비됐지만 종결 기록이 없고 증거가 불완전하다(원장 stored {pr.stored}/{len(steps)}, "
                            f"durable 행 일치 {evidence['n_matched']}/{len(steps)}, 누락 step {evidence['missing_steps']}) — 자동 종결하지 않는다(L0 재시작 필요)")
                    if not bool(confirm(f"sequence {sid} 는 모든 step({len(steps)}) 이 소비·저장됐지만 sequence_end 직전에 중단됐다. "
                                        "원장·durable log 증거로 종결(sequence_end) 을 기록할까? (N 이면 중단)")):
                        raise OperatorConfirmationRequired(f"sequence {sid} 종결 미확인 — 중단")
                    col.ledger.append("sequence_end", role=steps[0].role, sequence_id=sid, condition="BEHAVIOR",
                                      stored_transitions=pr.stored, failed=False, finalized_by_runner=True,
                                      finalize_evidence={"stored_steps": pr.stored, "n_steps": len(steps), "last_consumed_step": k,
                                                         "durable_matched": evidence["n_matched"], "durable_trial_uids": evidence["trial_uids"]})
                    finalized.append(sid)
                    continue
                # Blocker A: continue 는 소비 prefix 0..k 전체가 durable (run_id, trial_uid) 와 일치할 때만 허용. 결손이면 L0 재시작만 제안.
                prefix = durable_evidence_for_sequence(s.result_dir, recs, sid, n_steps=k + 1)
                if not prefix["complete"]:
                    col.ledger.append("evidence_flush_failed", sequence_id=sid, step_idx=k, reason="continue_refused_durable_prefix_incomplete",
                                      missing_steps=prefix["missing_steps"], n_matched=prefix["n_matched"])
                    if not bool(confirm(f"sequence {sid} 는 step {k} 까지 소비됐지만 durable log 에 step {prefix['missing_steps']} 행이 없다 — 계속(continue) 은 허용하지 않는다. "
                                        "참외를 모두 빼고 L0 부터 재시작할까? (N 이면 중단)")):
                        raise OperatorConfirmationRequired(f"sequence {sid} durable prefix 결손 — 재시작 미확인, 중단")
                    restarted.append(sid)
                    col.run_sequence(steps)
                    done.append(sid)
                    processed += 1
                    if stop_after is not None and processed >= stop_after:
                        break
                    continue
                msg = (f"sequence {sid} 는 step {k} 까지 소비된 채 중단됐다(마지막 post_y {pr.last_post_y:+.4f}). "
                       f"바구니에 step {k + 1} 구성({'+'.join(steps[k + 1].cumulative_melon_ids)}) 이 실제로 있으면 계속(y), 아니면 L0 재시작(N)")
                if pr.last_post_y is not None and bool(confirm(msg)):
                    fsm = restore_fsm_for_continue(col, steps[0], len(steps), condition="BEHAVIOR", resume_step=k + 1,
                                                   carried_y=float(pr.last_post_y))
                    col.ledger.append("sequence_open", role=steps[0].role, sequence_id=sid, condition="BEHAVIOR",
                                      pair_order=steps[0].pair_order, n_steps=len(steps),
                                      order_ids=list(steps[-1].cumulative_melon_ids), anchor_y=col.config.anchor_y,
                                      resumed_from_step=k + 1)
                    resume_ack_for_step(col, steps[k + 1], recs)
                    _run_steps(col, fsm, steps, start=k + 1)
                    continued.append(sid)
                    processed += 1
                    if stop_after is not None and processed >= stop_after:
                        break
                    continue
                if not bool(confirm(f"sequence {sid} 를 참외를 모두 빼고 L0 부터 재시작할까? (N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"sequence {sid} 재개 방식 미확인 — 중단")
                restarted.append(sid)
            col.run_sequence(steps)
            done.append(sid)
            processed += 1
            if stop_after is not None and processed >= stop_after:
                break
        complete = (len(done) + len(skipped) + len(continued) + len(finalized)) == len(seq_ids)
        col.close_session(complete=complete)
    except BaseException:
        col.close_session(complete=False)
        raise
    finally:
        try:
            rebuilt = save_buffers(s)
        finally:
            s.lock.release()
    return {"schema": RUNNER_SCHEMA, "role": v.role, "run_id": s.run_id, "done": done, "skipped": skipped, "restarted": restarted,
            "continued": continued, "finalized": finalized, "abandoned": abandoned, "complete": complete, "n_buffer": len(s.buffer), "n_buffer_rebuilt": rebuilt}


def buffer_binding_manifest(spec: FeatureSpecV3) -> Dict[str, object]:
    """buffer meta 에 수집 시점의 FeatureSpec 과 g2 보고서 내용 sha 를 박는다(Codex R4). config_sha256 은 provenance 가 이미 갖는다."""
    from payload_rl.melon_train_v3 import g2_source_sha256
    return {"features": spec.meta(), "g2_source_sha256": g2_source_sha256(spec)}


def save_buffers(s: SessionV3) -> int:
    """(1) 이 run 의 buffer 를 run_id 이름으로(비어 있으면 생략, 덮어쓰기 거부), (2) 원장+durable log 에서 **완료된 sequence 의 채택 transition** 만
    골라 학습용 전체 buffer(BUFFER_NAME) 를 재구성해 저장(파생물 — 덮어써도 원본 손실 없음). 반환: 재구성 행 수."""
    if len(s.buffer) > 0:
        per_run = os.path.join(s.result_dir, f"dev_buffer_v3_{s.run_id}.npz")
        if os.path.exists(per_run):
            raise RunnerContractError(f"{per_run} 가 이미 있다 — run_id 는 결과 디렉터리 안에서 유일해야 한다")
        s.buffer.save(per_run, extra_manifest={**s.ccfg.provenance, **buffer_binding_manifest(s.spec), "role": s.inputs.role, "run_id": s.run_id, "kind": "per_run"})
    recs = EventLedgerV3.replay(s.ledger.path)
    full = rebuild_dev_buffer(s.result_dir, recs, policy_state_dim=s.spec.dim, schedule_sha256=s.ccfg.schedule_sha256)
    if len(full) > 0:
        full.save(os.path.join(s.result_dir, BUFFER_NAME),
                  extra_manifest={**s.ccfg.provenance, **buffer_binding_manifest(s.spec), "role": s.inputs.role, "kind": "rebuilt_from_ledger_and_durable_log",
                                  "derived_from": TRANSITIONS_NAME, "last_run_id": s.run_id,
                                  "rule": "sequence_end 가 있는 sequence 만; (sequence, step) 별 마지막 채택 trial(run_id, trial_uid)"})
    return len(full)


def _terminal_uid(r: Mapping[str, object]) -> int:
    """실패 기록의 trial_uid — 없으면 fail-closed(Codex 14:43 Blocker B: 실패도 정확한 (run_id, trial_uid) 로 대조)."""
    uid = r.get("trial_uid")
    if uid is None:
        raise RunnerContractError(f"{r.get('kind')} 기록(seq {r.get('sequence_id')} step {r.get('step_idx')}) 에 trial_uid 가 없다 — 정확 대조 불가")
    return int(uid)


def attempt_trials(recs: Sequence[Mapping[str, object]], sid: int, *, include_detected: bool = False) -> Dict[int, Tuple[str, int, bool]]:
    """종결 여부와 무관하게 sequence sid 의 **현재 시도**(마지막 sequence_open 이후; continue 면 prefix 유지) 의 step → (run_id, trial_uid, success)."""
    run_id = ""
    last: Dict[int, Tuple[str, int, bool]] = {}
    for r in recs:
        k = r.get("kind")
        if k == "session_header":
            run_id = str(r.get("run_id", ""))
        if r.get("sequence_id") is None or int(r["sequence_id"]) != sid:
            continue
        if k == "sequence_open":
            resume_from = r.get("resumed_from_step")
            for st in [st for st in last if resume_from is None or st >= int(resume_from)]:
                del last[st]
        elif k == "attempt_abandoned":
            last.clear()
        elif k == "trial_result" and r.get("success"):
            last[int(r["step_idx"])] = (run_id, int(r["trial_uid"]), True)
        elif k == "safety_terminal" and r.get("stored"):
            last[int(r["step_idx"])] = (str(r.get("origin_run_id") or run_id), _terminal_uid(r), False)   # 복구 commit 은 원 시도의 run_id
        elif include_detected and k == "safety_terminal_detected" and r.get("store", True):
            last[int(r["step_idx"])] = (run_id, _terminal_uid(r), False)
    return last


def durable_evidence_for_sequence(result_dir: str, recs: Sequence[Mapping[str, object]], sid: int, *, n_steps: int,
                                  include_detected: bool = False) -> Dict[str, object]:
    """finalize 전 증거(Codex 2026-09-09 재검토 R3): durable log 에 현재 시도의 step 마다 (run_id, trial_uid) 가 일치하는 행이 있어야 한다.
    원장 step_final 은 durable append **앞** 에 기록되므로 원장만으로는 증거가 아니다."""
    want = attempt_trials(recs, sid, include_detected=include_detected)
    path = os.path.join(result_dir, TRANSITIONS_NAME)
    have: Dict[int, int] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if int(row["sequence_id"]) != sid:
                    continue
                st = int(row["step_idx"]); w = want.get(st)
                if w is None:
                    continue
                rid = str((row.get("metadata") or {}).get("run_id", ""))
                if rid != w[0]:
                    continue
                if int(row["trial_uid"]) == w[1] and bool(row.get("success")) == bool(w[2]):        # 정확한 trial_uid + success 일치
                    have[st] = int(row["trial_uid"])
    missing = [st for st in range(n_steps) if st not in have]
    return {"complete": not missing and len(want) == n_steps, "n_matched": len(have), "missing_steps": missing,
            "trial_uids": {str(k): v for k, v in sorted(have.items())}}


def accepted_trials(recs: Sequence[Mapping[str, object]]) -> Dict[Tuple[int, int], Tuple[str, int, bool]]:
    """원장에서 (sequence, step) → (run_id, trial_uid, success) 채택표. 완료(sequence_end) 된 sequence 만; 재시작·계속으로 여러 시도가 있으면 마지막 시도.
    안전 terminal(저장되는 실패) 도 **정확한 trial_uid** 로 success=False 행과 매칭한다(Codex 14:43 Blocker B)."""
    run_id = ""
    last: Dict[Tuple[int, int], Tuple[str, int, bool]] = {}
    ended: Dict[int, bool] = {}
    for r in recs:
        k = r.get("kind")
        if k == "session_header":
            run_id = str(r.get("run_id", ""))
        elif k == "sequence_open":
            sid = int(r["sequence_id"])
            ended[sid] = False
            # Codex R4: L0 재시작(resumed_from_step 없음) 은 과거 채택표를 끊고, continue 는 검증된 prefix(< resumed_from_step) 만 남긴다
            resume_from = r.get("resumed_from_step")
            for key in [key for key in last if key[0] == sid]:
                if resume_from is None or key[1] >= int(resume_from):
                    del last[key]
        elif k == "attempt_abandoned":
            for key in [key for key in last if key[0] == int(r["sequence_id"])]:
                del last[key]
        elif k == "trial_result" and r.get("success"):
            last[(int(r["sequence_id"]), int(r["step_idx"]))] = (run_id, int(r["trial_uid"]), True)
        elif k == "safety_terminal" and r.get("stored"):
            last[(int(r["sequence_id"]), int(r["step_idx"]))] = (str(r.get("origin_run_id") or run_id), _terminal_uid(r), False)
        elif k == "sequence_end":
            ended[int(r["sequence_id"])] = True
    return {key: val for key, val in last.items() if ended.get(key[0])}


def rebuild_dev_buffer(result_dir: str, recs: Sequence[Mapping[str, object]], *, policy_state_dim: int, schedule_sha256: str) -> MelonReplayBufferV2:
    import numpy as np
    from payload_rl.melon_buffer import MelonTransition
    accepted = accepted_trials(recs)
    buf = MelonReplayBufferV2(policy_state_dim, schedule_sha256)
    path = os.path.join(result_dir, TRANSITIONS_NAME)
    if not os.path.exists(path):
        return buf
    picked: Dict[Tuple[int, int], dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["sequence_id"]), int(row["step_idx"]))
            want = accepted.get(key)
            if want is None:
                continue
            rid = str((row.get("metadata") or {}).get("run_id", ""))
            if rid != want[0]:
                continue
            if int(row["trial_uid"]) != want[1] or bool(row.get("success")) != bool(want[2]):
                continue
            picked[key] = row                                   # 같은 채택 키가 두 번 나오면 마지막 기록
    for key in sorted(picked):
        row = picked[key]
        buf.push(MelonTransition(
            raw_state=np.asarray(row["raw_state"], dtype=np.float32), selected_policy_state=np.asarray(row["selected_policy_state"], dtype=np.float32),
            policy_action_delta_y=row["policy_action_delta_y"], physical_delta_3d=tuple(row["physical_delta_3d"]), reward=row["reward"],
            raw_reward=row["raw_reward"], actual_next_raw_state=np.asarray(row["actual_next_raw_state"], dtype=np.float32),
            actual_next_policy_state=np.asarray(row["actual_next_policy_state"], dtype=np.float32), sequence_done=row["sequence_done"],
            sequence_id=row["sequence_id"], step_idx=row["step_idx"], trial_uid=row["trial_uid"], pre_y=row["pre_y"], post_y=row["post_y"],
            behavior_target_y=row["behavior_target_y"], success=row["success"], reason=row["reason"], schedule_sha256=row["schedule_sha256"],
            d_lateral=row["d_lateral"], metadata=row.get("metadata") or {}))
    return buf


def _run_steps(col: MelonCollectorV3, fsm, steps: Sequence[SequenceStepV3], *, start: int, max_retries: int = 3) -> None:
    """run_sequence 의 루프를 임의 시작 step 부터(재개용). run_sequence 와 같은 재시도·종료 규칙."""
    from payload_rl.melon_collect_v2 import MeasurementFailure, SetParamFailure
    from payload_rl.melon_collect_v3 import ActionRejected, PendingCompletionRequired
    index, retries = start, 0
    while index < len(steps):
        step = steps[index]
        nxt = steps[index + 1] if index + 1 < len(steps) else None
        try:
            report = col.run_step(fsm, step, nxt, condition="BEHAVIOR")
        except PendingCompletionRequired:
            raise
        except ActionRejected:
            raise OperatorConfirmationRequired(f"sequence {step.sequence_id} step {step.step_idx}: 제안 행동이 범위 밖 — clip 하지 않고 중단")
        except (MeasurementFailure, SetParamFailure):
            retries += 1
            if retries > max_retries:
                raise OperatorConfirmationRequired(f"step {step.step_idx} 재시도 {max_retries}회 초과")
            continue
        if report.outcome.terminal:
            break
        if report.outcome.consumed:
            retries = 0
            index += 1
    col.ledger.append("sequence_end", role=steps[0].role, sequence_id=steps[0].sequence_id, condition="BEHAVIOR",
                      stored_transitions=fsm.stored_transitions, failed=fsm.phase is Phase.SEQUENCE_FAILED)


def run_paired_eval(s: SessionV3, *, confirm: Callable[[str], bool], stop_after: Optional[int] = None) -> Dict[str, object]:
    """MIXED/UNSEEN 짝 평가. 완료 order 건너뜀; 중단된 order 는 L0 재시작만(B/C 두 chain 복원은 하지 않는다)."""
    v = s.inputs
    if v.role not in (ROLE_MIXED, ROLE_UNSEEN):
        raise RunnerContractError("짝 평가는 MIXED/UNSEEN 에만")
    arms_needed = sorted({a for r in v.rows for a in r.pair_order if a != "B"})
    missing = [a for a in arms_needed if a not in s.collector.policies]
    if missing:
        raise RunnerContractError(f"schedule 의 팔 {arms_needed} 중 {missing} 의 행동 콜러블이 없다(C=ensemble, G=GP manifest) — 짝 평가를 시작할 수 없다")
    col = s.collector
    s.lock.acquire()                                              # 중복 실행 차단
    try:
        recs = EventLedgerV3.replay(s.ledger.path)
        progress = progress_from_ledger(recs, schedule_sha256=s.ccfg.schedule_sha256)
        col.open_session(run_id=s.run_id, role=v.role, n_rows=len(v.rows))
        s._note_lock_takeover()
    except BaseException:
        s.lock.release()
        raise
    ev = PairedEvaluatorV3(col)
    seq_ids = sorted({r.sequence_id for r in v.rows})
    done, skipped, restarted, finalized = [], [], [], []
    processed = 0
    try:
        for sid in seq_ids:
            rows = [r for r in v.rows if r.sequence_id == sid]
            pr = progress.get(sid)
            if pr is not None and pr.ended:
                skipped.append(sid)
                continue
            if pr is not None and pr.opened and pr.detected_uncommitted is not None and pr.open_terminal_step < 0:
                # 규약 (2)(사용자 결정 2026-09-09): 평가 intent(store=False, durable 없음) → 운영자 확인 뒤 commit 을 복구하고 아래 확정 종결로 이어간다. 자동 재실행 없음.
                det = pr.detected_uncommitted
                if not bool(confirm(f"order {sid} step {det['step_idx']} 팔 {det.get('condition')} 의 안전 terminal({det.get('terminal_kind')}) 이 detected 만 기록되고 commit 이 없다. "
                                    "commit 을 복구하고 이 order 를 해당 팔 실패로 확정 종결할까? (N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"order {sid} 평가 terminal 복구 미확인 — 중단")
                col.ledger.append("safety_terminal", role=rows[0].role, sequence_id=sid, step_idx=int(det["step_idx"]), condition=det.get("condition"),
                                  reason=det.get("reason"), terminal_kind=det.get("terminal_kind", "posture"), departure_stats=det.get("departure_stats"),
                                  penalty=det.get("penalty"), trial_uid=int(det["trial_uid"]), committed=True, recovered_by_runner=True,
                                  origin_run_id=det.get("run_id"), recovered_in_run_id=s.run_id,
                                  stored=False, terminal=True, is_censor=False, remaining_steps_structurally_unavailable=True)
                ct = {"step_idx": int(det["step_idx"]), "condition": det.get("condition"), "terminal_kind": det.get("terminal_kind", "posture"),
                      "trial_uid": det.get("trial_uid"), "run_id": det.get("run_id")}
                pr.committed_eval_terminal_unclosed = ct
                pr.eval_terminals_unclosed.append(ct)
                pr.detected_uncommitted = None
                recs = EventLedgerV3.replay(s.ledger.path)
            if pr is not None and pr.opened and pr.eval_terminals_unclosed:
                # 규약 (2): committed 평가 terminal 뒤 종결 없이 중단된 order 는 **해당 팔(들) 실패로 확정 종결**, 남은 stage 재실행 없음.
                # 한 order 에 팔별 복수 terminal 이 유효한 상태(terminal 뒤 다른 팔은 계속) — 전부 보존한다(Codex 16:10 R1).
                terms = list(pr.eval_terminals_unclosed)
                desc = ", ".join(f"step {t['step_idx']} 팔 {t.get('condition')}({t.get('terminal_kind')})" for t in terms)
                if not bool(confirm(f"order {sid} 는 안전 terminal [{desc}] 이 commit 된 채 종결 없이 중단됐다. "
                                    "이 order 를 해당 팔(들) 실패로 확정 종결할까? (재실행 없음; N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"order {sid} 확정 종결 미확인 — 중단")
                _finalize_eval_order_after_terminal(col, rows, recs, terms)
                finalized.append(sid)
                continue
            if pr is not None and pr.opened:
                if not bool(confirm(f"order {sid} 는 중단됐다 — 참외를 모두 빼고 L0 부터 재시작할까? (N 이면 중단)")):
                    raise OperatorConfirmationRequired(f"order {sid} 재시작 미확인 — 중단")
                restarted.append(sid)
            ev.run_order(rows)
            done.append(sid)
            processed += 1
            if stop_after is not None and processed >= stop_after:
                break
        complete = (len(done) + len(skipped) + len(finalized)) == len(seq_ids)
        col.close_session(complete=complete)
    except BaseException:
        col.close_session(complete=False)
        raise
    finally:
        s.lock.release()
    return {"schema": RUNNER_SCHEMA, "role": v.role, "run_id": s.run_id, "done": done, "skipped": skipped, "restarted": restarted,
            "finalized": finalized, "complete": complete, "n_stages": len(ev.stages)}


def _finalize_eval_order_after_terminal(col: MelonCollectorV3, rows: Sequence[SequenceStepV3], recs: Sequence[Mapping[str, object]],
                                        terminals: Sequence[Mapping[str, object]]) -> None:
    """평가 order 확정 종결(규약 2, 복수 terminal 지원): terminal 이 있는 stage 에 pair_stage 가 없으면 runner 가 합성 — 그 stage 의 terminal 팔 = safety_terminal,
    그 전 stage 에서 이미 죽은 팔 = structurally_unavailable, 같은 stage 에서 trial_result 로 끝난 팔 = ok(값), 나머지 = not_run_after_crash.
    sequence_end(failed=true, arms_failed=[모든 terminal 팔]) 를 기록한다. 남은 stage 는 기록하지 않는다(재실행 없음·상태 미상)."""
    from payload_rl.melon_eval_v3 import _arm_rec
    sid = rows[0].sequence_id
    order = rows[0].pair_order or "BC"
    terms = sorted(({"step_idx": int(t["step_idx"]), "arm": str(t.get("condition"))} for t in terminals), key=lambda d: (d["step_idx"], d["arm"]))
    arms_failed = sorted({t["arm"] for t in terms})
    first_dead = {}
    for t in terms:
        first_dead.setdefault(t["arm"], t["step_idx"])
    stages_with_terminal = sorted({t["step_idx"] for t in terms})
    synthesized = []
    for tstep in stages_with_terminal:
        if any(r.get("kind") == "pair_stage" and int(r["sequence_id"]) == sid and int(r["step_idx"]) == tstep for r in recs):
            continue
        step = [r for r in rows if r.step_idx == tstep][0]
        arms = {}
        for a in order:
            if first_dead.get(a) == tstep:
                arms[a] = _arm_rec("safety_terminal", None, None)
            elif a in first_dead and first_dead[a] < tstep:
                arms[a] = _arm_rec("structurally_unavailable", None, None)
            else:
                res = [r for r in recs if r.get("kind") == "trial_result" and int(r["sequence_id"]) == sid and int(r["step_idx"]) == tstep
                       and r.get("condition") == a and r.get("success")]
                arms[a] = _arm_rec("ok", float(res[-1]["signed_bias_m"]), float(res[-1].get("d_lat_rms_m", float("nan")))) if res else _arm_rec("not_run_after_crash", None, None)
        b, c = arms.get("B", _arm_rec()), arms.get("C", _arm_rec())
        col.ledger.append("pair_stage", role=step.role, sequence_id=sid, step_idx=tstep, pair_order=order, arms=arms,
                          b_status=b["status"], c_status=c["status"], b_bias=b["bias"], c_bias=c["bias"], b_rms=b["rms"], c_rms=c["rms"],
                          complete=False, mass_label=step.mass_label, group_order=step.group_order, synthesized_by_runner=True,
                          synthesis_reason="committed_eval_terminal_unclosed")
        synthesized.append(tstep)
    last_t = max(stages_with_terminal)
    col.ledger.append("sequence_end", role=rows[0].role, sequence_id=sid, condition="PAIR", stored_transitions=0, failed=True, arms_failed=arms_failed,
                      finalized_by_runner=True, finalize_evidence={"reason": "committed_eval_terminal_unclosed", "terminals": terms, "arms_failed": arms_failed,
                                                                   "synthesized_stages": synthesized,
                                                                   "remaining_stages_not_rerun": [r.step_idx for r in rows if r.step_idx > last_t],
                                                                   "policy": "user_decision_20260909_recovery_contract_2"})


TRAINING_MANIFEST_SCHEMA = "payload_rl.melon_frozen_training_artifacts.v3"


def _tm_body_sha256(doc: Mapping[str, object]) -> str:
    body = {k: v for k, v in doc.items() if k != "training_manifest_sha256"}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def freeze_training_artifacts(*, config: ConfigV3, registry_path: str, split_path: str, dev_buffer_path: str,
                              dev_schedule_path: str, dev_schedule_manifest_path: str, ensemble_manifest_path: str = "", gp_manifest_path: str = "",
                              arms: Sequence[str] = ()) -> Dict[str, object]:
    """평가 전에 C/G 산출물을 **이 실험**(DEV buffer·DEV schedule·split/registry/config/feature) 에 묶는 frozen training manifest (Codex R3).

    자기 선언 hash 를 믿지 않는다: 파일 hash 를 다시 계산해 산출물 manifest 의 dataset/schedule 선언과 대조하고, buffer meta 의
    config/feature 결합도 검사한다. 어느 하나라도 어긋나면 만들지 않는다.
    """
    from payload_rl.melon_buffer import MelonReplayBufferV2
    from payload_rl.melon_train_v3 import assert_buffer_bound_to_config, feature_binding
    # DEV schedule 은 verify_inputs 를 그대로 통과해야 한다(manifest 대조·artifact 검증·config seed 결정론 재생성·72행 pin) — 행 hash 자기일관성만으로는 부족(Codex 13:03)
    dev_v = verify_inputs(config=config, registry_path=registry_path, split_path=split_path, schedule_path=dev_schedule_path,
                          schedule_manifest_path=dev_schedule_manifest_path, role=ROLE_DEV)
    reg, split = dev_v.reg, dev_v.split
    spec = feature_spec_for_config(config)
    _, meta = MelonReplayBufferV2.load(dev_buffer_path)
    if {str((md or {}).get("role")) for md in (meta.get("metadata") or [])} - {"DEV"}:
        raise RunnerContractError("DEV 외 role 이 학습 buffer 에 있다")
    binding = assert_buffer_bound_to_config(meta, config_sha256=config.sha256, spec=spec)
    if str(meta.get("registry_sha256", "")) != split.registry_sha256 or str(meta.get("split_sha256", "")) != split.manifest()["split_sha256"]:
        raise RunnerContractError("DEV buffer 의 registry/split 지문이 현재 registry/split 과 다르다")
    dev_buffer_sha = sha256_file(dev_buffer_path)
    dev_sched_rows_sha = dev_v.schedule_sha256
    if str(meta.get("schedule_sha256", "")) != dev_sched_rows_sha:
        raise RunnerContractError(f"DEV buffer 의 schedule 지문 {str(meta.get('schedule_sha256', ''))[:12]} ≠ DEV schedule CSV 행 hash {dev_sched_rows_sha[:12]}")
    arms = tuple(arms) if arms else tuple(str(a) for a in config.design.get("arms", ()))
    arts: Dict[str, object] = {}
    if "C" in arms:
        if not ensemble_manifest_path:
            raise RunnerContractError("arms 에 C 가 있다 — ensemble manifest 가 필요하다")
        from payload_rl.melon_policy1d_v3 import load_ensemble
        _, em = load_ensemble(ensemble_manifest_path)
        if em.get("dataset_sha256") != dev_buffer_sha or em.get("schedule_sha256") != dev_sched_rows_sha:
            raise RunnerContractError("C ensemble 의 dataset/schedule 선언이 이 DEV buffer/schedule 의 실제 hash 와 다르다")
        if feature_binding(em.get("features") or {}) != binding["features"]:
            raise RunnerContractError("C ensemble 의 features 가 DEV buffer/현재 spec 과 다르다")
        arts["ensemble"] = {"path": os.path.abspath(ensemble_manifest_path), "manifest_sha256": sha256_file(ensemble_manifest_path),
                            "member_sha256": list(em.get("member_sha256") or []), "dataset_sha256": em.get("dataset_sha256"),
                            "schedule_sha256": em.get("schedule_sha256")}
    if "G" in arms:
        if not gp_manifest_path:
            raise RunnerContractError("arms 에 G 가 있다 — GP manifest 가 필요하다")
        from payload_rl.melon_gp_baseline_v3 import load_gp_response
        _, gm = load_gp_response(gp_manifest_path)
        if gm.get("dataset_sha256") != dev_buffer_sha or gm.get("schedule_sha256") != dev_sched_rows_sha:
            raise RunnerContractError("G GP 의 dataset/schedule 선언이 이 DEV buffer/schedule 의 실제 hash 와 다르다")
        if feature_binding(gm.get("features") or {}) != binding["features"]:
            raise RunnerContractError("G GP 의 features 가 DEV buffer/현재 spec 과 다르다")
        arts["gp"] = {"path": os.path.abspath(gp_manifest_path), "manifest_sha256": sha256_file(gp_manifest_path),
                      "model_sha256": gm.get("model_sha256"), "dataset_sha256": gm.get("dataset_sha256"), "schedule_sha256": gm.get("schedule_sha256"),
                      "fit": gm.get("fit")}
    doc: Dict[str, object] = {"schema": TRAINING_MANIFEST_SCHEMA, "arms": list(arms), "config_sha256": config.sha256,
                              "registry_sha256": split.registry_sha256, "split_sha256": split.manifest()["split_sha256"],
                              "dev_buffer_path": os.path.abspath(dev_buffer_path), "dev_buffer_sha256": dev_buffer_sha,
                              "dev_schedule_path": os.path.abspath(dev_schedule_path), "dev_schedule_sha256": dev_sched_rows_sha,
                              "dev_schedule_csv_sha256": dev_v.schedule_file_sha256, "dev_schedule_manifest_sha256": dev_v.schedule_manifest_sha256,
                              "dev_schedule_verified": {"by": "verify_inputs(role=DEV)", "n_rows": len(dev_v.rows), "regenerated_from_config_seeds": True,
                                                        "panel_repeats": int(config.design["dev_panel_repeats"])},
                              "features": binding["features"],
                              "g2_source_sha256": binding["g2_source_sha256"], "artifacts": arts, "frozen": True,
                              "rule": "MIXED/UNSEEN 결과를 보고 어떤 산출물도 바꾸지 않는다"}
    doc["training_manifest_sha256"] = _tm_body_sha256(doc)
    return doc


def feature_spec_for_config(config: ConfigV3) -> FeatureSpecV3:
    g2 = str(config.design.get("g2_report_path") or "").strip()
    return spec_from_g2_v3(g2) if g2 else fallback_spec()


def verify_training_manifest(path: str, v: VerifiedInputs, *, ensemble_manifest_path: str = "", gp_manifest_path: str = "") -> Dict[str, object]:
    """평가 세션 시작 전: frozen training manifest 가 (1) 본문 hash 일치 (2) 현재 config/registry/split/feature 와 일치 (3) 넘겨받은 산출물
    파일의 **실제 hash** 가 manifest 에 기록된 것과 일치 — 를 모두 만족해야 한다. 아니면 시작하지 않는다."""
    from payload_rl.melon_train_v3 import feature_binding
    with open(path, encoding="utf-8") as fh:
        tm = json.load(fh)
    if tm.get("schema") != TRAINING_MANIFEST_SCHEMA:
        raise RunnerContractError(f"training manifest schema {tm.get('schema')!r}")
    if _tm_body_sha256(tm) != tm.get("training_manifest_sha256"):
        raise RunnerContractError("training manifest 본문 hash 불일치 — 변조/부분 수정")
    if tm.get("config_sha256") != v.cfg.sha256:
        raise RunnerContractError("training manifest 의 config sha 가 현재 config 와 다르다")
    if tm.get("registry_sha256") != v.split.registry_sha256 or tm.get("split_sha256") != v.split.manifest()["split_sha256"]:
        raise RunnerContractError("training manifest 의 registry/split 지문이 현재 입력과 다르다")
    if feature_binding(tm.get("features") or {}) != feature_binding(feature_spec(v).meta()):
        raise RunnerContractError("training manifest 의 features 가 이 세션의 FeatureSpec 과 다르다")
    arms_needed = sorted({a for r in v.rows for a in r.pair_order if a != "B"})
    arts = tm.get("artifacts") or {}
    if "C" in arms_needed:
        if "ensemble" not in arts or not ensemble_manifest_path:
            raise RunnerContractError("schedule 에 C 가 있는데 training manifest/인자에 ensemble 이 없다")
        if sha256_file(ensemble_manifest_path) != arts["ensemble"]["manifest_sha256"]:
            raise RunnerContractError("--ensemble-manifest 파일 hash 가 training manifest 에 동결된 값과 다르다")
    if "G" in arms_needed:
        if "gp" not in arts or not gp_manifest_path:
            raise RunnerContractError("schedule 에 G 가 있는데 training manifest/인자에 gp 가 없다")
        if sha256_file(gp_manifest_path) != arts["gp"]["manifest_sha256"]:
            raise RunnerContractError("--gp-manifest 파일 hash 가 training manifest 에 동결된 값과 다르다")
    return {"training_manifest_sha256": tm["training_manifest_sha256"], "training_manifest_path": os.path.abspath(path),
            "dev_buffer_sha256": tm.get("dev_buffer_sha256"), "dev_schedule_sha256": tm.get("dev_schedule_sha256")}


def load_policy_from_gp(manifest_path: str, *, bounds: ResidualBoundsV3, spec: FeatureSpecV3,
                        expected_dataset_sha256: Optional[str] = None, expected_schedule_sha256: Optional[str] = None):
    """G 팔: GP 응답모형 manifest → 1-step 탐욕 제어기(호출 가능 객체; last_choice 진단 노출) + provenance 지문.
    features 가 spec 과 다르면 거부. expected_* 가 주어지면(frozen training manifest) dataset/schedule 선언도 대조한다."""
    from payload_rl.melon_gp_baseline_v3 import GpContractError, GpGreedyController, load_gp_response
    model, m = load_gp_response(manifest_path)
    feats = m.get("features") or {}
    if list(feats.get("feature_indices", [])) != list(spec.indices) or list(feats.get("feature_names", [])) != list(spec.names):
        raise RunnerContractError("GP manifest 의 features 가 이 세션의 FeatureSpec 과 다르다 — G 는 C 와 같은 입력이어야 한다")
    if expected_dataset_sha256 and m.get("dataset_sha256") != expected_dataset_sha256:
        raise RunnerContractError("GP 가 학습된 DEV buffer 지문이 frozen training manifest 와 다르다")
    if expected_schedule_sha256 and m.get("schedule_sha256") != expected_schedule_sha256:
        raise RunnerContractError("GP 가 학습된 DEV schedule 지문이 frozen training manifest 와 다르다")
    if "carried_y" not in spec.names:
        raise GpContractError("FeatureSpec 에 carried_y 가 없어 G 제어기가 현재 y 를 읽을 수 없다")
    ctl = GpGreedyController(model, bounds=bounds, carried_index=list(spec.names).index("carried_y"))
    return ctl, {"gp_manifest_sha256": sha256_file(manifest_path), "gp_model_sha256": m.get("model_sha256"),
                 "gp_dataset_sha256": m.get("dataset_sha256"), "gp_training_schedule_sha256": m.get("schedule_sha256"),
                 "gp_controller": ctl.manifest()["rule"]}


def load_policy_from_ensemble(manifest_path: str, *, expected_schedule_sha256_of_training: Optional[str] = None,
                              expected_dataset_sha256: Optional[str] = None):
    """학습된 C ensemble → 정책 콜러블(정규화 포함). manifest 의 dataset/schedule 지문을 돌려주어 provenance 에 잇는다."""
    import numpy as np
    from payload_rl.melon_policy1d_v3 import load_ensemble
    ens, em = load_ensemble(manifest_path)
    if expected_schedule_sha256_of_training and em.get("schedule_sha256") != expected_schedule_sha256_of_training:
        raise RunnerContractError("ensemble 이 학습된 DEV schedule 지문이 기대값과 다르다")
    if expected_dataset_sha256 and em.get("dataset_sha256") != expected_dataset_sha256:
        raise RunnerContractError("ensemble 이 학습된 DEV buffer 지문이 frozen training manifest 와 다르다")
    mean = np.asarray(em["normalization"]["mean"], np.float32)
    std = np.asarray(em["normalization"]["std"], np.float32)

    def policy(state):
        return float(ens.delta_y((np.asarray(state, np.float32) - mean) / std))
    return policy, {"ensemble_manifest_sha256": sha256_file(manifest_path), "ensemble_dataset_sha256": em.get("dataset_sha256"),
                    "ensemble_training_schedule_sha256": em.get("schedule_sha256")}
