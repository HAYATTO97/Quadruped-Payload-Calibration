#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 테스트 공용 합성 fixture — **실측이 아닌** 가짜 질량/물리값. 실험에 쓰지 않는다.

모든 물리값은 테스트 전용 표식(`SYNTHETIC`)을 달고 있으며, 실제 config(`melon_sequence_v3.yaml`) 는
비어 있어야 한다(READY=NO 가 정상). 여기 값은 코드 경로를 통과시키기 위한 것뿐이다.
"""
import copy
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (os.path.join(ROOT, "payload_rl"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from payload_rl.melon_registry_v3 import MELON_IDS, SCHEMA as REG_SCHEMA  # noqa: E402
from payload_rl.melon_config_v3 import SCHEMA as CFG_SCHEMA  # noqa: E402

SYNTHETIC = "SYNTHETIC_TEST_FIXTURE_NOT_MEASURED"
FAKE_SHA = hashlib.sha256(b"synthetic-provenance").hexdigest()

# 16개 가짜 중앙값(g): 정렬 시 동률 없이 퍼지게
_FAKE_MASSES_G = [251.0, 263.0, 270.0, 277.0, 284.0, 291.0, 298.0, 305.0,
                  312.0, 319.0, 326.0, 333.0, 340.0, 347.0, 354.0, 361.0]


def synthetic_registry_dict(resolution_g: float = 0.1, *, break_id: str = "", extra_round: bool = False):
    melons = {}
    for mid, m in zip(MELON_IDS, _FAKE_MASSES_G):
        rounds = [[m - 0.1, m, m + 0.1]]           # 범위 0.2 = 2×0.1 → 채택
        if mid == break_id:
            rounds = [[m - 1.0, m, m + 1.0]]       # 범위 2.0 > 0.2 → 미채택
            if extra_round:
                rounds.append([m - 0.1, m + 0.05, m + 0.1])   # 두 번째 round 채택
        melons[mid] = {"rounds": rounds}
    return {"schema": REG_SCHEMA, "note": SYNTHETIC,
            "scale": {"scale_id": "SYNTH-SCALE", "unit": "g", "resolution_g": resolution_g,
                      "zero_check_time": "2026-01-01T00:00:00+0900"},
            "melons": melons}


SYNTH_B_PATH = "/tmp/synthetic_b.json"
SYNTH_COMM_PATH = "/tmp/synthetic_commissioning.json"


def _write_json_sha(path: str, body: dict) -> str:
    data = json.dumps(body, ensure_ascii=False, sort_keys=True, indent=1).encode()
    if not (os.path.exists(path) and open(path, "rb").read() == data):
        with open(path, "wb") as fh:
            fh.write(data)
    return hashlib.sha256(data).hexdigest()


def synthetic_artifacts(physical_wo_comm: dict, design: dict) -> tuple:
    """runner 가 실제로 열어 검증하는 두 artifact 의 합성본(SYNTHETIC 표식). (fixed_b_sha, commissioning_sha)."""
    from payload_rl import melon_config_v3 as C
    from payload_rl import melon_registry_v3 as R
    b_sha = _write_json_sha(SYNTH_B_PATH, {"schema": "synthetic_fixed_b_provenance", "note": SYNTHETIC,
                                           "sensitivity": {"recovered_all_frames": {"y_star_m": physical_wo_comm["fixed_b_anchor_y"], "kind": "root", "n": 72,
                                                                                    "available": True}}})
    # 테스트들은 registry 를 json.dump(기본 포맷) 으로 파일에 쓰고 load_registry_v3 는 **파일 sha** 를 registry_sha256 으로 쓴다 → 같은 바이트로 계산
    reg_dict = synthetic_registry_dict()
    reg_file_sha = hashlib.sha256(json.dumps(reg_dict).encode()).hexdigest()
    reg = R.parse_registry_v3(reg_dict, source_path="<synthetic>", source_sha256=reg_file_sha); split = R.split_stratified(reg, design["split_seed"])
    # core sha 는 fixed_b_provenance(실제 b_sha) 를 포함하고 commissioning 필드만 비운 config 의 지문이다 — 최종 config 와 같은 순서로 채운다
    core = {**physical_wo_comm, "fixed_b_provenance": {"path": SYNTH_B_PATH, "sha256": b_sha}}
    raw = {"schema": CFG_SCHEMA, "physical": {**core, "commissioning_manifest": {"path": "", "sha256": ""}}, "design": design, "note": SYNTHETIC}
    body = {"schema": "payload_rl.melon_commissioning_manifest.v3", "recorded_at": "2026-01-01T00:00:00+09:00", "operator": "synthetic",
            "registry_sha256": split.registry_sha256, "split_sha256": split.manifest()["split_sha256"], "config_sha256": C.core_sha256_of_raw(raw),
            "config_binding": "core_sha256 (physical.commissioning_manifest excluded)",
            "stages": [{"n_melons": 0, "total_added_g": 0.0, "y": -0.028, "max_roll_deg": 0.5, "max_pitch_deg": 1.0},
                       {"n_melons": 12, "total_added_g": 4800.0, "y": -0.028, "max_roll_deg": 1.5, "max_pitch_deg": 2.0}],
            "verdict": "pass", "note": SYNTHETIC, "disclaimer": "synthetic"}
    body["manifest_sha256"] = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    c_sha = _write_json_sha(SYNTH_COMM_PATH, body)
    return b_sha, c_sha


def synthetic_config_dict(*, ready: bool = True):
    physical = {
        "fixed_b_anchor_y": -0.028, "fixed_b_provenance": {"path": SYNTH_B_PATH, "sha256": FAKE_SHA},
        "behavior_target_y_grid": [-0.05, -0.04, -0.03, -0.02, -0.01],
        "absolute_y_min": -0.06, "absolute_y_max": 0.0, "delta_y_limit": 0.02,
        "max_melon_count": 13, "mass_caps_enforced": True, "max_added_mass_kg": 5.0, "max_total_logged_mass_kg": 15.0,
        "logging_base_true_mass_kg": 9.0,
        "hard_abort_roll_deg": 4.0, "hard_abort_pitch_deg": 4.0, "imu_stale_s": 0.5,
        "marker_stale_s": 0.9, "min_marker_frames_forward": 14, "max_d_lateral_m": 0.5,
        "lateral_departure_consecutive_frames": 3, "lateral_departure_min_duration_s": 0.3,
        "commissioning_manifest": {"path": SYNTH_COMM_PATH, "sha256": FAKE_SHA},
    }
    if not ready:
        physical = {k: (None if not isinstance(v, (dict, list)) else ({"path": "", "sha256": ""} if isinstance(v, dict) else []))
                    for k, v in physical.items()}
    design = {"split_seed": 20260903, "dev_order_seed": 20260904, "dev_target_seed": 20260905, "dev_panel_repeats": 1, "corridor_half_width_m": 0.25,
              "mixed_perm_seed": 20260906, "unseen_row_seed": 20260907, "arms": ["B", "G", "C"],
              "fixed_offset_x": 0.0, "fixed_declared_mass_kg": 8.0,
              "gamma_primary": 0.9, "gamma_sensitivity": 0.95, "seeds": [0, 1, 2, 3, 4],
              "hidden": 16, "steps": 30, "batch_size": 16, "rl_term_scale": 1.0, "bc_loss_coef": 1.0,
              "safety_penalty_reward": -50.0, "g2_report_path": "",
              # 합성 테스트 전용 reward 선택 — 실제 결정은 사용자 (Codex 15:48 HOLD). 실제 yaml 은 null.
              "reward": ({"kind": "rms2", "alpha": None, "beta": None, "soft_rms_m": None, "boundary_coeff": None}
                         if ready else {"kind": None, "alpha": None, "beta": None, "soft_rms_m": None, "boundary_coeff": None})}
    if ready:
        core = {k: v for k, v in physical.items() if k != "commissioning_manifest"}
        b_sha, c_sha = synthetic_artifacts(core, design)
        physical["fixed_b_provenance"] = {"path": SYNTH_B_PATH, "sha256": b_sha}
        physical["commissioning_manifest"] = {"path": SYNTH_COMM_PATH, "sha256": c_sha}
    return {"schema": CFG_SCHEMA, "physical": physical, "design": design, "note": SYNTHETIC}


def deep(d):
    return copy.deepcopy(d)


def buffer_binding_manifest(cfg, spec=None):
    """학습 CLI 의 buffer↔config/feature 결합 검사(Codex 09-09 R4) 를 통과하는 extra_manifest 조각 — runner.save_buffers 가 실제로 넣는 것과 같다."""
    from payload_rl.melon_features_v3 import fallback_spec
    from payload_rl.melon_train_v3 import g2_source_sha256
    spec = spec or fallback_spec()
    return {"config_sha256": cfg.sha256, "features": spec.meta(), "g2_source_sha256": g2_source_sha256(spec)}
