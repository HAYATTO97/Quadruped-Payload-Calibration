#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 단계 1: registry(triplicate/분해능/누락/NaN/중복), 무게 층화 분할 기본, Williams, DEV schedule fail-closed,
config READY 게이트. 분할·DEV/MIXED/UNSEEN 상세는 test_melon_v3_amendment.py. 합성 fixture 만 사용(실측 없음)."""
import json
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

from melon_v3_fixtures import (deep, synthetic_config_dict,             # noqa: E402
                               synthetic_registry_dict)
from payload_rl import melon_registry_v3 as R                           # noqa: E402
from payload_rl import melon_sequence_v3 as S                           # noqa: E402
from payload_rl import melon_config_v3 as C                             # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {fn.__name__}")


def test_registry_parse_and_adopt_round():
    reg = R.parse_registry_v3(synthetic_registry_dict())
    assert len(reg.melons) == 16 and reg.melons["M01"].adopted_round == 0
    assert abs(reg.melons["M01"].mass_g - 251.0) < 1e-9
    # 첫 round 범위 초과 → 거부, round 추가 시 두 번째 round 채택(이전 round 보존)
    _raises(R.RegistryError, R.parse_registry_v3, synthetic_registry_dict(break_id="M05"))
    reg2 = R.parse_registry_v3(synthetic_registry_dict(break_id="M05", extra_round=True))
    assert reg2.melons["M05"].adopted_round == 1 and len(reg2.melons["M05"].rounds) == 2


def test_registry_rejects_missing_duplicate_nan_unit():
    d = synthetic_registry_dict(); del d["melons"]["M16"]
    _raises(R.RegistryError, R.parse_registry_v3, d)
    d = synthetic_registry_dict(); d["melons"]["M99"] = d["melons"]["M01"]
    _raises(R.RegistryError, R.parse_registry_v3, d)
    d = synthetic_registry_dict(); d["melons"]["M03"]["rounds"] = [[float("nan"), 1.0, 1.0]]
    _raises(R.RegistryError, R.parse_registry_v3, d)
    d = synthetic_registry_dict(); d["melons"]["M03"]["rounds"] = [[1.0, 1.0]]      # 2회
    _raises(R.RegistryError, R.parse_registry_v3, d)
    d = synthetic_registry_dict(); d["scale"]["unit"] = "kg"
    _raises(R.RegistryError, R.parse_registry_v3, d)
    d = synthetic_registry_dict(); d["scale"]["zero_check_time"] = ""
    _raises(R.RegistryError, R.parse_registry_v3, d)
    d = synthetic_registry_dict(); d["melons"]["M02"]["rounds"] = []
    _raises(R.RegistryError, R.parse_registry_v3, d)


def test_split_stratified_basic_and_manifest_roundtrip():
    """상세 분할 검사는 test_melon_v3_amendment 에 있다 — 여기서는 기본 형태와 manifest 왕복만."""
    reg = R.parse_registry_v3(synthetic_registry_dict())
    s1 = R.split_stratified(reg, 20260903)
    assert (len(s1.dev_ids), len(s1.test1_ids), len(s1.test2_ids)) == (8, 4, 4)
    R.verify_split_manifest(s1.manifest(), reg)


def test_williams_even_ok_odd_rejected_unless_double():
    for n in (6, 10):
        sq = S.williams_square(n)
        info = S.verify_williams(sq, n)
        assert info["per_ordered_pair"] == 1 and info["rows"] == n
    _raises(S.ScheduleError, S.williams_square, 7)
    sq7 = S.williams_square(7, allow_odd_double_square=True)
    assert S.verify_williams(sq7, 7)["per_ordered_pair"] == 2 and len(sq7) == 14
    # 깨진 square 는 거부
    broken = [list(r) for r in S.williams_square(6)]
    broken[0][0], broken[0][1] = broken[0][1], broken[0][0]
    _raises(S.ScheduleError, S.verify_williams, broken, 6)


def _cfg_objs():
    cfg = C.config_from_dict(synthetic_config_dict())
    cfg.require_ready("test")
    p = cfg.raw["physical"]
    bounds = S.ResidualBoundsV3(p["delta_y_limit"], p["absolute_y_min"], p["absolute_y_max"])
    sc = S.ScheduleConfig(anchor_y=p["fixed_b_anchor_y"], behavior_grid=tuple(p["behavior_target_y_grid"]),
                          bounds=bounds, base_true_mass_kg=p["logging_base_true_mass_kg"],
                          max_melon_count=p["max_melon_count"], max_added_mass_kg=p["max_added_mass_kg"],
                          max_total_logged_mass_kg=p["max_total_logged_mass_kg"])
    reg = R.parse_registry_v3(synthetic_registry_dict())
    split = R.split_stratified(reg, cfg.design["split_seed"])
    return cfg, sc, reg, split


def test_dev_schedule_fail_closed_on_unreachable_grid_and_empty_grid():
    cfg, sc, reg, split = _cfg_objs()
    empty = S.ScheduleConfig(**{**sc.__dict__, "behavior_grid": ()})
    _raises(S.ScheduleError, S.build_dev_schedule, reg, split, empty, order_seed=1, target_seed=2)
    narrow = S.ScheduleConfig(**{**sc.__dict__, "bounds": S.ResidualBoundsV3(0.005, -0.06, 0.0)})
    _raises(S.ScheduleError, S.build_dev_schedule, reg, split, narrow, order_seed=1, target_seed=2)
    small = S.ScheduleConfig(**{**sc.__dict__, "max_melon_count": 7})
    _raises(S.ScheduleError, S.build_dev_schedule, reg, split, small, order_seed=1, target_seed=2)
    assert S.mass_label(10.0, 9.0) == "mass_extrapolation" and S.mass_label(9.0, 9.0) == "count_composition_generalization"


def test_config_ready_gate_and_validation():
    cfg = C.config_from_dict(synthetic_config_dict(ready=False))
    rep = cfg.ready_report()
    assert not rep.ready and len(rep.missing) == len(C.PHYSICAL_REQUIRED) + len(C.METHOD_REQUIRED)
    _raises(C.ConfigError, cfg.reward_spec_dict)                       # reward kind 미결 → 거부 (기본값 없음)
    assert C.config_from_dict(synthetic_config_dict()).reward_spec_dict()["kind"] == "rms2"
    d = synthetic_config_dict(); d["design"]["reward"] = {"kind": "legacy", "alpha": 14.0, "beta": None, "soft_rms_m": 0.25, "boundary_coeff": 100.0}
    _raises(C.ConfigError, C.config_from_dict(d).reward_spec_dict)     # legacy 계수 누락 거부
    _raises(C.ConfigError, cfg.require_ready, "schedule")
    _raises(C.ConfigError, cfg.physical, "delta_y_limit")
    ok = C.config_from_dict(synthetic_config_dict())
    assert ok.ready_report().ready
    ok.require_ready("schedule")
    # 모순값 거부
    d = synthetic_config_dict(); d["physical"]["fixed_b_anchor_y"] = 0.05
    _raises(C.ConfigError, C.config_from_dict(d).require_ready, "x")
    d = synthetic_config_dict(); d["physical"]["behavior_target_y_grid"] = [-0.05, -0.05]
    _raises(C.ConfigError, C.config_from_dict(d).require_ready, "x")
    d = synthetic_config_dict(); d["physical"]["fixed_b_provenance"]["sha256"] = "abc"
    _raises(C.ConfigError, C.config_from_dict(d).require_ready, "x")
    d = synthetic_config_dict(); d["design"]["fixed_declared_mass_kg"] = 9.0
    _raises(C.ConfigError, C.config_from_dict, d)
    d = synthetic_config_dict(); d["design"]["tu_panel_seeds"] = [1, 1]          # 폐기 키 → 거부
    _raises(C.ConfigError, C.config_from_dict, d)
    # 저장소의 실제 v3 yaml 은 READY=NO 여야 한다 (물리값 비움)
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    assert not real.ready_report().ready, "실제 v3 config 에 물리값이 채워져 있다 — 승인 없이 채우지 않는다"


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 foundation" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
