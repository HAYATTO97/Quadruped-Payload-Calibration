#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 amendment(2026-09-08) 실패 선행 테스트 — DEV8/TEST1 4/TEST2 4 무게 층화, DEV 8×9, MIXED 직접 생성 2×2,
UNSEEN N=8 부분행, step 단위 mass 라벨, config 게이트, load-ack 원장·결합·정책 입력 분리. 합성 fixture 만."""
import json
import os
import sys
import tempfile
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

from melon_v3_fixtures import synthetic_config_dict, synthetic_registry_dict   # noqa: E402
from payload_rl import melon_registry_v3 as R                                    # noqa: E402
from payload_rl import melon_sequence_v3 as S                                    # noqa: E402
from payload_rl import melon_config_v3 as C                                      # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


def _ctx():
    cfg = C.config_from_dict(synthetic_config_dict())
    cfg.require_ready("test")
    p = cfg.raw["physical"]
    bounds = S.ResidualBoundsV3(p["delta_y_limit"], p["absolute_y_min"], p["absolute_y_max"])
    sc = S.ScheduleConfig(anchor_y=p["fixed_b_anchor_y"], behavior_grid=tuple(p["behavior_target_y_grid"]),
                          bounds=bounds, base_true_mass_kg=p["logging_base_true_mass_kg"],
                          max_melon_count=p["max_melon_count"], max_added_mass_kg=p["max_added_mass_kg"],
                          max_total_logged_mass_kg=p["max_total_logged_mass_kg"], arms=tuple(cfg.design["arms"]))
    reg = R.parse_registry_v3(synthetic_registry_dict())
    split = R.split_stratified(reg, cfg.design["split_seed"])
    return cfg, sc, reg, split


# ── §2 무게 층화 ────────────────────────────────────────────────────────────────
def test_split_stratified_4x211_deterministic_and_fail_closed():
    reg = R.parse_registry_v3(synthetic_registry_dict())
    s1, s2 = R.split_stratified(reg, 20260903), R.split_stratified(reg, 20260903)
    assert (s1.dev_ids, s1.test1_ids, s1.test2_ids) == (s2.dev_ids, s2.test1_ids, s2.test2_ids)
    assert len(s1.dev_ids) == 8 and len(s1.test1_ids) == 4 and len(s1.test2_ids) == 4
    allids = set(s1.dev_ids) | set(s1.test1_ids) | set(s1.test2_ids)
    assert allids == set(R.MELON_IDS) and len(s1.dev_ids) + len(s1.test1_ids) + len(s1.test2_ids) == 16
    assert len(s1.strata) == 4 and all(len(st) == 4 for st in s1.strata)
    # 층은 채택 질량 오름차순(동률 ID 순) 연속 4개
    masses = [reg.melons[i].mass_g for st in s1.strata for i in st]
    assert masses == sorted(masses)
    for st in s1.strata:
        assert len(set(st) & set(s1.dev_ids)) == 2 and len(set(st) & set(s1.test1_ids)) == 1 and len(set(st) & set(s1.test2_ids)) == 1
    assert s1.algorithm == R.SPLIT_ALGORITHM and "four_strata" in s1.algorithm
    ms = s1.mass_summary
    assert set(ms) >= {"dev", "test1", "test2", "all", "dev_total_added_g", "strata_bounds_g"}
    assert abs(ms["dev_total_added_g"] - reg.mass_g(s1.dev_ids)) < 1e-9
    s3 = R.split_stratified(reg, 7)
    assert (s3.dev_ids, s3.test1_ids) != (s1.dev_ids, s1.test1_ids)
    m = s1.manifest()
    assert m["schema"] == R.SPLIT_SCHEMA and m["dev_ids"] == list(s1.dev_ids) and m["test2_ids"] == list(s1.test2_ids)
    R.verify_split_manifest(m, reg)
    bad = dict(m); bad["test1_ids"] = list(s3.test1_ids)
    _raises(R.RegistryError, R.verify_split_manifest, bad, reg)
    bad2 = dict(m); bad2["seed"] = 7
    _raises(R.RegistryError, R.verify_split_manifest, bad2, reg)
    # 구 알고리즘(10/6) 은 더 이상 제공하지 않는다 — 옛 manifest 는 거부
    assert not hasattr(R, "split_two_strata")
    old = dict(m); old["algorithm"] = "two_strata_by_mass_5dev_3test_v1"
    _raises(R.RegistryError, R.verify_split_manifest, old, reg)
    # SplitV3 에 test_ids 통합 접근자(TEST1+TEST2, 정렬) 와 unseen_ids
    assert tuple(sorted(s1.test1_ids + s1.test2_ids)) == s1.unseen_ids


# ── §3 DEV 8×9 ─────────────────────────────────────────────────────────────────
def test_dev_schedule_8_orders_9_steps_balance_and_gate():
    cfg, sc, reg, split = _ctx()
    rows = S.build_dev_schedule(reg, split, sc, order_seed=1, target_seed=2)
    assert len(rows) == 72 and len({r.sequence_id for r in rows}) == 8 and {r.role for r in rows} == {S.ROLE_DEV}
    for sid in range(1, 9):
        seq = [r for r in rows if r.sequence_id == sid]
        assert [r.step_idx for r in seq] == list(range(9)) and seq[-1].sequence_done and not seq[0].sequence_done
        assert set(seq[-1].cumulative_melon_ids) == set(split.dev_ids)
        prev = sc.anchor_y
        for r in seq:
            ok, why, _ = sc.bounds.check(prev, r.behavior_target_y - prev); assert ok, why
            prev = r.behavior_target_y
    pos = Counter((r.added_melon_id, r.step_idx) for r in rows if r.step_idx > 0)
    assert all(pos[(m, k)] == 1 for m in split.dev_ids for k in range(1, 9))          # Williams N=8 자리 균형
    rep = S.target_balance_report(rows); assert rep["all_steps_within_one"], rep
    assert S.schedule_sha256(rows) == S.schedule_sha256(S.build_dev_schedule(reg, split, sc, order_seed=1, target_seed=2))
    assert len(S.build_dev_schedule(reg, split, sc, order_seed=1, target_seed=2, panel_repeats=2)) == 144
    _raises(S.ScheduleError, S.build_dev_schedule, reg, split, sc, order_seed=1, target_seed=2, panel_repeats=3)
    small = S.ScheduleConfig(**{**sc.__dict__, "max_melon_count": 7})
    _raises(S.ScheduleError, S.build_dev_schedule, reg, split, small, order_seed=1, target_seed=2)
    assert S.DEV_STEPS == 9 and not hasattr(S, "D10_STEPS") and not hasattr(S, "build_d10_schedule")
    with tempfile.TemporaryDirectory() as td:
        back = S.read_schedule_csv(S.write_schedule_csv(rows, os.path.join(td, "dev.csv")))
        assert S.schedule_sha256(back) == S.schedule_sha256(rows)


# ── §4 MIXED 직접 생성 2×2 ────────────────────────────────────────────────────
def test_mixed_schedule_direct_generation_2x2_and_stepwise_mass_label():
    cfg, sc, reg, split = _ctx()
    rows = S.build_mixed_schedule(reg, split, sc, perm_seed=5)
    seqs = sorted({r.sequence_id for r in rows})
    assert len(rows) == 4 * 13 and seqs == [1, 2, 3, 4] and {r.role for r in rows} == {S.ROLE_MIXED}
    cells = Counter()
    for sid in seqs:
        seq = [r for r in rows if r.sequence_id == sid]
        order = [r.added_melon_id for r in seq if r.step_idx > 0]
        assert len(order) == 12 and set(order) == set(split.dev_ids) | set(split.test1_ids)
        first8_dev = all(m in split.dev_ids for m in order[:8])
        first4_test = all(m in split.test1_ids for m in order[:4])
        assert first8_dev != first4_test                       # 정확히 한 군이 먼저 온다
        group_first = "dev_first" if first8_dev else "test_first"
        assert seq[0].group_order == group_first and sorted(seq[0].pair_order) == ["B", "C", "G"]
        cells[(group_first, seq[0].pair_order)] += 1
        # step 단위 라벨: 누적 실질량 > DEV 총질량 인 step 만 mass_extrapolation
        dev_total = split.mass_summary["dev_total_added_g"]
        for r in seq:
            expect = "mass_extrapolation" if r.cumulative_added_mass_g > dev_total + 1e-9 else "count_composition_generalization"
            assert r.mass_label == expect, (r.step_idx, r.mass_label)
        assert seq[0].mass_label == "count_composition_generalization"           # L0 는 절대 외삽 아님
        assert seq[-1].mass_label == "mass_extrapolation"                        # 12개 총질량 > 8개 총질량
    assert sum(cells.values()) == 4 and Counter(g for g, _ in cells) == {"dev_first": 2, "test_first": 2}
    assert all(len({p for (g2, p) in cells if g2 == g}) == 2 for g in ("dev_first", "test_first"))   # 군별 서로 다른 팔 순서 2개
    assert all(r.behavior_target_y is None for r in rows)
    assert S.schedule_sha256(rows) == S.schedule_sha256(S.build_mixed_schedule(reg, split, sc, perm_seed=5))
    assert S.schedule_sha256(rows) != S.schedule_sha256(S.build_mixed_schedule(reg, split, sc, perm_seed=6))
    over = S.ScheduleConfig(**{**sc.__dict__, "max_melon_count": 11})
    _raises(S.ScheduleError, S.build_mixed_schedule, reg, split, over, perm_seed=5)
    assert not hasattr(S, "build_tx_schedule") and not hasattr(S, "tx_mass_label")
    with tempfile.TemporaryDirectory() as td:
        back = S.read_schedule_csv(S.write_schedule_csv(rows, os.path.join(td, "mixed.csv")))
        assert S.schedule_sha256(back) == S.schedule_sha256(rows) and back[0].group_order == rows[0].group_order


# ── §4 UNSEEN N=8 Williams 부분행 ────────────────────────────────────────────
def test_unseen_schedule_4_rows_from_williams8_pair_balanced():
    cfg, sc, reg, split = _ctx()
    rows = S.build_unseen_schedule(reg, split, sc, row_seed=9)
    seqs = sorted({r.sequence_id for r in rows})
    assert len(rows) == 4 * 9 and seqs == [1, 2, 3, 4] and {r.role for r in rows} == {S.ROLE_UNSEEN}
    firsts = [r.pair_order for r in rows if r.step_idx == 0]
    assert all(sorted(o) == ["B", "C", "G"] for o in firsts) and all({o[pos] for o in firsts} == {"B", "G", "C"} for pos in range(3))
    square_rows = {tuple(r) for r in S.orders_from_square(S.williams_square(8), split.unseen_ids, 9)}
    for sid in seqs:
        order = tuple(r.added_melon_id for r in rows if r.sequence_id == sid and r.step_idx > 0)
        assert set(order) == set(split.unseen_ids) and order in square_rows      # 실제 Williams 행이다
    assert len({tuple(r.added_melon_id for r in rows if r.sequence_id == sid and r.step_idx > 0) for sid in seqs}) == 4
    dev_total = split.mass_summary["dev_total_added_g"]
    for r in rows:                                                                # 라벨은 이름이 아니라 실질량 규칙으로만
        assert r.mass_label == ("mass_extrapolation" if r.cumulative_added_mass_g > dev_total + 1e-9 else "count_composition_generalization")
    assert rows[0].mass_label == "count_composition_generalization"
    assert S.schedule_sha256(rows) == S.schedule_sha256(S.build_unseen_schedule(reg, split, sc, row_seed=9))
    assert not hasattr(S, "build_tu_schedule")


# ── manifest ─────────────────────────────────────────────────────────────────
def test_schedule_manifest_roles_alias_and_balance_claims():
    cfg, sc, reg, split = _ctx()
    dev = S.build_dev_schedule(reg, split, sc, order_seed=1, target_seed=2)
    mixed = S.build_mixed_schedule(reg, split, sc, perm_seed=5)
    unseen = S.build_unseen_schedule(reg, split, sc, row_seed=9)
    md = S.schedule_manifest(dev, split=split, cfg=sc, seeds={"a": 1}, role=S.ROLE_DEV)
    mm = S.schedule_manifest(mixed, split=split, cfg=sc, seeds={"a": 1}, role=S.ROLE_MIXED)
    mu = S.schedule_manifest(unseen, split=split, cfg=sc, seeds={"a": 1}, role=S.ROLE_UNSEEN)
    assert md["williams"]["n"] == 8 and md["williams"]["balanced"] is True and md["target_balance"] is not None
    assert mm["williams"]["balanced"] is False and mm["williams"]["generation"] == "direct_group_concat_2x2" and mm["arms"] == ["B", "G", "C"]
    assert mu["williams"]["balanced"] is False and mu["williams"]["rows_used"] == 4 and mu["williams"]["n"] == 8
    assert md["legacy_role_alias"] == "D10" and mm["legacy_role_alias"] == "TX" and mu["legacy_role_alias"] == "TU"
    assert mm["mass_label_counts"]["mass_extrapolation"] > 0
    assert sum(mu["mass_label_counts"].values()) == len(unseen) and sum(mm["mass_label_counts"].values()) == len(mixed)
    assert mu["mass_label_rule"].startswith("per step") and md["mass_label_counts"] == {}
    assert "n_independent_samples" not in json.dumps(mm) and mm["pair_stages"] == 52 and mu["pair_stages"] == 36
    assert mm["not_independent_samples_note"]


# ── config ───────────────────────────────────────────────────────────────────
def test_config_design_keys_and_capacity_gate():
    d = synthetic_config_dict()
    for k in ("dev_order_seed", "dev_target_seed", "mixed_perm_seed", "unseen_row_seed"):
        assert k in d["design"], k
    for old in ("d10_order_seed", "d10_target_seed", "tu_panel_seeds", "tx_panel_seed", "tx_extra_dev_ids"):
        assert old not in d["design"], old
    cfg = C.config_from_dict(d); cfg.require_ready("x")
    bad = synthetic_config_dict(); bad["physical"]["max_melon_count"] = 7
    _raises(C.ConfigError, C.config_from_dict(bad).require_ready, "x")            # dev_count(8) 기준
    ok8 = synthetic_config_dict(); ok8["physical"]["max_melon_count"] = 8
    C.config_from_dict(ok8).require_ready("x")                                     # 게이트는 8 이면 통과 (MIXED 는 schedule 에서 거부)
    missing = synthetic_config_dict(); del missing["design"]["mixed_perm_seed"]
    _raises(C.ConfigError, C.config_from_dict, missing)
    legacy = synthetic_config_dict(); legacy["design"]["tu_panel_seeds"] = [1, 2]
    _raises(C.ConfigError, C.config_from_dict, legacy)                             # 폐기 키 존재 → 거부(암묵 상속 방지)
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    assert not real.ready_report().ready and "mixed_perm_seed" in real.design and "tu_panel_seeds" not in real.design
    assert C.LOAD_ACK_L0_CODE == "00" and C.load_ack_code("M07") == "07" and C.load_ack_code("") == "00"


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 amendment" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
