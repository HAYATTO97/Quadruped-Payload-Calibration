#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 단계 3: LOSO 누출 0·fold-only 정규화, SAC+BC 계수 방향성, bandit gamma 0, IQL, ablation,
5-seed median ensemble 저장/로드/hash/금지키 거부, GP 기준선 gate, v2/비-DEV buffer 거부. 합성 buffer(FakeAdapter)."""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import test_melon_v3_runtime as RT
from payload_rl import melon_config_v3 as C                               # noqa: E402  (FakeAdapter, _ctx, _collector 재사용)
from payload_rl import melon_features_v3 as F                    # noqa: E402
from payload_rl import melon_policy1d_v3 as P                    # noqa: E402
from payload_rl import melon_train_v3 as T                       # noqa: E402
from payload_rl.melon_buffer import MelonReplayBufferV2          # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


_CACHE = {}


def synthetic_dev_buffer(td: str, n_seq: int = 8, config_path: str = "") -> str:
    """FakeAdapter 로 DEV schedule 을 실제 collector 경로로 수집해 v3 buffer npz 를 만든다.
    config_path 를 주면 buffer↔config 결합(config_sha256) 을 그 파일의 sha 로 박는다(학습 CLI 가 같은 파일을 읽어야 통과)."""
    key = (td, n_seq, config_path)
    if key in _CACHE:
        return _CACHE[key]
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    ad = RT.FakeAdapter()
    # reward: 영점 -0.03 근처의 2차 응답 + 약한 상태 의존 (roll 0.3 고정이라 정책이 배울 것은 y 만)
    ad.reward_fn = lambda y: (abs(y + 0.03) * 2.4 + 0.01, (y + 0.03) * 2.0, 28)
    col, buffer, ledger = RT._collector(td, ccfg, ad)
    col.open_session(run_id="synth", role="DEV", n_rows=len(dev))
    for sid in range(1, n_seq + 1):
        col.run_sequence([r for r in dev if r.sequence_id == sid])
    col.close_session(complete=True)
    path = os.path.join(td, "d10_buffer.npz")
    from melon_v3_fixtures import buffer_binding_manifest
    bind_cfg = C.load_config_v3(config_path) if config_path else cfg
    buffer.save(path, extra_manifest={"schedule_sha256": ccfg.schedule_sha256, "role": "DEV", **buffer_binding_manifest(bind_cfg)})
    _CACHE[key] = path
    return path


def test_load_v3_buffer_and_reject_non_v3_or_non_dev():
    with tempfile.TemporaryDirectory() as td:
        path = synthetic_dev_buffer(td)
        buffer, meta, data = T.load_v3_buffer(path)
        assert data.n_transitions == 72 and data.n_sequences == 8
        # v2 스타일(metadata 에 schema_v3 없음) 거부
        b2 = MelonReplayBufferV2(3, "")
        for tr in buffer.rows[:5]:
            tr2 = type(tr)(**{**tr.__dict__, "metadata": {"added_melon_id": "x"}, "schedule_sha256": ""})
            b2.push(tr2)
        p2 = os.path.join(td, "v2like.npz"); b2.save(p2)
        _raises(T.TrainingContractErrorV3, T.load_v3_buffer, p2)
        # T6 role 섞임 거부
        b3 = MelonReplayBufferV2(3, "")
        for tr in buffer.rows[:5]:
            b3.push(type(tr)(**{**tr.__dict__, "metadata": {**tr.metadata, "role": "UNSEEN"}, "schedule_sha256": ""}))
        p3 = os.path.join(td, "tu.npz"); b3.save(p3)
        _raises(T.TrainingContractErrorV3, T.load_v3_buffer, p3)


def test_loso_no_leak_and_fold_only_normalizer():
    with tempfile.TemporaryDirectory() as td:
        _, _, data = T.load_v3_buffer(synthetic_dev_buffer(td))
        folds = T.loso_folds(data.sequence_id)
        assert len(folds) == 8
        for tr, va in folds:
            T.assert_no_leak(tr, va, data.sequence_id)
            assert len(set(data.sequence_id[va])) == 1
        _raises(T.TrainingContractErrorV3, T.assert_no_leak, folds[0][0], folds[0][0], data.sequence_id)
        r = T.train_fold(data, folds[0][0], folds[0][1], objective=P.OBJ_PRIMARY, gamma=0.9, hidden=16, delta_y_limit=0.02,
                         seed=0, steps=5, batch_size=16, rl_term_scale=1.0, bc_loss_coef=1.0, fold=0)
        assert r.val_sequence not in r.normalizer_fit_sequences and len(r.normalizer_fit_sequences) == 7
        assert len(r.val_delta_y) == 9 and all(abs(d) <= 0.02 + 1e-9 for d in r.val_delta_y)   # 구조적 한계


def test_objectives_run_bandit_gamma0_iql_and_ablations():
    with tempfile.TemporaryDirectory() as td:
        buffer, meta, data = T.load_v3_buffer(synthetic_dev_buffer(td))
        common = dict(hidden=16, delta_y_limit=0.02, seeds=[0], steps=5, batch_size=16, rl_term_scale=1.0, bc_loss_coef=1.0)
        res_b = T.run_loso(data, objective=P.OBJ_BANDIT, gamma=0.9, **common)
        assert all(r.gamma == 0.0 for r in res_b)                       # bandit 은 gamma 0 으로 강제
        res_p = T.run_loso(data, objective=P.OBJ_PRIMARY, gamma=0.9, **common)
        assert all(r.gamma == 0.9 for r in res_p) and len(res_p) == 8
        res_i = T.run_loso(data, objective=P.OBJ_IQL, gamma=0.9, **common)
        assert len(res_i) == 8 and all(np.isnan(r.val_critic_mse) for r in res_i)   # IQL 은 critic_mse 미정의
        s = T.summarize(res_p); assert s["n_folds"] == 8 and "진단" in s["note"]
        sb = T.run_loso(T.state_blind_dataset(data), objective=P.OBJ_PRIMARY, gamma=0.9, **common)
        lb = T.run_loso(T.load_blind_dataset(data, F.fallback_spec()), objective=P.OBJ_PRIMARY, gamma=0.9, **common)
        assert len(sb) == 8 and len(lb) == 8
        gp = T.gp_response_baseline(buffer, meta)
        assert gp["available"] and "zero_bias_y_m" in gp
        meta2 = dict(meta, metadata=[dict(md, d_lateral_semantics="unknown") for md in meta["metadata"]])
        assert not T.gp_response_baseline(buffer, meta2)["available"]


def test_bc_coefficient_pulls_toward_behavior():
    with tempfile.TemporaryDirectory() as td:
        _, _, data = T.load_v3_buffer(synthetic_dev_buffer(td))
        rep = T.bc_directionality_check(data, hidden=16, delta_y_limit=0.02, seed=0, steps=200, batch_size=32, gamma=0.9,
                                        low=0.0, high=10.0)
        assert rep["pulls_toward_behavior"], rep
        assert "bc_loss_coef" in rep["formula"] and "rl_term_scale" in rep["formula"]


def test_median_ensemble_save_load_hash_and_forbidden_manifest():
    with tempfile.TemporaryDirectory() as td:
        _, _, data = T.load_v3_buffer(synthetic_dev_buffer(td))
        spec = F.fallback_spec()
        out = os.path.join(td, "ens"); os.makedirs(out)
        ens, em = T.train_final_ensemble(data, spec=spec, out_dir=out, gamma=0.9, hidden=16, delta_y_limit=0.02,
                                         seeds=[0, 1, 2, 3, 4], steps=5, batch_size=16, rl_term_scale=1.0, bc_loss_coef=1.0,
                                         dataset_sha256="d" * 64, schedule_sha256="s" * 64)
        assert em["n_members"] == 5 and len(em["member_paths"]) == 5 and em["member_seeds"] == [0, 1, 2, 3, 4]
        s = np.zeros(3, dtype=np.float32)
        members = ens.member_deltas(s)
        assert abs(ens.delta_y(s) - float(np.median(members))) < 1e-12
        ens2, m2 = P.load_ensemble(os.path.join(out, "c_median_ensemble_manifest.json"))
        assert abs(ens2.delta_y(s) - ens.delta_y(s)) < 1e-6
        _raises(T.TrainingContractErrorV3, T.train_final_ensemble, data, spec=spec, out_dir=out, gamma=0.9, hidden=16,
                delta_y_limit=0.02, seeds=[0, 1, 2], steps=1, batch_size=16, rl_term_scale=1.0, bc_loss_coef=1.0,
                dataset_sha256="d" * 64, schedule_sha256="s" * 64)
        # 금지 키가 들어간 manifest 는 로드 거부 (가중치 읽기 전)
        import torch
        p = em["member_paths"][0]
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck["manifest"]["features"]["feature_names"] = ["roll_deg", "marker_distance", "carried_y"]
        bad = os.path.join(td, "bad.pt"); torch.save(ck, bad)
        _raises(F.FeatureSpecV3Error, P.MelonResidualYAgentV3.load, bad)
        # hash 불일치 → 거부
        mp = os.path.join(out, "c_median_ensemble_manifest.json")
        m = json.load(open(mp)); m["member_sha256"][0] = "0" * 64
        json.dump(m, open(mp, "w"))
        _raises(P.PolicyContractError, P.load_ensemble, mp)
        _raises(P.PolicyContractError, P.MedianActionEnsemble, ens.agents[:4])       # 짝수 거부
        _raises(P.PolicyContractError, P.MelonPolicyConfigV3, 3, 16, 1.0, 0.02, 0)   # gamma 1.0 거부
        _raises(P.PolicyContractError, P.MelonPolicyConfigV3, 3, 16, 0.9, None, 0)   # delta TBD 거부


def test_full_report_quick_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        buffer, meta, data = T.load_v3_buffer(synthetic_dev_buffer(td))
        design = {"seeds": [0, 1, 2, 3, 4], "steps": 5, "hidden": 16, "batch_size": 16, "rl_term_scale": 1.0,
                  "bc_loss_coef": 1.0, "gamma_primary": 0.9, "gamma_sensitivity": 0.95}
        out = os.path.join(td, "rep"); os.makedirs(out)
        rep = T.full_report(data, buffer, meta, spec=F.fallback_spec(), design=design, delta_y_limit=0.02,
                            dataset_sha256="d" * 64, schedule_sha256="s" * 64, out_dir=out, quick=True)
        assert set(rep["objectives"]) == {P.OBJ_PRIMARY, P.OBJ_SENS_GAMMA, P.OBJ_BANDIT, P.OBJ_IQL}
        assert rep["objectives"][P.OBJ_SENS_GAMMA]["gamma"] == 0.95 and rep["objectives"][P.OBJ_BANDIT]["gamma"] == 0.0
        assert rep["final_adaptive_c"]["n_members"] == 5 and rep["gp_response_baseline"]["available"]
        assert os.path.exists(os.path.join(out, "c_median_ensemble_manifest.json"))


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 offline" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
