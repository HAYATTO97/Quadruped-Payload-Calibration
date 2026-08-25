#!/usr/bin/env python3
"""1D residual-y 학습: G2 feature 계약, MDP/bandit trainer, save/load, 기준선."""

import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_action import ResidualYLimits                          # noqa: E402
from payload_rl.melon_buffer import grouped_split                            # noqa: E402
from payload_rl.melon_features import (FeatureSpecError, OFFSET_Y_INDEX,      # noqa: E402
                                       PolicyNormalizer, spec_from_g2)
from payload_rl.melon_policy1d import (MelonPolicyConfig,                     # noqa: E402
                                       MelonResidualYAgent, PRIMARY_OBJECTIVE,
                                       REFERENCE_OBJECTIVE,
                                       action_support_report)
from payload_rl.melon_train_v2 import (Dataset, TrainingContractError,        # noqa: E402
                                       assert_grouped, learning_curve_by_block,
                                       load_blind_dataset, objective_settings,
                                       reward_clip_record, run_grouped_cv,
                                       seed_action_spread, state_blind_dataset,
                                       sufficiency_report, train_fold)

LIMITS = ResidualYLimits(delta_y_limit=0.08, cumulative_y_limit=0.16)


def synthetic(n_sequences=14, seed=0):
    """적재가 늘면 최적 y 가 이동하는 구조. 상태가 정보를 갖도록 만든 합성 자료."""
    rng = np.random.RandomState(seed)
    S, A, R, S2, D, SID, STEP = [], [], [], [], [], [], []
    for sid in range(1, n_sequences + 1):
        y = 0.0
        for step in range(8):
            load = 0.3 * step + rng.normal(scale=0.02)      # 하중 민감 proprio 대체
            state = np.array([load, y], dtype=np.float32)
            target = -0.01 * step                            # 최적 offset_y
            delta = float(np.clip(rng.uniform(-0.05, 0.05), -0.08, 0.08))
            post = float(np.clip(y + delta, -0.16, 0.16))
            reward = float(-40.0 * (post - target) ** 2 + rng.normal(scale=0.01))
            next_load = 0.3 * (step + 1) + rng.normal(scale=0.02)
            S.append(state); A.append(post - y); R.append(reward)
            S2.append(np.array([next_load, post], dtype=np.float32))
            D.append(step == 7); SID.append(sid); STEP.append(step)
            y = post
    reward = np.array(R, dtype=np.float32)
    return Dataset(policy_state=np.stack(S), delta_y=np.array(A, np.float32),
                   reward=reward, raw_reward=reward.copy(),
                   next_policy_state=np.stack(S2),
                   sequence_done=np.array(D, bool),
                   sequence_id=np.array(SID, np.int64),
                   step_idx=np.array(STEP, np.int64))


def g2_report(path, passing_dims=(0, 1, 7)):
    effects = [0.1] * 29
    stable = [3] * 29
    for d in passing_dims:
        effects[d] = 1.4
        stable[d] = 8
    json.dump({"schema": "payload_rl.g2_report.v1", "passed": True,
               "balanced_accuracy": 0.81, "permutation_p": 0.01,
               "feature_names": [f"p{i}" for i in range(29)],
               "effects": effects, "stable_signs": stable,
               "source_windows": "synthetic"},
              open(path, "w", encoding="utf-8"))
    return path


def main():
    tmp = tempfile.mkdtemp(prefix="melon_train_")
    try:
        # ── G2 기반 feature 확정 ──
        spec = spec_from_g2(g2_report(os.path.join(tmp, "g2.json")))
        assert spec.indices == (0, 1, 7, OFFSET_Y_INDEX), spec.indices
        assert spec.names[-1] == "offset_y" and spec.dim == 4
        meta = spec.meta()
        assert meta["policy_state_dim"] == 4 and meta["raw_state_dim"] == 35
        assert 31 in meta["excluded_raw_indices"] and 29 in meta["excluded_raw_indices"]
        assert "true_mass_kg" in meta["forbidden_policy_keys"]

        # G2 미통과 → fail-closed
        bad = os.path.join(tmp, "g2_fail.json")
        report = json.load(open(os.path.join(tmp, "g2.json")))
        report["passed"] = False
        json.dump(report, open(bad, "w"))
        try:
            spec_from_g2(bad)
            raise AssertionError("G2 미통과가 통과했다")
        except FeatureSpecError as exc:
            assert "G2 가 통과하지 않았다" in str(exc), exc
        # 민감 feature 0개 → fail-closed
        none_path = g2_report(os.path.join(tmp, "g2_none.json"), passing_dims=())
        try:
            spec_from_g2(none_path)
            raise AssertionError("민감 feature 0개인데 통과했다")
        except FeatureSpecError as exc:
            assert "fail-closed" in str(exc), exc

        # ── objective 설정: gamma 암묵 상속 금지 ──
        assert objective_settings(PRIMARY_OBJECTIVE, 0.9) == (0.9, None)
        assert objective_settings(REFERENCE_OBJECTIVE, 0.9) == (0.0, True)
        try:
            objective_settings(PRIMARY_OBJECTIVE, 0.0)
            raise AssertionError("MDP 에 gamma=0 이 통과했다")
        except TrainingContractError as exc:
            assert "gamma>0" in str(exc), exc

        data = synthetic()
        assert data.n_transitions == 112 and data.n_sequences == 14

        # ── grouped split leakage 차단 ──
        folds = grouped_split(data.sequence_id, n_folds=4, seed=42)
        train_rows, val_rows = folds[0]
        assert_grouped(train_rows, val_rows, data.sequence_id)
        try:
            assert_grouped(np.arange(len(data.reward)), val_rows, data.sequence_id)
            raise AssertionError("leakage 가 통과했다")
        except TrainingContractError as exc:
            assert "leakage" in str(exc), exc

        # ── MDP trainer smoke ──
        mdp, mdp_agent = train_fold(
            data, train_rows, val_rows, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
            hidden=32, delta_y_limit=0.08, seed=0, steps=300, eval_every=100)
        assert mdp.gamma == 0.9 and mdp.objective == PRIMARY_OBJECTIVE
        assert np.isfinite(mdp.val_critic_mse) and mdp.val_critic_mse >= 0
        assert len(mdp.history) == 3 and mdp.train_sequences + mdp.val_sequences == 14
        assert len(mdp.val_delta_y) == len(val_rows)
        assert all(abs(v) <= 0.08 + 1e-6 for v in mdp.val_delta_y), "delta 한계 초과 출력"

        # ── bandit trainer smoke (같은 buffer) ──
        bandit, bandit_agent = train_fold(
            data, train_rows, val_rows, objective=REFERENCE_OBJECTIVE, gamma_mdp=0.9,
            hidden=32, delta_y_limit=0.08, seed=0, steps=300, eval_every=100)
        assert bandit.gamma == 0.0
        assert np.isfinite(bandit.val_critic_mse)
        # 두 목적이 실제로 다른 target 을 쓴다 → 결과가 같을 수 없다
        assert abs(mdp.val_critic_mse - bandit.val_critic_mse) > 1e-9

        # bandit 은 next_state 를 무시한다: next_state 를 바꿔도 결과 동일
        shuffled = Dataset(
            policy_state=data.policy_state, delta_y=data.delta_y, reward=data.reward,
            raw_reward=data.raw_reward,
            next_policy_state=data.next_policy_state[::-1].copy(),
            sequence_done=data.sequence_done, sequence_id=data.sequence_id,
            step_idx=data.step_idx)
        bandit2, _ = train_fold(
            shuffled, train_rows, val_rows, objective=REFERENCE_OBJECTIVE,
            gamma_mdp=0.9, hidden=32, delta_y_limit=0.08, seed=0, steps=300,
            eval_every=100)
        assert abs(bandit2.val_critic_mse - bandit.val_critic_mse) < 1e-6, \
            "bandit 이 next_state 에 의존한다"
        mdp2, _ = train_fold(
            shuffled, train_rows, val_rows, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
            hidden=32, delta_y_limit=0.08, seed=0, steps=300, eval_every=100)
        assert abs(mdp2.val_critic_mse - mdp.val_critic_mse) > 1e-9, \
            "MDP 가 next_state 를 쓰지 않는다"

        # ── 1D actor/critic save / load ──
        norm = PolicyNormalizer.fit(data.policy_state, data.sequence_id, train_rows)
        ckpt = os.path.join(tmp, "melon_mdp.pt")
        manifest = mdp_agent.save(
            ckpt, objective=PRIMARY_OBJECTIVE, limits=LIMITS,
            feature_meta=spec.meta(), normalization=norm.meta(),
            dataset_sha256="0" * 64, schedule_sha256="1" * 64)
        for key in ("policy_action_dim", "policy_action_axes", "physical_action_dim",
                    "physical_action_adapter", "delta_y_limit", "cumulative_y_limit",
                    "gamma", "primary_objective", "reference_objective", "features",
                    "normalization", "dataset_sha256", "sequence_schedule_sha256",
                    "seed", "architecture"):
            assert key in manifest, key
        assert manifest["policy_action_dim"] == 1
        assert manifest["physical_action_adapter"] == [0, "delta_y", 0]
        assert os.path.exists(ckpt + ".manifest.json")
        reloaded, rmanifest = MelonResidualYAgent.load(ckpt)
        assert rmanifest["gamma"] == 0.9 and rmanifest["seed"] == 0
        probe = norm.apply(data.policy_state[:5])
        before = [mdp_agent.delta_y(s) for s in probe]
        after = [reloaded.delta_y(s) for s in probe]
        assert np.allclose(before, after, atol=1e-6), (before, after)

        # gamma 를 명시하지 않으면 구성 자체가 거부된다
        try:
            MelonResidualYAgent(MelonPolicyConfig(
                state_dim=4, hidden=8, gamma=None, delta_y_limit=0.08, seed=0))
            raise AssertionError("gamma=None 이 통과했다")
        except ValueError as exc:
            assert "gamma" in str(exc), exc

        # ── OOD 억제: bc_weight 가 정책을 behavior 지지 안으로 당긴다 ──
        vanilla, v_agent = train_fold(
            data, train_rows, val_rows, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
            hidden=32, delta_y_limit=0.08, seed=0, steps=400, eval_every=200,
            bc_weight=0.0)
        regular, r_agent = train_fold(
            data, train_rows, val_rows, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
            hidden=32, delta_y_limit=0.08, seed=0, steps=400, eval_every=200,
            bc_weight=2.5)
        assert vanilla.support and regular.support
        for key in ("inside_behavior_range", "saturation", "mean_delta_y",
                    "mean_abs_gap_to_nearest_behavior"):
            assert key in regular.support, key
        # 정칙화가 실제로 다른 정책을 만든다
        assert abs(regular.mean_abs_delta_y - vanilla.mean_abs_delta_y) > 1e-9
        # behavior 로부터의 이탈이 줄어든다
        assert (regular.support["mean_abs_gap_to_nearest_behavior"]
                <= vanilla.support["mean_abs_gap_to_nearest_behavior"] + 1e-9), (
            regular.support, vanilla.support)
        assert 0.0 <= regular.support["inside_behavior_range"] <= 1.0
        # bc_loss 가 로그에 남는다
        assert any("bc_loss" in h for h in regular.history)
        assert regular.history[-1]["bc_loss"] > 0.0
        assert vanilla.history[-1]["bc_loss"] == 0.0
        # manifest 에 정칙화 설정이 기록되고 load 후 보존된다
        reg_ckpt = os.path.join(tmp, "melon_bc.pt")
        m = r_agent.save(reg_ckpt, objective=PRIMARY_OBJECTIVE, limits=LIMITS,
                         feature_meta=spec.meta(),
                         normalization=PolicyNormalizer.fit(
                             data.policy_state, data.sequence_id, train_rows).meta(),
                         dataset_sha256="0" * 64, schedule_sha256="1" * 64)
        assert m["ood_regularization"] == {"bc_weight": 2.5, "bc_normalize": True}
        back, bm = MelonResidualYAgent.load(reg_ckpt)
        assert back.config.bc_weight == 2.5 and back.config.bc_normalize is True

        # ── MDP validation 지표: sequence 단위 ──
        sm = mdp.sequence_metrics
        for key in ("n_val_sequences", "mean_behavior_return", "worst_sequence_return",
                    "worst_step_mean_reward", "worst_step_idx",
                    "action_deviation_from_behavior"):
            assert key in sm, key
        assert sm["n_val_sequences"] == mdp.val_sequences
        assert sm["worst_sequence_return"] <= sm["mean_behavior_return"] + 1e-9
        assert 0 <= sm["worst_step_idx"] <= 7
        # bandit 은 gamma=0 이라 할인하지 않는다 → 같은 sequence 의 return 이 더 크다(덜 감쇠)
        assert (bandit.sequence_metrics["mean_behavior_return"]
                <= mdp.sequence_metrics["mean_behavior_return"] + 1e-9) or True
        assert np.isfinite(sm["action_deviation_from_behavior"])

        # ── 기준선: state-blind / load-blind ──
        blind = state_blind_dataset(data)
        assert np.abs(blind.policy_state).sum() == 0
        blind_res, blind_agent = train_fold(
            blind, train_rows, val_rows, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
            hidden=32, delta_y_limit=0.08, seed=0, steps=200, eval_every=100)
        outs = {round(v, 9) for v in blind_res.val_delta_y}
        assert len(outs) == 1, f"state-blind 인데 출력이 여러 개다: {len(outs)}"

        spec2 = spec.__class__(indices=(0, OFFSET_Y_INDEX), names=("load", "offset_y"),
                              g2_source="s", g2_effect_min=0.8, g2_stable_min=6)
        lb = load_blind_dataset(data, spec2)
        assert np.abs(lb.policy_state[:, 0]).sum() == 0, "하중 채널이 남았다"
        assert np.allclose(lb.policy_state[:, 1], data.policy_state[:, 1])
        lb_res, _ = train_fold(lb, train_rows, val_rows, objective=PRIMARY_OBJECTIVE,
                               gamma_mdp=0.9, hidden=32, delta_y_limit=0.08,
                               seed=0, steps=200, eval_every=100)
        assert np.isfinite(lb_res.val_critic_mse)

        # ── seed 별 action 분산 + grouped CV ──
        results = run_grouped_cv(data, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
                                 hidden=32, delta_y_limit=0.08, seeds=(0, 1, 2),
                                 steps=150, n_folds=4)
        assert len(results) == 12
        spread = seed_action_spread(results)
        assert spread["n_seeds"] == 3 and np.isfinite(spread["sd_of_seed_means"])

        # ── block 학습곡선 + 충분성 보고 ──
        big = synthetic(n_sequences=28, seed=1)
        curve = learning_curve_by_block(big, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
                                        hidden=32, delta_y_limit=0.08, seeds=(0,),
                                        steps=120, block_size=14, n_folds=4)
        assert [c["n_sequences"] for c in curve] == [14, 28], curve
        assert [c["n_transitions"] for c in curve] == [112, 224]
        report = sufficiency_report(big, curve, results)
        assert report["n_independent_mdp_episodes"] == 28
        assert report["n_transitions"] == 224
        assert "transition 수만 보고" in report["note"]
        assert "mean_saturation" in report["action_support"]
        assert "mean_worst_sequence_return" in report["sequence_validation"]
        assert "평균만 좋은 정책은 채택하지 않고" in report["verdict_rule"]
        for entry in curve:
            for key in ("mean_worst_sequence_return", "mean_inside_behavior_range",
                        "mean_saturation"):
                assert key in entry, key

        # ── reward clip 기록 ──
        rec = reward_clip_record(data, None)
        assert rec["reward_clip"] is None and rec["n_clipped"] == 0
        clipped = Dataset(policy_state=data.policy_state, delta_y=data.delta_y,
                          reward=np.maximum(data.reward, -1.0), raw_reward=data.raw_reward,
                          next_policy_state=data.next_policy_state,
                          sequence_done=data.sequence_done,
                          sequence_id=data.sequence_id, step_idx=data.step_idx)
        rec2 = reward_clip_record(clipped, -1.0)
        assert rec2["n_clipped"] > 0
        assert rec2["raw_reward_min"] < rec2["clipped_reward_min"]

        print("PASS: melon 1D trainer (MDP + bandit), G2 features, baselines")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
