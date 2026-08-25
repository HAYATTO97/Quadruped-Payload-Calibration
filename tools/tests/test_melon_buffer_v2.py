#!/usr/bin/env python3
"""buffer v2 round trip, v1 호환, 정책 상태 누출 차단, grouped split leakage 차단."""

import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_buffer import (BufferSchemaError, MelonReplayBufferV2,  # noqa: E402
                                     MelonTransition, grouped_split,
                                     load_v1_arrays)
from payload_rl.melon_features import (FORBIDDEN_POLICY_KEYS, FeatureSpec,    # noqa: E402
                                       FeatureSpecError, OFFSET_Y_INDEX,
                                       PolicyNormalizer,
                                       assert_no_forbidden_keys)
from payload_rl.replay_buffer import ReplayBuffer                             # noqa: E402

HASH = "e" * 64
SPEC = FeatureSpec(indices=(0, 1, 7, OFFSET_Y_INDEX),
                   names=("roll_deg", "pitch_deg", "jp_2", "offset_y"),
                   g2_source="synthetic", g2_effect_min=0.8, g2_stable_min=6)


def make_transition(seq, step, rng):
    raw = rng.normal(size=35).astype(np.float32)
    raw[OFFSET_Y_INDEX] = 0.01 * step
    nxt = rng.normal(size=35).astype(np.float32)
    nxt[OFFSET_Y_INDEX] = 0.01 * (step + 1)
    return MelonTransition(
        raw_state=raw, selected_policy_state=SPEC.select(raw),
        policy_action_delta_y=0.01, physical_delta_3d=(0.0, 0.01, 0.0),
        reward=-0.1 - 0.01 * step, raw_reward=-0.1 - 0.01 * step,
        actual_next_raw_state=nxt, actual_next_policy_state=SPEC.select(nxt),
        sequence_done=(step == 7), sequence_id=seq, step_idx=step,
        trial_uid=seq * 100 + step, pre_y=0.01 * step, post_y=0.01 * step + 0.01,
        behavior_target_y=0.01 * step + 0.01, success=True, reason="success",
        schedule_sha256=HASH, d_lateral=0.03,
        metadata={"logged_true_mass_kg": 9.0 + 0.27 * step,
                  "added_melon_id": str(step or ""), "cumulative_melon_ids": "1+2"})


def main():
    tmp = tempfile.mkdtemp(prefix="melon_buf_")
    try:
        rng = np.random.RandomState(0)
        buffer = MelonReplayBufferV2(policy_state_dim=SPEC.dim, schedule_sha256=HASH)
        for seq in range(1, 15):
            for step in range(8):
                buffer.push(make_transition(seq, step, rng))
        assert len(buffer) == 112, len(buffer)

        # ── x/mass delta 가 0 이 아니면 거부 ──
        bad = make_transition(1, 0, rng)
        try:
            MelonTransition(**{**bad.__dict__, "physical_delta_3d": (0.01, 0.01, 0.0)})
            raise AssertionError("x delta 가 0 이 아닌데 통과했다")
        except BufferSchemaError as exc:
            assert "x/mass" in str(exc), exc

        # ── schedule hash 불일치 거부 ──
        try:
            other = make_transition(1, 0, rng)
            other.schedule_sha256 = "f" * 64
            buffer.push(other)
            raise AssertionError("다른 schedule hash 가 통과했다")
        except BufferSchemaError as exc:
            assert "schedule hash" in str(exc), exc

        # ── round trip ──
        path = os.path.join(tmp, "melon_v2.npz")
        buffer.save(path, extra_manifest={"note": "test"})
        loaded, meta = MelonReplayBufferV2.load(path)
        assert meta["schema"] == "payload_rl.melon_replay_buffer.v2"
        assert meta["n_transitions"] == 112 and meta["note"] == "test"
        assert len(loaded) == 112
        a, b = buffer.arrays(), loaded.arrays()
        for key in a:
            assert np.allclose(a[key].astype(np.float64), b[key].astype(np.float64)), key
        assert loaded.rows[0].reason == "success"
        assert loaded.rows[0].metadata["added_melon_id"] == ""
        # 실제 next_state 가 0 이 아니다 (zero next_state 금지)
        assert np.abs(a["actual_next_raw_state"]).sum() > 0
        assert a["sequence_done"].sum() == 14, a["sequence_done"].sum()

        # ── true mass / 참외 ID 는 metadata 에만, 정책 상태에는 없다 ──
        assert SPEC.dim == 4
        policy = a["selected_policy_state"]
        masses = np.array([r.metadata["logged_true_mass_kg"] for r in loaded.rows])
        for col in range(policy.shape[1]):
            assert not np.allclose(policy[:, col], masses), f"col {col} 이 true mass 다"
        meta_keys = set(loaded.rows[0].metadata)
        assert meta_keys & set(FORBIDDEN_POLICY_KEYS), "metadata 에는 남아 있어야 한다"
        try:
            assert_no_forbidden_keys({"offset_y": 1.0, "true_mass_kg": 9.0})
            raise AssertionError("금지 키가 정책 입력으로 통과했다")
        except FeatureSpecError as exc:
            assert "true_mass_kg" in str(exc), exc
        assert_no_forbidden_keys({"offset_y": 1.0, "roll_deg": 0.1})

        # FeatureSpec 자체가 제외 인덱스/offset_y 누락을 막는다
        for bad_idx, needle in (((0, 1), "offset_y"), ((31, OFFSET_Y_INDEX), "제외 대상")):
            try:
                FeatureSpec(indices=bad_idx, names=tuple("x" * len(bad_idx)),
                            g2_source="s", g2_effect_min=0.8, g2_stable_min=6)
                raise AssertionError(f"{bad_idx} 가 통과했다")
            except FeatureSpecError as exc:
                assert needle in str(exc), exc

        # ── v1 호환 reader ──
        v1 = ReplayBuffer(capacity=10, state_dim=35, action_dim=3)
        for i in range(5):
            v1.push(np.full(35, i, np.float32), np.array([0.0, 0.01, 0.0], np.float32),
                    -0.1, np.full(35, i + 1, np.float32), True, 0.02)
        v1_path = os.path.join(tmp, "v1.npz")
        v1.save(v1_path)
        arrays = load_v1_arrays(v1_path)
        assert arrays["states"].shape == (5, 35) and arrays["actions"].shape == (5, 3)
        assert arrays["dones"].all()
        # v1 을 v2 loader 로 읽으면 명확히 실패한다
        try:
            MelonReplayBufferV2.load(v1_path)
            raise AssertionError("v1 을 v2 로 읽었다")
        except BufferSchemaError as exc:
            assert "meta_json" in str(exc), exc
        # v1 reader 는 여전히 원래 클래스로도 동작한다 (회귀)
        restored = ReplayBuffer(capacity=10, state_dim=35, action_dim=3)
        restored.load(v1_path)
        assert len(restored) == 5

        # ── grouped split: sequence 단위, leakage 없음 ──
        seq_ids = a["sequence_id"]
        folds = grouped_split(seq_ids, n_folds=4, seed=42)
        assert len(folds) == 4
        seen_val = set()
        for train_rows, val_rows in folds:
            train_seq = set(seq_ids[train_rows])
            val_seq = set(seq_ids[val_rows])
            assert not (train_seq & val_seq), "sequence 가 양쪽에 있다"
            # 같은 sequence 의 8 step 이 통째로 한쪽에 있어야 한다
            for sid in val_seq:
                assert (seq_ids[val_rows] == sid).sum() == 8, sid
            seen_val |= val_seq
        assert seen_val == set(seq_ids), "모든 sequence 가 한 번은 validation 이어야 한다"
        try:
            grouped_split(np.array([1, 1, 2]), n_folds=4)
            raise AssertionError("sequence 수보다 많은 fold 가 통과했다")
        except BufferSchemaError:
            pass

        # ── 정규화는 training fold 통계로만 fit ──
        train_rows, val_rows = folds[0]
        norm = PolicyNormalizer.fit(policy, seq_ids, train_rows)
        assert norm.fit_rows == len(train_rows)
        assert set(norm.fit_sequence_ids) == set(int(s) for s in seq_ids[train_rows])
        assert not (set(norm.fit_sequence_ids) & set(int(s) for s in seq_ids[val_rows]))
        expected_mean = policy[train_rows].mean(axis=0)
        assert np.allclose(np.array(norm.mean), expected_mean, atol=1e-5)
        # validation 통계가 섞이지 않았음을 직접 확인
        all_mean = policy.mean(axis=0)
        assert not np.allclose(np.array(norm.mean), all_mean, atol=1e-9)

        print("PASS: melon buffer v2 / v1 compat / grouped split")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
