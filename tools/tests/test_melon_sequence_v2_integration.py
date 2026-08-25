#!/usr/bin/env python3
"""sequence-v2 통합 smoke (하드웨어 없음): schedule → 수집 → 영속화 → crash 재개 → 학습.

계약이 파일 경계를 넘어 실제로 이어지는지 본다. 개별 단위 테스트가 통과해도 조립이
어긋날 수 있어서 이 경로가 따로 필요하다.
"""

import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_action import ResidualYLimits                            # noqa: E402
from payload_rl.melon_buffer import (DurableTransitionLog,                     # noqa: E402
                                     MelonReplayBufferV2, grouped_split)
from payload_rl.melon_collect_v2 import (CollectionConfig,                     # noqa: E402
                                         MelonSequenceCollector)
from payload_rl.melon_features import FeatureSpec, OFFSET_Y_INDEX              # noqa: E402
from payload_rl.melon_pending import PendingJournal                            # noqa: E402
from payload_rl.melon_policy1d import (MelonResidualYAgent,                    # noqa: E402
                                       PRIMARY_OBJECTIVE, REFERENCE_OBJECTIVE,
                                       sha256_file)
from payload_rl.melon_protocol import load_registry                            # noqa: E402
from payload_rl.melon_sequence import (build_schedule, schedule_sha256,        # noqa: E402
                                       verify_schedule)
from payload_rl.melon_train_v2 import (dataset_from_arrays, run_grouped_cv,    # noqa: E402
                                       seed_action_spread, sufficiency_report,
                                       train_fold)

GRID = [-0.06, -0.03, 0.0, 0.03, 0.06]
LIMITS = ResidualYLimits(delta_y_limit=0.08, cumulative_y_limit=0.16)
SPEC = FeatureSpec(indices=(0, 1, OFFSET_Y_INDEX), names=("roll", "pitch", "offset_y"),
                   g2_source="integration", g2_effect_min=0.8, g2_stable_min=6)


class SimRobot:
    """물리 대역: 적재가 늘면 최적 offset_y 가 이동하는 구조를 흉내낸다."""

    def __init__(self, crash_at=None):
        self.offset_y = 0.0
        self.settled = False
        self.load_kg = 9.0
        self.step_hint = 0
        self.crash_at = crash_at
        self.n_measure = 0

    def set_offset(self, ox, oy, mass):
        assert ox == 0.0 and mass == 8.0
        self.offset_y, self.settled = oy, False

    def wait_settled(self):
        self.settled = True

    def observe_raw_state(self):
        assert self.settled, "정착 전 관측"
        s = np.zeros(35, np.float32)
        s[0] = 0.02 * self.step_hint            # roll: 적재에 반응
        s[1] = 2.7 - 0.03 * self.step_hint      # pitch: 적재에 반응
        s[OFFSET_Y_INDEX] = self.offset_y
        return s

    def drive_forward(self):
        pass

    def measure_reward(self):
        self.n_measure += 1
        if self.crash_at == self.n_measure:
            raise KeyboardInterrupt("simulated crash")
        target = -0.008 * self.step_hint
        d_lat = abs(self.offset_y - target) + 0.02
        return float(-40.0 * (self.offset_y - target) ** 2 - 0.1), float(d_lat)

    def prompt_add_melon(self, step):
        self.step_hint = step.step_idx

    def confirm(self, message):
        return True


def collect(rows, tmp, digest, sequences, crash_at=None):
    bot = SimRobot(crash_at=crash_at)
    buffer = MelonReplayBufferV2(policy_state_dim=SPEC.dim, schedule_sha256=digest)
    journal = PendingJournal(tmp)
    log = DurableTransitionLog(os.path.join(tmp, "transitions.jsonl"))
    config = CollectionConfig(limits=LIMITS, fixed_offset_x=0.0,
                             fixed_declared_mass_kg=8.0, safe_return_neutral_y=0.0,
                             sequence_start_y=0.0, schedule_sha256=digest)
    collector = MelonSequenceCollector(bot, config, SPEC, buffer, journal,
                                       durable_log=log)
    for sid in sequences:
        bot.step_hint = 0
        collector.run_sequence([r for r in rows if r.sequence_id == sid])
    return collector, buffer, log, journal


def main():
    tmp = tempfile.mkdtemp(prefix="melon_integ_")
    try:
        # ── 1. schedule ──
        reg = load_registry(os.path.join(ROOT, "experiments", "melon_202608",
                                         "melons.json"))
        rows = build_schedule(reg.masses_g, reg.baseline_kg, target_grid=GRID,
                              sequence_start_y=0.0, delta_y_limit=0.08,
                              cumulative_y_limit=0.16, panel_repeats=1,
                              seed=20260820, training_ids=reg.training_ids)
        verify_schedule(rows, panel_repeats=1, sequence_start_y=0.0,
                        delta_y_limit=0.08, cumulative_y_limit=0.16,
                        training_ids=reg.training_ids)
        digest = schedule_sha256(rows)

        # ── 2. 수집 (14 sequence 전부) ──
        collector, buffer, log, journal = collect(rows, tmp, digest, range(1, 15))
        assert len(buffer) == 112, len(buffer)
        assert journal.read() is None
        arrays = buffer.arrays()
        assert arrays["sequence_done"].sum() == 14
        assert np.all(arrays["physical_delta_3d"][:, [0, 2]] == 0)

        # ── 3. 영속 로그로 buffer 를 복원할 수 있다 ──
        recovered = DurableTransitionLog(log.path).replay(SPEC.dim, digest)
        assert len(recovered) == 112
        assert np.allclose(recovered.arrays()["reward"], arrays["reward"], atol=1e-6)

        # ── 4. 저장 → 로드 → dataset ──
        buf_path = os.path.join(tmp, "melon_v2.npz")
        buffer.save(buf_path, extra_manifest={"schedule_sha256": digest})
        reloaded, meta = MelonReplayBufferV2.load(buf_path)
        assert meta["schedule_sha256"] == digest and len(reloaded) == 112
        data = dataset_from_arrays(reloaded.arrays())
        assert data.n_transitions == 112 and data.n_sequences == 14

        # ── 5. crash 중간 종료: pending 이 남고 자동 소비되지 않는다 ──
        crash_dir = tempfile.mkdtemp(dir=tmp)
        bot = SimRobot(crash_at=3)
        cbuf = MelonReplayBufferV2(policy_state_dim=SPEC.dim, schedule_sha256=digest)
        cjournal = PendingJournal(crash_dir)
        clog = DurableTransitionLog(os.path.join(crash_dir, "transitions.jsonl"))
        ccfg = CollectionConfig(limits=LIMITS, fixed_offset_x=0.0,
                               fixed_declared_mass_kg=8.0, safe_return_neutral_y=0.0,
                               sequence_start_y=0.0, schedule_sha256=digest)
        ccol = MelonSequenceCollector(bot, ccfg, SPEC, cbuf, cjournal,
                                      durable_log=clog)
        try:
            ccol.run_sequence([r for r in rows if r.sequence_id == 1])
            raise AssertionError("crash 가 발생하지 않았다")
        except KeyboardInterrupt:
            pass
        # 완성된 2개는 파일에 남았고, 3번째는 pending 도 없다(측정 자체가 죽었으므로)
        done_lines = [l for l in open(clog.path, encoding="utf-8").read().splitlines() if l]
        assert len(done_lines) == 2, len(done_lines)
        assert cjournal.read() is None, "측정 실패 시점에 pending 이 생겼다"
        # 새 프로세스가 파일만으로 복구한다
        restored = DurableTransitionLog(clog.path).replay(SPEC.dim, digest)
        assert len(restored) == 2 and restored.arrays()["step_idx"].tolist() == [0, 1]

        # ── 6. 두 목적 학습 (같은 buffer) ──
        folds = grouped_split(data.sequence_id, n_folds=4, seed=42)
        train_rows, val_rows = folds[0]
        mdp, mdp_agent = train_fold(data, train_rows, val_rows,
                                    objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
                                    hidden=32, delta_y_limit=0.08, seed=0,
                                    steps=400, eval_every=200, bc_weight=2.5)
        bandit, _ = train_fold(data, train_rows, val_rows,
                               objective=REFERENCE_OBJECTIVE, gamma_mdp=0.9,
                               hidden=32, delta_y_limit=0.08, seed=0,
                               steps=400, eval_every=200, bc_weight=2.5)
        assert mdp.gamma == 0.9 and bandit.gamma == 0.0
        assert mdp.sequence_metrics["n_val_sequences"] == len(set(
            data.sequence_id[val_rows]))
        assert all(abs(v) <= 0.08 + 1e-6 for v in mdp.val_delta_y)
        assert 0.0 <= mdp.support["inside_behavior_range"] <= 1.0

        # ── 7. checkpoint manifest 가 전 계약을 담는다 ──
        from payload_rl.melon_features import PolicyNormalizer
        norm = PolicyNormalizer.fit(data.policy_state, data.sequence_id, train_rows)
        ckpt = os.path.join(tmp, "melon_seq_mdp.pt")
        manifest = mdp_agent.save(
            ckpt, objective=PRIMARY_OBJECTIVE, limits=LIMITS,
            feature_meta=SPEC.meta(), normalization=norm.meta(),
            dataset_sha256=sha256_file(buf_path), schedule_sha256=digest)
        assert manifest["primary_objective"] == "sequence_mdp"
        assert manifest["reference_objective"] == "horizon1_bandit"
        assert manifest["sequence_schedule_sha256"] == digest
        assert manifest["dataset_sha256"] == sha256_file(buf_path)
        assert manifest["policy_action_dim"] == 1
        assert manifest["physical_action_adapter"] == [0, "delta_y", 0]
        assert manifest["features"]["policy_state_dim"] == SPEC.dim
        assert manifest["normalization"]["fit_rows"] == len(train_rows)
        # 저장된 manifest 파일과 일치
        on_disk = json.load(open(ckpt + ".manifest.json", encoding="utf-8"))
        assert on_disk["sequence_schedule_sha256"] == digest

        # ── 8. 다중 seed + 충분성 보고 ──
        results = run_grouped_cv(data, objective=PRIMARY_OBJECTIVE, gamma_mdp=0.9,
                                 hidden=32, delta_y_limit=0.08, seeds=(0, 1),
                                 steps=200, n_folds=4, bc_weight=2.5)
        assert len(results) == 8
        spread = seed_action_spread(results)
        report = sufficiency_report(data, [], results)
        assert report["n_independent_mdp_episodes"] == 14
        assert report["n_transitions"] == 112
        assert np.isfinite(report["action_support"]["mean_saturation"])

        print(f"PASS: sequence-v2 통합 smoke "
              f"(14 seq / 112 transition, sha={digest[:12]}, "
              f"seed sd={spread['sd_of_seed_means']:.5f})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
