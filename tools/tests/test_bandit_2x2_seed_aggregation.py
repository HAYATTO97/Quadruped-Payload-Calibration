#!/usr/bin/env python3
"""bandit_2x2 SAC seed 집계의 fold별 지표 보존 회귀 테스트."""

import importlib.util
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "bandit_2x2.py"
SPEC = importlib.util.spec_from_file_location("bandit_2x2", MODULE_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def test_sac_seed_aggregation_preserves_reward_and_dlat_folds():
    """seed 집계에서 dlat_folds 누락 시 §4b가 KeyError로 죽는 문제를 잡는다."""
    per_seed = [
        {
            "ope_mean": -0.20,
            "action_mean": [0.01, -0.02, 0.10],
            "fold_scores": [-0.10, -0.30],
            "dlat_folds": [0.08, 0.12],
        },
        {
            "ope_mean": -0.40,
            "action_mean": [0.03, -0.04, 0.30],
            "fold_scores": [-0.20, -0.40],
            "dlat_folds": [0.10, 0.14],
        },
    ]

    got = MOD.aggregate_sac_seeds("SAC", per_seed)

    np.testing.assert_allclose(got["fold_scores"], [-0.15, -0.35])
    np.testing.assert_allclose(got["dlat_folds"], [0.09, 0.13])
    np.testing.assert_allclose(got["action_mean"], [0.02, -0.03, 0.20])
    assert got["ope_mean"] == -0.25

