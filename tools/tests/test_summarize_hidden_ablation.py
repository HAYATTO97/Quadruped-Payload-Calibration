#!/usr/bin/env python3
"""Regression tests for the preregistered hidden-ablation verdict."""

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "summarize_hidden_ablation.py"
SPEC = importlib.util.spec_from_file_location("summarize_hidden_ablation", MODULE_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _report(hidden, primary, sha):
    return {
        "entropy_coords_in_ckpt": "normalized",
        "arch": {"hidden": hidden},
        "buffer_sha256": "buffer",
        "checkpoint_sha256": sha,
        "primary": {"median_abs_dy_minus_ystar": primary},
        "det_action": {"median": [0.0, -0.02, 0.0]},
        "supporting": {"median_abs_pred_bias": primary * 3.0},
        "support_inside_frac": 1.0,
        "saturation_frac": [0.0, 0.0, 0.0],
    }


def test_establishes_effect_only_when_all_preregistered_gates_pass():
    reports = {}
    for mode in MOD.STATE_MODES:
        for hidden, value in ((16, 0.004), (32, 0.010), (128, 0.012)):
            for seed in MOD.SEEDS:
                reports[(hidden, seed, mode)] = _report(
                    hidden, value + (seed - 12) * 0.0001,
                    f"{mode}-{hidden}-{seed}")
    summary = MOD.summarize(reports)
    assert summary["verdict"] == "SMALLER_HIDDEN_BENEFIT_ESTABLISHED"
    assert summary["comparison_to_h128"]["best_hidden_all"] == 16
    assert summary["comparison_to_h128"]["positive_seed_count"] == 3


def test_rejects_effect_when_improvement_is_below_threshold():
    reports = {}
    for mode in MOD.STATE_MODES:
        for hidden, value in ((16, 0.0081), (32, 0.009), (128, 0.012)):
            for seed in MOD.SEEDS:
                reports[(hidden, seed, mode)] = _report(
                    hidden, value, f"{mode}-{hidden}-{seed}")
    summary = MOD.summarize(reports)
    assert summary["verdict"] == "SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED"


def test_reports_na_instead_of_degenerate_zero_when_h128_is_best():
    """best 가 128 이면 improvement 0.0 / 0-of-3 은 퇴화값이다.

    2026-08-24 C축 실행이 이 경우였고, Markdown 의 `0.00000 m` 과 `0/3` 이
    "seed 가 불일치했다" 로 오독될 수 있었다. 비교 대상이 없다는 뜻이어야 한다.
    """
    reports = {}
    for mode in MOD.STATE_MODES:
        for hidden, value in ((16, 0.016), (32, 0.016), (128, 0.009)):
            for seed in MOD.SEEDS:
                reports[(hidden, seed, mode)] = _report(
                    hidden, value, f"{mode}-{hidden}-{seed}")
    summary = MOD.summarize(reports)
    comp = summary["comparison_to_h128"]
    assert comp["best_hidden_all"] == 128
    assert comp["comparison_applicable"] is False
    assert summary["verdict"] == "SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED"
    md = MOD.render_markdown(summary)
    assert "`N/A` (best hidden 이 128 — 비교 대상 없음)" in md
    assert "0.00000 m" not in md
    assert "`0/3`" not in md


def test_comparison_is_applicable_when_a_smaller_hidden_wins():
    reports = {}
    for mode in MOD.STATE_MODES:
        for hidden, value in ((16, 0.004), (32, 0.010), (128, 0.012)):
            for seed in MOD.SEEDS:
                reports[(hidden, seed, mode)] = _report(
                    hidden, value, f"{mode}-{hidden}-{seed}")
    summary = MOD.summarize(reports)
    assert summary["comparison_to_h128"]["comparison_applicable"] is True
    assert "N/A" not in MOD.render_markdown(summary)
