#!/usr/bin/env python3
"""Summarize the preregistered Site-A C-axis hidden-width ablation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


HIDDENS = (16, 32, 128)
SEEDS = (11, 12, 13)
STATE_MODES = ("all", "temporal-val")
MIN_IMPROVEMENT_M = 0.005
NAME_RE = re.compile(
    r"^c_axis_h(?P<hidden>16|32|128)_seed(?P<seed>11|12|13)_"
    r"(?P<mode>all|temporal-val)\.json$")


def load_reports(eval_dir: Path) -> dict[tuple[int, int, str], dict]:
    reports: dict[tuple[int, int, str], dict] = {}
    for path in sorted(eval_dir.glob("c_axis_h*_seed*_*.json")):
        match = NAME_RE.match(path.name)
        if not match:
            continue
        key = (int(match["hidden"]), int(match["seed"]), match["mode"])
        if key in reports:
            raise ValueError(f"duplicate report: {key}")
        report = json.loads(path.read_text())
        if report.get("entropy_coords_in_ckpt") != "normalized":
            raise ValueError(f"non-normalized checkpoint: {path}")
        if int(report.get("arch", {}).get("hidden", -1)) != key[0]:
            raise ValueError(f"hidden mismatch: {path}")
        reports[key] = report

    expected = {(h, s, m) for h in HIDDENS for s in SEEDS for m in STATE_MODES}
    missing = sorted(expected - reports.keys())
    if missing:
        raise ValueError(f"missing reports: {missing}")
    hashes = {report["buffer_sha256"] for report in reports.values()}
    if len(hashes) != 1:
        raise ValueError(f"buffer hash mismatch: {sorted(hashes)}")
    return reports


def summarize(reports: dict[tuple[int, int, str], dict]) -> dict:
    modes = {}
    for mode in STATE_MODES:
        hidden_rows = {}
        for hidden in HIDDENS:
            rows = []
            for seed in SEEDS:
                report = reports[(hidden, seed, mode)]
                rows.append({
                    "seed": seed,
                    "primary_m": float(
                        report["primary"]["median_abs_dy_minus_ystar"]),
                    "median_dy_m": float(report["det_action"]["median"][1]),
                    "pred_abs_bias_m": float(
                        report["supporting"]["median_abs_pred_bias"]),
                    "support_inside_frac": float(report["support_inside_frac"]),
                    "dy_saturation_frac": float(report["saturation_frac"][1]),
                    "checkpoint_sha256": report["checkpoint_sha256"],
                })
            hidden_rows[str(hidden)] = {
                "seeds": rows,
                "primary_median_m": float(np.median([r["primary_m"] for r in rows])),
                "pred_abs_bias_median_m": float(
                    np.median([r["pred_abs_bias_m"] for r in rows])),
                "median_dy_across_seeds_m": float(
                    np.median([r["median_dy_m"] for r in rows])),
                "min_support_inside_frac": float(
                    min(r["support_inside_frac"] for r in rows)),
                "max_dy_saturation_frac": float(
                    max(r["dy_saturation_frac"] for r in rows)),
            }
        best = min(HIDDENS, key=lambda h: hidden_rows[str(h)]["primary_median_m"])
        modes[mode] = {"hiddens": hidden_rows, "best_hidden": best}

    best = int(modes["all"]["best_hidden"])
    primary = modes["all"]["hiddens"]
    improvement = (primary["128"]["primary_median_m"]
                   - primary[str(best)]["primary_median_m"])
    paired = []
    for index, seed in enumerate(SEEDS):
        delta = (primary["128"]["seeds"][index]["primary_m"]
                 - primary[str(best)]["seeds"][index]["primary_m"])
        paired.append({"seed": seed, "improvement_m": float(delta)})
    paired_positive = sum(row["improvement_m"] > 0 for row in paired)
    temporal_best = int(modes["temporal-val"]["best_hidden"])
    # best 가 128 이면 improvement 는 128 을 자신과 비교한 값(항상 0.0)이고
    # paired_positive 도 항상 0 이다. 이 퇴화값을 그대로 찍으면 "seed 가 불일치했다" 로
    # 오독된다 — 실제로는 비교할 후보가 없었다는 뜻이다. 명시적으로 구분한다.
    comparison_applicable = best != 128
    established = bool(
        comparison_applicable
        and improvement >= MIN_IMPROVEMENT_M
        and paired_positive >= 2
        and temporal_best == best
    )
    return {
        # v2 (2026-08-24): comparison_applicable 추가 + best==128 일 때 Markdown 이
        # 퇴화값 대신 N/A 를 찍는다. 수치·gate·verdict 는 v1 과 동일하다.
        "schema": "payload_rl.hidden_ablation.v2",
        "contract": {
            "hiddens": list(HIDDENS), "seeds": list(SEEDS),
            "state_modes": list(STATE_MODES),
            "min_improvement_m": MIN_IMPROVEMENT_M,
            "required_positive_seeds": 2,
            "automatic_policy_promotion": False,
        },
        "buffer_sha256": next(iter(
            report["buffer_sha256"] for report in reports.values())),
        "modes": modes,
        "comparison_to_h128": {
            "comparison_applicable": comparison_applicable,
            "best_hidden_all": best,
            "best_hidden_temporal_val": temporal_best,
            "median_improvement_m": float(improvement),
            "paired_seed_improvements": paired,
            "positive_seed_count": paired_positive,
        },
        "verdict": (
            "SMALLER_HIDDEN_BENEFIT_ESTABLISHED" if established
            else "SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED"
        ),
        "scope": "hardware-free diagnostic only; no checkpoint promotion",
    }


def render_markdown(summary: dict) -> str:
    lines = [
        "# Site-A C축 hidden ablation",
        "",
        f"- verdict: **{summary['verdict']}**",
        f"- buffer SHA256: `{summary['buffer_sha256']}`",
        "- scope: hardware-free diagnostic only; no checkpoint promotion",
        "",
        "| states | hidden | primary median (m) | predicted |bias| median (m) | median dy (m) | min support | max dy saturation |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in STATE_MODES:
        for hidden in HIDDENS:
            row = summary["modes"][mode]["hiddens"][str(hidden)]
            lines.append(
                f"| {mode} | {hidden} | {row['primary_median_m']:.5f} | "
                f"{row['pred_abs_bias_median_m']:.5f} | "
                f"{row['median_dy_across_seeds_m']:+.5f} | "
                f"{row['min_support_inside_frac']:.3f} | "
                f"{row['max_dy_saturation_frac']:.3f} |"
            )
    comp = summary["comparison_to_h128"]
    lines += [
        "",
        f"- all-state best hidden: `{comp['best_hidden_all']}`",
        f"- temporal-val best hidden: `{comp['best_hidden_temporal_val']}`",
        (f"- h128 대비 중앙 개선: `{comp['median_improvement_m']:.5f} m`"
         if comp["comparison_applicable"]
         else "- h128 대비 중앙 개선: `N/A` (best hidden 이 128 — 비교 대상 없음)"),
        (f"- seed별 개선 방향 일치: `{comp['positive_seed_count']}/3`"
         if comp["comparison_applicable"]
         else "- seed별 개선 방향 일치: `N/A` (비교 대상 없음)"),
        "- 판정 gate: 작은 hidden의 개선 >=0.005 m, 2/3 seed 같은 방향, temporal-val best 일치.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    summary = summarize(load_reports(Path(args.eval_dir)))
    out_json, out_md = Path(args.out_json), Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    out_md.write_text(render_markdown(summary))
    print(render_markdown(summary), end="")
    print(f"[json] {out_json}")
    print(f"[md] {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
