#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/analyze_eval.py — 실기 평가 결과 분석.

eval_meta_*.json 에서 ckpt 와 training_stats CSV 를 자동으로 매핑한 뒤
ckpt 별로 d_lat_mean / d_lat_max / ep_reward / success_rate 를 비교한다.

사용:
  python3 -m payload_rl.analyze_eval                                  # 오늘 날짜
  python3 -m payload_rl.analyze_eval --date 20260427                  # 특정 날짜
  python3 -m payload_rl.analyze_eval --date 20260428 20260429         # 여러 날짜 통합
  python3 -m payload_rl.analyze_eval --date 20260428 --tag eval_run_1

같은 ckpt_path 의 세션은 한 행/한 박스로 묶어 보여준다.
"""

import argparse
import csv
import glob
import json
import os
from datetime import datetime
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
import numpy as np

for _cand in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if any(_cand in f.name for f in _fm.fontManager.ttflist):
        matplotlib.rcParams["font.family"] = _cand
        break
matplotlib.rcParams["axes.unicode_minus"] = False


BASE = os.path.expanduser("~/chamdog_ws/results/payload_rl_stationary")
D_LAT_LIMIT = 0.5  # max_d_lateral_m


def load_training_stats(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


VALID_REASONS = ("success", "d_lateral_limit", "marker_lost", "fall")


def stats_summary(rows: List[dict]) -> Optional[dict]:
    if not rows:
        return None

    # user_abort* 처럼 trial 종료가 아닌 reason 은 통계에서 뺀다
    rows = [r for r in rows if r.get("reason") in VALID_REASONS]
    if not rows:
        return None

    def _f(k):
        return np.array([float(r[k]) for r in rows if r.get(k) not in (None, "")])

    d_mean = _f("d_lat_mean")
    d_max = _f("d_lat_max")
    rwd = _f("ep_reward")
    reasons = [r.get("reason", "") for r in rows]
    n = len(rows)

    return {
        "n": n,
        "n_success": sum(1 for r in reasons if r == "success"),
        "n_d_lat_limit": sum(1 for r in reasons if r == "d_lateral_limit"),
        "n_marker_lost": sum(1 for r in reasons if r == "marker_lost"),
        "n_fall": sum(1 for r in reasons if r == "fall"),
        # n_other 는 VALID_REASONS 4종에 안 드는 잔여 카운트. rows 가 이미
        # VALID_REASONS 로 걸러진 상태라 사실상 0 이어야 한다. 예전엔 fall 을
        # 따로 빼지 않아 fall 이 "other" 로 잡히던 버그가 있었다.
        "n_other": sum(1 for r in reasons if r not in VALID_REASONS),
        "success_rate": sum(1 for r in reasons if r == "success") / n,
        "d_lat_mean": d_mean,
        "d_lat_max": d_max,
        "ep_reward": rwd,
        "d_lat_mean_med": float(np.median(d_mean)) if len(d_mean) else 0.0,
        "d_lat_mean_p25": float(np.percentile(d_mean, 25)) if len(d_mean) else 0.0,
        "d_lat_mean_p75": float(np.percentile(d_mean, 75)) if len(d_mean) else 0.0,
        "d_lat_max_med": float(np.median(d_max)) if len(d_max) else 0.0,
        "d_lat_max_p25": float(np.percentile(d_max, 25)) if len(d_max) else 0.0,
        "d_lat_max_p75": float(np.percentile(d_max, 75)) if len(d_max) else 0.0,
        "ep_reward_mean": float(rwd.mean()) if len(rwd) else 0.0,
        "ep_reward_std": float(rwd.std()) if len(rwd) else 0.0,
    }


def short_ckpt(p: str, n: int = 36) -> str:
    name = os.path.basename(p)
    if len(name) <= n:
        return name
    return name[:n - 3] + "..."


def algo_label(name: str) -> str:
    """ckpt 파일명에서 알고리즘 라벨을 뽑는다."""
    n = name.lower()
    if "cql" in n: return "CQL"
    if "td3_bc" in n: return "TD3+BC"
    if "offline_sac" in n: return "off-SAC"
    if n.startswith("bc_"): return "BC"
    if n.startswith("ep_") or "latest" in n: return "online"
    return "?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--date", nargs="+",
                   default=[datetime.now().strftime("%Y%m%d")],
                   help="날짜 하나 또는 여러 개 (공백 구분)")
    p.add_argument("--tag", default="",
                   help="출력 PNG 구분용 suffix")
    p.add_argument("--out-dir", default=f"{BASE}/docs")
    args = p.parse_args()

    metas = []
    for d in args.date:
        metas.extend(sorted(glob.glob(f"{BASE}/{d}/eval_meta_*.json")))
    if not metas:
        print(f"[error] no eval_meta found in dates: {'+'.join(args.date)}")
        return

    # ckpt_path 기준으로 rows 누적 — 같은 ckpt 의 세션들을 한데 묶는다
    grouped: dict = {}
    for mp in metas:
        with open(mp) as f:
            meta = json.load(f)
        rows = load_training_stats(meta["training_stats_csv"])
        ck = meta["eval_ckpt_path"]
        if ck not in grouped:
            grouped[ck] = {
                "ckpt_path": ck,
                "ckpt_name": os.path.basename(ck),
                "algo": algo_label(os.path.basename(ck)),
                "kind": meta.get("eval_kind", "?"),
                "session_ts": [meta["session_ts"]],
                "rows": list(rows),
            }
        else:
            grouped[ck]["session_ts"].append(meta["session_ts"])
            grouped[ck]["rows"].extend(rows)

    sessions = []
    for ck, g in grouped.items():
        s = stats_summary(g["rows"])
        if s is None or s["n"] == 0:
            continue
        sessions.append({
            "session_ts": "+".join(g["session_ts"]),
            "ckpt_path": g["ckpt_path"],
            "ckpt_name": g["ckpt_name"],
            "kind": g["kind"],
            "algo": g["algo"],
            "stats": s,
        })
    # algo 순서로 정렬: online, CQL, off-SAC, TD3+BC, BC, ?
    algo_order = {"online": 0, "CQL": 1, "off-SAC": 2, "TD3+BC": 3, "BC": 4, "?": 99}
    sessions.sort(key=lambda x: (algo_order.get(x["algo"], 50), x["ckpt_name"]))

    if not sessions:
        print("[error] no eval sessions with valid trial data")
        return

    # ── 표 ──
    print(f"\n=== Eval results — {'+'.join(args.date)} ({len(sessions)} sessions) ===\n")
    header = (f"{'#':>2s}  {'algo':<8s} {'ckpt':<40s} {'n':>3s} "
              f"{'succ%':>6s} {'d_max_med':>10s} {'d_mean_med':>11s} "
              f"{'rwd_μ':>8s} {'rwd_σ':>7s}")
    print(header)
    print("-" * len(header))
    for i, ss in enumerate(sessions, 1):
        s = ss["stats"]
        print(f"{i:>2d}  {ss['algo']:<8s} {short_ckpt(ss['ckpt_name'],40):<40s} "
              f"{s['n']:>3d} {s['success_rate']*100:>5.0f}% "
              f"{s['d_lat_max_med']:>10.3f} {s['d_lat_mean_med']:>11.3f} "
              f"{s['ep_reward_mean']:>8.2f} {s['ep_reward_std']:>7.2f}")

    print("\nreason breakdown:")
    print(f"{'#':>2s}  {'success':>8s} {'d_lat_limit':>12s} "
          f"{'marker_lost':>12s} {'fall':>5s} {'other':>6s}")
    for i, ss in enumerate(sessions, 1):
        s = ss["stats"]
        print(f"{i:>2d}  {s['n_success']:>8d} {s['n_d_lat_limit']:>12d} "
              f"{s['n_marker_lost']:>12d} {s['n_fall']:>5d} {s['n_other']:>6d}")

    # ── Box plot 비교 ──
    n = len(sessions)
    fig, axs = plt.subplots(1, 3, figsize=(max(12, 3 * n), 6))
    labels = [f"[{i+1}] {ss['algo']}" for i, ss in enumerate(sessions)]
    colors = plt.cm.tab10(np.linspace(0, 1, n))

    # (0) d_lat_mean
    ax = axs[0]
    data = [ss["stats"]["d_lat_mean"] for ss in sessions]
    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.set_title("d_lat_mean per trial  (lower = more precise)")
    ax.set_ylabel("d_lat_mean (m)")
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # (1) d_lat_max
    ax = axs[1]
    data = [ss["stats"]["d_lat_max"] for ss in sessions]
    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.axhline(D_LAT_LIMIT, color="red", linestyle="--", lw=1,
               label=f"limit ({D_LAT_LIMIT}m)")
    ax.set_title("d_lat_max per trial  (reaching limit = fail)")
    ax.set_ylabel("d_lat_max (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # (2) ep_reward
    ax = axs[2]
    data = [ss["stats"]["ep_reward"] for ss in sessions]
    bp = ax.boxplot(data, labels=labels, patch_artist=True)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.set_title("ep_reward per trial  (higher = better)")
    ax.set_ylabel("ep_reward")
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # 범례에는 ckpt 전체 이름을 적는다
    legend_lines = [
        f"  [{i+1}] {ss['algo']:<8s} {ss['ckpt_name']}"
        for i, ss in enumerate(sessions)]
    fig.text(0.5, -0.04, "\n".join(legend_lines),
             ha="center", va="top", fontsize=8, family="monospace")

    fig.suptitle(f"Eval comparison — {'+'.join(args.date)}  "
                 f"(n={len(sessions)} sessions, payload≈9kg)",
                 fontsize=14, y=1.02)
    fig.tight_layout()

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(
        args.out_dir, f"eval_comparison_{'+'.join(args.date)}{suffix}.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"\nplot: {out_path}")

    # ── JSON summary 도 함께 저장 ──
    json_path = os.path.join(
        args.out_dir, f"eval_comparison_{'+'.join(args.date)}{suffix}.json")
    summary = []
    for ss in sessions:
        s = ss["stats"].copy()
        # numpy array 는 list 로 변환
        for k in ("d_lat_mean", "d_lat_max", "ep_reward"):
            s[k] = s[k].tolist()
        summary.append({
            "session_ts": ss["session_ts"],
            "algo": ss["algo"],
            "ckpt_name": ss["ckpt_name"],
            "ckpt_path": ss["ckpt_path"],
            "stats": s,
        })
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"json: {json_path}")


if __name__ == "__main__":
    main()
