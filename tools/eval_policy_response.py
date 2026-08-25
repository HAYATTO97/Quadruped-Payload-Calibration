#!/usr/bin/env python3
"""정책 하나를 물리 응답모형으로 채점한다 (ROS·로봇 없이).

2026-08-21 합의 지표 (Codex/Claude, `.agents/to_codex/20260821_160256_*`):
  주 지표  : median |det_dy - y*|
  보조 지표: 예측 |bias| = |intercept + slope * det_dy|, 그리고 시간 hold-out
  기록만  : val critic MSE (단독 게이트로 쓰지 않는다)

왜 이 도구가 필요한가 — critic 이 상수예측 기준선을 이겨도 **argmax 위치는 틀릴 수 있다**
(08-11: 상태 20개 중 85% 가 Q 최대점이 행동 격자 끝). 그래서 "학습됐는가" 를 val MSE 로
묻지 않고 "정책이 실제로 어디를 가리키는가" 로 묻는다.

Q sweep 의 집계 정의를 인자로 남긴다 — 2026-08-21 에 Claude(버퍼 x·mass 고정, 범위 0.3644)와
Codex(정책의 결정적 x·mass, 0.34845)가 다른 값을 얻었고 결론(최대점 y=-0.04)만 같았다.
`--sweep-xm` 로 어느 정의인지 항상 명시하고 출력에 박아 둔다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

# Site-A 4 m / basket-on / 2026-08-21 O100 공식 54행+100행 적합
DEFAULT_INTERCEPT = -0.07374
DEFAULT_SLOPE = -3.00210
DEFAULT_Y_STAR = -0.0246


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def actor_forward(ck: dict, states: np.ndarray):
    """배포 경로와 동일: a = scale * tanh(mean_head(h)) + bias."""
    sd = ck["actor"]
    h = torch.from_numpy(states.astype(np.float32))
    for i in (0, 2):
        h = torch.relu(F.linear(h, sd[f"net.{i}.weight"], sd[f"net.{i}.bias"]))
    mean = F.linear(h, sd["mean_head.weight"], sd["mean_head.bias"])
    norm = torch.tanh(mean)
    scale = ck["action_scale"].reshape(1, -1)
    bias = ck["action_bias"].reshape(1, -1)
    return (scale * norm + bias).detach().numpy(), norm.detach().numpy()


def critic_min(ck: dict, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    sd = ck["critic"]
    x = torch.from_numpy(np.column_stack([states, actions]).astype(np.float32))
    outs = []
    for q in ("q1", "q2"):
        h = x
        for i in (0, 2):
            h = torch.relu(F.linear(h, sd[f"{q}.{i}.weight"], sd[f"{q}.{i}.bias"]))
        outs.append(F.linear(h, sd[f"{q}.4.weight"], sd[f"{q}.4.bias"]))
    return torch.min(*outs).detach().numpy().reshape(-1)


def q_sweep(ck, states, buffer_actions, det_actions, *, mode: str,
            box_half: float, points: int) -> dict:
    """a_y 를 box 전체로 쓸며 mean min(Q1,Q2) 를 본다.

    mode="buffer" : x·mass 를 버퍼 실측값으로 고정 (Claude 2026-08-21 정의)
    mode="policy" : x·mass 를 정책의 결정적 출력으로 고정 (Codex 정의)
    """
    if mode == "buffer":
        base = buffer_actions.copy()
    elif mode == "policy":
        base = det_actions.copy()
    else:
        raise ValueError(f"unknown sweep-xm mode: {mode}")
    ys = np.linspace(-box_half, box_half, points)
    means = []
    for yv in ys:
        aa = base.copy()
        aa[:, 1] = yv
        means.append(float(critic_min(ck, states, aa).mean()))
    means = np.asarray(means)
    return {
        "mode": mode, "points": int(points), "box_half": float(box_half),
        "q_at_argmax": float(means.max()), "q_min": float(means.min()),
        "q_range": float(means.max() - means.min()),
        "argmax_y": float(ys[int(means.argmax())]),
        "at_box_edge": bool(abs(abs(float(ys[int(means.argmax())])) - box_half) < 1e-9),
        "grid": ys.tolist(), "q_mean": means.tolist(),
    }


AXES = ("dx", "dy", "dmass")
# 사전등록 §3.2 의 축별 국소 창 (±). `offline_selection.S_LOCAL_WINDOWS` 와 같은 값이어야 한다.
LOCAL_WINDOWS = {"dx": 0.010, "dy": 0.015, "dmass": 0.50}
LOCAL_MIN_COUNT = 3


def support_report(det: np.ndarray, actions: np.ndarray) -> dict:
    """축별 support + 국소 창 밀도 (T3).

    ① 축별 min/max 안인가 ② 각 채점 행동 주변 국소 창에 관측이 `LOCAL_MIN_COUNT` 개 이상인가.
    `dy` 가 밖이면 보상모형이 외삽하므로 **채점 불가**, `dx`·`dmass` 는 warn 이다
    (사전등록 §4 게이트 (a) 두 층 중 선택-support 층).
    """
    per = {}
    lo, hi = actions.min(axis=0), actions.max(axis=0)
    for i, ax in enumerate(AXES):
        inside = (det[:, i] >= lo[i]) & (det[:, i] <= hi[i])
        win = LOCAL_WINDOWS[ax]
        dense = np.array([
            int(np.sum(np.abs(actions[:, i] - v) <= win)) >= LOCAL_MIN_COUNT
            for v in det[:, i]])
        per[ax] = {
            "buffer_min": float(lo[i]), "buffer_max": float(hi[i]),
            "inside_frac": float(inside.mean()),
            "window": win, "min_count": LOCAL_MIN_COUNT,
            "dense_frac": float(dense.mean()),
            "eligible_frac": float((inside & dense).mean()),
        }
    # 사전등록 §3.2/§4(a): **세 축 중 하나라도** S 국소 support 실패면 채점·승격 불가다.
    # 이전 판은 구 `model_selection_spec` 의 "dy 만 부적격, dx·dmass warn" 규칙을 썼다 —
    # 동결 문서가 이긴다 (Codex `20260825_193212` F5). 축별 상세는 진단으로 남긴다.
    failing = [ax for ax in AXES if per[ax]["eligible_frac"] < 1.0]
    all_ok = not failing
    dy_ok = per["dy"]["eligible_frac"] >= 1.0
    return {
        "per_axis": per,
        "eligible": bool(all_ok),            # **판정**: 세 축 모두 통과해야 채점·승격 가능
        "failing_axes": failing,
        "dy_eligible": bool(dy_ok),          # 진단: 어느 축이 깼는지 구분용 (판정 아님)
        "all_axes_eligible": bool(all_ok),   # 하위 호환 (= eligible)
        "verdict": "eligible" if all_ok else "ineligible",
        "note": ("세 축 중 하나라도 S 국소 support 실패 → 채점·승격 불가 (사전등록 §3.2·§4(a)). "
                 "failing_axes 는 진단용이며 판정은 eligible 한 필드다."),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--buffer", required=True, help="정책을 채점할 상태 집합")
    ap.add_argument("--states", choices=["all", "temporal-val"], default="all",
                    help="temporal-val = 뒤쪽 --val-ratio 만 (시간 hold-out)")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--y-star", type=float, default=DEFAULT_Y_STAR)
    ap.add_argument("--intercept", type=float, default=DEFAULT_INTERCEPT)
    ap.add_argument("--slope", type=float, default=DEFAULT_SLOPE)
    # **기본값은 음수 sentinel = ckpt `action_scale[1]`(y) 에서 읽는다** (2026-08-24).
    # 예전 기본 0.04 는 **대칭 가정**이라 x±0.04/y±0.06 ckpt 를 평가하면 조용히 틀린다 —
    # box_edge_frac 이 |dy|>0.04 를 경계로 오판하고 q_sweep 격자가 새로 넓힌
    # [0.04, 0.06] 구간을 아예 안 훑는다. 기본이 옳아야 임의 평가가 안 틀린다.
    # 과거 산출물 재현이 필요한 두 ablation 러너
    # (run_hidden_ablation.sh / run_entropy_ablation.sh)는 0.04 를 **명시**로 넘긴다.
    ap.add_argument("--box-half", type=float, default=-1.0,
                    help="q_sweep 격자·box_edge_frac 의 기준 반폭(m). "
                         "기본 음수 = ckpt action_scale[1](y) 에서 읽는다. "
                         "과거 산출물 재현에는 0.04 를 명시로 줄 것")
    ap.add_argument("--sweep-xm", choices=["buffer", "policy", "none"],
                    default="buffer")
    ap.add_argument("--sweep-points", type=int, default=17)
    ap.add_argument("--label", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    # --box-half 는 물리 반폭(m)이다. **음수는 sentinel**(ckpt 에서 읽기), 0 은 무의미,
    # 0.15 초과는 단위 착오(cm 를 m 로 준 경우)로 본다 — mdp.py 의 상한과 같은 문턱이다.
    box_half_from_ckpt = args.box_half < 0.0
    if not box_half_from_ckpt and not 0.0 < args.box_half <= 0.15:
        sys.exit(f"ERROR: --box-half 가 범위를 벗어났다: {args.box_half} "
                 f"(0 < box_half <= 0.15 m, 또는 음수=ckpt 에서 읽기)")

    with np.load(os.path.expanduser(args.buffer)) as data:
        states, actions = data["states"].copy(), data["actions"].copy()
    n_all = len(states)
    if args.states == "temporal-val":
        n_val = max(1, int(n_all * args.val_ratio))
        states, actions = states[-n_val:], actions[-n_val:]

    ck = torch.load(os.path.expanduser(args.ckpt), map_location="cpu",
                    weights_only=False)
    if box_half_from_ckpt:
        sc = np.asarray(ck["action_scale"]).reshape(-1)
        args.box_half = float(sc[1])          # y 축 반폭
        if not 0.0 < args.box_half <= 0.15:
            sys.exit(f"ERROR: ckpt action_scale[1] 이 범위를 벗어났다: {args.box_half}")
        print(f"[box-half] ckpt action_scale[1] = {args.box_half:.6f} m 를 쓴다 "
              f"(x={sc[0]:.6f} / y={sc[1]:.6f})")
    det, norm = actor_forward(ck, states)
    dy = det[:, 1]
    # ⚠ T4 (사전등록 §5): `y*` 는 **채점 경로에서 제거**했다. 상수 `DEFAULT_Y_STAR` 는 채점
    #   대상 행까지 포함해 추정한 값이고, 블록별로 1.85 cm 나 움직인다(효과 크기와 같은 규모).
    #   아래 `dist` 는 **기술통계**로만 남기고 주 지표는 예측보상 순위(별도 selector)가 맡는다.
    dist = np.abs(dy - args.y_star)
    pred_bias = args.intercept + args.slope * dy

    rep = {
        "label": args.label or os.path.basename(args.ckpt),
        "checkpoint": os.path.realpath(os.path.expanduser(args.ckpt)),
        "checkpoint_sha256": sha256(os.path.expanduser(args.ckpt)),
        "buffer": os.path.realpath(os.path.expanduser(args.buffer)),
        "buffer_sha256": sha256(os.path.expanduser(args.buffer)),
        "entropy_coords_in_ckpt": ck.get("entropy_coords", "real (키 없음 = 08-21 수정 이전)"),
        "update_count": int(ck.get("update_count", -1)),
        "alpha": float(torch.exp(ck["log_alpha"])) if "log_alpha" in ck else None,
        "arch": {k: (int(v) if isinstance(v, (int, float)) else v)
                 for k, v in ck.get("arch", {}).items()},
        "action_scale": [float(v) for v in ck["action_scale"].reshape(-1)],
        "states_used": {"mode": args.states, "n": int(len(states)), "n_buffer": n_all},
        # box_edge_frac·q_sweep 이 쓴 기준 반폭을 산출물에 남긴다. ckpt 의 실제 행동 상자
        # (action_scale)와 다를 수 있으므로 둘을 함께 읽어야 한다.
        "box_half_m": float(args.box_half),
        "box_half_source": "ckpt_action_scale_y" if box_half_from_ckpt else "cli",
        "response_model": {"intercept": args.intercept, "slope": args.slope,
                           "y_star": args.y_star},
        # ── 기술통계 (T4: 더 이상 "주 지표" 가 아니다) ──
        # `median |det_dy − y*|` 는 y* 추정 불확실성(블록별 1.85 cm)을 그대로 물려받는다.
        # 모형 선택은 `tools/select_by_reward_model.py` 의 예측보상 **순위**가 맡는다.
        "descriptive_y_star": {
            "note": "y* 는 기술통계다. 채점·선택에 쓰지 않는다 (사전등록 §5, T4).",
            "median_abs_dy_minus_ystar": float(np.median(dist)),
            "mean_abs_dy_minus_ystar": float(dist.mean()),
        },
        # 하위 호환: 기존 집계 스크립트가 `primary` 키를 읽는다. 값은 같지만 이름으로
        # "주 지표가 아님" 을 알린다.
        "primary": {
            "deprecated": "T4 — 채점 경로에서 제거됨. descriptive_y_star 를 볼 것",
            "median_abs_dy_minus_ystar": float(np.median(dist)),
            "mean_abs_dy_minus_ystar": float(dist.mean()),
        },
        # ── 보조 지표 ──
        "supporting": {
            "median_abs_pred_bias": float(np.median(np.abs(pred_bias))),
            "pred_bias_at_median_dy": float(args.intercept
                                            + args.slope * float(np.median(dy))),
            "pred_bias_at_y0": float(args.intercept),
        },
        "det_action": {
            "median": [float(v) for v in np.median(det, axis=0)],
            "mean": [float(v) for v in det.mean(axis=0)],
            "sd": [float(v) for v in det.std(axis=0)],
            "min": [float(v) for v in det.min(axis=0)],
            "max": [float(v) for v in det.max(axis=0)],
        },
        "saturation_frac": [float(v) for v in (np.abs(norm) > 0.99).mean(axis=0)],
        # ── T3: support 를 **축별**로 본다 ────────────────────────────────────
        # 3차원 동시조건은 주 지표가 보지도 않는 축이 판정을 지배한다 — h128 의
        # temporal-val support 붕괴(1.00→0.00)는 **dx 단독**이 원인이었다(dy·dmass 는 상자 안).
        "support": support_report(det, actions),
        # 하위 호환(3차원 동시). 새 판정은 위 `support` 를 쓴다.
        "support_inside_frac": float(np.mean(
            np.all((det >= actions.min(axis=0)) & (det <= actions.max(axis=0)), axis=1))),
        "box_edge_frac": float(np.mean(np.abs(dy) > args.box_half - 1e-4)),
    }
    if args.sweep_xm != "none":
        rep["q_sweep"] = q_sweep(ck, states, actions, det, mode=args.sweep_xm,
                                 box_half=args.box_half, points=args.sweep_points)

    print(f"[{rep['label']}] entropy_coords={rep['entropy_coords_in_ckpt']} "
          f"updates={rep['update_count']} alpha={rep['alpha']}")
    print(f"  상태 {rep['states_used']['n']}개 ({args.states}) / "
          f"det_dy 중앙 {rep['det_action']['median'][1]:+.5f} "
          f"sd {rep['det_action']['sd'][1]:.5f}")
    print(f"  기술통계 median |det_dy - y*| = "
          f"{rep['descriptive_y_star']['median_abs_dy_minus_ystar']:.5f}"
          f"   (y* {args.y_star:+.4f}, **채점에 쓰지 않는다** — T4)")
    print(f"  보조     예측 |bias| 중앙 = {rep['supporting']['median_abs_pred_bias']:.5f}"
          f"   (y=0 이면 {abs(rep['supporting']['pred_bias_at_y0']):.5f})")
    sup = rep["support"]
    print(f"  포화 {rep['saturation_frac']}  box 경계 {rep['box_edge_frac']:.3f}")
    print("  support(축별) " + "  ".join(
        f"{ax}: 범위내 {sup['per_axis'][ax]['inside_frac']:.2f}/"
        f"국소 {sup['per_axis'][ax]['dense_frac']:.2f}" for ax in AXES)
        + f"  → {sup['verdict']}"
        + (f" (실패축 {sup['failing_axes']})" if sup["failing_axes"] else ""))
    if "q_sweep" in rep:
        q = rep["q_sweep"]
        # 경계 표시를 조건부 접미사로 붙인다 — 예전엔 `range …:.5f} ` 뒤에 빈 문자열이
        # 와서 non-edge 행마다 trailing space 가 남았고, 캡처된 로그가 그대로 커밋됐다.
        edge = "  ← box 경계" if q["at_box_edge"] else ""
        print(f"  Q sweep({q['mode']}) argmax y={q['argmax_y']:+.4f} "
              f"range {q['q_range']:.5f}{edge}")
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
        print(f"  [json] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
