#!/usr/bin/env python3
"""S-DM 식별력 몬테카를로 — 재현 가능한 산출물 생성기.

Codex `20260825_160114` 요구 6: "Commit a reproducible MC script plus JSON/Markdown artifact
before requesting the seed-rule change." 이전 회신의 표는 커밋된 산출물이 아니었고
집중 테스트(0.375)와 메시지 표(0.415)가 어긋났다 — 서로 다른 seed·반복수를 썼기 때문이다.
이 스크립트가 **정본 생성기**다.

무엇을 재는가
  사전등록 §3.1 의 A-prime DM 을 S 블록 크기(n)에서 적합했을 때, **후보 정책들의 예측보상
  argmax 가 진짜 모형의 argmax 와 일치하는 비율**. 즉 "선택 절차가 옳은 후보를 고르는가".

한계 (반드시 함께 읽을 것)
  - **합성 자료다.** 진짜 계수 θ 와 잡음 sd 는 가정이며 R120 실측이 아니다. sd 는 08-21 O100
    S 블록 잔차 sd ≈ 0.27 을 중심으로 0.05/0.27/0.50 을 훑는다.
  - 후보 배치("몰림" vs "넓게 퍼짐")가 결과를 지배한다. 08-24 사양의 "순위 9/9 일치" 는
    몰린 경우였다.
  - 이 결과만으로 사전등록의 3-seed 규칙을 바꾸지 않는다 — 판단 근거의 하나일 뿐이다.

사용:
  ~/torch_env/bin/python tools/mc_dm_identifiability.py            # 산출물 기록
  ~/torch_env/bin/python tools/mc_dm_identifiability.py --check    # 기록 없이 표만 출력
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.offline_selection import (  # noqa: E402
    ACTION_COST_BETA, TIE_MARGIN, action_cost, dm_design, fit_dm,
)

# ── 고정 설정 (자료를 보기 전에 정한 값. 바꾸면 산출물 버전을 올린다) ─────────────
THETA = (-0.30, 0.90, -12.0, 0.20, 0.02)     # const, dy, dy², dx, dm
HALVES = (0.04, 0.06, 2.0)
BASE_SEED = 1000                              # rep k 는 seed BASE_SEED + k 를 쓴다
REPS = 400
N_ROWS = (24, 48, 120)
SDS = (0.05, 0.27, 0.50)
LAYOUTS = {
    # 실제 C 후보(같은 아키텍처 3 seed)는 dy 가 서로 가깝다 — 08-21 O100 에서 [-0.041,-0.031]
    "clustered": [(0.0, d, 0.0) for d in (-0.045, -0.041, -0.037, -0.033, -0.029)],
    # 대비용: 상자 전체에 퍼진 후보
    "wide": [(0.0, d, 0.0) for d in (-0.05, -0.02, 0.0, 0.02, 0.05)],
}
VERSION = "2026-08-25.1"


def true_pred(P: np.ndarray) -> np.ndarray:
    return dm_design(P) @ np.array(THETA) - action_cost(P)


def run() -> dict:
    halves = np.array(HALVES)
    rows = []
    for lname, cand in LAYOUTS.items():
        P = np.asarray(cand, dtype=float)
        tp = true_pred(P)
        true_span = float(tp.max() - tp.min())
        for sd in SDS:
            for n in N_ROWS:
                top = order = tie_all = used = 0
                spans = []
                for k in range(REPS):
                    rng = np.random.default_rng(BASE_SEED + k)
                    A = rng.uniform(-halves, halves, size=(n, 3))
                    r = dm_design(A) @ np.array(THETA) - action_cost(A) \
                        + rng.normal(0, sd, n)
                    f = fit_dm(A, r)
                    if f.underdetermined:
                        continue
                    used += 1
                    ps = f.predict(P)
                    spans.append(float(ps.max() - ps.min()))
                    top += int(np.argmax(ps) == np.argmax(tp))
                    order += int(list(np.argsort(-ps)) == list(np.argsort(-tp)))
                    tie_all += int((ps.max() - ps.min()) < TIE_MARGIN)
                rows.append({
                    "layout": lname, "sd": sd, "n": n, "reps_used": used,
                    "argmax_agreement": top / used if used else None,
                    "full_order_agreement": order / used if used else None,
                    "all_tied_frac": tie_all / used if used else None,
                    "pred_span_median": float(np.median(spans)) if spans else None,
                    "pred_span_p90": float(np.percentile(spans, 90)) if spans else None,
                    "true_pred_span": true_span,
                })
    return {
        "version": VERSION,
        "generator": "tools/mc_dm_identifiability.py",
        "synthetic": True,
        "theta": {"const": THETA[0], "dy": THETA[1], "dy2": THETA[2],
                  "dx": THETA[3], "dm": THETA[4]},
        "box_half": {"dx": HALVES[0], "dy": HALVES[1], "dmass": HALVES[2]},
        "action_cost_beta": ACTION_COST_BETA,
        "tie_margin": TIE_MARGIN,
        "base_seed": BASE_SEED, "reps": REPS,
        "numpy_version": np.__version__,
        "rows": rows,
        "caveats": [
            "합성 자료다. θ 와 sd 는 가정이며 R120 실측이 아니다.",
            "sd 0.27 은 2026-08-21 O100 S 블록 잔차 sd 실측을 참고한 값이다.",
            "후보 배치가 결과를 지배한다. 08-24 사양의 '순위 9/9 일치' 는 clustered 경우였다.",
            "이 결과만으로 사전등록의 3-seed 규칙을 바꾸지 않는다.",
        ],
    }


def to_markdown(res: dict) -> str:
    L = [f"# S-DM 식별력 MC — {res['version']}", "",
         f"생성기 `{res['generator']}` · numpy {res['numpy_version']} · "
         f"base_seed {res['base_seed']} · reps {res['reps']}", "",
         "**합성 자료다.** θ = " + json.dumps(res["theta"], ensure_ascii=False)
         + f", 상자 {res['box_half']}, action cost β={res['action_cost_beta']}, "
         f"동률 마진 {res['tie_margin']}", "",
         "| 후보 배치 | sd | n | argmax 일치 | 전순위 일치 | 전원 동률 | 예측 span 중앙 | span p90 | 진짜 span |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res["rows"]:
        L.append("| {layout} | {sd:.2f} | {n} | {a:.3f} | {o:.3f} | {t:.3f} | "
                 "{m:.4f} | {p:.4f} | {ts:.4f} |".format(
                     layout=r["layout"], sd=r["sd"], n=r["n"],
                     a=r["argmax_agreement"], o=r["full_order_agreement"],
                     t=r["all_tied_frac"], m=r["pred_span_median"],
                     p=r["pred_span_p90"], ts=r["true_pred_span"]))
    L += ["", "## 한계", ""] + [f"- {c}" for c in res["caveats"]]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="파일을 쓰지 않고 표만 출력")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "payload_rl", "docs"))
    args = ap.parse_args()
    res = run()
    md = to_markdown(res)
    print(md)
    if args.check:
        return 0
    os.makedirs(args.out_dir, exist_ok=True)
    base = f"dm_identifiability_mc_{res['version'].replace('.', '_')}"
    with open(os.path.join(args.out_dir, base + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, sort_keys=True)
    with open(os.path.join(args.out_dir, base + ".md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"기록: {os.path.join(args.out_dir, base)}.{{json,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
