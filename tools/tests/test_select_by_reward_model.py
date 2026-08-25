#!/usr/bin/env python3
"""오프라인 선택 CLI 검증 (사전등록 §3, 게이트 T2) + T1·T3·T4 배선.

torch 없이 돌린다 — `--candidate-actions` 로 상태별 행동을 직접 준다(재현·테스트용 경로).

검사 항목:
  1. T1 `train.py --val-split psh` — P 로만 학습, **H 는 어디에도 없다**
  2. T3 `eval_policy_response.support_report` — 축별 + 국소 창, dy 실패는 채점 불가
  3. T4 `eval_policy_response` 에서 y* 가 채점 경로에 없다 (기술통계로만)
  4. T2 selector CLI — 순위·자격·coverage·보고서
  5. T2 H 개봉 1회 가드 — 두 번째 `--open-h` 는 거부
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))
sys.path.insert(0, os.path.join(PROJ, "tools"))

from eval_policy_response import AXES, LOCAL_WINDOWS, support_report  # noqa: E402
from payload_rl.offline_selection import (  # noqa: E402
    ACTION_COST_BETA, action_cost, dm_design, time_ordered_split,
)
from payload_rl.train import train_val_split  # noqa: E402

PY_BIN = sys.executable
SELECTOR = os.path.join(PROJ, "tools", "select_by_reward_model.py")
THETA = np.array([-0.30, 0.90, -30.0, 0.20, 0.02])     # 최적 dy = 0.9/60 = 0.015
FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def make_buffer(path: str, n: int = 120, seed: int = 3, cliffs=(5, 80)) -> dict:
    rng = np.random.default_rng(seed)
    halves = np.array([0.04, 0.06, 2.0])
    A = rng.uniform(-halves, halves, size=(n, 3))
    R = dm_design(A) @ THETA - action_cost(A) + rng.normal(0, 0.05, n)
    D = np.abs(rng.normal(0.1, 0.03, n))
    for i in cliffs:                                    # cliff 행: 큰 음수 보상 + d>=0.5
        D[i], R[i] = 0.6, -25.0
    S = rng.normal(0, 1, size=(n, 35))
    np.savez(path, states=S, actions=A, rewards=R, d_laterals=D)
    return {"A": A, "R": R, "D": D, "S": S}


def run_sel(*extra, expect_fail=False):
    r = subprocess.run([PY_BIN, SELECTOR, *extra], capture_output=True, text=True)
    if not expect_fail and r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-1500:])
    return r


def main() -> int:
    print("1) T1 — train.py --val-split psh")
    d = {"rewards": np.arange(120.0), "states": np.zeros((120, 3)),
         "actions": np.zeros((120, 3))}
    tr, va = train_val_split(d, 0.2, 42, mode="psh")
    sp = time_ordered_split(120)
    check(len(tr["rewards"]) == 72 and len(va["rewards"]) == 24, "P=72 학습 / S=24 검증",
          f"{len(tr['rewards'])}/{len(va['rewards'])}")
    check(tr["rewards"].max() == 71 and va["rewards"].min() == 72, "시간순 연속 블록")
    used = set(tr["rewards"]).union(va["rewards"])
    check(not (used & set(float(i) for i in sp.H)),
          "**H(96–119) 는 학습·검증 어디에도 없다**")
    check(len(used) == 96, "P+S 만 쓴다 (H 24행 제외)", str(len(used)))

    print("\n2) T3 — 축별 support + 국소 창")
    rng = np.random.default_rng(1)
    actions = rng.uniform([-0.04, -0.06, -2.0], [0.04, 0.06, 2.0], size=(120, 3))
    r_mid = support_report(np.tile([0.0, 0.02, 0.0], (20, 1)), actions)
    check(r_mid["verdict"] == "eligible" and r_mid["dy_eligible"], "중앙 후보는 자격 있음")
    check(set(r_mid["per_axis"]) == set(AXES), "축별 보고")
    r_dy = support_report(np.tile([0.0, 0.10, 0.0], (20, 1)), actions)
    check(r_dy["verdict"] == "dy_out_of_support" and not r_dy["dy_eligible"],
          "dy 가 밖이면 **채점 불가**")
    r_dx = support_report(np.tile([0.10, 0.02, 0.0], (20, 1)), actions)
    check(r_dx["verdict"] == "dy_ok_other_warn" and r_dx["dy_eligible"]
          and not r_dx["all_axes_eligible"],
          "dx 만 밖이면 dy 는 채점 가능하고 물리 승격은 불가 (두 층 분리)")
    check(LOCAL_WINDOWS == {"dx": 0.010, "dy": 0.015, "dmass": 0.50},
          "국소 창이 사전등록 값과 같다")
    sparse = np.array([[0.0, 0.0, 0.0], [0.03, 0.05, 1.5]])
    check(support_report(np.array([[0.03, 0.05, 1.5]]), sparse)["dy_eligible"] is False,
          "국소 표본 부족도 채점 불가")

    print("\n3) T4 — y* 가 채점 경로에 없다")
    src = open(os.path.join(PROJ, "tools", "eval_policy_response.py")).read()
    check('"descriptive_y_star"' in src, "y* 지표가 descriptive 로 분리됐다")
    check('"deprecated"' in src and "채점 경로에서 제거" in src,
          "primary 키는 하위 호환용이며 폐기 표시가 있다")
    check("채점에 쓰지 않는다" in src, "출력에도 명시된다")
    check('"support": support_report(' in src, "support 는 축별 보고를 쓴다")

    print("\n4) T2 — selector CLI")
    with tempfile.TemporaryDirectory() as td:
        buf = os.path.join(td, "buf.npz")
        make_buffer(buf)
        # 후보 3개: 최적 근처 / 조금 벗어남 / dy 가 상자 밖(부적격)
        acts = {}
        for cid, dy in (("seed11", 0.015), ("seed12", -0.02), ("seed13", 0.30)):
            p = os.path.join(td, f"{cid}.json")
            json.dump([[0.0, dy, 0.0]] * 24, open(p, "w"))
            acts[cid] = p
        r = run_sel("--buffer", buf, "--results-dir", td,
                    *[f"--candidate-actions={cid}={p}" for cid, p in acts.items()])
        check(r.returncode == 0, "정상 종료", f"rc={r.returncode}")
        rep = json.load(open(os.path.join(td, "selection_report.json")))
        check(rep["split"] == {"P": [0, 71], "S": [72, 95], "H": [96, 119]},
              "3분할 기록", str(rep["split"]))
        check(rep["s_non_cliff_rows"] == 23, "S 의 cliff 1행(80) 제외",
              str(rep["s_non_cliff_rows"]))
        check(not rep["s_dm"]["underdetermined"] and rep["s_dm"]["df_resid"] == 23 - 5,
              "S-DM 적합 (df 18)", str(rep["s_dm"]["df_resid"]))
        check(rep["s_dm"]["beta"] == ACTION_COST_BETA, "알려진 β 를 쓴다")
        ids = [c["cid"] for c in rep["ranking"]["ranked"]]
        check("seed13" not in ids, "dy 상자 밖 후보는 순위에서 빠진다")
        check([c["cid"] for c in rep["ranking"]["ineligible"]] == ["seed13"],
              "부적격은 따로 보고된다")
        check(rep["ranking"]["winner"] == "seed11",
              "최적 근처 후보가 승자", str(rep["ranking"]["winner"]))
        check(rep["h_opened"] is False, "기본 실행은 H 를 열지 않는다")
        check(not os.path.exists(os.path.join(td, "h_opened.json")), "표식도 없다")
        check(rep["coverage"]["verdict"] in ("both", "pos_only", "neg_only", "neither"),
              "coverage 판정 기록", rep["coverage"]["verdict"])
        # H 를 열지 않는 실행은 몇 번이든 안전하다
        r2 = run_sel("--buffer", buf, "--results-dir", td,
                     *[f"--candidate-actions={cid}={p}" for cid, p in acts.items()])
        check(r2.returncode == 0, "H 미개봉 실행은 반복 가능")

        print("\n5) T2 — H 개봉 1회 가드")
        hp = os.path.join(td, "seed11_h.json")
        json.dump([[0.0, 0.015, 0.0]] * 24, open(hp, "w"))
        # S 상태 행동을 H 에 재사용하면 안 되므로 --h-actions 를 따로 준다
        r_noh = run_sel("--buffer", buf, "--results-dir", td,
                        f"--candidate-actions=seed11={acts['seed11']}",
                        "--winner", "seed11", "--open-h", expect_fail=True)
        check(r_noh.returncode != 0 and "H 상태별 행동" in (r_noh.stdout + r_noh.stderr),
              "H 상태 행동 없이 개봉하면 거부한다 (S 행동 재사용 금지)")
        check(not os.path.exists(os.path.join(td, "h_opened.json")),
              "거부됐으면 표식도 남지 않는다")
        r3 = run_sel("--buffer", buf, "--results-dir", td,
                     f"--candidate-actions=seed11={acts['seed11']}",
                     "--winner", "seed11", "--h-actions", hp, "--open-h")
        check(r3.returncode == 0, "첫 개봉은 성공", f"rc={r3.returncode}")
        marker = os.path.join(td, "h_opened.json")
        check(os.path.exists(marker), "개봉 표식이 남는다")
        mk = json.load(open(marker))
        check(mk["winner"] == "seed11" and "pass" in mk, "표식에 승자·판정 기록")
        rep3 = json.load(open(os.path.join(td, "selection_report.json")))
        check(rep3["h_opened"] is True and "h_gate" in rep3, "보고서에 H 게이트")
        g = rep3["h_gate"]
        check("mse_h_dm" in g and "mse_h_const" in g, "MSE 비교가 근거")
        check(g["mse_h_dm"] < g["mse_h_const"], "옳은 DM 은 상수예측을 이긴다",
              f"{g['mse_h_dm']:.4f} < {g['mse_h_const']:.4f}")
        check(g["pass"] is True, "H 게이트 통과")
        r4 = run_sel("--buffer", buf, "--results-dir", td,
                     f"--candidate-actions=seed11={acts['seed11']}",
                     "--winner", "seed11", "--h-actions", hp, "--open-h",
                     expect_fail=True)
        check(r4.returncode != 0, "**두 번째 개봉은 거부**", f"rc={r4.returncode}")
        check("이미 열렸다" in (r4.stdout + r4.stderr), "거부 사유 명시")

    print("\n6) T2 — 필수 입력 검증")
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "nodlat.npz")
        rng2 = np.random.default_rng(0)
        np.savez(bad, states=rng2.normal(size=(120, 35)),
                 actions=rng2.normal(size=(120, 3)), rewards=rng2.normal(size=120))
        r5 = run_sel("--buffer", bad, "--results-dir", td,
                     "--candidate-actions=x=/dev/null", expect_fail=True)
        check(r5.returncode != 0 and "d_laterals" in (r5.stdout + r5.stderr),
              "d_laterals 없으면 거부 (cliff 식별 기준)")
        buf2 = os.path.join(td, "b.npz")
        make_buffer(buf2)
        r6 = run_sel("--buffer", buf2, "--results-dir", td, expect_fail=True)
        check(r6.returncode != 0, "후보 없으면 거부")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_select_by_reward_model")
    sys.exit(main())
