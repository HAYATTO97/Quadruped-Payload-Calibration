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


def run_sel(*extra, expect_fail=False, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run([PY_BIN, SELECTOR, *extra], capture_output=True, text=True, env=e)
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
    check(r_dy["verdict"] == "ineligible" and r_dy["failing_axes"] == ["dy"],
          "dy 가 밖이면 채점 불가")
    r_dx = support_report(np.tile([0.10, 0.02, 0.0], (20, 1)), actions)
    check(r_dx["verdict"] == "ineligible" and r_dx["failing_axes"] == ["dx"],
          "**dx 만 밖이어도 부적격** — 세 축 모두 fail-closed (F5, 사전등록 §3.2)")
    r_dm = support_report(np.tile([0.0, 0.02, 5.0], (20, 1)), actions)
    check(r_dm["verdict"] == "ineligible" and r_dm["failing_axes"] == ["dmass"],
          "dmass 만 밖이어도 부적격")
    check(LOCAL_WINDOWS == {"dx": 0.010, "dy": 0.015, "dmass": 0.50},
          "국소 창이 사전등록 값과 같다")
    sparse = np.array([[0.0, 0.0, 0.0], [0.03, 0.05, 1.5]])
    check(support_report(np.array([[0.03, 0.05, 1.5]]), sparse)["eligible"] is False,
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
            json.dump([[0.0, dy, 0.0]] * 24, open(p, "w"))   # S 행 수(24)와 같아야 한다
            acts[cid] = p
        r = run_sel("--buffer", buf, "--results-dir", td,
                    *[f"--test-only-candidate-actions={cid}={p}" for cid, p in acts.items()])
        check(r.returncode == 0, "정상 종료", f"rc={r.returncode}")
        rep = json.load(open(os.path.join(td, "selection_report.test_only.json")))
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
                     *[f"--test-only-candidate-actions={cid}={p}" for cid, p in acts.items()])
        check(r2.returncode == 0, "H 미개봉 실행은 반복 가능")

        print("\n5) T2 — 격리 경로는 H 를 열 수 없다 (F3)")
        hp = os.path.join(td, "seed11_h.json")
        json.dump([[0.0, 0.015, 0.0]] * 24, open(hp, "w"))
        r3 = run_sel("--buffer", buf, "--results-dir", td,
                     f"--test-only-candidate-actions=seed11={acts['seed11']}",
                     "--h-actions", hp, "--open-h", expect_fail=True)
        check(r3.returncode != 0 and "격리 경로" in (r3.stdout + r3.stderr),
              "격리 경로에서 --open-h 는 거부된다")
        check(not os.path.exists(os.path.join(td, "h_result.json")),
              "H 산출물이 생기지 않는다")
        check(not os.path.exists(os.path.join(td, "pre_h_manifest.json")),
              "격리 경로는 production manifest 도 만들지 않는다")

        print("\n5b) F3 — 격리 경로 입력 검증")
        one = os.path.join(td, "one.json")
        json.dump([[0.0, 0.015, 0.0]], open(one, "w"))
        r_one = run_sel("--buffer", buf, "--results-dir", td,
                        f"--test-only-candidate-actions=seed11={one}", expect_fail=True)
        check(r_one.returncode != 0 and "(24, 3)" in (r_one.stdout + r_one.stderr),
              "행 수가 S 와 다르면 거부 (1행 통과 재현 차단)")
        r_mix = run_sel("--buffer", buf, "--results-dir", td,
                        "--candidate=seed11=/dev/null",
                        f"--test-only-candidate-actions=seed12={acts['seed12']}",
                        expect_fail=True)
        check(r_mix.returncode != 0, "production 과 격리 경로를 섞을 수 없다")
        src_sel = open(SELECTOR).read()
        for flag in ("--tie-margin", "--beta", "--min-df"):
            check(flag not in src_sel, f"{flag} CLI override 제거됨 (동결 상수)")
        check("PREREGISTERED_CIDS = (\"seed11\", \"seed12\", \"seed13\")" in src_sel,
              "사전등록 후보 집합이 코드에 고정됐다")
        check("CKPT_REQUIRED" in src_sel and "_best" in src_sel,
              "ckpt metadata(hidden·update·entropy)와 _best 금지를 검사한다")
        check("O_CREAT | os.O_EXCL" in src_sel, "H claim 이 원자적이다")
        check("claim_key(" in src_sel and "results_dir 에 묶으면" in src_sel,
              "claim 키가 buffer+사전등록 기준이다 (results_dir 무관)")
        check("--winner" in src_sel and "override 는 허용하지 않는다" in src_sel,
              "--winner 는 확인용이며 override 가 아니다")

    print("\n5c) F4 — production H 개봉 프로토콜 (원자 claim·전역·1회)")
    import torch
    with tempfile.TemporaryDirectory() as td:
        buf = os.path.join(td, "buf.npz")
        make_buffer(buf)
        claim_dir = os.path.join(td, "claims")
        env = {"R120_CLAIM_DIR": claim_dir,
               "R120_H_LEDGER": os.path.join(td, "ledger.jsonl")}

        def fake_ckpt(path, dy):
            """상수 정책 ckpt — 사전등록 계약(hidden 128·update 15000·normalized)을 만족."""
            sd = {
                "net.0.weight": torch.zeros(128, 35), "net.0.bias": torch.zeros(128),
                "net.2.weight": torch.zeros(128, 128), "net.2.bias": torch.zeros(128),
                "mean_head.weight": torch.zeros(3, 128),
                "mean_head.bias": torch.tensor([0.0, float(np.arctanh(dy / 0.06)), 0.0]),
            }
            torch.save({"actor": sd, "critic": {},
                        "action_scale": torch.tensor([0.04, 0.06, 2.0]),
                        "action_bias": torch.zeros(3),
                        "arch": {"hidden": 128}, "update_count": 15000,
                        "entropy_coords": "normalized"}, path)
            return path

        cks = {cid: fake_ckpt(os.path.join(td, f"{cid}.pt"), dy)
               for cid, dy in (("seed11", 0.015), ("seed12", 0.010), ("seed13", 0.005))}
        prod = [f"--candidate={cid}={p}" for cid, p in cks.items()]
        r1 = run_sel("--buffer", buf, "--results-dir", td, *prod, env=env)
        check(r1.returncode == 0, "production 실행 성공", f"rc={r1.returncode}")
        man = json.load(open(os.path.join(td, "pre_h_manifest.json")))
        check(man["production"] is True and set(man["candidates"]) == set(cks),
              "pre-H manifest 에 후보 3개")
        check(all("sha256" in v for v in man["candidates"].values()),
              "후보 ckpt hash 기록")
        check(man["frozen_constants"]["tie_margin"] == 0.02
              and man["frozen_constants"]["beta"] == 0.5,
              "동결 상수 기록")
        check(man["buffer"]["sha256"] and man["prereg"]["sha256"],
              "buffer·사전등록 hash 기록")
        winner = man["ranking"]["winner"]
        check(winner == "seed11", "승자", str(winner))

        # --winner override 금지
        r_ov = run_sel("--buffer", buf, "--results-dir", td, *prod,
                       "--winner", "seed13", "--open-h", expect_fail=True, env=env)
        check(r_ov.returncode != 0 and "override" in (r_ov.stdout + r_ov.stderr),
              "동결 승자와 다른 --winner 는 거부된다")
        check(not os.path.exists(claim_dir) or not os.listdir(claim_dir),
              "거부됐으면 claim 도 생기지 않는다")

        # 첫 개봉
        r_h = run_sel("--buffer", buf, "--results-dir", td, *prod, "--open-h", env=env)
        check(r_h.returncode == 0, "첫 H 개봉 성공", f"rc={r_h.returncode}")
        claims = os.listdir(claim_dir)
        check(len(claims) == 1, "claim 파일 1개", str(claims))
        cl = json.load(open(os.path.join(claim_dir, claims[0])))
        check(cl["state"] == "finalized" and cl["winner"] == winner,
              "claim 이 finalized 로 남는다", cl["state"])
        led = [json.loads(x) for x in open(env["R120_H_LEDGER"]) if x.strip()]
        check(len(led) == 1 and led[0]["state"] == "finalized", "전역 원장에 1행")
        hres = json.load(open(os.path.join(td, "h_result.json")))
        check(hres["gate"]["mse_h_dm"] < hres["gate"]["mse_h_const"],
              "H 게이트 MSE 비교", f"{hres['gate']['mse_h_dm']:.4f}")

        # 두 번째 개봉 거부
        r_h2 = run_sel("--buffer", buf, "--results-dir", td, *prod, "--open-h",
                       expect_fail=True, env=env)
        check(r_h2.returncode != 0 and "이미 claim" in (r_h2.stdout + r_h2.stderr),
              "**두 번째 개봉 거부**")

        # **fresh results_dir 로도 재개봉 불가** (claim 이 buffer+prereg 기준)
        td2 = os.path.join(td, "fresh")
        r_h3 = run_sel("--buffer", buf, "--results-dir", td2, *prod, "--open-h",
                       expect_fail=True, env=env)
        check(r_h3.returncode != 0, "새 results_dir 로도 재개봉 불가 (전역 claim)")
        check(len(os.listdir(claim_dir)) == 1, "claim 이 늘어나지 않는다")

        # 개봉 뒤 비-H 실행이 보고서를 덮어쓰지 못한다
        before = open(os.path.join(td, "selection_report.json")).read()
        r_np = run_sel("--buffer", buf, "--results-dir", td, *prod,
                       expect_fail=True, env=env)
        check(r_np.returncode != 0 and "덮어쓰지 않는다" in (r_np.stdout + r_np.stderr),
              "H 개봉 뒤 비-H 실행은 거부된다")
        check(open(os.path.join(td, "selection_report.json")).read() == before,
              "보고서가 그대로다")

        # ckpt 계약 위반 (hidden 64) 거부
        bad = os.path.join(td, "bad.pt")
        torch.save({"actor": {}, "critic": {},
                    "action_scale": torch.tensor([0.04, 0.06, 2.0]),
                    "action_bias": torch.zeros(3), "arch": {"hidden": 64},
                    "update_count": 15000, "entropy_coords": "normalized"}, bad)
        r_bad = run_sel("--buffer", buf, "--results-dir", os.path.join(td, "x"),
                        f"--candidate=seed11={bad}", f"--candidate=seed12={cks['seed12']}",
                        f"--candidate=seed13={cks['seed13']}", expect_fail=True, env=env)
        check(r_bad.returncode != 0 and "계약 위반" in (r_bad.stdout + r_bad.stderr),
              "hidden 128 아니면 거부")
        r_set = run_sel("--buffer", buf, "--results-dir", os.path.join(td, "y"),
                        f"--candidate=seed11={cks['seed11']}", expect_fail=True, env=env)
        check(r_set.returncode != 0 and "후보 집합" in (r_set.stdout + r_set.stderr),
              "후보가 3개가 아니면 거부")

    print("\n6) T2 — 필수 입력 검증")
    with tempfile.TemporaryDirectory() as td:
        bad = os.path.join(td, "nodlat.npz")
        rng2 = np.random.default_rng(0)
        np.savez(bad, states=rng2.normal(size=(120, 35)),
                 actions=rng2.normal(size=(120, 3)), rewards=rng2.normal(size=120))
        r5 = run_sel("--buffer", bad, "--results-dir", td,
                     "--test-only-candidate-actions=x=/dev/null", expect_fail=True)
        check(r5.returncode != 0 and "d_laterals" in (r5.stdout + r5.stderr),
              "d_laterals 없으면 거부 (cliff 식별 기준)")
        buf2 = os.path.join(td, "b.npz")
        make_buffer(buf2)
        r6 = run_sel("--buffer", buf2, "--results-dir", td, expect_fail=True)
        check(r6.returncode != 0, "후보 없으면 거부")
        # F2 — 정확히 120행이어야 한다
        small = os.path.join(td, "n100.npz")
        make_buffer(small, n=100, cliffs=(5,))
        a100 = os.path.join(td, "a100.json")
        json.dump([[0.0, 0.015, 0.0]] * 20, open(a100, "w"))
        r7 = run_sel("--buffer", small, "--results-dir", td,
                     f"--test-only-candidate-actions=seed11={a100}", expect_fail=True)
        check(r7.returncode != 0 and "120 행" in (r7.stdout + r7.stderr),
              "n=100 buffer 는 거부된다 (R120 계약)")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_select_by_reward_model")
    sys.exit(main())
