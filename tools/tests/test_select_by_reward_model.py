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
    """CLI 경로 (고정 claim/ledger/prereg 경로를 쓴다). production H 는 열지 않는다."""
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run([PY_BIN, SELECTOR, *extra], capture_output=True, text=True, env=e)
    if not expect_fail and r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-1500:])
    return r


class _Res:
    """`run_selection()` 직접 호출 결과를 subprocess 결과처럼 감싼다."""

    def __init__(self, rc, out, err):
        self.returncode, self.stdout, self.stderr = rc, out, err


def run_core(argv, *, claim_dir, ledger_path, prereg=None, prereg_sha=None,
             expect_fail=False):
    """**core 함수에 임시 경로를 주입**해 격리한다 (환경변수 우회가 아니다 — Codex 조건 5)."""
    import contextlib
    import io
    sys.path.insert(0, os.path.join(PROJ, "tools"))
    import select_by_reward_model as sel
    ap_argv = list(argv)
    buf_out, buf_err = io.StringIO(), io.StringIO()
    rc = 0
    old = sys.argv
    try:
        sys.argv = [sel.__file__, *ap_argv]
        import argparse as _a  # noqa: F401
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            ns = _parse_for_core(sel, ap_argv)
            rc = sel.run_selection(ns, claim_dir=claim_dir, ledger_path=ledger_path,
                                   prereg=prereg or sel.PREREG,
                                   prereg_sha=(sel.PREREG_SHA256 if prereg_sha is None
                                               else prereg_sha))
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if isinstance(e.code, str):
            buf_err.write(e.code)
    finally:
        sys.argv = old
    res = _Res(rc, buf_out.getvalue(), buf_err.getvalue())
    if not expect_fail and rc != 0:
        print(res.stdout[-1200:]); print(res.stderr[-1200:])
    return res


def _parse_for_core(sel, argv):
    """selector 의 인자 정의를 재사용해 Namespace 를 만든다."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--candidate", action="append")
    ap.add_argument("--test-only-candidate-actions", action="append")
    ap.add_argument("--h-actions", default="")
    ap.add_argument("--winner", default="")
    ap.add_argument("--open-h", action="store_true")
    return ap.parse_args(argv)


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
        check(rep["coverage"] is None,
              "**pre-H 보고서에 coverage 없음** (H 미접촉 — F4(b))")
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
        check("PREREGISTERED_SEEDS = (11, 12, 13)" in src_sel,
              "사전등록 **seed** 집합이 코드에 고정됐다 (cid 문자열이 아니라 seed 가 권위)")
        check("MANIFEST_REQUIRED" in src_sel and "training_manifest" in src_sel,
              "training manifest exact match 를 검사한다 (F3)")
        check("CKPT_REQUIRED" in src_sel and "_best" in src_sel,
              "ckpt metadata(hidden·update·entropy)와 _best 금지를 검사한다")
        check("O_CREAT | os.O_EXCL" in src_sel, "H claim 이 원자적이다")
        check("claim_key(" in src_sel and "results_dir 에 묶으면" in src_sel,
              "claim 키가 buffer+사전등록 기준이다 (results_dir 무관)")
        check("--winner" in src_sel and "override 는 허용하지 않는다" in src_sel,
              "--winner 는 확인용이며 override 가 아니다")

    print("\n5c) F4 — production H 개봉 프로토콜 (원자 claim·전역·1회, core 주입 격리)")
    import torch
    with tempfile.TemporaryDirectory() as td:
        buf = os.path.join(td, "buf.npz")
        make_buffer(buf)
        claim_dir = os.path.join(td, "claims")
        ledger_p = os.path.join(td, "ledger.jsonl")

        sys.path.insert(0, os.path.join(PROJ, "payload_rl"))
        sys.path.insert(0, os.path.join(PROJ, "tools"))
        from payload_rl.agent import manifest_sha256
        import select_by_reward_model as _sel
        buf_sha = _sel.sha256_file(buf)
        prereg_sha_now = _sel.sha256_file(_sel.PREREG)

        def make_manifest(seed, **over):
            """`train.py` 가 남기는 것과 같은 계약 manifest."""
            m = {"seed": seed, "mode": "offline_sac", "steps": 15000, "gamma": 0.0,
                 "hidden": 128, "entropy_coords": "normalized", "val_split": "psh",
                 "bounds_rows": 72, "reward_clip": 0.0, "patience": 0,
                 "require_beat_baseline": False, "obs_whiten": False,
                 "buffer_path": buf, "buffer_sha256": buf_sha,
                 "prereg_path": _sel.PREREG, "prereg_sha256": prereg_sha_now}
            m.update(over)
            return m

        def fake_ckpt(path, dy, seed, *, manifest=None, sidecar_manifest="same",
                      drop_manifest=False):
            sd = {
                "net.0.weight": torch.zeros(128, 35), "net.0.bias": torch.zeros(128),
                "net.2.weight": torch.zeros(128, 128), "net.2.bias": torch.zeros(128),
                "mean_head.weight": torch.zeros(3, 128),
                "mean_head.bias": torch.tensor([0.0, float(np.arctanh(dy / 0.06)), 0.0]),
            }
            payload = {"actor": sd, "critic": {},
                       "action_scale": torch.tensor([0.04, 0.06, 2.0]),
                       "action_bias": torch.zeros(3),
                       "arch": {"hidden": 128}, "update_count": 15000,
                       "entropy_coords": "normalized"}
            man = manifest if manifest is not None else make_manifest(seed)
            if not drop_manifest:
                payload["training_manifest"] = man
                payload["training_manifest_sha256"] = manifest_sha256(man)
            torch.save(payload, path)
            if not drop_manifest:
                side = man if sidecar_manifest == "same" else sidecar_manifest
                json.dump({"training_manifest": side,
                           "training_manifest_sha256": manifest_sha256(side),
                           "ckpt": path}, open(path + ".manifest.json", "w"))
            return path

        cks = {cid: fake_ckpt(os.path.join(td, f"{cid}.pt"), dy, seed)
               for cid, dy, seed in (("seed11", 0.015, 11), ("seed12", 0.010, 12),
                                     ("seed13", 0.005, 13))}
        prod = [f"--candidate={cid}={p}" for cid, p in cks.items()]
        inj = dict(claim_dir=claim_dir, ledger_path=ledger_p)

        r1 = run_core(["--buffer", buf, "--results-dir", td, *prod], **inj)
        check(r1.returncode == 0, "production 실행 성공", f"rc={r1.returncode}")
        man = json.load(open(os.path.join(td, "pre_h_manifest.json")))
        check(man["production"] is True and set(man["candidates"]) == set(cks),
              "pre-H manifest 에 후보 3개")
        check(man["coverage"] is None,
              "**pre-H manifest 에 coverage 가 없다** (H 를 만지지 않는다 — F4(b))")
        check(man["prereg"]["sha_locked"] is True, "사전등록 hash 가 잠겨 있다")
        winner = man["ranking"]["winner"]
        check(winner == "seed11", "승자", str(winner))

        # F4(b) — H 행만 바꿔도 pre-H 산출물이 같아야 한다
        buf2 = os.path.join(td, "buf_hflip.npz")
        with np.load(buf) as z:
            dd = {k: z[k] for k in z.files}
        dd["actions"] = dd["actions"].copy()
        dd["actions"][96:, 1] = -dd["actions"][96:, 1] * 0 - 0.055     # H 만 −0.055
        np.savez(buf2, **dd)
        # manifest 가 ckpt 를 특정 buffer 에 결속하므로(F3) 다른 buffer 로는 production 이
        # 애초에 거부된다 — 그 자체가 계약이다. H 누출 여부는 격리 경로로 두 buffer 를 비교한다.
        r_wrongbuf = run_core(["--buffer", buf2, "--results-dir", os.path.join(td, "wb"),
                               *prod], **inj, expect_fail=True)
        check(r_wrongbuf.returncode != 0
              and "buffer" in (r_wrongbuf.stdout + r_wrongbuf.stderr),
              "학습 buffer 와 다른 buffer 로는 production 이 거부된다 (F3)")
        acts_iso = os.path.join(td, "iso.json")
        json.dump([[0.0, 0.012, 0.0]] * 24, open(acts_iso, "w"))
        reps = []
        for name, bpath in (("iso_a", buf), ("iso_b", buf2)):
            rd = os.path.join(td, name); os.makedirs(rd, exist_ok=True)
            rr = run_core(["--buffer", bpath, "--results-dir", rd,
                           f"--test-only-candidate-actions=seed11={acts_iso}"], **inj)
            check(rr.returncode == 0, f"격리 실행 {name}", f"rc={rr.returncode}")
            reps.append(json.load(open(os.path.join(rd, "selection_report.test_only.json"))))
        check(reps[0]["coverage"] is None and reps[1]["coverage"] is None,
              "두 실행 모두 pre-H coverage 가 없다")
        check(reps[0]["ranking"]["ranked"][0]["score"]
              == reps[1]["ranking"]["ranked"][0]["score"],
              "**H 행만 다른 두 buffer 의 pre-H 점수가 동일** (H 누출 차단 — F4(b))",
              f"{reps[0]['ranking']['ranked'][0]['score']:.6f}")

        # --winner override 금지
        r_ov = run_core(["--buffer", buf, "--results-dir", td, *prod,
                         "--winner", "seed13", "--open-h"], **inj, expect_fail=True)
        check(r_ov.returncode != 0 and "override" in (r_ov.stdout + r_ov.stderr),
              "동결 승자와 다른 --winner 거부")
        check(not os.path.exists(claim_dir) or not os.listdir(claim_dir),
              "거부됐으면 claim 도 없다")

        # 첫 개봉
        r_h = run_core(["--buffer", buf, "--results-dir", td, *prod, "--open-h"], **inj)
        check(r_h.returncode == 0, "첫 H 개봉 성공", f"rc={r_h.returncode}")
        claims = os.listdir(claim_dir)
        check(len(claims) == 1, "claim 1개", str(claims))
        cl = json.load(open(os.path.join(claim_dir, claims[0])))
        check(cl["state"] == "finalized" and cl["winner"] == winner, "claim finalized")
        rep_h = json.load(open(os.path.join(td, "selection_report.json")))
        check(rep_h["coverage"] is not None and rep_h["h_opened"] is True,
              "**coverage 는 claim 이후 보고서에만** 있다")
        check(len([1 for _ in open(ledger_p)]) == 1, "전역 원장 1행")

        # 두 번째 개봉 거부 / fresh dir 도 거부
        r_h2 = run_core(["--buffer", buf, "--results-dir", td, *prod, "--open-h"],
                        **inj, expect_fail=True)
        check(r_h2.returncode != 0 and "이미 claim" in (r_h2.stdout + r_h2.stderr),
              "두 번째 개봉 거부")
        r_h3 = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "fresh"),
                         *prod, "--open-h"], **inj, expect_fail=True)
        check(r_h3.returncode != 0, "fresh results_dir 로도 거부")
        check(len(os.listdir(claim_dir)) == 1, "claim 이 늘지 않는다")

        # F4(a) — claim dir 를 바꿔도 재개봉되면 안 된다: CLI 에는 그 인자가 아예 없다
        src_sel = open(SELECTOR).read()
        check("R120_CLAIM_DIR" not in src_sel and "R120_H_LEDGER" not in src_sel,
              "**환경변수 우회 제거** (claim 경로를 바꿀 수 없다)")
        check("--prereg" not in src_sel, "--prereg 인자 제거 (정본 경로 고정)")
        check("PREREG_SHA256" in src_sel and "잠금" in src_sel, "사전등록 hash 잠금 상수")
        # 잠금 상수가 비면 H 를 못 연다
        r_nolock = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "nl"),
                            *prod, "--open-h"], claim_dir=os.path.join(td, "c2"),
                            ledger_path=os.path.join(td, "l2.jsonl"), prereg_sha="",
                            expect_fail=True)
        check(r_nolock.returncode != 0 and "잠금" in (r_nolock.stdout + r_nolock.stderr),
              "hash 잠금이 비어 있으면 H 개봉 거부")
        # 정본 hash 가 다르면 즉시 거부
        r_badsha = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "bs"),
                            *prod], claim_dir=claim_dir, ledger_path=ledger_p,
                            prereg_sha="0" * 64, expect_fail=True)
        check(r_badsha.returncode != 0 and "hash 불일치" in (r_badsha.stdout + r_badsha.stderr),
              "사전등록 hash 불일치 거부")

        # 개봉 뒤 비-H 실행이 보고서를 덮어쓰지 못한다
        before = open(os.path.join(td, "selection_report.json")).read()
        r_np = run_core(["--buffer", buf, "--results-dir", td, *prod], **inj,
                        expect_fail=True)
        check(r_np.returncode != 0 and "덮어쓰지 않는다" in (r_np.stdout + r_np.stderr),
              "H 개봉 뒤 비-H 실행 거부")
        check(open(os.path.join(td, "selection_report.json")).read() == before,
              "보고서 불변")

        # F3 적대 — manifest 결속 우회 시도
        m_missing = fake_ckpt(os.path.join(td, "nm.pt"), 0.015, 11, drop_manifest=True)
        r_nm = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "nm"),
                         f"--candidate=seed11={m_missing}",
                         f"--candidate=seed12={cks['seed12']}",
                         f"--candidate=seed13={cks['seed13']}"], **inj, expect_fail=True)
        check(r_nm.returncode != 0 and "training_manifest" in (r_nm.stdout + r_nm.stderr),
              "manifest 없는 ckpt 거부 (학습 provenance 없이는 후보 아님)")
        m_side = fake_ckpt(os.path.join(td, "sm.pt"), 0.015, 11,
                           sidecar_manifest=dict(make_manifest(11), seed=12))
        r_sm = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "sm"),
                         f"--candidate=seed11={m_side}",
                         f"--candidate=seed12={cks['seed12']}",
                         f"--candidate=seed13={cks['seed13']}"], **inj, expect_fail=True)
        check(r_sm.returncode != 0 and "sidecar" in (r_sm.stdout + r_sm.stderr),
              "sidecar 가 ckpt 내부와 다르면 거부")
        for label, over, needle in (
                ("다른 buffer 로 학습", {"buffer_sha256": "0" * 64}, "buffer"),
                ("gamma≠0", {"gamma": 0.99}, "계약 위반"),
                ("steps≠15000", {"steps": 5000}, "계약 위반"),
                ("val_split≠psh", {"val_split": "temporal"}, "계약 위반"),
                ("bounds_rows≠72", {"bounds_rows": 120}, "계약 위반"),
                ("reward_clip 적용", {"reward_clip": -5.0}, "계약 위반"),
                ("patience>0", {"patience": 10}, "계약 위반"),
                ("사전등록 hash 다름", {"prereg_sha256": "0" * 64}, "사전등록"),
                ("seed 14", {"seed": 14}, "seed")):
            bad_ck = fake_ckpt(os.path.join(td, f"bad_{abs(hash(label)) % 9999}.pt"),
                               0.015, 11, manifest=dict(make_manifest(11), **over))
            rb = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "bd"),
                           f"--candidate=seed11={bad_ck}",
                           f"--candidate=seed12={cks['seed12']}",
                           f"--candidate=seed13={cks['seed13']}"], **inj, expect_fail=True)
            check(rb.returncode != 0 and needle in (rb.stdout + rb.stderr),
                  f"manifest {label} 거부", (rb.stdout + rb.stderr).strip()[-46:])
        # cid 와 manifest seed 가 어긋나면 거부 (라벨은 증거가 아니다)
        swap = fake_ckpt(os.path.join(td, "swap.pt"), 0.015, 13,
                         manifest=make_manifest(13))
        r_swap = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "sw"),
                           f"--candidate=seed11={swap}",
                           f"--candidate=seed12={cks['seed12']}",
                           f"--candidate=seed13={cks['seed13']}"], **inj, expect_fail=True)
        check(r_swap.returncode != 0 and "어긋난다" in (r_swap.stdout + r_swap.stderr),
              "cid seed11 에 seed13 학습 ckpt 를 붙이면 거부")

        # ckpt 계약 위반 / 후보 수
        bad = fake_ckpt(os.path.join(td, "bad.pt"), 0.015, 11)
        _bd = torch.load(bad, map_location="cpu", weights_only=False)
        _bd["arch"] = {"hidden": 64}
        torch.save(_bd, bad)
        r_bad = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "x"),
                          f"--candidate=seed11={bad}", f"--candidate=seed12={cks['seed12']}",
                          f"--candidate=seed13={cks['seed13']}"], **inj, expect_fail=True)
        check(r_bad.returncode != 0 and "계약 위반" in (r_bad.stdout + r_bad.stderr),
              "hidden 128 아니면 거부")
        r_set = run_core(["--buffer", buf, "--results-dir", os.path.join(td, "y"),
                          f"--candidate=seed11={cks['seed11']}"], **inj, expect_fail=True)
        check(r_set.returncode != 0 and "후보 집합" in (r_set.stdout + r_set.stderr),
              "후보 3개 아니면 거부")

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
