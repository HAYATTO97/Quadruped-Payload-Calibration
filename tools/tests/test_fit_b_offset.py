#!/usr/bin/env python3
"""B 고정 오프셋 CLI 검증 (사전등록 §2, 게이트 T6).

검사 항목:
  1. 정상 경로 — P(0–71)만 적합, 알려진 최소점 회복, 산출물 필드·provenance
  2. **열거 규칙** — 박스 안에 실근이 있으면 꼭짓점을 쓰지 않는다
  3. R120 계약 — 사용 가능 행이 120 이 아니면 거부
  4. 열 계약 — 필요한 열이 없으면 거부
  5. rank-deficient → **B 사용 불가** (y=0 으로 대체하지 않는다)
  6. 중복 판정 — 5 mm 안이면 A/B 2팔, 밖이면 3팔
  7. 폐기 행(빈 `d_lat_bias`)은 자동으로 빠진다
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.offline_selection import B_MASS_REF, time_ordered_split  # noqa: E402

PY_BIN = sys.executable
TOOL = os.path.join(PROJ, "tools", "fit_b_offset.py")
COLS = ["episode", "offset_x", "offset_y", "mass", "d_lat_bias", "reason", "trial_uid"]
FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def write_stats(path, n=120, *, a=3.0, b=0.05, c=0.002, seed=7, n_discard=0,
                drop_col=None, degenerate=False):
    """합성 stats CSV. 진짜 관계: bias = c + b·y + a·y² + 0.01x + 0.001(m−8) (+잡음)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_discard):                       # 폐기 행: bias 가 빈 값
        rows.append({"episode": -1 - i, "offset_x": 0.0, "offset_y": 0.0, "mass": 8.0,
                     "d_lat_bias": "", "reason": "discard:low_frames", "trial_uid": -1 - i})
    for i in range(n):
        if degenerate:
            yv, xv, mv = 0.0, 0.0, B_MASS_REF        # 설명변수가 상수 → rank-deficient
        else:
            yv = float(rng.uniform(-0.06, 0.06))
            xv = float(rng.uniform(-0.04, 0.04))
            mv = float(B_MASS_REF + rng.uniform(-2, 2))
        bias = (c + b * yv + a * yv ** 2 + 0.01 * xv + 0.001 * (mv - B_MASS_REF)
                + float(rng.normal(0, 1e-4)))
        rows.append({"episode": i, "offset_x": xv, "offset_y": yv, "mass": mv,
                     "d_lat_bias": bias, "reason": "success", "trial_uid": i})
    cols = [x for x in COLS if x != drop_col]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def run(*extra, expect_fail=False):
    r = subprocess.run([PY_BIN, TOOL, *extra], capture_output=True, text=True)
    if not expect_fail and r.returncode != 0:
        print(r.stdout[-1200:]); print(r.stderr[-1200:])
    return r


def main() -> int:
    print("1) 정상 경로 — P 만 적합")
    with tempfile.TemporaryDirectory() as td:
        st = write_stats(os.path.join(td, "stats.csv"))
        out = os.path.join(td, "b.json")
        r = run("--stats", st, "--out", out)
        check(r.returncode == 0, "정상 종료", f"rc={r.returncode}")
        d = json.load(open(out))
        sp = time_ordered_split(120)
        check(d["split"] == sp.to_dict(), "3분할 기록", str(d["split"]))
        check(d["fit"]["n"] == len(sp.P) == 72, "**P 72행만** 적합", str(d["fit"]["n"]))
        check(d["frozen"]["fit_rows"] == "P only (0-71)", "동결 조건에 명시")
        check(d["fit"]["available"] and d["fit"]["rank"] == 6, "rank 6")
        # 진짜 계수 a=3.0, b=0.05, c=0.002 → 실근 존재(판별식 0.0025−0.024<0? 아니오)
        q = d["quadratic_at_ref"]
        check(abs(q["a"] - 3.0) < 0.6 and abs(q["b"] - 0.05) < 0.05,
              "기준점 2차식 계수 회복", f"a={q['a']:.2f} b={q['b']:.3f}")
        check(-0.06 <= d["b_value"] <= 0.06, "B 값이 박스 안", f"{d['b_value']:+.5f}")
        check(d["stats"]["sha256"] and len(d["stats"]["sha256"]) == 64, "stats hash 기록")
        check("prereg" in d and "frozen" in d, "provenance·동결 상수 기록")
        check(d["n_usable_rows"] == 120, "사용 가능 행 120")

    print("\n2) 열거 규칙 — 실근이 있으면 꼭짓점을 쓰지 않는다")
    with tempfile.TemporaryDirectory() as td:
        # a=10, b=0.4, c=-0.002 → 근 하나가 박스 안(≈+0.0045), 꼭짓점은 −0.02
        st = write_stats(os.path.join(td, "s.csv"), a=10.0, b=0.4, c=-0.002, seed=11)
        out = os.path.join(td, "b.json")
        r = run("--stats", st, "--out", out)
        d = json.load(open(out))
        mn = d["minimizer"]
        check(r.returncode == 0 and mn["kind"] == "root",
              "박스 내 실근을 택한다", f"kind={mn['kind']} y={mn['y']:+.5f}")
        check(mn["abs_q"] < 1e-6, "|q| ≈ 0", f"{mn['abs_q']:.2e}")
        vtx = d["quadratic_at_ref"]["vertex_not_used"]
        check(abs(mn["y"] - vtx) > 1e-3, "꼭짓점을 쓰지 않는다", f"vertex={vtx:+.5f}")
        check("candidates" in mn and mn["n_candidates"] >= 3, "후보 열거 기록",
              str(mn["n_candidates"]))

    print("\n3) R120 계약 — 120행이 아니면 거부")
    with tempfile.TemporaryDirectory() as td:
        st = write_stats(os.path.join(td, "s.csv"), n=100)
        r = run("--stats", st, "--out", os.path.join(td, "b.json"), expect_fail=True)
        check(r.returncode != 0 and "정확히 120" in (r.stdout + r.stderr),
              "100행 거부", (r.stdout + r.stderr).strip().splitlines()[-1][:52])
        st2 = write_stats(os.path.join(td, "s2.csv"), n=121)
        r2 = run("--stats", st2, "--out", os.path.join(td, "b2.json"), expect_fail=True)
        check(r2.returncode != 0, "121행도 거부")

    print("\n4) 열 계약")
    with tempfile.TemporaryDirectory() as td:
        st = write_stats(os.path.join(td, "s.csv"), drop_col="d_lat_bias")
        r = run("--stats", st, "--out", os.path.join(td, "b.json"), expect_fail=True)
        check(r.returncode != 0 and "d_lat_bias" in (r.stdout + r.stderr),
              "필수 열 없으면 거부")

    print("\n5) rank-deficient → B 사용 불가")
    with tempfile.TemporaryDirectory() as td:
        st = write_stats(os.path.join(td, "s.csv"), degenerate=True)
        out = os.path.join(td, "b.json")
        r = run("--stats", st, "--out", out)
        d = json.load(open(out))
        check(r.returncode == 0, "종료 코드는 0 (판정은 산출물에 담는다)")
        check(d["fit"]["available"] is False and d["b_value"] is None,
              "**B 사용 불가** — y=0 으로 대체하지 않는다", str(d["b_value"]))
        check("rank" in d["fit"]["reason"], "사유 기록", d["fit"]["reason"][:40])

    print("\n6) 중복 판정 (§3.4)")
    with tempfile.TemporaryDirectory() as td:
        st = write_stats(os.path.join(td, "s.csv"))
        out = os.path.join(td, "b.json")
        run("--stats", st, "--out", out)
        b_val = json.load(open(out))["b_value"]
        r_near = run("--stats", st, "--out", out, "--c-value", f"{b_val + 0.002:.6f}")
        d_near = json.load(open(out))["duplicate_check"]
        check(d_near["duplicate"] is True and d_near["arms"] == "A/B",
              "5 mm 안 → duplicate, 2팔 축소", f"{d_near['distance_m']:.4f}")
        r_far = run("--stats", st, "--out", out, "--c-value", f"{b_val + 0.02:.6f}")
        d_far = json.load(open(out))["duplicate_check"]
        check(d_far["duplicate"] is False and d_far["arms"] == "A/B/C", "멀면 3팔 유지")
        check("센서 재현성" not in d_far["note"], "5 mm 를 센서 재현성으로 서술하지 않는다")

    print("\n7) 폐기 행은 자동으로 빠진다")
    with tempfile.TemporaryDirectory() as td:
        st = write_stats(os.path.join(td, "s.csv"), n=120, n_discard=7)
        out = os.path.join(td, "b.json")
        r = run("--stats", st, "--out", out)
        d = json.load(open(out))
        check(r.returncode == 0 and d["n_usable_rows"] == 120 and d["n_skipped_rows"] == 7,
              "빈 d_lat_bias 7행을 건너뛰고 120행을 쓴다",
              f"{d['n_usable_rows']}/{d['n_skipped_rows']}")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_fit_b_offset")
    sys.exit(main())
