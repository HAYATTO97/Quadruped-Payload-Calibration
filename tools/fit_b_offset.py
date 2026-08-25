#!/usr/bin/env python3
"""B 조건 고정 오프셋 산출 (사전등록 §2, 구현 게이트 T6).

정본: `results/payload_rl/docs/phase1_r120_prereg_20260825.md`

B 는 **동결된 고정값 하나**다. 자료를 보기 전에 정한 응답모형을 **P 블록(0–71)만** 으로
적합하고, `x=0 · mass=8 · centered_trial=0` 에서 만든 y 의 2차식에 대해
`|signed_bias|` 최소점을 **열거**로 찾는다.

    signed_bias ~ 1 + y + y² + x + (mass − 8) + centered_trial

왜 열거인가 (§2.2): `y = −b/(2a)` 는 `q` 의 **꼭짓점**이고 `|q|` 의 최소가 아니다. 박스 안에
실근이 있으면 `|q| = 0` 이 최소다. 후보 = 양 끝점 ∪ 박스 내 모든 실근 ∪ (범위 내) 꼭짓점.
동률(차이 < 1e−4)은 `|y|` 작은 쪽 → 부호 있는 y 작은 쪽. rank-deficient 면 **B 사용 불가**다
(`y=0` 을 조용히 만들지 않는다).

입력은 **stats CSV**(trial 별 `offset_y`·`offset_x`·`mass`·`d_lat_bias`)다 — buffer 에는
`signed_bias` 가 없다. R120 계약을 fail-closed 로 검사한다: 사용 가능한 행이 **정확히 120**,
그중 앞 **72행이 P**. 상수(행 수·분할·박스·기준 질량·동률 마진)는 CLI 로 바꿀 수 없다.

사용:
  python tools/fit_b_offset.py --stats <training_stats_*.csv> --out b_offset.json
  # C(또는 fallback) 값과의 중복 판정까지
  python tools/fit_b_offset.py --stats ... --c-value -0.0212
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.offline_selection import (  # noqa: E402
    B_BOX, B_MASS_REF, R120_N, b_minimizer, duplicate_with_b, fit_b_response,
    time_ordered_split,
)

PREREG = os.path.join(ROOT, "results", "payload_rl", "docs",
                      "phase1_r120_prereg_20260825.md")
# 동결 열: 사전등록 응답모형이 요구하는 것들. 이름이 바뀌면 조용히 다른 걸 적합하게 된다.
REQUIRED_COLS = ("offset_y", "offset_x", "mass", "d_lat_bias")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(os.path.expanduser(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path: str) -> tuple:
    """stats CSV 에서 **응답모형에 쓸 수 있는 행**만 시간 순서로 뽑는다.

    사용 가능 = 네 열이 모두 유한. 폐기 trial 은 `d_lat_bias` 가 비어 있으므로 자연히 빠진다.
    (되돌아보기 방지: 여기서 어떤 필터도 자료를 보고 정하지 않는다 — 열 유효성만 본다.)
    """
    with open(os.path.expanduser(path), newline="") as f:
        rdr = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLS if c not in (rdr.fieldnames or [])]
        if missing:
            sys.exit(f"ERROR: stats CSV 에 필요한 열이 없다: {missing}\n"
                     f"       (있는 열: {rdr.fieldnames})")
        rows, skipped = [], 0
        for r in rdr:
            try:
                vals = [float(r[c]) for c in REQUIRED_COLS]
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not all(np.isfinite(vals)):
                skipped += 1
                continue
            rows.append({c: v for c, v in zip(REQUIRED_COLS, vals)} |
                        {"reason": r.get("reason", ""), "trial_uid": r.get("trial_uid", "")})
    return rows, skipped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, help="trial 별 stats CSV")
    ap.add_argument("--out", default="", help="산출 JSON (기본 <stats 옆>/b_offset.json)")
    ap.add_argument("--c-value", type=float, default=None,
                    help="C(또는 fallback) 의 y 값. 주면 §3.4 중복 판정을 함께 낸다")
    ap.add_argument("--prereg", default=PREREG)
    args = ap.parse_args()

    rows, skipped = load_rows(args.stats)
    n = len(rows)
    print(f"[stats] 사용 가능 {n}행 (건너뜀 {skipped}) — {os.path.basename(args.stats)}")
    if n != R120_N:
        sys.exit(f"ERROR: 사용 가능한 행이 {n} 이다 — R120 은 정확히 {R120_N} 행이어야 한다 "
                 "(사전등록 §1). 폐기·검열 회계를 먼저 확인할 것")
    sp = time_ordered_split(n)
    P = [rows[i] for i in sp.P]                      # **P 만** 쓴다. S·H 는 만지지 않는다.
    y = np.array([r["offset_y"] for r in P])
    x = np.array([r["offset_x"] for r in P])
    m = np.array([r["mass"] for r in P])
    b = np.array([r["d_lat_bias"] for r in P])
    # centered_trial: P 안에서 0 중심으로. 세션 표류 항이다 (사전등록 §2 주 모형).
    ct = np.arange(len(P), dtype=float)
    ct = (ct - ct.mean()) / max(1.0, ct.std())

    fit = fit_b_response(y, x, m, ct, b)
    print(f"[적합] P={len(P)}행  rank={fit.rank}  available={fit.available}"
          + (f"  ⛔ {fit.reason}" if not fit.available else ""))
    out = {
        "prereg": {"path": args.prereg,
                   "sha256": sha256_file(args.prereg) if os.path.exists(args.prereg) else ""},
        "stats": {"path": os.path.realpath(os.path.expanduser(args.stats)),
                  "sha256": sha256_file(args.stats)},
        "n_usable_rows": n, "n_skipped_rows": skipped,
        "split": sp.to_dict(),
        "frozen": {"n_expected": R120_N, "box": list(B_BOX), "mass_ref": B_MASS_REF,
                   "model": "signed_bias ~ 1 + y + y^2 + x + (mass-8) + centered_trial",
                   "fit_rows": "P only (0-71)"},
        "fit": {"available": fit.available, "rank": fit.rank, "n": fit.n,
                "reason": fit.reason,
                "coef": [float(c) for c in fit.coef],
                "coef_names": ["const", "y", "y2", "x", "mass-8", "centered_trial"]},
        "created_at": time.time(),
    }
    if not fit.available:
        out["b_value"] = None
        out["verdict"] = "B 사용 불가 (rank-deficient 또는 비유한) — y=0 으로 대체하지 않는다"
        print(f"  ⛔ {out['verdict']}")
    else:
        a_, b_, c_ = fit.quadratic_at_ref()
        mn = b_minimizer(a_, b_, c_)
        out["quadratic_at_ref"] = {"a": a_, "b": b_, "c": c_,
                                   "vertex_not_used": (-b_ / (2 * a_)) if a_ else None}
        out["minimizer"] = mn
        out["b_value"] = mn["y"]
        out["verdict"] = "ok"
        print(f"  q(y) = {a_:+.4f}y² {b_:+.5f}y {c_:+.6f}")
        print(f"  후보 {mn['n_candidates']}개 → **B = {mn['y']:+.5f} m** "
              f"(kind={mn['kind']}, |q|={mn['abs_q']:.2e}, tie={mn['tie_size']})"
              + (f"  flags={mn['flags']}" if mn["flags"] else ""))
        if mn["kind"] != "vertex" and a_:
            print(f"     (꼭짓점 −b/2a = {-b_ / (2 * a_):+.5f} — 이것을 쓰지 않는다)")
        if args.c_value is not None:
            dup = duplicate_with_b(args.c_value, mn["y"])
            out["duplicate_check"] = dict(dup, c_value=args.c_value)
            print(f"  [중복] C={args.c_value:+.5f} vs B={mn['y']:+.5f} → "
                  f"거리 {dup['distance_m']:.4f} m → 팔 {dup['arms']}  ({dup['note']})")

    dest = args.out or os.path.join(os.path.dirname(os.path.abspath(
        os.path.expanduser(args.stats))), "b_offset.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, sort_keys=True)
    print(f"[산출] {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
