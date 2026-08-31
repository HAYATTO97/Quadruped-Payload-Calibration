#!/usr/bin/env python3
"""B 조건 고정 오프셋 산출 — **R120 strict-only** (사전등록 §2, 게이트 T6).

정본: `results/payload_rl/docs/phase1_r120_prereg_20260825.md`

B 는 동결된 고정값 하나다. 자료를 보기 전에 정한 응답모형을 **P 블록(0–71)만** 으로 적합하고,
`x=0 · mass=8 · centered_trial=0` 에서 만든 y 의 2차식에 대해 `|signed_bias|` 최소점을
**열거**로 찾는다.

    signed_bias ~ 1 + y + y² + x + (mass − 8) + centered_trial

동결 계약 (2026-08-25, Codex `20260825_202325`)
  - **R120 전용**: `--stats`·`--ledger`·`--buffer` 를 모두 요구한다. 원장 없는 입력은 무조건
    거부한다. 레거시(O100 등) 재분석 경로는 **여기에 없다** — 필요하면 별도 read-only 진단
    도구로 만들고 이 산출물 형식·경로를 공유하지 않는다.
  - **1:1 결속**: 원장의 `retained` 120행을 **권위**로 삼아 `draw_index` 순서와 unique
    `trial_uid` 로 stats·buffer 를 묶는다. 중복·누락·extra·순서 불일치·행동 불일치·비유한
    stats·retained 아닌 reason 은 모두 거부한다. **검열된 draw gap 은 허용**한다(원장 회계가
    맞으면).
  - **time origin**: valid transition index `0..119` 의 고정 중앙 **59.5**. scale 도 P 통계가
    아니라 R120 고정 상수(`std(0..119)`)를 쓰고 산출물에 기록한다. **H 통계는 쓰지 않는다.**
  - 사전등록 문서는 **고정 경로 + 기대 hash** 가 모두 맞아야 한다.

사용:
  python tools/fit_b_offset.py --stats <training_stats_part1.csv> \
      [--stats <training_stats_part2.csv> ...] \
      --ledger <censor_ledger.jsonl> --buffer <buffer.npz> [--verdict <session_verdict.json>] \
      [--c-value -0.0212] [--out b_offset.json]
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

from payload_rl.collection_integrity import (  # noqa: E402
    OUTCOME_RETAINED, CensorLedger,
)
from payload_rl.offline_selection import (  # noqa: E402
    B_BOX, B_MASS_REF, R120_N, assert_r120_buffer, b_minimizer, duplicate_with_b,
    fit_b_response, time_ordered_split,
)

PREREG = os.path.join(ROOT, "results", "payload_rl", "docs",
                      "phase1_r120_prereg_20260825.md")
# 사전등록을 고치면 이 상수도 **의도적으로** 갱신해야 한다 = 버전 잠금 (Codex 조건 5).
PREREG_SHA256 = "03504d3ff66cff5ad0014982cbae2f42fa61f4f10b451eb43240f03524e0d9b9"
REQUIRED_COLS = ("offset_y", "offset_x", "mass", "d_lat_bias", "trial_uid", "reason")
# time covariate: 원점·척도를 R120 고정 상수로 둔다 (P 통계로 정하지 않는다).
TIME_ORIGIN = (R120_N - 1) / 2.0                     # 59.5
TIME_SCALE = float(np.std(np.arange(R120_N)))        # std(0..119) ≈ 34.641
# ── 보존/검열 판정의 **권위는 원장의 UID→outcome** 이다 ──────────────────────────
# stats reason 문자열로 추론하면 실제 FSM 형식에서 오분류가 난다
# (Codex `20260825_213100`: `user_discard_SS_FORWARD` 를 보존으로, retained `fall_tilt_limit`
#  를 검열로 잘못 봤다). reason 은 **2차 정합성 검사**로만 쓴다.
# 원장 outcome → stats reason 이 가질 수 있는 접두들 (실제 FSM 형식을 한 곳에 모은다).
CENSOR_REASON_ALIASES = {
    "user_discard": ("user_discard", "discard"),
    "low_frames_forward": ("low_frames", "ss_low_frames"),
    "low_frames_reference": ("low_frames", "ref_", "ss_ref"),
    "marker_lost": ("marker_lost",),
    "apply_action_failed": ("apply_action_failed", "setparam"),
    "melon_load_changed": ("melon_load_changed", "melon"),
    "emergency_abort": ("emergency", "fall", "abort"),
    "sensor_stall": ("sensor_stall", "lidar", "stall"),
    "crash_unresolved": ("crash_unresolved", "pending"),
    "other": (),          # 무엇이든 허용 (note 로 구분한다)
}
# stats CSV 는 offset 을 `%.4f`, mass 를 `%.1f` 로 적는다 → 반올림 폭을 허용오차로 잡는다.
# R120 은 trial 마다 `(0,0,8)` 로 reset 하므로 `offset_x·offset_y·mass−8` 이 곧 행동이다
# (Codex `20260825_212400` 요구 1).
OFFSET_TOL = 2e-4
MASS_TOL = 0.06


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(os.path.expanduser(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_stats(paths: list[str]) -> tuple:
    """One or more chronological stats CSV segments; never rewrites source data."""
    rows = []
    for path in paths:
        with open(os.path.expanduser(path), newline="") as f:
            rdr = csv.DictReader(f)
            missing = [c for c in REQUIRED_COLS if c not in (rdr.fieldnames or [])]
            if missing:
                sys.exit(f"ERROR: stats CSV 에 필요한 열이 없다: {missing}\n"
                         f"       파일: {path}\n       (있는 열: {rdr.fieldnames})")
            rows.extend(rdr)
    by_uid, dup = {}, []
    for r in rows:
        try:
            uid = int(float(r["trial_uid"]))
        except (TypeError, ValueError):
            continue
        if uid in by_uid:
            dup.append(uid)
        by_uid[uid] = r
    return rows, by_uid, sorted(set(dup))


def join_or_die(ledger: CensorLedger, by_uid: dict, dup_uids: list,
                buf_actions: np.ndarray, response_indices: set[int]) -> list:
    """원장 retained 120행을 권위로 stats·buffer 를 1:1 결속한다. 실패면 종료.

    반환: valid index(0..119) 순서의 `{draw_index, trial_uid, action, stats_row}` 목록.
    """
    err = ledger.strict_prefix_check(True)
    if err:
        sys.exit(f"ERROR: 원장 무결성 실패 — {err}")
    if ledger.unresolved_pending():
        sys.exit("ERROR: 미확정 pending 이 남아 있다: "
                 f"{[a.draw_index for a in ledger.unresolved_pending()]} — 수집이 끝나지 않았다")
    retained = [a for a in ledger.attempts if a.outcome == OUTCOME_RETAINED]
    retained.sort(key=lambda a: a.draw_index)
    if len(retained) != R120_N:
        sys.exit(f"ERROR: 원장의 retained 행이 {len(retained)} 이다 — 정확히 {R120_N} 이어야 "
                 "한다 (사전등록 §1). 검열 회계를 먼저 확인할 것")
    if dup_uids:
        sys.exit(f"ERROR: stats 에 trial_uid 중복이 있다: {dup_uids[:8]}")
    uids = [a.trial_uid for a in retained]
    if any(u is None for u in uids):
        sys.exit("ERROR: 원장에 trial_uid 가 없는 retained 행이 있다 — 구 원장 형식이면 "
                 "이 도구로 검증할 수 없다")
    if len(set(uids)) != len(uids):
        sys.exit("ERROR: 원장 retained 의 trial_uid 가 중복이다")
    if buf_actions.shape[0] != R120_N:
        sys.exit(f"ERROR: buffer 행 수 {buf_actions.shape[0]} != {R120_N}")

    # ── 집합 결속: **원장 UID→outcome 이 권위** (Codex `20260825_213100` 요구 1) ──
    # dict 로 접기 **전에** 원장 final 전역 UID 유일성을 본다. 접은 뒤에는 검열↔보존
    # 사이의 중복이 조용히 사라져, 검열 행이 보존 행으로 덮이고 그 검열 stats 행을
    # 지우면 1:1 검사를 전부 통과한다 (Codex `20260825_233200` 재현).
    seen_uid: dict = {}
    uid_collisions = []
    for a in ledger.attempts:
        if a.trial_uid is None:
            continue
        prev = seen_uid.get(a.trial_uid)
        if prev is not None:
            uid_collisions.append((a.trial_uid, prev.draw_index, prev.outcome,
                                   a.draw_index, a.outcome))
        else:
            seen_uid[a.trial_uid] = a
    if uid_collisions:
        sys.exit("ERROR: 원장 final 의 trial_uid 가 전역 중복이다 (uid, draw/outcome 쌍): "
                 f"{uid_collisions[:5]} — 검열↔보존 중복은 UID 1:1 결속을 무의미하게 "
                 "만든다. 원장을 먼저 확인할 것")
    led_final = {a.trial_uid: a for a in ledger.attempts if a.trial_uid is not None}
    retained_uids = {a.trial_uid for a in retained}
    stats_uids = set(by_uid)
    unknown = sorted(stats_uids - set(led_final))
    if unknown:
        sys.exit(f"ERROR: 원장 final 에 없는 stats UID 가 있다: {unknown[:8]} — 다른 세션·"
                 "재정렬 행이 섞였을 수 있다")
    missing = sorted(retained_uids - stats_uids)
    if missing:
        sys.exit(f"ERROR: 원장 retained 인데 stats 행이 없다: uid {missing[:8]}")
    # 검열 stats 행: 원장에서 non-retained 여야 하고, reason 이 그 outcome 과 정합해야 한다.
    reason_mismatch = []
    for uid, row in by_uid.items():
        a = led_final[uid]
        if a.outcome == OUTCOME_RETAINED:
            continue
        rsn = str(row.get("reason", "")).strip().lower()
        allowed = CENSOR_REASON_ALIASES.get(a.outcome, ())
        if allowed and not any(rsn.startswith(pfx) for pfx in allowed):
            reason_mismatch.append((uid, a.outcome, rsn))
    if reason_mismatch:
        sys.exit("ERROR: 검열 stats reason 이 원장 outcome 과 정합하지 않다: "
                 f"{reason_mismatch[:5]} (허용 접두는 CENSOR_REASON_ALIASES 참조)")

    joined = []
    for i, a in enumerate(retained):
        row = by_uid.get(a.trial_uid)
        if row is None:
            sys.exit(f"ERROR: stats 에 trial_uid={a.trial_uid} (draw {a.draw_index}) 행이 없다")
        # B 의 response 경계는 P 뿐이다. S/H reason·bias 를 읽거나 오류에 싣지 않는다.
        # UID·행동 1:1 결속은 아래에서 120행 전부 계속 검사한다 (D10).
        bias = None
        if i in response_indices:
            # retained 인데 stats 가 **명시적 폐기 표시**를 달고 있으면 모순이다.
            rsn_ret = str(row.get("reason", "")).strip().lower()
            if rsn_ret.startswith(("user_discard", "discard")):
                sys.exit(f"ERROR: P 원장은 retained 인데 stats reason 이 명시적 폐기다: "
                         f"uid={a.trial_uid} reason={rsn_ret!r} — 두 기록이 모순이다")
            try:
                bias = float(row["d_lat_bias"])
            except (TypeError, ValueError):
                bias = float("nan")
            if not np.isfinite(bias):
                sys.exit(f"ERROR: P retained uid={a.trial_uid}(draw {a.draw_index}) 에 signed bias 가 "
                         f"없다 (reason={str(row.get('reason', '')).strip()!r}). 응답모형을 적합할 "
                         "수 없다 — B 사용 불가이며 P 보존 판정을 먼저 확인할 것")
        try:
            vals = {c: float(row[c]) for c in ("offset_y", "offset_x", "mass")}
        except (TypeError, ValueError):
            sys.exit(f"ERROR: uid={a.trial_uid} stats offset/mass 가 비었다/파싱 불가")
        if not all(np.isfinite(list(vals.values()))):
            sys.exit(f"ERROR: uid={a.trial_uid} stats 에 비유한 값이 있다")
        req = np.asarray(a.requested, dtype=float)
        got = np.asarray(buf_actions[i], dtype=float)
        if not np.all(np.abs(req - got) <= 1e-9):
            sys.exit(f"ERROR: draw {a.draw_index}(uid {a.trial_uid}) 의 원장 행동과 buffer "
                     f"행동이 다르다: {req.tolist()} vs {got.tolist()} — 순서 또는 자료가 어긋난다")
        # **stats 도 같은 행동을 가리켜야 한다.** 이 대조가 없으면 stats 의 y 를 바꿔도
        # "1:1 확인" 이 통과한다(Codex 재현 1). R120 은 trial 마다 (0,0,8) reset 이므로
        # `offset_x·offset_y·mass−8` 이 곧 그 trial 의 행동이다.
        cmd = np.asarray(a.commanded if a.commanded is not None else a.requested,
                         dtype=float)
        st_act = np.array([vals["offset_x"], vals["offset_y"],
                           vals["mass"] - B_MASS_REF], dtype=float)
        tol = np.array([OFFSET_TOL, OFFSET_TOL, MASS_TOL])
        for ref, what in ((cmd, "원장 commanded"), (got, "buffer 행동")):
            if not np.all(np.abs(st_act - ref) <= tol):
                sys.exit(f"ERROR: uid {a.trial_uid}(draw {a.draw_index}) 의 stats offset/mass 가 "
                         f"{what} 과 다르다: stats {st_act.round(5).tolist()} vs "
                         f"{ref.round(5).tolist()} (허용 {tol.tolist()})")
        # 회귀의 x/y/mass 설명변수는 **rounded stats 가 아니라 권위 행동**을 쓴다
        # (Codex 요구 3) — stats 는 `d_lat_bias` 와 진단값의 출처로만 남긴다.
        item = {"valid_index": i, "draw_index": a.draw_index,
                "trial_uid": a.trial_uid, "action": req.tolist(),
                "commanded": cmd.tolist()}
        if i in response_indices:
            item.update(stats=vals, signed_bias=bias)
        joined.append(item)
    return joined


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, action="append",
                    help="trial 별 stats CSV; resume로 분할됐으면 시간순으로 반복 지정")
    ap.add_argument("--ledger", required=True, help="censor_ledger.jsonl (권위)")
    ap.add_argument("--buffer", required=True, help="수집 buffer npz (행동 대조)")
    ap.add_argument("--verdict", default="", help="session_verdict.json (있으면 계약 검사)")
    ap.add_argument("--out", default="")
    ap.add_argument("--c-value", type=float, default=None,
                    help="C(또는 fallback) 의 y 값. 주면 §3.4 중복 판정을 함께 낸다")
    args = ap.parse_args()

    # ── 사전등록 정본: 고정 경로 + 기대 hash ──────────────────────────────
    if not os.path.exists(PREREG):
        sys.exit(f"ERROR: 사전등록 정본이 없다: {PREREG}")
    prereg_sha = sha256_file(PREREG)
    if PREREG_SHA256 and prereg_sha != PREREG_SHA256:
        sys.exit(f"ERROR: 사전등록 hash 불일치 — 기대 {PREREG_SHA256[:12]}… / "
                 f"실제 {prereg_sha[:12]}…. 문서를 고쳤다면 버전 잠금 상수를 함께 갱신할 것")

    # ── 입력 ──────────────────────────────────────────────────────────────
    with np.load(os.path.expanduser(args.buffer)) as d:
        buf = {k: d[k] for k in d.files}
    berr = assert_r120_buffer(buf)
    if berr:
        sys.exit(f"ERROR: buffer R120 계약 위반 — {berr}")
    ledger = CensorLedger.resume_from(os.path.expanduser(args.ledger))
    rows, by_uid, dup = load_stats(args.stats)
    sp = time_ordered_split(R120_N)
    joined = join_or_die(ledger, by_uid, dup,
                         np.asarray(buf["actions"], dtype=float)[:, :3], set(sp.P))
    led_stats = ledger.to_dict(include_attempts=False)
    print(f"[join] 원장 retained {R120_N}행 ↔ stats ↔ buffer 1:1 확인 "
          f"(시도 {led_stats['n_attempted']} / 검열 {led_stats['n_censored']})")

    verdict_info = {}
    if args.verdict:
        with open(os.path.expanduser(args.verdict)) as f:
            v = json.load(f)
        verdict_info = {"path": os.path.realpath(os.path.expanduser(args.verdict)),
                        "sha256": sha256_file(args.verdict),
                        "incomplete_for_training": v.get("incomplete_for_training"),
                        "valid_transitions": v.get("valid_transitions"),
                        "action_schedule_sha256": (v.get("action_schedule") or {}
                                                   ).get("actions_sha256")}
        if v.get("incomplete_for_training"):
            sys.exit("ERROR: 이 세션은 `incomplete_for_training` 이다 — B 학습에 쓰지 않는다 "
                     "(사전등록 §1)")
        if v.get("valid_transitions") not in (None, R120_N):
            sys.exit(f"ERROR: verdict 의 valid_transitions={v.get('valid_transitions')} "
                     f"!= {R120_N}")

    # ── P(0–71) 만 적합 ──────────────────────────────────────────────────
    P = [joined[i] for i in sp.P]
    # 설명변수 = 원장 commanded(= buffer action, 3자 대조 통과분). `%.1f` 로 반올림된 stats
    # mass 를 쓰지 않으므로 0.06 kg 모호성이 회귀에 들어오지 않는다.
    y = np.array([r["commanded"][1] for r in P])
    x = np.array([r["commanded"][0] for r in P])
    m = np.array([B_MASS_REF + r["commanded"][2] for r in P])
    b = np.array([r["signed_bias"] for r in P])
    # time covariate: **세션 중앙(59.5)** 원점, R120 고정 척도. P 통계를 쓰지 않는다.
    ct = (np.array([r["valid_index"] for r in P], dtype=float) - TIME_ORIGIN) / TIME_SCALE

    fit = fit_b_response(y, x, m, ct, b)
    print(f"[적합] P={len(P)}행  rank={fit.rank}  available={fit.available}"
          + (f"  ⛔ {fit.reason}" if not fit.available else ""))
    out = {
        "prereg": {"path": PREREG, "sha256": prereg_sha,
                   "expected_sha256": PREREG_SHA256 or None},
        "stats": {"paths": [os.path.realpath(os.path.expanduser(p)) for p in args.stats],
                  "sha256": [sha256_file(p) for p in args.stats],
                  "n_files": len(args.stats), "n_rows": len(rows)},
        "ledger": {"path": os.path.realpath(os.path.expanduser(args.ledger)),
                   "sha256": sha256_file(args.ledger), "summary": led_stats},
        "buffer": {"path": os.path.realpath(os.path.expanduser(args.buffer)),
                   "sha256": sha256_file(args.buffer)},
        "verdict": verdict_info or None,
        "join": {"n_retained": len(joined),
                 "draw_index_range": [joined[0]["draw_index"], joined[-1]["draw_index"]],
                 "p_trial_uids": [r["trial_uid"] for r in P]},
        "split": sp.to_dict(),
        "frozen": {"n_expected": R120_N, "box": list(B_BOX), "mass_ref": B_MASS_REF,
                   "time_origin_valid_index": TIME_ORIGIN, "time_scale": TIME_SCALE,
                   "model": "signed_bias ~ 1 + y + y^2 + x + (mass-8) + centered_trial",
                   "explanatory_source": "ledger commanded (== buffer action)",
                   "response_source": "stats d_lat_bias",
                   "fit_rows": "P only (0-71)", "r120_strict_only": True},
        "fit": {"available": fit.available, "rank": fit.rank, "n": fit.n,
                "reason": fit.reason, "coef": [float(c) for c in fit.coef],
                "coef_names": ["const", "y", "y2", "x", "mass-8", "centered_trial"]},
        "created_at": time.time(),
    }
    if not fit.available:
        out["b_value"] = None
        out["verdict_b"] = "B 사용 불가 (rank-deficient 또는 비유한) — y=0 으로 대체하지 않는다"
        print(f"  ⛔ {out['verdict_b']}")
    else:
        a_, b_, c_ = fit.quadratic_at_ref()
        mn = b_minimizer(a_, b_, c_)
        out["quadratic_at_ref"] = {"a": a_, "b": b_, "c": c_,
                                   "vertex_not_used": (-b_ / (2 * a_)) if a_ else None}
        out["minimizer"] = mn
        out["b_value"] = mn["y"]
        out["verdict_b"] = "ok"
        print(f"  q(y) = {a_:+.4f}y² {b_:+.5f}y {c_:+.6f}   (t0=valid index {TIME_ORIGIN})")
        print(f"  후보 {mn['n_candidates']}개 → **B = {mn['y']:+.5f} m** "
              f"(kind={mn['kind']}, |q|={mn['abs_q']:.2e}, tie={mn['tie_size']})"
              + (f"  flags={mn['flags']}" if mn["flags"] else ""))
        if mn["kind"] != "vertex" and a_:
            print(f"     (꼭짓점 −b/2a = {-b_ / (2 * a_):+.5f} — 이것을 쓰지 않는다)")
        if args.c_value is not None:
            dup2 = duplicate_with_b(args.c_value, mn["y"])
            out["duplicate_check"] = dict(dup2, c_value=args.c_value)
            print(f"  [중복] C={args.c_value:+.5f} vs B={mn['y']:+.5f} → "
                  f"거리 {dup2['distance_m']:.4f} m → 팔 {dup2['arms']}  ({dup2['note']})")

    dest = args.out or os.path.join(os.path.dirname(os.path.abspath(
        os.path.expanduser(args.stats[0]))), "b_offset.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, sort_keys=True)
    print(f"[산출] {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
