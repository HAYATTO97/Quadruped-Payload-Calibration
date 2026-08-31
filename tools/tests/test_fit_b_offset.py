#!/usr/bin/env python3
"""B 고정 오프셋 CLI 검증 — **R120 strict-only** (사전등록 §2, 게이트 T6).

2026-08-25 Codex `20260825_200200`/`20260825_202325` 반영:
  - 원장(`censor_ledger.jsonl`)이 **권위**다. `--ledger`·`--buffer` 없이는 돌지 않는다.
  - stats·buffer 를 `trial_uid`·draw 순서로 **1:1 결속**하고 중복·누락·행동 불일치·
    폐기 reason 을 거부한다. **검열 draw gap 은 허용**한다.
  - time covariate 원점은 valid index **59.5**(세션 중앙), 척도는 R120 고정 상수.
  - 레거시 opt-in 경로는 **없다**.

검사 항목:
  1. 정상 — P 72행만 적합, 알려진 최소점 회복, provenance(원장·buffer·stats·사전등록 hash)
  2. **time origin** — 참값이 세션 중앙 기준 0 이면 B ≈ 0 (P 중앙 기준이면 어긋난다)
  3. 열거 규칙 — 박스 내 실근이 있으면 꼭짓점을 쓰지 않는다
  4. 적대: 원장 없음 / retained ≠ 120 / uid 중복 / uid 누락 / 행동 불일치 / 폐기 reason
  5. 검열 gap 은 허용
  6. verdict `incomplete_for_training` 이면 거부
  7. rank-deficient → B 사용 불가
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

from payload_rl.collection_integrity import CensorLedger, OUTCOME_RETAINED  # noqa: E402
from payload_rl.offline_selection import B_MASS_REF, R120_N  # noqa: E402

PY_BIN = sys.executable
TOOL = os.path.join(PROJ, "tools", "fit_b_offset.py")
COLS = ["episode", "offset_x", "offset_y", "mass", "d_lat_bias", "reason", "trial_uid"]
TIME_ORIGIN = (R120_N - 1) / 2.0
TIME_SCALE = float(np.std(np.arange(R120_N)))
FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def build_session(td, *, a=3.0, b=0.05, c=0.002, drift=0.0, seed=7, n_censor=0,
                  degenerate=False, uid_offset=0, censor_outcome="low_frames_forward",
                  censor_reason="low_frames_forward", retained_reason="success",
                  retained_note="", drop_bias_rows=0):
    """원장 + stats + buffer 를 **일관되게** 만든다 (실제 수집 순서를 모사)."""
    rng = np.random.default_rng(seed)
    led_path = os.path.join(td, "censor_ledger.jsonl")
    led = CensorLedger(jsonl_path=led_path)
    stats_rows, actions, uids = [], [], []
    draw = 0
    uid = 100 + uid_offset
    for i in range(R120_N):
        for _ in range(1 if (n_censor and i % 40 == 39) else 0):   # 중간중간 검열 1건
            act_c = rng.uniform([-0.04, -0.06, -2.0], [0.04, 0.06, 2.0])
            led.record_pending(draw, i, "C", act_c, trial_uid=uid)
            led.record(draw, i, "C", act_c, censor_outcome, trial_uid=uid)
            stats_rows.append({"episode": i, "offset_x": float(act_c[0]),
                               "offset_y": float(act_c[1]),
                               "mass": B_MASS_REF + float(act_c[2]), "d_lat_bias": "",
                               "reason": censor_reason, "trial_uid": uid})
            draw += 1
            uid += 1
        if degenerate:
            yv, xv, mv = 0.0, 0.0, B_MASS_REF
        else:
            yv = float(rng.uniform(-0.06, 0.06))
            xv = float(rng.uniform(-0.04, 0.04))
            mv = float(B_MASS_REF + rng.uniform(-2, 2))
        act = np.array([xv, yv, mv - B_MASS_REF])
        bias = (c + b * yv + a * yv ** 2 + 0.01 * xv + 0.001 * (mv - B_MASS_REF)
                + drift * (i - TIME_ORIGIN) + float(rng.normal(0, 1e-5)))
        led.record_pending(draw, i, "C", act, trial_uid=uid)
        led.record(draw, i, "C", act, OUTCOME_RETAINED, commanded=act, apply_ok=True,
                   note=retained_note, trial_uid=uid)
        stats_rows.append({"episode": i, "offset_x": xv, "offset_y": yv, "mass": mv,
                           "d_lat_bias": ("" if i < drop_bias_rows else bias),
                           "reason": retained_reason, "trial_uid": uid})
        actions.append(act)
        uids.append(uid)
        draw += 1
        uid += 1
    st = os.path.join(td, "stats.csv")
    with open(st, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in stats_rows:
            w.writerow(r)
    A = np.asarray(actions, dtype=float)
    buf = os.path.join(td, "buffer.npz")
    np.savez(buf, states=rng.normal(size=(R120_N, 35)), actions=A,
             rewards=rng.normal(size=R120_N),
             d_laterals=np.abs(rng.normal(0.1, 0.02, R120_N)))
    return {"stats": st, "ledger": led_path, "buffer": buf, "uids": uids,
            "actions": A, "rows": stats_rows}


def run(sess, *extra, expect_fail=False, **kw):
    cmd = [PY_BIN, TOOL, "--stats", kw.get("stats", sess["stats"]),
           "--ledger", kw.get("ledger", sess["ledger"]),
           "--buffer", kw.get("buffer", sess["buffer"]), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not expect_fail and r.returncode != 0:
        print(r.stdout[-1200:]); print(r.stderr[-1200:])
    return r


def main() -> int:
    print("1) 정상 경로 — P 만 적합, 원장 권위")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td)
        out = os.path.join(td, "b.json")
        r = run(s, "--out", out)
        check(r.returncode == 0, "정상 종료", f"rc={r.returncode}")
        d = json.load(open(out))
        check(d["fit"]["n"] == 72, "**P 72행만** 적합", str(d["fit"]["n"]))
        check(d["join"]["n_retained"] == 120, "retained 120 결속")
        check(d["join"]["p_trial_uids"] == s["uids"][:72], "P 의 trial_uid 가 원장 순서와 같다")
        check(all(d[k]["sha256"] for k in ("stats", "ledger", "buffer")),
              "stats·원장·buffer hash 기록")
        check(d["prereg"]["sha256"] and d["frozen"]["r120_strict_only"] is True,
              "사전등록 hash·strict-only 표기")
        check(d["frozen"]["time_origin_valid_index"] == TIME_ORIGIN,
              "time origin 59.5 기록", str(d["frozen"]["time_origin_valid_index"]))
        q = d["quadratic_at_ref"]
        check(abs(q["a"] - 3.0) < 0.6 and abs(q["b"] - 0.05) < 0.05, "계수 회복",
              f"a={q['a']:.2f} b={q['b']:.3f}")

    print("\n2) time origin — 세션 중앙(59.5) 기준 (Codex 재현 대응)")
    with tempfile.TemporaryDirectory() as td:
        # 참값: bias = y + drift·(i − 59.5) → 세션 중앙에서 b=1 뿐이므로 |q| 최소는 c≈0 → y≈0
        s = build_session(td, a=0.0, b=1.0, c=0.0, drift=0.0005, seed=3)
        out = os.path.join(td, "b.json")
        r = run(s, "--out", out)
        d = json.load(open(out))
        check(r.returncode == 0 and abs(d["b_value"]) < 2e-3,
              "세션 중앙 기준이면 B ≈ 0 (P 중앙 기준이면 +0.012 규모로 어긋난다)",
              f"B={d['b_value']:+.5f}")
        ct_coef = d["fit"]["coef"][5]
        check(abs(ct_coef - 0.0005 * TIME_SCALE) < 5e-4, "표류 계수 회복(고정 척도)",
              f"{ct_coef:+.5f} vs {0.0005 * TIME_SCALE:+.5f}")

    print("\n3) 열거 규칙")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td, a=10.0, b=0.4, c=-0.002, seed=11)
        out = os.path.join(td, "b.json")
        r = run(s, "--out", out)
        d = json.load(open(out))
        mn = d["minimizer"]
        check(mn["kind"] == "root" and mn["abs_q"] < 1e-6, "박스 내 실근 선택",
              f"y={mn['y']:+.5f}")
        check(abs(mn["y"] - d["quadratic_at_ref"]["vertex_not_used"]) > 1e-3,
              "꼭짓점을 쓰지 않는다")

    print("\n4) 적대 경로")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td)
        # 원장 인자 자체가 필수
        r0 = subprocess.run([PY_BIN, TOOL, "--stats", s["stats"], "--buffer", s["buffer"]],
                            capture_output=True, text=True)
        check(r0.returncode != 0 and "ledger" in (r0.stdout + r0.stderr),
              "--ledger 없으면 실행 불가 (레거시 경로 없음)")
        src = open(TOOL).read()
        check("--legacy-no-ledger" not in src and "identity_unverified" not in src,
              "레거시 opt-in 이 아예 없다")
        # retained 119 (원장 1행 삭제)
        led119 = os.path.join(td, "led119.jsonl")
        rows = [json.loads(x) for x in open(s["ledger"]) if x.strip()]
        keep = [x for x in rows if not (x["phase"] == "final"
                                        and x["draw_index"] == rows[-1]["draw_index"])]
        open(led119, "w").writelines(json.dumps(x) + "\n" for x in keep)
        r1 = run(s, expect_fail=True, ledger=led119)
        check(r1.returncode != 0, "retained 120 아니면 거부")
        # stats uid 중복
        st_dup = os.path.join(td, "dup.csv")
        rr = list(csv.DictReader(open(s["stats"])))
        rr[5]["trial_uid"] = rr[4]["trial_uid"]
        with open(st_dup, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr]
        r2 = run(s, expect_fail=True, stats=st_dup)
        check(r2.returncode != 0 and "중복" in (r2.stdout + r2.stderr), "uid 중복 거부")
        # stats uid 누락
        st_miss = os.path.join(td, "miss.csv")
        rr_fresh = list(csv.DictReader(open(s["stats"])))   # dup 변조본을 재사용하지 않는다
        with open(st_miss, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr_fresh[1:]]
        r3 = run(s, expect_fail=True, stats=st_miss)
        check(r3.returncode != 0 and "행이 없다" in (r3.stdout + r3.stderr), "uid 누락 거부")
        # buffer 행동 불일치
        badbuf = os.path.join(td, "bad.npz")
        with np.load(s["buffer"]) as z:
            dd = {k: z[k] for k in z.files}
        dd["actions"] = dd["actions"].copy()
        dd["actions"][7, 1] += 0.01
        np.savez(badbuf, **dd)
        r4 = run(s, expect_fail=True, buffer=badbuf)
        check(r4.returncode != 0 and "buffer" in (r4.stdout + r4.stderr),
              "원장 행동과 buffer 행동 불일치 거부")
        # 폐기 reason 인데 retained
        st_bad = os.path.join(td, "badreason.csv")
        rr2 = list(csv.DictReader(open(s["stats"])))
        for x in rr2:
            if x["reason"] == "success":
                x["reason"] = "discard:low_frames"
        with open(st_bad, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr2]
        r5 = run(s, expect_fail=True, stats=st_bad)
        msg5 = r5.stdout + r5.stderr
        check(r5.returncode != 0 and "명시적 폐기" in msg5,
              "원장 retained 인데 stats 가 명시적 폐기 표시면 거부 (전부 discard 재현 차단)",
              msg5.strip()[-44:])

        # ── 2026-08-25 21:2x Codex 적대 재현 2건 (요구 1·2) ────────────────
        # (1) stats 의 offset 만 바꿔도 "1:1 확인" 이 통과하던 구멍
        st_off = os.path.join(td, "offtamper.csv")
        rr3 = list(csv.DictReader(open(s["stats"])))
        n_tamper = 0
        for x in rr3:
            if x["reason"] == "success" and n_tamper == 0:
                x["offset_y"] = f"{float(x['offset_y']) + 0.05:.4f}"
                n_tamper += 1
        with open(st_off, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr3]
        check(n_tamper == 1, "stats 행 1건의 offset_y 를 +0.05 변조했다")
        r6 = run(s, expect_fail=True, stats=st_off)
        check(r6.returncode != 0 and "stats offset/mass" in (r6.stdout + r6.stderr),
              "**stats offset 이 원장·buffer 행동과 다르면 거부**", (r6.stdout + r6.stderr).strip()[-48:])
        # mass 변조도 잡는다 (stats 는 %.1f 라 허용오차 0.06)
        st_mass = os.path.join(td, "masstamper.csv")
        rr4 = list(csv.DictReader(open(s["stats"])))
        for x in rr4:
            if x["reason"] == "success":
                x["mass"] = f"{float(x['mass']) + 0.5:.1f}"
                break
        with open(st_mass, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr4]
        r7 = run(s, expect_fail=True, stats=st_mass)
        check(r7.returncode != 0 and "stats offset/mass" in (r7.stdout + r7.stderr),
              "stats mass 변조도 거부")
        # (2) 원장에 없는 extra success 행이 조용히 무시되던 구멍
        st_extra = os.path.join(td, "extra.csv")
        rr5 = list(csv.DictReader(open(s["stats"])))
        rr5.append(dict(rr5[0], trial_uid="999999", reason="success"))
        with open(st_extra, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr5]
        r8 = run(s, expect_fail=True, stats=st_extra)
        check(r8.returncode != 0 and "원장 final 에 없는" in (r8.stdout + r8.stderr),
              "**원장에 없는 extra success 행 거부**", (r8.stdout + r8.stderr).strip()[-44:])
        # 원장에 대응 없는 폐기 stats 행도 거부
        st_orph = os.path.join(td, "orphan.csv")
        rr6 = list(csv.DictReader(open(s["stats"])))
        rr6.append(dict(rr6[0], trial_uid="888888", reason="discard:low_frames",
                        d_lat_bias=""))
        with open(st_orph, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rr6]
        r9 = run(s, expect_fail=True, stats=st_orph)
        check(r9.returncode != 0 and "원장 final 에 없는" in (r9.stdout + r9.stderr),
              "원장에 대응 없는 폐기 stats 행 거부")

    print("\n4b) 실제 FSM reason 경로 (Codex `20260825_213100` 재현 2건)")
    with tempfile.TemporaryDirectory() as td:
        # (1) 원장 outcome=user_discard ↔ stats reason=`user_discard_SS_FORWARD`
        #     (실제 `discard_current_trial()` 형식). 보존으로 오분류하면 안 된다.
        s1 = build_session(td, n_censor=1, censor_outcome="user_discard",
                           censor_reason="user_discard_SS_FORWARD")
        out = os.path.join(td, "b1.json")
        r1 = run(s1, "--out", out)
        check(r1.returncode == 0, "실제 `user_discard_SS_FORWARD` 검열 세션 통과",
              f"rc={r1.returncode} {(r1.stdout + r1.stderr).strip()[-60:]}")
        d1 = json.load(open(out))
        check(d1["ledger"]["summary"]["n_censored"] == 3 and d1["join"]["n_retained"] == 120,
              "검열 3건(i%40==39)·retained 120",
              f'censored={d1["ledger"]["summary"]["n_censored"]}')
    with tempfile.TemporaryDirectory() as td:
        # (2) 원장 outcome=retained + note=`fall:tilt_limit` ↔ stats reason=`fall_tilt_limit`
        #     (penalty 로 buffer 에 들어간 보존 행). 검열로 오분류하면 안 된다.
        s2 = build_session(td, retained_reason="fall_tilt_limit", retained_note="fall:tilt_limit")
        out2 = os.path.join(td, "b2.json")
        r2 = run(s2, "--out", out2)
        check(r2.returncode == 0, "retained `fall_tilt_limit` 세션 통과 (검열로 오분류 안 함)",
              f"rc={r2.returncode} {(r2.stdout + r2.stderr).strip()[-60:]}")
        d2 = json.load(open(out2))
        check(d2["join"]["n_retained"] == 120 and d2["fit"]["n"] == 72, "결속·적합 정상")
    with tempfile.TemporaryDirectory() as td:
        # (3) 검열 reason 이 원장 outcome 과 정합하지 않으면 거부
        s3 = build_session(td, n_censor=1, censor_outcome="user_discard",
                           censor_reason="melon_load_changed_SS_WAIT")
        r3 = run(s3, expect_fail=True)
        check(r3.returncode != 0 and "정합하지 않" in (r3.stdout + r3.stderr),
              "검열 reason ↔ 원장 outcome 불일치 거부")
    with tempfile.TemporaryDirectory() as td:
        # (4) retained 인데 signed bias 가 없으면 **조용히 검열로 바꾸지 않고** 명시 실패
        s4 = build_session(td, drop_bias_rows=1)
        r4 = run(s4, expect_fail=True)
        check(r4.returncode != 0 and "signed bias 가 " in (r4.stdout + r4.stderr),
              "retained 인데 bias 없음 → B 사용 불가로 명시 실패",
              (r4.stdout + r4.stderr).strip()[-52:])

    print("\n4c) 검열↔보존 cross-outcome UID 중복 거부 (Codex `20260825_233200` 재현)")
    with tempfile.TemporaryDirectory() as td:
        s6 = build_session(td, n_censor=1)
        led_lines = [json.loads(l) for l in open(s6["ledger"]) if l.strip()]
        finals = [d for d in led_lines if d.get("phase", "final") == "final"]
        cen = next(d for d in finals if d["outcome"] != "retained")
        victim = s6["uids"][60]          # 뒤쪽 retained UID 로 검열 UID 를 덮는다
        dup_path = os.path.join(td, "dup_ledger.jsonl")
        with open(dup_path, "w") as f:
            for d in led_lines:
                if d["draw_index"] == cen["draw_index"]:
                    d = dict(d, trial_uid=victim)
                f.write(json.dumps(d) + "\n")
        # 덮인 검열 stats 행을 지운다 → draw prefix·행동·retained 120 은 모두 유지되고
        # UID 집합 검사도 통과한다. 전역 유일성 검사만 이걸 잡는다.
        st_dup = os.path.join(td, "dup_stats.csv")
        rows = [r for r in csv.DictReader(open(s6["stats"]))
                if int(r["trial_uid"]) != cen["trial_uid"]]
        with open(st_dup, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            [w.writerow(x) for x in rows]
        r6 = run(s6, expect_fail=True, ledger=dup_path, stats=st_dup)
        msg6 = r6.stdout + r6.stderr
        check(r6.returncode != 0 and "전역 중복" in msg6,
              "**검열 UID 를 보존 UID 로 덮고 그 stats 행을 지운 세션 거부**",
              msg6.strip()[-58:])
        # 같은 조작에서 원본 원장은 여전히 통과해야 한다 (거부가 과도하지 않음을 확인)
        r6b = run(s6, "--out", os.path.join(td, "ok.json"))
        check(r6b.returncode == 0, "조작 전 원본 세션은 통과",
              f"rc={r6b.returncode} {(r6b.stdout + r6b.stderr).strip()[-50:]}")

    print("\n5) 검열 draw gap 은 허용")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td, n_censor=3)
        out = os.path.join(td, "b.json")
        r = run(s, "--out", out)
        d = json.load(open(out))
        check(r.returncode == 0, "검열이 섞여도 통과", f"rc={r.returncode}")
        check(d["ledger"]["summary"]["n_censored"] == 3
              and d["join"]["n_retained"] == 120, "검열 3건·retained 120",
              str(d["ledger"]["summary"]["n_censored"]))
        check(d["join"]["draw_index_range"][1] > 119, "draw 는 검열만큼 더 진행됐다",
              str(d["join"]["draw_index_range"]))

    print("\n5b) resume로 분할된 stats 원본을 반복 지정")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td)
        rows = list(csv.DictReader(open(s["stats"])))
        parts = []
        for part_no, part_rows in enumerate((rows[:39], rows[39:]), 1):
            path = os.path.join(td, f"stats_part{part_no}.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
                w.writeheader()
                w.writerows(part_rows)
            parts.append(path)
        out = os.path.join(td, "b_split.json")
        cmd = [PY_BIN, TOOL, "--stats", parts[0], "--stats", parts[1],
               "--ledger", s["ledger"], "--buffer", s["buffer"], "--out", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        d = json.load(open(out)) if r.returncode == 0 else {}
        check(r.returncode == 0 and d.get("stats", {}).get("n_files") == 2
              and d.get("stats", {}).get("n_rows") == 120,
              "분할 stats 2개를 원본 경로·hash와 함께 결속", (r.stdout + r.stderr)[-80:])

        with open(parts[1], "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writerow(rows[0])
        r_dup = subprocess.run(cmd, capture_output=True, text=True)
        check(r_dup.returncode != 0 and "중복" in (r_dup.stdout + r_dup.stderr),
              "분할 경계 UID 중복 거부")

    print("\n6) verdict incomplete 는 거부")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td)
        vp = os.path.join(td, "verdict.json")
        json.dump({"incomplete_for_training": True, "valid_transitions": 100,
                   "action_schedule": {"actions_sha256": "x"}}, open(vp, "w"))
        r = run(s, "--verdict", vp, expect_fail=True)
        check(r.returncode != 0 and "incomplete_for_training" in (r.stdout + r.stderr),
              "학습 부적격 세션 거부")
        json.dump({"incomplete_for_training": False, "valid_transitions": 120,
                   "action_schedule": {"actions_sha256": "abc"}}, open(vp, "w"))
        out = os.path.join(td, "b.json")
        r2 = run(s, "--verdict", vp, "--out", out)
        d = json.load(open(out))
        check(r2.returncode == 0 and d["verdict"]["action_schedule_sha256"] == "abc",
              "정상 verdict 는 통과하고 표 hash 를 기록한다")

    print("\n6b) D10 — S/H response 결측·reason은 B 오류 채널이 아니다")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td)
        rows = list(csv.DictReader(open(s["stats"])))
        rows[80]["d_lat_bias"] = ""
        rows[80]["reason"] = "S_H_SENTINEL_DLAT_LIMIT"
        stats = os.path.join(td, "stats_sh_sentinel.csv")
        with open(stats, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        out = os.path.join(td, "b_sh_safe.json")
        r = run(s, "--out", out, stats=stats)
        msg = r.stdout + r.stderr
        check(r.returncode == 0 and os.path.exists(out),
              "S/H bias 결측이 P-only B를 막지 않는다", msg[-80:])
        check("S_H_SENTINEL" not in msg, "S/H reason이 오류·stdout에 노출되지 않는다")

    print("\n7) rank-deficient → B 사용 불가")
    with tempfile.TemporaryDirectory() as td:
        s = build_session(td, degenerate=True)
        out = os.path.join(td, "b.json")
        r = run(s, "--out", out)
        d = json.load(open(out))
        check(r.returncode == 0 and d["fit"]["available"] is False and d["b_value"] is None,
              "B 사용 불가 — y=0 대체 없음", str(d["b_value"]))

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_fit_b_offset")
    sys.exit(main())
