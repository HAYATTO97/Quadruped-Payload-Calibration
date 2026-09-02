#!/usr/bin/env python3
"""R120 수집 자료 정합성 순수 로직 검증 (사전등록 §7 T10·T11·T12).

Codex 권고 `20260825_150400` (b) + 재검토 `20260825_153327` 개정 4건 반영:
  ① 시행별 durable 직렬화 ② 행동 벡터 fail-closed ③ RNG resume 등가성
  ④ "명령값(commanded, post-clip)" vs "관측 실행값" 용어 분리.

**이 테스트가 통과해도 수집 계약이 강제되는 것은 아니다** — FSM 배선이 없다.

검사 항목:
  1. T10 요청 vs 명령 대조 (허용오차·3축·비유한·차원)
  2. T11 원장: 시행별 직렬화, JSONL durability, retained 의 강한 조건, 닫힌 사유
  3. T12 ActionSchedule: resume 등가성(폐기가 draw 를 소비해도), sha256 검증, 경계
  4. T12 bit-generator 상태 저장/복원
  5. 2026-08-25 반려 회귀 — seed 강제변환·원장 resume·표 길이 계약 아님·
     크래시 꼬리 수리(resume→append→resume 등가성)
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

import json  # noqa: E402

from payload_rl.collection_integrity import (  # noqa: E402
    ACTION_DIM, AXES, CENSOR_REASONS, DEFAULT_APPLY_TOL, OUTCOME_RETAINED,
    ActionSchedule, CensorLedger, check_commanded_action, make_rng, restore_rng,
    rng_state_dict, uniform_action, validate_action, validate_seed,
)

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, *a, **k) -> bool:
    """**검증 예외만** 성공으로 본다.

    `except Exception` 로 두면 호출 시그니처 오타의 `TypeError` 나 오타로 인한
    `AttributeError` 도 "거부됐다" 로 읽혀 회귀를 가린다.
    """
    try:
        fn(*a, **k)
    except (ValueError, IndexError):
        return True
    return False


def main() -> int:
    a = [0.01, -0.02, 0.5]

    print("1) T10 — 요청값 vs 명령값(post-clip)")
    check(check_commanded_action(a, a) == [], "동일하면 불일치 없음")
    check(check_commanded_action(a, [0.01 + DEFAULT_APPLY_TOL / 2, -0.02, 0.5]) == [],
          "허용오차 안이면 통과 (float32 왕복)")
    m = check_commanded_action([0.05, -0.02, 0.5], [0.04, -0.02, 0.5])
    check(len(m) == 1 and m[0].axis == "dx", "clip 된 축을 잡는다", str(m))
    check(abs(m[0].delta + 0.01) < 1e-12, "delta = commanded − requested")
    check(m[0].to_dict()["commanded"] == 0.04, "직렬화 키가 'commanded' 다 (용어 정정)")
    check([x.axis for x in check_commanded_action([0.05, 0.07, 3.0], [0.04, 0.06, 2.0])]
          == list(AXES), "세 축 모두 잡는다")
    check(raises(check_commanded_action, a, [0.01, float("nan"), 0.5]),
          "비유한 명령값은 예외 (fail-closed)")
    check(raises(validate_action, [0.0, 0.0], "x"), "3축 아니면 예외")
    check(raises(validate_action, [0.0, float("inf"), 0.0], "x"), "inf 거부")

    print("\n2) T11 — 시행별 원장·durability·fail-closed")
    L = CensorLedger()
    L.record(0, 1, "C", a, OUTCOME_RETAINED, commanded=a, apply_ok=True)
    L.record(1, 2, "C", a, "low_frames_forward")
    L.record(2, 3, "B", a, "apply_action_failed", commanded=a, apply_ok=False)
    L.record(3, 4, "C", a, "low_frames_forward")
    d = L.to_dict()
    check(d["n_attempted"] == 4 and d["n_retained"] == 1 and d["n_censored"] == 3,
          "항등식 attempted = retained + censored", str(d["n_attempted"]))
    check(d["censored_by_reason"] == {"low_frames_forward": 2, "apply_action_failed": 1},
          "사유별 집계")
    check(d["draw_index_range"] == [0, 3] and d["draw_index_contiguous"] is True,
          "draw_index 범위·연속성 보고")
    check(len(d["attempts"]) == 4, "**시행별** 기록이 남는다 (집계만이 아니다)")
    rec0 = d["attempts"][0]
    # 2026-08-25 18:2x — 2단계 기록(F1) 으로 `phase` 가 추가됐다.
    # 2026-08-25 20:2x — `trial_uid` 추가(원장·stats·buffer 1:1 join 키, Codex 조건 2)
    check({"phase", "draw_index", "trial_idx", "trial_uid", "requested", "commanded",
           "apply_ok", "outcome", "note", "mismatch", "condition"} == set(rec0),
          "시행 기록 필드", ",".join(sorted(rec0)))
    check(rec0["phase"] == "final", "record() 는 final 행을 남긴다")
    check(raises(L.record, 4, 5, "C", a, "made_up_reason"), "닫힌 집합 밖 사유 거부")
    check(raises(L.record, 4, 5, "C", a, "other"), "other 는 note 없으면 거부")
    check(raises(L.record, 4, 5, "C", a, OUTCOME_RETAINED, None, True),
          "retained 인데 commanded 없으면 거부")
    check(raises(L.record, 4, 5, "C", a, OUTCOME_RETAINED, a, False),
          "retained 인데 apply_ok=False 면 거부")
    check(raises(L.record, 4, 5, "C", [0.05, 0, 0], OUTCOME_RETAINED, [0.04, 0, 0], True),
          "retained 인데 clip 되면 거부 (R120 에서 계약 위반)")
    check(raises(L.record, 4, 5, "C", [0.01, float("nan"), 0], "user_discard"),
          "비유한 requested 거부")
    check(raises(L.record, -1, 5, "C", a, "user_discard"), "음수 draw_index 거부")
    check(set(L.by_reason()) == set(CENSOR_REASONS), "by_reason 은 모든 사유 키를 갖는다")
    check(L.retained_actions().shape == (1, ACTION_DIM), "보존 행동 배열 shape")
    check(CensorLedger().to_dict()["retention_frac"] is None, "빈 원장은 None")

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sub", "censor.jsonl")
        J = CensorLedger(jsonl_path=path)
        J.record(0, 1, "C", a, OUTCOME_RETAINED, commanded=a, apply_ok=True)
        J.record(1, 2, "C", a, "marker_lost")
        rows = CensorLedger.read_jsonl(path)
        check(len(rows) == 2, "record 시점마다 JSONL append (프로세스 사망 대비)")
        check(rows[1]["outcome"] == "marker_lost" and rows[1]["draw_index"] == 1,
              "JSONL 내용 일치")
        # 별 프로세스에서 읽어도 유효한 JSON 이어야 한다
        out = subprocess.run([sys.executable, "-c",
                              f"import json;[json.loads(l) for l in open({path!r})];print('ok')"],
                             capture_output=True, text=True)
        check(out.stdout.strip() == "ok", "외부 프로세스에서 파싱 가능", out.stderr[:40])

    print("\n2b) T11 2단계 기록 — pending/final (2026-08-25 F1)")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "two_phase.jsonl")
        P = CensorLedger(jsonl_path=path)
        P.record_pending(0, 1, "C", a)
        check(len(P.pending) == 1 and P.n_attempted == 0,
              "pending 은 final 집계에 들어가지 않는다")
        P.record(0, 1, "C", a, OUTCOME_RETAINED, commanded=a, apply_ok=True)
        check(not P.pending and P.n_attempted == 1, "final 이 오면 pending 이 해제된다")
        P.record_pending(1, 2, "C", a)                 # 적용 후 사망 모사
        R = CensorLedger.resume_from(path)
        check([x.draw_index for x in R.unresolved_pending()] == [1],
              "재기동이 미확정 pending 을 찾아낸다")
        check(R.n_attempted == 1, "final 만 집계된다")
        check(raises(R.record_pending, 1, 2, "C", a), "같은 draw 에 pending 중복 금지")
        check(raises(R.record_pending, 0, 2, "C", a), "pending draw 역순 금지")
        R.record(1, 2, "C", a, "crash_unresolved", note="pending_without_final")
        check(R.n_attempted == 2 and not R.unresolved_pending(),
              "crash_unresolved 로 닫으면 미확정이 사라진다")
        check("crash_unresolved" in CENSOR_REASONS, "닫힌 사유에 crash_unresolved 포함")
        check(R.strict_prefix_check() == "", "0..1 연속")

        M = CensorLedger()
        M.record_pending(0, 7, "", a, trial_uid=70)
        check(raises(M.record, 0, 8, "", a, OUTCOME_RETAINED,
                     a, True, trial_uid=70),
              "final trial_idx 가 pending 과 다르면 거부")
        check(raises(M.record, 0, 7, "C", a, OUTCOME_RETAINED,
                     a, True, trial_uid=70),
              "final condition 이 pending 과 다르면 거부")
        check(raises(M.record, 0, 7, "", [0.011, -0.02, 0.5],
                     OUTCOME_RETAINED, a, True, trial_uid=70),
              "final requested 가 pending 과 다르면 거부")
        check(M.to_dict()["unresolved_pending"] == [0] and M.n_attempted == 0,
              "메타데이터 불일치 뒤 pending 을 보존한다")

    print("\n2c) 원장 무결성 — prefix 유실·표 대조 (2026-08-25 F2)")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "strict.jsonl")
        S = CensorLedger(jsonl_path=path)
        sch = ActionSchedule(20260826, 0.04, 0.06, 2.0, 10)
        for i in range(4):
            # 실제 실행 경로는 표의 float64 행동을 float32 로 바꿔 원장에 기록한다.
            act = sch.draw(i).astype(np.float32)
            S.record(i, i, "C", act, OUTCOME_RETAINED, commanded=act, apply_ok=True)
        check(S.strict_prefix_check() == "", "0..3 은 정상")
        check(S.verify_against_schedule(sch) == "",
              "float32 실행 표현은 표와 일치")

        exact = CensorLedger()
        exact_action = sch.draw(0)
        exact.record(0, 0, "C", exact_action, OUTCOME_RETAINED,
                     commanded=exact_action, apply_ok=True)
        check(exact.verify_against_schedule(sch) == "",
              "float64 표 원본 기록도 호환")

        changed = CensorLedger()
        changed_action = sch.draw(0).astype(np.float32)
        changed_action[0] = np.nextafter(
            changed_action[0], np.float32(np.inf), dtype=np.float32)
        changed.record(0, 0, "C", changed_action, OUTCOME_RETAINED,
                       commanded=changed_action, apply_ok=True)
        check(bool(changed.verify_against_schedule(sch)),
              "float32 1 ULP 행동 변조도 거부")
        rows = [json.loads(x) for x in open(path) if x.strip()]
        with open(path, "w") as f:                     # draw 0 삭제
            for r in rows[1:]:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        S2 = CensorLedger.resume_from(path)
        check("draw 0" in S2.strict_prefix_check(),
              "**prefix 유실을 잡는다**", S2.strict_prefix_check()[:38])
        check(S2.missing_draw_indices() == [],
              "missing_draw_indices 는 이것을 못 잡는다 (그래서 strict 검사가 필요)")
        check(bool(S2.verify_against_schedule(ActionSchedule(20260827, 0.04, 0.06, 2.0, 10))),
              "다른 표와는 불일치를 잡는다")

    print("\n3) T12 — ActionSchedule resume 등가성")
    S = ActionSchedule(20260825, 0.04, 0.06, 2.0, 140)
    check(S.actions.shape == (140, ACTION_DIM), "표 크기")
    halves = np.array([0.04, 0.06, 2.0])
    check(bool(np.all(np.abs(S.actions) <= halves + 1e-12)), "상자 밖 표본 0개")
    frac = float(np.mean(np.abs(S.actions[:, 1]) >= 0.04))
    check(abs(frac - 1 / 3) < 0.12, "y 외측 밴드 비율 ≈ 1/3", f"{frac:.3f}")
    S2 = ActionSchedule(20260825, 0.04, 0.06, 2.0, 140)
    check(np.array_equal(S.actions, S2.actions), "같은 seed → 같은 표")
    check(not np.array_equal(S.actions, ActionSchedule(20260826, 0.04, 0.06, 2.0, 140).actions),
          "다른 seed → 다른 표")
    # 중단 없이 12회 vs 재시작 후 이어받기 — 폐기가 draw 를 소비하는 상황 포함
    uninterrupted = [S.draw(i) for i in range(12)]
    first_half = [S.draw(i) for i in range(5)]
    R = ActionSchedule.from_provenance(S.provenance())      # 재시작: provenance 로 복원
    second_half = [R.draw(i) for i in range(5, 12)]
    check(all(np.array_equal(x, y) for x, y in
              zip(uninterrupted, first_half + second_half)),
          "재시작 후 draw_index 를 이어받으면 수열이 동일하다")
    check(not np.array_equal(uninterrupted[5], make_rng(20260825).uniform(
              -halves, halves, size=(1, ACTION_DIM))[0]),
          "seed 만 다시 쓰면 draw 0 으로 되돌아간다 (그래서 표가 필요하다)")
    prov_bad = dict(S.provenance())
    prov_bad["actions_sha256"] = "0" * 64
    check(raises(ActionSchedule.from_provenance, prov_bad), "sha256 불일치 거부")
    check(raises(ActionSchedule.from_provenance, {"seed": 1}), "필수 키 없으면 거부")
    check(raises(S.draw, 140), "표 길이를 넘는 draw 거부")
    check(raises(S.draw, -1) and raises(S.draw, 1.5), "음수·실수 draw_index 거부")
    check(raises(ActionSchedule, 1, 0.0, 0.06, 2.0, 10), "반폭 0 거부")
    check(raises(ActionSchedule, 1, 0.04, 0.06, 2.0, 0), "n_draws 0 거부")
    prov = S.provenance()
    need = {"generator", "numpy_version", "seed", "behavior", "box_half", "n_draws",
            "actions_sha256"}
    check(need <= set(prov), "provenance 필수 필드", ",".join(sorted(need - set(prov))) or "ok")
    check(prov["behavior"] == "commanded_uniform_random", "behavior 는 '명령된' 균등")
    check(prov["n_draws"] == 140 and prov["n_draws"] > 120,
          "표는 폐기 여유를 두고 120보다 길다", str(prov["n_draws"]))

    print("\n4) T12 — bit-generator 상태 저장/복원")
    g = make_rng(7)
    _ = [uniform_action(g, 0.04, 0.06, 2.0) for _ in range(3)]
    st = rng_state_dict(g)
    check(json.loads(json.dumps(st)) == st, "상태가 JSON 직렬화 가능")
    nxt = uniform_action(g, 0.04, 0.06, 2.0)
    g2 = restore_rng(st)
    check(np.allclose(uniform_action(g2, 0.04, 0.06, 2.0), nxt),
          "복원한 Generator 가 같은 다음 값을 낸다")
    check(raises(make_rng, None) and raises(make_rng, 1.5) and raises(make_rng, True)
          and raises(make_rng, -1) and raises(make_rng, 2 ** 32),
          "seed 강제 (None·float·bool·범위 밖 거부)")

    print("\n5) 2026-08-25 Codex `20260825_160114` 반려 3건 회귀")
    # 결함 1 — seed 강제변환 우회. 이전 판은 ActionSchedule 이 int(seed) 를 먼저 불러
    #          True→1, 1.5→1, '7'→7 이 통과했다.
    for bad in (True, 1.5, "7", None, -1, 2 ** 32):
        check(raises(ActionSchedule, bad, 0.04, 0.06, 2.0, 10),
              f"ActionSchedule seed={bad!r} 거부")
        check(raises(validate_seed, bad), f"validate_seed({bad!r}) 거부")
    check(validate_seed(np.int64(7)) == 7, "numpy 정수는 허용")
    check(ActionSchedule(7, 0.04, 0.06, 2.0, 10).seed == 7, "정상 seed 통과")

    # 결함 2 — 원장 resume. 표만 resume 등가여도 원장이 아니면 집계가 거짓이 된다.
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "led.jsonl")
        L1 = CensorLedger(jsonl_path=path)
        L1.record(0, 1, "C", a, OUTCOME_RETAINED, commanded=a, apply_ok=True)
        L1.record(1, 2, "C", a, "marker_lost")
        R = CensorLedger.resume_from(path)
        check(R.n_attempted == 2 and R.resumed_rows == 2,
              "재시작 시 기존 행을 되살린다", f"{R.n_attempted}")
        d = R.to_dict()
        check(d["draw_index_range"] == [0, 1] and d["n_retained"] == 1,
              "resume 후 집계가 맞다", str(d["draw_index_range"]))
        check(R.attempts[0].commanded is not None and R.attempts[0].apply_ok is True,
              "commanded·apply_ok 도 복원된다")
        check(raises(R.record, 1, 3, "C", a, "user_discard"), "중복 draw_index 거부")
        check(raises(R.record, 0, 3, "C", a, "user_discard"), "역순 draw_index 거부")
        R.record(5, 3, "C", a, "user_discard")
        check(R.to_dict()["missing_draw_indices"] == [2, 3, 4],
              "gap 은 보고한다 (자동 보정하지 않는다)")
        check(R.to_dict()["draw_index_contiguous"] is False, "연속성 거짓 보고")
        # 마지막 줄 잘림 (프로세스 사망) → 앞부분 복구 + 잘림 표시
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"draw_index": 6, "trial_idx"')
        R2 = CensorLedger.resume_from(path)
        check(R2.n_attempted == 3 and R2.to_dict()["truncated_tail_recovered"] is True,
              "마지막 줄 잘림은 복구하고 표시한다", f"{R2.n_attempted}")
        # 중간 줄 손상은 조용히 넘기지 않는다
        bad_path = os.path.join(td, "bad.jsonl")
        with open(bad_path, "w", encoding="utf-8") as f:
            f.write('{"broken"\n{"also": 1}\n')
        check(raises(CensorLedger.resume_from, bad_path), "중간 줄 손상은 예외")
        check(raises(CensorLedger, None, True), "jsonl_path 없이 resume 은 거부")

    # 결함 4(2026-08-25 16:34) — resume → append → resume 등가성.
    # 이전 판은 잘린 줄을 남겨둔 채 append 해서 그 줄에 다음 JSON 이 붙었고, 이후 resume 이
    # 합쳐진 줄을 버려 **기록된 시행이 영구히 사라졌다**.
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "crash.jsonl")
        L = CensorLedger(jsonl_path=path)
        L.record(0, 1, "C", a, OUTCOME_RETAINED, commanded=a, apply_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"draw_index": 1, "trial')          # 프로세스 사망 모사
        R = CensorLedger.resume_from(path)
        check(R.n_attempted == 1 and R.truncated_tail, "잘린 꼬리를 인식한다")
        check(len(R.repaired_fragments) == 1 and os.path.exists(R.repaired_fragments[0]),
              "깨진 조각을 별 파일로 **보존**한다 (조용히 버리지 않는다)")
        check(open(R.repaired_fragments[0], encoding="utf-8").read().startswith('{"draw_index": 1'),
              "조각 내용이 그대로 남는다")
        R.record(2, 3, "C", a, "user_discard")            # 이어서 기록
        R2 = CensorLedger.resume_from(path)
        check(R2.n_attempted == 2, "resume→append→resume 후 행 수가 맞다", f"{R2.n_attempted}")
        check(2 in [x.draw_index for x in R2.attempts],
              "append 한 시행이 **살아남는다** (이전 판은 영구 유실됐다)")
        check(len(open(path, encoding="utf-8").readlines()) == 2, "파일에 완결된 2줄만 남는다")
        # 개행 없이 끝난 온전한 줄은 잘라내지 않고 개행만 보충한다
        path2 = os.path.join(td, "nonl.jsonl")
        L2 = CensorLedger(jsonl_path=path2)
        L2.record(0, 1, "C", a, "user_discard")
        with open(path2, "rb+") as f:                     # 마지막 개행 제거
            data = f.read().rstrip(b"\n")
            f.seek(0); f.truncate(); f.write(data)
        R3 = CensorLedger.resume_from(path2)
        check(R3.n_attempted == 1 and not R3.repaired_fragments,
              "개행만 없는 온전한 줄은 보존한다 (잘라내지 않는다)")
        R3.record(1, 2, "C", a, "user_discard")
        check(CensorLedger.resume_from(path2).n_attempted == 2, "그 뒤 append 도 정상")

    # 결함 3 — n_draws 는 사전등록 계약이 아니다 (최대 시도 횟수 결정과 얽힌다)
    prov = ActionSchedule(1, 0.04, 0.06, 2.0, 140).provenance()
    check(prov.get("n_draws_is_preregistered_contract") is False,
          "표 길이는 계약이 아니라고 provenance 에 표시한다")
    check(raises(ActionSchedule, 1, 0.04, 0.06, 2.0, True), "n_draws=bool 거부")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_collection_integrity")
    sys.exit(main())
