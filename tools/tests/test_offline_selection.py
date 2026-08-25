#!/usr/bin/env python3
"""R120 오프라인 선택 순수 로직 검증 (사전등록 §2~§4 / 게이트 T1·T2·T5·T6).

정본 `results/payload_rl/docs/phase1_r120_prereg_20260825.md` (2026-08-25 확정).
**자료를 보기 전에** 절차를 고정하는 것이 목적이므로, 이 테스트는 합성 자료만 쓴다.

검사 항목:
  1. T1 시간순 3분할 (P/S/H 연속·배타·전수)
  2. T2 A-prime DM — signed dm, 알려진 β 해석적 처리, rank/df 게이트, 계수 회복
  3. T2 S 국소 support 3축
  4. T2 후보 순위 — 동률 tiebreak, 부적격 제외
  5. T2 H 게이트 — 동결 예측기 전이(재적합 없음)
  6. T5 coverage 밴드
  7. T6 B 열거 최소점 — 꼭짓점 공식이 답이 아닌 경우를 명시적으로 고정
  8. T6 B 응답모형 rank 게이트 / fallback duplicate 판정
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.offline_selection import (  # noqa: E402
    ACTION_COST_BETA, AXES, B_BOX, Candidate, action_cost, b_minimizer,
    coverage_bands, dm_design, duplicate_with_b, fit_b_response, fit_dm, global_support,
    h_gate, non_cliff_mask, rank_candidates, s_local_support, s_local_support_matrix,
    time_ordered_split,
)


def const_policy(action, n_states: int = 5) -> np.ndarray:
    """상수 정책의 상태별 행동 행렬. API 가 (n_states, 3) 을 요구한다."""
    return np.tile(np.asarray(action, dtype=float), (n_states, 1))

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except Exception:
        return True
    return False


def synth(n: int, seed: int, halves=(0.04, 0.06, 2.0),
          theta=(-0.30, 0.90, -12.0, 0.20, 0.02), sd: float = 0.05):
    """알려진 A-prime 진짜 모형에서 (actions, rewards) 를 만든다."""
    rng = np.random.default_rng(seed)
    lo = -np.array(halves)
    hi = np.array(halves)
    A = rng.uniform(lo, hi, size=(n, 3))
    X = dm_design(A)
    r = X @ np.array(theta) - action_cost(A) + rng.normal(0, sd, size=n)
    return A, r


def main() -> int:
    print("1) T1 — 시간순 3분할")
    sp = time_ordered_split(120)
    check([len(sp.P), len(sp.S), len(sp.H)] == [72, 24, 24], "n=120 → 72/24/24",
          str([len(sp.P), len(sp.S), len(sp.H)]))
    check(sp.to_dict() == {"P": [0, 71], "S": [72, 95], "H": [96, 119]}, "인덱스 범위")
    check(np.array_equal(sp.P, np.arange(72)) and np.array_equal(sp.S, np.arange(72, 96)),
          "연속 블록 (무작위 아님)")
    check(len(set(sp.P) | set(sp.S) | set(sp.H)) == 120, "전수·배타")
    check(sp.P[-1] < sp.S[0] < sp.H[0], "시간순")
    check(raises(time_ordered_split, 3) or len(time_ordered_split(10).S) >= 1,
          "너무 작은 n 은 거부하거나 최소 1행 유지")
    check(raises(time_ordered_split, 0) and raises(time_ordered_split, -5),
          "n<=0 거부")
    check(raises(time_ordered_split, 120, (0.5, 0.2, 0.2)), "fracs 합 != 1 거부")
    m = non_cliff_mask([0.1, 0.6, -0.55, 0.49])
    check(list(m) == [True, False, False, True], "cliff 는 |d_lateral| >= 0.5")

    print("\n2) T2 — A-prime DM")
    D = dm_design(np.array([[0.01, -0.02, -1.5]]))
    check(D.shape == (1, 5), "설계행렬 5열 [1, dy, dy², dx, dm]")
    check(D[0, 4] == -1.5, "**부호 있는** dm (|dm| 이 아니다 — 비용과 교락 방지)", str(D[0, 4]))
    check(abs(action_cost(np.array([[0.01, -0.02, -1.5]]))[0]
              - ACTION_COST_BETA * 1.53) < 1e-12, "알려진 action cost = β·Σ|a|")
    theta = (-0.30, 0.90, -12.0, 0.20, 0.02)
    A, r = synth(24, 7, theta=theta)
    f = fit_dm(A, r)
    check(not f.underdetermined, "S=24 · 계수 5개 → df 19 로 적합", f"df={f.df_resid}")
    check(f.df_resid == 24 - 5 and f.rank == 5, "rank/df 회계")
    # ⚠ S=24 에서는 **개별 계수가 식별되지 않는다** — dy∈[−0.06,0.06] 이라 dy² 의 분산이
    #   0~0.0036 뿐이고, 실측에서 dx 계수의 부호가 뒤집혔다(진값 +0.20 → 추정 −0.227).
    #   그래서 사전등록이 "절대 점수를 해석하지 않고 **순위만** 쓴다" 로 되어 있다.
    #   계수 회복은 대표본에서만 확인한다.
    Abig, rbig = synth(1000, 7, theta=theta)
    fbig = fit_dm(Abig, rbig)
    check(np.allclose(fbig.coef, theta, atol=0.35), "대표본에서 계수 회복",
          str(fbig.coef.round(2)))
    check(not np.allclose(f.coef, theta, atol=0.1),
          "S=24 에서는 개별 계수가 식별되지 않는다 (그래서 순위만 쓴다)",
          f"dx 계수 {f.coef[3]:+.3f} vs 진값 {theta[3]:+.3f}")
    # ── 식별력 probe (2026-08-25 실측, seed 고정 → 결정적) ────────────────────
    # 08-24 사양은 "S(20) 적합과 전체(100) 적합의 순위가 9/9 일치" 를 근거로 삼았지만 그건
    # 후보가 dy∈[−0.041,−0.031] 로 몰린 **유리한 경우**였다. 여기서 그 조건을 분리해 재는다.
    probe = np.array([[0.0, dyv, 0.0] for dyv in (-0.05, -0.02, 0.0, 0.02, 0.05)])
    truth_pred = dm_design(probe) @ np.array(theta) - action_cost(probe)
    def argmax_agreement(n_rows: int, reps: int = 200, sd: float = 0.05) -> float:
        hit = 0
        for k in range(reps):
            Ak, rk = synth(n_rows, 3000 + k, theta=theta, sd=sd)
            fk = fit_dm(Ak, rk)
            if fk.underdetermined:
                continue
            hit += int(np.argmax(fk.predict(probe)) == np.argmax(truth_pred))
        return hit / reps
    agree_24 = argmax_agreement(24)
    agree_1k = argmax_agreement(1000)
    check(agree_24 < 0.70,
          "S=24 에서는 넓게 퍼진 후보의 argmax 도 진값과 자주 어긋난다 (식별력 한계)",
          f"{agree_24:.3f}")
    check(agree_1k > 0.90, "대표본에서는 argmax 가 일치한다", f"{agree_1k:.3f}")
    check(agree_1k > agree_24, "표본이 늘면 식별력이 오른다")
    pred = f.predict(A)
    check(np.corrcoef(pred, r)[0, 1] > 0.95, "예측보상이 실제 보상과 강한 상관",
          f"{np.corrcoef(pred, r)[0, 1]:.3f}")
    # 비용을 정확히 되돌리는지 — 설계응답 예측에서 비용을 뺀 값과 같아야 한다
    check(np.allclose(pred, dm_design(A) @ f.coef - action_cost(A)),
          "예측 = 응답적합 − 고정비용 (해석적 복원)")
    A16, r16 = synth(16, 3)
    check(fit_dm(A16, r16).underdetermined and "df_resid" in fit_dm(A16, r16).reason,
          "df_resid < 12 → underdetermined", fit_dm(A16, r16).reason)
    Adeg = np.column_stack([np.zeros(20), np.linspace(-0.06, 0.06, 20), np.zeros(20)])
    fd = fit_dm(Adeg, np.zeros(20))
    check(fd.underdetermined and "rank" in fd.reason, "rank deficient 탐지", fd.reason)
    check(raises(fd.predict, Adeg), "underdetermined 로는 예측 불가")
    check(raises(fit_dm, A, r[:-1]), "행 수 불일치 거부")
    check(raises(fit_dm, A, np.r_[r[:-1], np.nan]), "비유한 보상 거부")

    print("\n3) T2 — S 국소 support (3축)")
    S = np.column_stack([np.linspace(-0.04, 0.04, 40), np.linspace(-0.06, 0.06, 40),
                         np.linspace(-2.0, 2.0, 40)])
    ok = s_local_support([0.0, 0.0, 0.0], S)
    check(ok["eligible"] and ok["support_inside_frac"] == 1.0, "중앙 후보는 자격 있음")
    check(set(ok["per_axis"]) == set(AXES), "축별 보고")
    out = s_local_support([0.05, 0.0, 0.0], S)      # dx 가 S 범위 밖
    check(not out["inside_all"] and not out["eligible"], "dx 범위 밖 → 부적격")
    check(out["per_axis"]["dx"]["inside"] is False and out["per_axis"]["dy"]["inside"],
          "실패 축만 표시된다")
    sparse = np.array([[0.0, 0.0, 0.0], [0.03, 0.05, 1.5]])
    thin = s_local_support([0.03, 0.05, 1.5], sparse)
    check(not thin["dense_all"] and not thin["eligible"],
          "국소 창에 표본 부족 → 부적격 (외삽 차단)")
    check(raises(s_local_support, [0.0, 0.0], S), "3축 아니면 예외")
    check(raises(s_local_support, [0.0, 0.0, 0.0], np.zeros((0, 3))), "빈 S 거부")

    print("\n4) T2 — 후보 순위")
    cands = [Candidate("seed11", const_policy((0.0, 0.03, 0.0))),
             Candidate("seed12", const_policy((0.0, 0.0375, 0.0))),
             Candidate("seed13", const_policy((0.0, -0.10, 0.0)))]   # dy 가 S 범위 밖
    A2, r2 = synth(60, 11, theta=(0.0, 0.0, -30.0, 0.0, 0.0))   # 최적 dy = 0
    f2 = fit_dm(A2, r2)
    res = rank_candidates(f2, cands, S)
    check(res["winner"] in ("seed11", "seed12"), "자격 있는 후보 중 승자", str(res["winner"]))
    check(len(res["ineligible"]) == 1 and res["ineligible"][0]["cid"] == "seed13",
          "부적격은 보고하되 승격 후보에서 제외")
    check(all(c["support"]["eligible"] for c in res["ranked"]), "ranked 는 모두 자격 있음")
    scores = [c["score"] for c in res["ranked"]]
    check(scores == sorted(scores, reverse=True), "점수 내림차순")
    # 상태별 행동 행렬 — 행동 하나만 주면 상수 정책을 암묵 가정한다
    check(res["ranked"][0]["n_states"] == 5, "상태별 행동 행렬로 채점한다")
    varying = np.array([[0.0, 0.02, 0.0], [0.0, 0.03, 0.0], [0.0, -0.10, 0.0]])
    rv = rank_candidates(f2, [Candidate("v", varying)], S)
    check(len(rv["ineligible"]) == 1,
          "상태 하나라도 support 밖이면 후보 전체가 부적격 (fail-closed)")
    mm = s_local_support_matrix(varying, S)
    check(not mm["eligible"] and abs(mm["eligible_frac"] - 2 / 3) < 1e-9,
          "행별 자격 비율 보고", f"{mm['eligible_frac']:.3f}")
    check(mm["worst_action"]["per_axis"]["dy"]["inside"] is False, "최악 행동을 지목한다")
    check(raises(Candidate, "bad", np.zeros((2, 2))), "(n,3) 아니면 거부")
    check(Candidate("one", (0.0, 0.0, 0.0)).actions.shape == (1, 3), "1D 입력은 1행으로")
    # 물리 승격 support (전역 P∪S) 는 선택 자격과 별개다
    gs = global_support(const_policy((0.0, 0.03, 0.0)), S)
    check(gs["promotable"] and set(gs["per_axis"]) == set(AXES), "전역 support 보고")
    check(not global_support(const_policy((0.0, 0.10, 0.0)), S)["promotable"],
          "범위 밖은 물리 승격 reject")
    res_g = rank_candidates(f2, cands, S, ps_actions=S)
    check(res_g["ranked"][0]["global_ok"] is True, "순위 결과에 물리 승격 여부 동반")
    # 동률: 같은 행동을 다른 cid 로 → tiebreak 은 cid 최소
    tie = rank_candidates(f2, [Candidate("seed13x", const_policy((0.0, 0.02, 0.0))),
                               Candidate("seed11x", const_policy((0.0, 0.02, 0.0)))], S)
    check(tie["winner"] == "seed11x" and len(tie["tie_group"]) == 2,
          "동률이면 cid 최소 (자료 의존 tiebreak 금지)", str(tie["tie_group"]))
    und = rank_candidates(fit_dm(A16, r16), cands, S)
    check(und["underdetermined"] and und["winner"] is None,
          "underdetermined DM → 승자 없음")

    print("\n5) T2 — H 게이트 (동결 예측기 전이)")
    AH, rH = synth(24, 21, theta=theta)
    AS, rS = synth(24, 22, theta=theta)
    fS = fit_dm(AS, rS)
    g = h_gate(fS, rS, AH, rH, winner_h_actions=const_policy((0.0, 0.0, 0.0)),
               s_actions=S)
    check(g["pass"], "옳은 모형은 H 에서 상수예측을 이긴다",
          f"{g['mse_h_dm']:.4f} < {g['mse_h_const']:.4f}")
    check(g["mse_h_dm"] < g["mse_h_const"], "MSE 비교가 판정 근거")
    check("loss_diff_ci95_paired_bootstrap" in g and len(g["loss_diff_ci95_paired_bootstrap"]) == 2,
          "paired bootstrap 구간 보고 (사후 p-값 없음)")
    g2 = h_gate(fS, rS, AH, rH, winner_h_actions=const_policy((0.05, 0.0, 0.0)),
                s_actions=S)
    check(not g2["pass"] and g2["winner_support_ok"] is False,
          "승자가 H 상태에서 support 실패면 통과 못 한다")
    bad = fit_dm(AS, np.zeros(24))                      # 상수 자료로 적합한 무력한 DM
    gb = h_gate(bad, rS, AH, rH, const_policy((0.0, 0.0, 0.0)), S)
    check(not gb["pass"], "엉뚱한 동결 DM 은 통과 못 한다",
          f"{gb['mse_h_dm']:.2f} vs {gb['mse_h_const']:.2f}")
    g_same = h_gate(fS, rS, AH, rH, const_policy((0.0, 0.0, 0.0)), S)
    check(g_same["loss_diff_ci95_paired_bootstrap"] == g["loss_diff_ci95_paired_bootstrap"],
          "bootstrap 은 고정 seed 로 결정적")
    check(h_gate(fit_dm(A16, r16), rS, AH, rH, const_policy((0.0, 0.0, 0.0)), S)["pass"]
          is False, "S-DM underdetermined 면 즉시 실패")
    check(raises(h_gate, fS, rS, AH, rH, None, S),
          "support 증거가 없으면 통과시키지 않고 예외 (fail-closed)")
    check(raises(h_gate, fS, rS, AH, rH, const_policy((0.0, 0.0, 0.0)), None),
          "S 행동 없으면 예외")
    check(g["n_winner_h_actions"] == 5, "H 상태별 승자 행동 수 보고")

    print("\n6) T5 — coverage 밴드")
    dy = np.random.default_rng(5).uniform(-0.06, 0.06, 120)
    cv = coverage_bands(dy)
    check(cv["verdict"] == "both" and cv["pos_ok"] and cv["neg_ok"],
          "균등 120 이면 양측 통과", f"{cv['n_pos_band']}/{cv['n_neg_band']}")
    cv2 = coverage_bands(np.r_[np.full(100, 0.05), np.full(20, 0.0)])
    check(cv2["verdict"] == "pos_only" and not cv2["neg_ok"], "음수쪽 미달 탐지")
    check(coverage_bands(np.zeros(120))["verdict"] == "neither", "양쪽 미달 탐지")

    print("\n7) T6 — B 열거 최소점 (꼭짓점 공식은 답이 아니다)")
    # q(y) = 10y² + 0.4y − 0.002 → 박스 안에 실근이 있다. 꼭짓점은 −0.02.
    a, b, c = 10.0, 0.4, -0.002
    r6 = b_minimizer(a, b, c)
    vtx = -b / (2 * a)
    check(r6["kind"] == "root" and r6["abs_q"] < 1e-9,
          "박스 안 실근이 있으면 |q|=0 인 근을 택한다", f"y={r6['y']:.5f}")
    check(abs(r6["y"] - vtx) > 1e-6, "꼭짓점 −b/2a 를 택하지 않는다", f"vtx={vtx:.5f}")
    # 실근 없음 → 꼭짓점 또는 끝점
    r7 = b_minimizer(10.0, 0.0, 0.01)
    check(r7["kind"] == "vertex" and "no_real_root" in r7["flags"],
          "실근 없으면 꼭짓점 (flag 기록)", str(r7["flags"]))
    # 오목(a<0): 최소 |q| 는 근 또는 끝점, flag 필요
    r8 = b_minimizer(-10.0, 0.0, 0.005)
    check("concave_or_flat_a<=0" in r8["flags"], "a<=0 flag", str(r8["flags"]))
    r9 = b_minimizer(0.0, 2.0, -0.04)                 # 선형 퇴화 → 근 0.02
    check(r9["kind"] == "root" and abs(r9["y"] - 0.02) < 1e-12
          and "degenerate_linear" in r9["flags"], "선형 퇴화는 근을 후보에 넣는다")
    r10 = b_minimizer(0.0, 0.0, 0.01)
    check(r10["y"] == 0.0 and "degenerate_constant" in r10["flags"], "상수 퇴화 → y=0 + flag")
    # 동률: q 가 대칭이면 |y| 작은 쪽
    r11 = b_minimizer(1.0, 0.0, -0.0036)               # 근 ±0.06 (양 끝점)
    check(abs(abs(r11["y"]) - 0.06) < 1e-9 and r11["y"] < 0,
          "동률이면 |y| 같고 부호 있는 y 작은 쪽", f"{r11['y']}")
    check(all(B_BOX[0] <= cd["y"] <= B_BOX[1] for cd in r6["candidates"]),
          "후보는 모두 박스 안")
    check(raises(b_minimizer, float("nan"), 0.0, 0.0), "비유한 계수 거부")
    # Codex `20260825_160114` 반례: 끝점 목적값 차이 9.6e−5 < 1e−4 → **동률**이므로
    # tiebreak 이 −0.06 을 골라야 한다. 이전 판은 정확한 최소(+0.06)를 골라 규칙과 어긋났다.
    r12 = b_minimizer(0.0, 0.0008, -0.000048)
    check(abs(r12["y"] + 0.06) < 1e-12,
          "동률 범위 안이면 |y| 같고 부호 작은 −0.06 (사전등록 규칙)", f"{r12['y']}")
    check(r12["tie_size"] >= 2 and any("objective_tie" in f for f in r12["flags"]),
          "동률 집합 크기·flag 보고", f"tie={r12['tie_size']}")
    # 퇴화 문턱은 1e−6 이다 (이전 판 1e−12)
    r13 = b_minimizer(1e-9, 2.0, -0.04)
    check("degenerate_linear" in r13["flags"], "|a| < 1e−6 → 선형 퇴화", str(r13["flags"]))
    r14 = b_minimizer(1e-4, 2.0, -0.04)
    check("degenerate_linear" not in r14["flags"], "|a| = 1e−4 는 2차로 다룬다")
    r15 = b_minimizer(1e-9, 1e-9, 0.01)
    check("degenerate_constant" in r15["flags"] and r15["y"] == 0.0,
          "|a|,|b| < 1e−6 → 상수 퇴화")

    print("\n8) T6 — B 응답모형·duplicate 판정")
    rng = np.random.default_rng(2)
    n = 72
    yv = rng.uniform(-0.06, 0.06, n)
    xv = rng.uniform(-0.04, 0.04, n)
    mv = 8.0 + rng.uniform(-2, 2, n)
    tv = np.linspace(-1, 1, n)
    truth = 0.002 + 0.05 * yv + 3.0 * yv ** 2 + 0.01 * xv + 0.001 * (mv - 8) + 0.0005 * tv
    bf = fit_b_response(yv, xv, mv, tv, truth + rng.normal(0, 1e-4, n))
    check(bf.available and bf.rank == 6, "P 행 적합 성공 (rank 6)")
    A_, B_, C_ = bf.quadratic_at_ref()
    check(abs(A_ - 3.0) < 0.5 and abs(B_ - 0.05) < 0.05, "기준점 2차식 계수 회복",
          f"a={A_:.2f} b={B_:.3f}")
    ymin = b_minimizer(A_, B_, C_)
    check(B_BOX[0] <= ymin["y"] <= B_BOX[1], "B 값은 박스 안", f"{ymin['y']:.5f}")
    deg = fit_b_response(np.zeros(20), np.zeros(20), np.full(20, 8.0),
                         np.zeros(20), np.zeros(20))
    check(not deg.available and "rank" in deg.reason,
          "rank deficient → **B 사용 불가** (y=0 을 조용히 만들지 않는다)", deg.reason)
    check(raises(deg.quadratic_at_ref), "사용 불가 적합에서 계수 요청은 예외")
    check(duplicate_with_b(-0.021, -0.0235)["arms"] == "A/B",
          "5 mm 안이면 duplicate → 2팔")
    check(duplicate_with_b(-0.021, -0.040)["arms"] == "A/B/C", "멀면 3팔 유지")
    check(duplicate_with_b(-0.021, None)["arms"] == "A/C", "B 불가면 비교 대상 없음")
    check("센서 재현성" not in duplicate_with_b(-0.021, -0.0235)["note"],
          "5 mm 를 센서 재현성으로 서술하지 않는다")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_offline_selection")
    sys.exit(main())
