"""R120 오프라인 선택 — 순수 로직 (사전등록 §2~§4, 구현 게이트 T1·T2·T5·T6).

정본: `results/payload_rl/docs/phase1_r120_prereg_20260825.md`
(2026-08-25 확정, Codex `20260825_142211` 권고 전량 수용).

이 모듈은 **자료를 보기 전에** 고정돼야 하는 절차를 코드로 옮긴 것이다 — 결과를 본 뒤 분석
선택이 완성되는 것을 막는 것이 목적이다(Codex `20260825_150400` 순서 ③).

**상태: 순수 부분 구현 (pure partial).** T1~T6 를 "완료" 로 표시하지 않는다 —
CLI·train.py 배선·H 1회 개봉 가드·전역 P∪S 물리 support 보고는 아직 없다
(Codex `20260825_160114`).

담는 것
  T1  `time_ordered_split()`      시간순 연속 P/S/H (무작위 k-fold 금지 — 세션 내 표류)
  T2  `fit_dm()` / `rank_candidates()` / `h_gate()`   3축 A-prime DM·순위·H 동결 전이 검정
  T5  `coverage_bands()`          외측 밴드 기술적 coverage
  T6  `b_minimizer()` / `fit_b_response()`   열거 기반 |signed_bias| 최소점

담지 않는 것 — 파일 I/O·CLI·정책 로딩은 `tools/select_by_reward_model.py` 가 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ── 사전등록 상수. 자료를 보기 전에 고정됐다. 런타임에 바꾸지 않는다. ──────────────
SPLIT_FRACS = (0.60, 0.20, 0.20)      # P / S / H
CLIFF_D_LATERAL = 0.5                 # 이 이상은 별개의 안전 사건 → DM 적합에서 제외
ACTION_COST_BETA = 0.5                # config 고정 상수. 추정하지 않고 해석적으로 처리한다
MIN_DF_RESID = 12                     # 미달 = DM underdetermined → SAC 승격 없음
TIE_MARGIN = 0.02                     # 예측보상 차이가 이보다 작으면 동률
S_LOCAL_WINDOWS = {"dx": 0.010, "dy": 0.015, "dmass": 0.50}   # 축별 국소 창 (±)
S_LOCAL_MIN_COUNT = 3
COVERAGE_INNER = 0.04                 # |y| >= 0.04 를 외측 밴드로 본다
COVERAGE_MIN_COUNT = 12               # 밴드별 최소 valid 행 (기술적 coverage 지표)
B_BOX = (-0.06, 0.06)                 # B 최소점 정의역 (y 반폭)
B_MASS_REF = 8.0                      # 응답모형 평가 기준 질량
AXES = ("dx", "dy", "dmass")


# ──────────────────────────────────────────────────────────────────────────────
# T1 — 시간순 연속 3분할
# ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Split:
    P: np.ndarray
    S: np.ndarray
    H: np.ndarray

    def to_dict(self) -> dict:
        return {k: [int(v[0]), int(v[-1])] if len(v) else None
                for k, v in (("P", self.P), ("S", self.S), ("H", self.H))}


def time_ordered_split(n: int, fracs: Sequence[float] = SPLIT_FRACS) -> Split:
    """행 순서(=시간순)를 유지한 연속 블록 분할. 무작위 분할을 쓰지 않는다.

    세션 안에서 응답이 표류하므로(`bias ~ y + time` t=+3.06, 83분에 1.8 cm) 무작위 fold 는
    시간 이웃을 섞어 "이후 시점에도 통하는가" 를 물을 수 없게 만든다.
    """
    if not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError(f"n 은 양의 정수여야 한다: {n!r}")
    n = int(n)
    if abs(sum(fracs) - 1.0) > 1e-9 or any(f <= 0 for f in fracs):
        raise ValueError(f"fracs 는 양수이고 합이 1이어야 한다: {fracs}")
    n_p = int(round(n * fracs[0]))
    n_s = int(round(n * fracs[1]))
    if n_p <= 0 or n_s <= 0 or n - n_p - n_s <= 0:
        raise ValueError(f"n={n} 은 3분할에 너무 작다")
    idx = np.arange(n)
    sp = Split(idx[:n_p], idx[n_p:n_p + n_s], idx[n_p + n_s:])
    # 불변식: 서로 배타적이고 전체를 덮고 시간순이다
    assert len(set(sp.P) & set(sp.S)) == 0 and len(set(sp.S) & set(sp.H)) == 0
    assert len(sp.P) + len(sp.S) + len(sp.H) == n
    assert sp.P[-1] < sp.S[0] < sp.H[0]
    return sp


R120_N = 120                          # 사전등록이 인덱스 0–71/72–95/96–119 로 고정한 행 수


def assert_r120_buffer(data: dict, n_expected: int = R120_N) -> str:
    """R120 계약을 fail-closed 로 검사한다 (Codex `20260825_193212` F2).

    `time_ordered_split(n)` 은 임의 n 을 60/20/20 으로 나눈다 — n=100 이 조용히 통과하면
    사전등록의 고정 인덱스(0–71/72–95/96–119)와 실제 분할이 어긋난다.
    문제가 있으면 사유 문자열, 정상이면 빈 문자열.
    """
    need = ("states", "actions", "rewards", "d_laterals")
    missing = [k for k in need if k not in data]
    if missing:
        return f"필수 배열이 없다: {missing}"
    n = len(np.asarray(data["rewards"]).reshape(-1))
    if n != int(n_expected):
        return f"행 수가 {n} 이다 — R120 은 정확히 {n_expected} 행이어야 한다"
    for k in need:
        arr = np.asarray(data[k])
        if arr.shape[0] != n:
            return f"'{k}' 행 수 불일치: {arr.shape[0]} != {n}"
        if not np.all(np.isfinite(np.asarray(arr, dtype=float))):
            return f"'{k}' 에 비유한 값이 있다"
    a = np.asarray(data["actions"], dtype=float)
    if a.ndim != 2 or a.shape[1] != 3:
        return f"actions 는 (n, 3) 이어야 한다: {a.shape}"
    return ""


def non_cliff_mask(d_lateral: Sequence[float],
                   limit: float = CLIFF_D_LATERAL) -> np.ndarray:
    """cliff 는 보상 크기가 아니라 **별개의 안전 사건**이다 → DM 적합에서만 제외한다.

    저장된 보상을 변형하지 않는다(clipping 금지 유지). 식별 기준은 `d_lateral` 이다 —
    `dones` 는 γ=0 밴딧이라 전부 True 여서 쓸 수 없다.
    """
    d = np.abs(np.asarray(d_lateral, dtype=float).reshape(-1))
    return d < float(limit)


# ──────────────────────────────────────────────────────────────────────────────
# T2 — 3축 A-prime DM
# ──────────────────────────────────────────────────────────────────────────────
def dm_design(actions: np.ndarray) -> np.ndarray:
    """설계행렬 `[1, dy, dy², dx, dm]`. `dm` 은 **부호 있는** 값이다.

    `|dm|` 을 쓰면 알려진 action cost `β·|dm|` 와 교락된다(Codex `20260825_142211`).
    """
    a = np.asarray(actions, dtype=float).reshape(-1, 3)
    dx, dy, dm = a[:, 0], a[:, 1], a[:, 2]
    return np.column_stack([np.ones_like(dy), dy, dy ** 2, dx, dm])


def action_cost(actions: np.ndarray, beta: float = ACTION_COST_BETA) -> np.ndarray:
    """알려진 action cost `β·(|dx|+|dy|+|dm|)`. 추정하지 않는다."""
    a = np.asarray(actions, dtype=float).reshape(-1, 3)
    return float(beta) * np.abs(a).sum(axis=1)


@dataclass
class DMFit:
    coef: np.ndarray
    n: int
    rank: int
    df_resid: int
    beta: float
    underdetermined: bool
    reason: str = ""
    resid_sd: float = float("nan")

    def predict(self, actions: np.ndarray) -> np.ndarray:
        """예측 **보상**. 적합된 응답에서 고정 음수 비용을 정확히 다시 더한다."""
        if self.underdetermined:
            raise RuntimeError(f"underdetermined DM 으로 예측할 수 없다: {self.reason}")
        X = dm_design(actions)
        return X @ self.coef - action_cost(actions, self.beta)

    def to_dict(self) -> dict:
        return {"coef": [float(c) for c in self.coef], "n": self.n, "rank": self.rank,
                "df_resid": self.df_resid, "beta": self.beta,
                "underdetermined": self.underdetermined, "reason": self.reason,
                "resid_sd": self.resid_sd,
                "coef_names": ["const", "dy", "dy2", "dx", "dm"]}


def fit_dm(actions: np.ndarray, rewards: Sequence[float],
           beta: float = ACTION_COST_BETA,
           min_df: int = MIN_DF_RESID) -> DMFit:
    """S 블록 비-cliff 행에 A-prime DM 을 적합한다.

    응답은 `r + β·(|dx|+|dy|+|dm|)` — 알려진 비용을 **해석적으로 제거**한 뒤 적합하고,
    예측 시 정확히 되돌린다. full rank 이고 `df_resid >= min_df` 가 아니면
    **underdetermined** 로 표시해 어떤 SAC 후보도 승격하지 않게 한다.
    """
    a = np.asarray(actions, dtype=float).reshape(-1, 3)
    r = np.asarray(rewards, dtype=float).reshape(-1)
    if a.shape[0] != r.shape[0]:
        raise ValueError(f"행 수 불일치: actions {a.shape[0]} vs rewards {r.shape[0]}")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(r)):
        raise ValueError("actions/rewards 에 비유한 값이 있다 (fail-closed)")
    n = a.shape[0]
    X = dm_design(a)
    y = r + action_cost(a, beta)
    coef, _res, rank, _sv = np.linalg.lstsq(X, y, rcond=None)
    df = n - int(rank)
    resid = y - X @ coef
    sd = float(np.std(resid, ddof=1)) if n - int(rank) > 1 else float("nan")
    bad = ""
    if int(rank) < X.shape[1]:
        bad = f"rank deficient: rank {rank} < {X.shape[1]}"
    elif df < int(min_df):
        bad = f"df_resid {df} < {min_df}"
    return DMFit(coef=coef, n=n, rank=int(rank), df_resid=df, beta=float(beta),
                 underdetermined=bool(bad), reason=bad, resid_sd=sd)


# ── S 국소 support (선택 자격) ────────────────────────────────────────────────
def global_support(actions: np.ndarray, ps_actions: np.ndarray) -> dict:
    """**물리 승격** support — `P ∪ S` 의 축별 관측 범위 (밀도 조건 없음).

    §4 게이트 (a) 의 두 번째 층이다. 세 축 중 하나라도 밖이면 물리 승격 reject.
    선택 자격(§3.2 `s_local_support`)과 목적이 다르므로 분리해 보고한다.
    """
    A = np.asarray(actions, dtype=float).reshape(-1, 3)
    PS = np.asarray(ps_actions, dtype=float).reshape(-1, 3)
    if PS.shape[0] == 0 or A.shape[0] == 0:
        raise ValueError("actions / ps_actions 가 비었다")
    per = {}
    ok_all = True
    for i, ax in enumerate(AXES):
        lo, hi = float(PS[:, i].min()), float(PS[:, i].max())
        inside = bool(np.all((A[:, i] >= lo) & (A[:, i] <= hi)))
        per[ax] = {"ps_min": lo, "ps_max": hi, "a_min": float(A[:, i].min()),
                   "a_max": float(A[:, i].max()), "inside_all": inside}
        ok_all &= inside
    return {"per_axis": per, "promotable": ok_all,
            "note": "물리 승격 게이트. 선택 자격(S 국소)과 별개다."}


def s_local_support_matrix(actions: np.ndarray, s_actions: np.ndarray,
                           windows: Dict[str, float] = None,
                           min_count: int = S_LOCAL_MIN_COUNT) -> dict:
    """**상태별 결정적 행동 전체**에 대해 S 국소 support 를 본다 (Codex `20260825_160114` 4).

    정책은 상태마다 다른 행동을 낼 수 있다. 행동 하나만 검사하면 **상수 정책을 암묵 가정**
    하는 것이다. 채점되는 모든 행동이 자격을 만족해야 한다(fail-closed).
    """
    A = np.asarray(actions, dtype=float).reshape(-1, 3)
    if A.shape[0] == 0:
        raise ValueError("actions 가 비었다")
    per = [s_local_support(A[i], s_actions, windows, min_count) for i in range(A.shape[0])]
    n_ok = int(sum(1 for p in per if p["eligible"]))
    worst = min(per, key=lambda p: (p["inside_all"], p["dense_all"], p["support_inside_frac"]))
    return {"n_actions": A.shape[0], "n_eligible": n_ok,
            "eligible_frac": n_ok / A.shape[0],
            "eligible": bool(n_ok == A.shape[0]),
            "worst_action": worst,
            "per_action": per}


def s_local_support(candidate: Sequence[float], s_actions: np.ndarray,
                    windows: Dict[str, float] = None,
                    min_count: int = S_LOCAL_MIN_COUNT) -> dict:
    """3축 marginal support. DM 이 가법형·무교호이므로 축별 검사가 대응한다.

    ① 세 축 모두 S 의 min/max 안 ② 축별 국소 창 안에 S 관측 `min_count` 개 이상.
    하나라도 실패하면 **S-underdetermined → 승격 불가**.
    """
    win = dict(S_LOCAL_WINDOWS if windows is None else windows)
    c = np.asarray(candidate, dtype=float).reshape(-1)
    S = np.asarray(s_actions, dtype=float).reshape(-1, 3)
    if c.shape[0] != 3:
        raise ValueError(f"candidate 는 3축이어야 한다: {c.shape[0]}")
    if S.shape[0] == 0:
        raise ValueError("S 행이 없다")
    per: Dict[str, dict] = {}
    inside_all, dense_all = True, True
    for i, ax in enumerate(AXES):
        lo, hi = float(S[:, i].min()), float(S[:, i].max())
        inside = bool(lo <= c[i] <= hi)
        cnt = int(np.sum(np.abs(S[:, i] - c[i]) <= win[ax]))
        dense = bool(cnt >= int(min_count))
        per[ax] = {"value": float(c[i]), "s_min": lo, "s_max": hi,
                   "inside": inside, "window": win[ax], "n_in_window": cnt,
                   "dense": dense}
        inside_all &= inside
        dense_all &= dense
    return {"per_axis": per,
            "support_inside_frac": float(np.mean([p["inside"] for p in per.values()])),
            "inside_all": inside_all, "dense_all": dense_all,
            "eligible": bool(inside_all and dense_all),
            "min_count": int(min_count)}


# ── 후보 순위 ────────────────────────────────────────────────────────────────
def cid_sort_key(cid: str):
    """동률 tiebreak 키 — **seed 번호(수치)** 우선, 그 다음 문자열.

    사전등록은 "seed 번호 최소" 다. 사전순만 쓰면 `seed9` 가 `seed11` 보다 커진다
    (Codex `20260825_193212` F3).
    """
    import re
    m = re.search(r"(\d+)\s*$", str(cid))
    return (int(m.group(1)) if m else float("inf"), str(cid))


@dataclass
class Candidate:
    """후보 정책. `actions` 는 **S 상태별 결정적 행동** 행렬 `(n_states, 3)` 이다.

    사양은 점수를 `median_s pred_r(det_action(s))` 로 정의한다 — 행동 하나만 주면 상수 정책을
    가정하는 셈이므로 API 가 행렬을 요구한다(상수 정책이면 같은 행이 반복될 뿐이다).
    """
    cid: str
    actions: np.ndarray
    score: float = float("nan")
    support: dict = field(default_factory=dict)
    eligible: bool = False
    global_ok: Optional[bool] = None

    def __post_init__(self) -> None:
        A = np.asarray(self.actions, dtype=float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        if A.ndim != 2 or A.shape[1] != 3:
            raise ValueError(f"actions 는 (n_states, 3) 이어야 한다: {A.shape}")
        if not np.all(np.isfinite(A)):
            raise ValueError("actions 에 비유한 값이 있다")
        self.actions = A

    def to_dict(self) -> dict:
        return {"cid": self.cid, "n_states": int(self.actions.shape[0]),
                "action_median": [float(v) for v in np.median(self.actions, axis=0)],
                "score": self.score, "eligible": self.eligible,
                "global_ok": self.global_ok, "support": self.support}


def rank_candidates(fit: DMFit, candidates: Sequence[Candidate],
                    s_actions: np.ndarray, tie_margin: float = TIE_MARGIN,
                    ps_actions: Optional[np.ndarray] = None) -> dict:
    """예측보상 **중앙값** 순위. 순위만 쓰고 절대 점수를 해석하지 않는다.

    점수 = `median_s pred_r(det_action(s))`. 자격은 상태별 행동 **전체**가 S 국소 support 를
    만족할 때만 준다. 동률(차이 < tie_margin)이면 tiebreak 은 **cid 사전순 최소**.
    `ps_actions` 를 주면 물리 승격 support 도 함께 보고한다(선택 자격과 별개).
    """
    if fit.underdetermined:
        return {"underdetermined": True, "reason": fit.reason,
                "winner": None, "ranked": [], "tie_group": [], "ineligible": []}
    out: List[Candidate] = []
    for c in candidates:
        sup = s_local_support_matrix(c.actions, s_actions)
        score = float(np.median(fit.predict(c.actions)))
        g = None if ps_actions is None else global_support(c.actions, ps_actions)["promotable"]
        out.append(Candidate(c.cid, c.actions, score, sup, sup["eligible"], g))
    elig = [c for c in out if c.eligible]
    ranked = sorted(elig, key=lambda c: (-c.score, cid_sort_key(c.cid)))
    tie: List[str] = []
    winner = None
    if ranked:
        top = ranked[0].score
        tie = [c.cid for c in ranked if (top - c.score) < float(tie_margin)]
        winner = sorted(tie, key=cid_sort_key)[0] if len(tie) > 1 else ranked[0].cid
    return {"underdetermined": False, "winner": winner, "tie_group": tie,
            "tie_margin": float(tie_margin),
            "ranked": [c.to_dict() for c in ranked],
            "ineligible": [c.to_dict() for c in out if not c.eligible]}


# ── H 개봉 1회: 동결 예측기 전이 검정 ─────────────────────────────────────────
def h_gate(fit_S: DMFit, s_rewards: Sequence[float], h_actions: np.ndarray,
           h_rewards: Sequence[float], winner_h_actions: np.ndarray,
           s_actions: np.ndarray,
           bootstrap_seed: int = 20260825, n_boot: int = 2000) -> dict:
    """H 에서 **재적합 없이** 동결 S-DM 과 동결 S-상수예측의 예측 MSE 를 비교한다.

    통과 조건(둘 다): `MSE_H(DM) < MSE_H(const)` **그리고** 승자 행동이 H 상태에서도
    S 국소 support 를 만족. 손실 차이의 paired bootstrap 구간은 **기술적 보고**이며
    사후 p-값 문턱을 두지 않는다(사전등록 §3.3).
    """
    if fit_S.underdetermined:
        return {"pass": False, "reason": f"S-DM underdetermined: {fit_S.reason}"}
    Ha = np.asarray(h_actions, dtype=float).reshape(-1, 3)
    Hr = np.asarray(h_rewards, dtype=float).reshape(-1)
    if Ha.shape[0] != Hr.shape[0] or Ha.shape[0] == 0:
        raise ValueError("H 행 수 불일치 또는 0")
    const = float(np.mean(np.asarray(s_rewards, dtype=float)))   # 동결 S 상수예측
    e_dm = (Hr - fit_S.predict(Ha)) ** 2
    e_c = (Hr - const) ** 2
    mse_dm, mse_c = float(np.mean(e_dm)), float(np.mean(e_c))
    diff = e_dm - e_c                                            # 음수면 DM 이 낫다
    rng = np.random.default_rng(int(bootstrap_seed))
    idx = rng.integers(0, len(diff), size=(int(n_boot), len(diff)))
    boots = diff[idx].mean(axis=1)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    # support 증거가 없으면 **통과시키지 않는다** (Codex `20260825_160114` 4).
    if winner_h_actions is None or s_actions is None:
        raise ValueError("승자의 H 상태 행동 행렬과 S 행동이 모두 필요하다 (fail-closed)")
    sup = s_local_support_matrix(winner_h_actions, s_actions)
    sup_ok = bool(sup["eligible"])
    ok = bool(mse_dm < mse_c and sup_ok)
    return {"pass": ok,
            "mse_h_dm": mse_dm, "mse_h_const": mse_c,
            "s_constant_prediction": const,
            "loss_diff_mean": float(np.mean(diff)),
            "loss_diff_ci95_paired_bootstrap": ci,
            "bootstrap_seed": int(bootstrap_seed), "n_boot": int(n_boot),
            "winner_support_on_h": sup, "winner_support_ok": sup_ok,
            "n_winner_h_actions": int(np.asarray(winner_h_actions).reshape(-1, 3).shape[0]),
            "note": "구간은 기술적 보고. 사후 p-값 문턱을 두지 않는다."}


# ──────────────────────────────────────────────────────────────────────────────
# T5 — 외측 밴드 coverage (기술적 지표)
# ──────────────────────────────────────────────────────────────────────────────
def coverage_bands(dy: Sequence[float], inner: float = COVERAGE_INNER,
                   outer: float = B_BOX[1],
                   min_count: int = COVERAGE_MIN_COUNT) -> dict:
    """`[+inner,+outer]` · `[−outer,−inner]` 밴드의 valid 행 수. **S 국소 support 를
    대신하지 않는다** — 이것은 전체 buffer 의 기술적 coverage 지표다."""
    d = np.asarray(dy, dtype=float).reshape(-1)
    pos = int(np.sum((d >= inner) & (d <= outer)))
    neg = int(np.sum((d <= -inner) & (d >= -outer)))
    return {"n": int(d.size), "inner": float(inner), "outer": float(outer),
            "min_count": int(min_count),
            "n_pos_band": pos, "n_neg_band": neg,
            "pos_ok": pos >= min_count, "neg_ok": neg >= min_count,
            "verdict": ("both" if pos >= min_count and neg >= min_count else
                        "pos_only" if pos >= min_count else
                        "neg_only" if neg >= min_count else "neither"),
            "note": "미달 밴드는 결론을 유보한다. 수집을 자동으로 늘리지 않는다."}


# ──────────────────────────────────────────────────────────────────────────────
# T6 — B: 응답모형과 열거 기반 최소점
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class BFit:
    coef: np.ndarray
    rank: int
    n: int
    available: bool
    reason: str = ""

    def quadratic_at_ref(self) -> Tuple[float, float, float]:
        """`x=0, mass=B_MASS_REF, centered_trial=0` 에서의 `(a, b, c)`."""
        if not self.available:
            raise RuntimeError(f"B 사용 불가: {self.reason}")
        c0, cy, cyy, _cx, _cm, _ct = self.coef
        return float(cyy), float(cy), float(c0)


def fit_b_response(y: Sequence[float], x: Sequence[float], mass: Sequence[float],
                   centered_trial: Sequence[float],
                   signed_bias: Sequence[float]) -> BFit:
    """`signed_bias ~ 1 + y + y² + x + (mass−8) + centered_trial` (P 행만으로 적합).

    rank-deficient 또는 비유한 적합이면 `available=False` — **`y=0` 을 조용히 만들지 않는다.**
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    X = np.column_stack([np.ones_like(y), y, y ** 2,
                         np.asarray(x, dtype=float).reshape(-1),
                         np.asarray(mass, dtype=float).reshape(-1) - B_MASS_REF,
                         np.asarray(centered_trial, dtype=float).reshape(-1)])
    b = np.asarray(signed_bias, dtype=float).reshape(-1)
    if X.shape[0] != b.shape[0]:
        raise ValueError("행 수 불일치")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(b)):
        return BFit(np.zeros(6), 0, X.shape[0], False, "비유한 입력")
    coef, _r, rank, _sv = np.linalg.lstsq(X, b, rcond=None)
    if int(rank) < X.shape[1]:
        return BFit(coef, int(rank), X.shape[0], False,
                    f"rank deficient: {rank} < {X.shape[1]}")
    if not np.all(np.isfinite(coef)):
        return BFit(coef, int(rank), X.shape[0], False, "비유한 계수")
    return BFit(coef, int(rank), X.shape[0], True)


def b_minimizer(a: float, b: float, c: float, box: Tuple[float, float] = B_BOX,
                tie_eps: float = 1e-4) -> dict:
    """`|q(y)| = |a y² + b y + c|` 의 최소점을 **열거**로 찾는다 (사전등록 §2.2).

    `y = −b/(2a)` 는 `q` 의 꼭짓점이고 `|q|` 의 최소가 아니다 — 박스 안에 실근이 있으면
    `|q| = 0` 이 최소다. 후보 = 양 끝점 ∪ 박스 내 실근 ∪ (범위 내) 꼭짓점.
    동률(차이 < tie_eps)은 `|y|` 작은 쪽 → 부호 있는 y 작은 쪽.
    """
    lo, hi = float(box[0]), float(box[1])
    if not (lo < hi):
        raise ValueError(f"box 가 잘못됐다: {box}")
    if not all(np.isfinite([a, b, c])):
        raise ValueError("계수에 비유한 값이 있다")
    # 사전등록 문턱: `|a| < 1e−6` 이면 선형 퇴화, `|b| < 1e−6` 이면 상수 퇴화.
    # 이전 판은 1e−12 를 썼다 (Codex `20260825_160114` 결함 5).
    eps = 1e-6
    q = lambda t: a * t * t + b * t + c          # noqa: E731
    cands: List[Tuple[float, str]] = [(lo, "endpoint"), (hi, "endpoint")]
    flags: List[str] = []
    if abs(a) > eps:
        disc = b * b - 4 * a * c
        if disc >= 0:
            sq = float(np.sqrt(disc))
            for root in ((-b + sq) / (2 * a), (-b - sq) / (2 * a)):
                if lo <= root <= hi:
                    cands.append((float(root), "root"))
        else:
            flags.append("no_real_root")
        vtx = -b / (2 * a)
        if lo <= vtx <= hi:
            cands.append((float(vtx), "vertex"))
        if a <= 0:
            flags.append("concave_or_flat_a<=0")
    elif abs(b) > eps:
        flags.append("degenerate_linear")
        root = -c / b
        if lo <= root <= hi:
            cands.append((float(root), "root"))
    else:
        flags.append("degenerate_constant")
        cands.append((0.0, "zero"))
    # 동률 규칙: **최소값과의 차이가 tie_eps 미만인 후보 전체가 동률**이고, 그 안에서
    # `|y|` 작은 쪽 → 부호 있는 y 작은 쪽. (이전 판의 `round(|q|/tie_eps)` 버킷팅은
    # 이와 동등하지 않았다 — Codex `20260825_160114` 결함 5.)
    vals = [(abs(q(t)), t, k) for t, k in cands]
    qmin = min(v[0] for v in vals)
    tied = [v for v in vals if (v[0] - qmin) < float(tie_eps)]
    tied.sort(key=lambda v: (abs(v[1]), v[1]))
    _, y_star, kind = tied[0]
    if len(tied) > 1:
        flags.append(f"objective_tie_{len(tied)}")
    return {"y": float(y_star), "kind": kind, "abs_q": float(abs(q(y_star))),
            "tie_size": len(tied), "tie_eps": float(tie_eps),
            "flags": flags, "n_candidates": len(cands),
            "candidates": [{"y": float(t), "kind": k, "abs_q": float(abs(q(t)))}
                           for t, k in cands]}


def duplicate_with_b(y_fallback: float, y_b: Optional[float],
                     tol: float = 0.005) -> dict:
    """fallback C 가 B 와 같은 값인지 (사전등록 §3.4).

    `tol` 은 **최소 유의 변화·추정 불확실성 마진**이며 센서 재현성 실측값이 아니다.
    """
    if y_b is None:
        return {"duplicate": False, "reason": "B 사용 불가 — 비교 대상 없음",
                "arms": "A/C"}
    dist = abs(float(y_fallback) - float(y_b))
    dup = dist <= float(tol)
    return {"duplicate": dup, "distance_m": dist, "tol_m": float(tol),
            "arms": "A/B" if dup else "A/B/C",
            "note": ("C 를 duplicate 로 표시하고 2팔로 축소" if dup else
                     "목적함수가 다르므로 3팔 유지 (C=보상 최대, B=편향 최소)")}
