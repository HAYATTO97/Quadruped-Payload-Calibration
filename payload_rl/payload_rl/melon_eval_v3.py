#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 held-out 평가 — Fixed-B / Adaptive-C 짝 실행기 + pair 권위 분석.

계약 §7·§8.
  - 각 order(sequence) 의 L0..Lk 적재 상태마다 B 와 C 를 **같은 상태**에서 짝지어 실행, BC/CB 는 schedule 이 균형.
  - B chain: anchor 고정. C chain: 자기 carried 를 보존; 관측은 carried 재적용·정착 뒤 fresh.
  - 어느 팔(B/G/C)이든 action-induced safety terminal 이면 penalty·episode 실패로 기록하고 이후 그 팔의 stage 는 structurally_unavailable.
    다른 팔은 계속하되 그 팔이 낀 pair 는 incomplete(Codex 2026-09-09 R2: B 도 같은 전이 — B FSM 은 SEQUENCE_FAILED 라 계속 호출하면 crash 했다).
  - 분석 단위 = order pair. 주 지표 = order 별 sequence mean |signed bias| 의 paired C−B. BC/CB 무작위화 반영한
    paired CI + sign-flip 정확 순열. incomplete pair · action-induced failure · 외생 censor 는 서로 다른 표.
  - MIXED/UNSEEN 의 step 단위 mass 라벨(mass_extrapolation | count_composition_generalization) 을 stage 에 그대로 붙이고 라벨별 도수를 보고한다(amendment §5).
  - 4 order 는 균형 설계가 아니며 pair-stage 는 독립 표본이 아니다 — 순서별 paired 결과와 제한을 함께 보고한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from payload_rl.melon_collect_v2 import MeasurementFailure, SetParamFailure
from payload_rl.melon_collect_v3 import ActionRejected, MelonCollectorV3, MelonSequenceFsmV3
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired, Phase
from payload_rl.melon_sequence_v3 import SequenceStepV3

ANALYSIS_SCHEMA = "payload_rl.melon_paired_analysis.v3"


def _arm_rec(status: str = "pending", bias: Optional[float] = None, rms: Optional[float] = None) -> Dict[str, object]:
    return {"status": status, "bias": bias, "rms": rms}


@dataclass
class StageRecord:
    """한 stage(같은 적재 상태) 의 팔별 결과. `arms` 가 정본이고 b_/c_ 속성은 2팔 호환 뷰다."""
    sequence_id: int
    step_idx: int
    pair_order: str
    b_bias: Optional[float] = None
    c_bias: Optional[float] = None
    b_status: str = "pending"      # ok | exogenous_censor | safety_terminal
    c_status: str = "pending"      # ok | exogenous_censor | safety_terminal | structurally_unavailable
    b_rms: Optional[float] = None
    c_rms: Optional[float] = None
    mass_label: str = ""
    group_order: str = ""
    arms: Dict[str, Dict[str, object]] = field(default_factory=dict)

    def __post_init__(self):
        if not self.arms:
            self.arms = {"B": _arm_rec(self.b_status, self.b_bias, self.b_rms), "C": _arm_rec(self.c_status, self.c_bias, self.c_rms)}
        else:
            self._sync_legacy()

    def set_arm(self, arm: str, status: str, bias: Optional[float], rms: Optional[float]) -> None:
        self.arms[arm] = _arm_rec(status, bias, rms)
        self._sync_legacy()

    def _sync_legacy(self) -> None:
        b, c = self.arms.get("B", _arm_rec()), self.arms.get("C", _arm_rec())
        self.b_status, self.b_bias, self.b_rms = str(b["status"]), b["bias"], b["rms"]
        self.c_status, self.c_bias, self.c_rms = str(c["status"]), c["bias"], c["rms"]

    def complete_for(self, x: str, y: str) -> bool:
        return self.arms.get(x, _arm_rec())["status"] == "ok" and self.arms.get(y, _arm_rec())["status"] == "ok"

    @property
    def complete(self) -> bool:
        return self.complete_for("C", "B")


class PairedEvaluatorV3:
    """collector 위에서 B/C 를 같은 적재 상태에 짝지어 돌린다. 저장은 원장(pair_stage)·collector 원장만."""

    def __init__(self, collector: MelonCollectorV3, *, max_retries: int = 3):
        self.col = collector
        self.max_retries = max_retries
        self.stages: List[StageRecord] = []

    def _run_condition(self, fsm: MelonSequenceFsmV3, step: SequenceStepV3, nxt, cond: str) -> Tuple[str, Optional[float], Optional[float]]:
        retries = 0
        while True:
            try:
                rep = self.col.run_step(fsm, step, nxt, condition=cond, store=False, advance=False)
            except ActionRejected:
                raise OperatorConfirmationRequired(f"{cond} 제안 행동이 범위 밖 — clip 없이 중단 (seq {step.sequence_id} step {step.step_idx})")
            except (MeasurementFailure, SetParamFailure):
                retries += 1
                if retries > self.max_retries:
                    return "exogenous_censor", None, None
                continue
            if rep.classification == "safety_terminal":
                return "safety_terminal", None, None
            if rep.classification == "exogenous_censor":
                retries += 1
                if retries > self.max_retries:
                    return "exogenous_censor", None, None
                continue
            return "ok", float(rep.signed_bias), (float(rep.rms) if rep.rms is not None else None)

    def run_order(self, rows: Sequence[SequenceStepV3]) -> List[StageRecord]:
        rows = list(rows)
        first = rows[0]
        order = first.pair_order or "BC"
        arms = tuple(order)
        if len(set(arms)) != len(arms) or "B" not in arms:
            raise ValueError(f"pair_order {order!r} 가 유효한 팔 순서가 아니다")
        missing = [a for a in arms if a != "B" and a not in self.col.policies]
        if missing:
            raise ValueError(f"팔 {missing} 의 행동 콜러블(policies) 이 없다 — 시작하지 않는다")
        n = len(rows)
        fsms = {a: self.col.new_fsm(first.sequence_id, n, condition=a) for a in arms}
        self.col.ledger.append("sequence_open", role=first.role, sequence_id=first.sequence_id, condition="PAIR",
                               pair_order=order, arms=list(arms), n_steps=n, order_ids=list(rows[-1].cumulative_melon_ids),
                               anchor_y=self.col.config.anchor_y)
        self.col.request_load_ack(first, kind="l0")             # 빈 바구니 확인 1회 (모든 팔 공유)
        dead = {a: False for a in arms}
        out: List[StageRecord] = []
        for k, step in enumerate(rows):
            nxt = rows[k + 1] if k + 1 < n else None
            rec = StageRecord(step.sequence_id, step.step_idx, order, mass_label=step.mass_label, group_order=step.group_order,
                              arms={a: _arm_rec() for a in arms})
            for cond in arms:
                if dead[cond]:                                   # B 포함 모든 팔: terminal 뒤 그 팔만 structurally_unavailable, 다른 팔은 계속(Codex R2)
                    rec.set_arm(cond, "structurally_unavailable", None, None)
                    continue
                status, bias, rms = self._run_condition(fsms[cond], step, nxt, cond)
                rec.set_arm(cond, status, bias, rms)
                if status == "safety_terminal":
                    dead[cond] = True
            self.col.ledger.append("pair_stage", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                                   pair_order=order, arms=rec.arms, b_status=rec.b_status, c_status=rec.c_status,
                                   b_bias=rec.b_bias, c_bias=rec.c_bias, b_rms=rec.b_rms, c_rms=rec.c_rms,
                                   complete=rec.complete, mass_label=step.mass_label, group_order=step.group_order)
            out.append(rec)
            if nxt is not None:
                self.col.request_load_ack(nxt)                  # 물리 적재 1회 ↔ 모든 팔: step 당 ACK 1회
                for fsm in fsms.values():
                    if fsm.phase is Phase.ADD_MELON:
                        self.col.advance_chain(fsm)
                    elif fsm.phase is Phase.APPLY_CARRIED:      # 외생 실패로 미소비 → 위치를 강제로 맞춘다
                        fsm.step_idx = nxt.step_idx
        self.col.ledger.append("sequence_end", role=first.role, sequence_id=first.sequence_id, condition="PAIR",
                               stored_transitions=0, failed=any(dead.values()), arms_failed=[a for a, d in dead.items() if d])
        self.stages.extend(out)
        return out


# ── 분석 ───────────────────────────────────────────────────────────────────────
def _t_ppf975(df: int) -> float:
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, df))
    except Exception:                                    # noqa: BLE001
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
                 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}
        return table.get(df, 1.96)


def _sign_flip_p(d: np.ndarray) -> float:
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if n <= 16:
        cnt = 0
        for signs in itertools.product((-1, 1), repeat=n):
            if abs((d * np.asarray(signs)).mean()) >= obs - 1e-15:
                cnt += 1
        return cnt / 2 ** n
    rng = np.random.default_rng(0)
    m = 20000
    flips = rng.choice((-1, 1), size=(m, n))
    return float(np.mean(np.abs((flips * d).mean(axis=1)) >= obs - 1e-15))


def stages_from_ledger(records: Sequence[Mapping[str, object]]) -> List[StageRecord]:
    out = []
    for r in records:
        if r.get("kind") == "pair_stage":
            arms = r.get("arms")
            if isinstance(arms, dict) and arms:
                out.append(StageRecord(int(r["sequence_id"]), int(r["step_idx"]), str(r.get("pair_order", "")),
                                       mass_label=str(r.get("mass_label", "") or ""), group_order=str(r.get("group_order", "") or ""),
                                       arms={a: dict(v) for a, v in arms.items()}))
            else:
                out.append(StageRecord(int(r["sequence_id"]), int(r["step_idx"]), str(r.get("pair_order", "")),
                                       r.get("b_bias"), r.get("c_bias"), str(r.get("b_status")), str(r.get("c_status")),
                                       r.get("b_rms"), r.get("c_rms"), str(r.get("mass_label", "") or ""), str(r.get("group_order", "") or "")))
    return out


def c_action_trajectory(records: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    """C 의 order×stage carried/delta/target 표 (원장 action_applied 에서)."""
    rows = []
    for r in records:
        if r.get("kind") == "action_applied" and r.get("condition") == "C":
            rows.append({"sequence_id": r["sequence_id"], "step_idx": r["step_idx"], "carried_y": r.get("pre_y"),
                         "delta_y": r.get("delta_y"), "target_y": r.get("post_y"), "source": r.get("source")})
    return rows


def analyze_pairs(stages: Sequence[StageRecord], *, role: str,
                  records: Optional[Sequence[Mapping[str, object]]] = None) -> Dict[str, object]:
    by_order: Dict[int, List[StageRecord]] = {}
    for s in stages:
        by_order.setdefault(s.sequence_id, []).append(s)
    complete_orders, partial_orders, failed_orders = [], [], []
    diffs_complete, diffs_common = [], []
    order_rows = []
    for sid, sts in sorted(by_order.items()):
        both = [s for s in sts if s.complete]
        c_fail = any(s.c_status == "safety_terminal" for s in sts)
        b_fail = any(s.b_status == "safety_terminal" for s in sts)
        all_complete = len(both) == len(sts)
        if both:
            mb = float(np.mean([abs(s.b_bias) for s in both]))
            mc = float(np.mean([abs(s.c_bias) for s in both]))
            d = mc - mb
        else:
            mb = mc = d = float("nan")
        row = {"sequence_id": sid, "pair_order": sts[0].pair_order, "group_order": sts[0].group_order, "n_stages": len(sts), "n_common_stages": len(both),
               "mean_abs_bias_B_m": mb, "mean_abs_bias_C_m": mc, "diff_C_minus_B_m": d,
               "c_action_failure": c_fail, "b_action_failure": b_fail,
               "n_c_structurally_unavailable": sum(1 for s in sts if s.c_status == "structurally_unavailable"),
               "n_exogenous_censor": sum(1 for s in sts if any("exogenous" in st for st in (s.b_status, s.c_status))),
               "worst_stage_abs_bias_C_m": max((abs(s.c_bias) for s in both), default=float("nan")),
               "final_stage_abs_bias_C_m": (abs(both[-1].c_bias) if both else float("nan")),
               "worst_stage_abs_bias_B_m": max((abs(s.b_bias) for s in both), default=float("nan")),
               "final_stage_abs_bias_B_m": (abs(both[-1].b_bias) if both else float("nan"))}
        order_rows.append(row)
        if c_fail or b_fail:
            failed_orders.append(sid)
        if all_complete:
            complete_orders.append(sid); diffs_complete.append(d)
        elif both:
            partial_orders.append(sid); diffs_common.append(d)

    def paired(diffs: List[float]) -> Dict[str, object]:
        d = np.asarray(diffs, dtype=float)
        n = len(d)
        if n < 2:
            return {"n_pairs": n, "available": False}
        se = d.std(ddof=1) / math.sqrt(n)
        t = d.mean() / se if se > 0 else float("nan")
        crit = _t_ppf975(n - 1)
        return {"n_pairs": n, "available": True, "estimate_m": float(d.mean()), "sd_m": float(d.std(ddof=1)), "se_m": float(se),
                "ci95_m": [float(d.mean() - crit * se), float(d.mean() + crit * se)], "t": float(t), "df": n - 1,
                "sign_flip_p_two_sided": _sign_flip_p(d),
                "note": "결론은 이 개체·이 order 들에서의 추정과 CI 로 제한한다 — powered population generalization 아님"}
    per_stage: Dict[int, List[float]] = {}
    for s in stages:
        if s.complete:
            per_stage.setdefault(s.step_idx, []).append(abs(s.c_bias) - abs(s.b_bias))
    # 보조: full-run RMS paired (complete pair, 양쪽 rms 유한인 order 만) — signed bias 와 섞지 않는다
    rms_diffs = []
    for sid, sts in sorted(by_order.items()):
        both = [s for s in sts if s.complete and s.b_rms is not None and s.c_rms is not None]
        if both and len(both) == len(sts):
            rms_diffs.append(float(np.mean([s.c_rms for s in both]) - np.mean([s.b_rms for s in both])))
    secondary_rms = dict(paired(rms_diffs), estimand="paired C−B of per-order mean full-run Marker RMS (secondary)") \
        if rms_diffs else {"available": False, "reason": "rms not recorded in pair_stage (older ledger) or no complete pair"}
    traj = c_action_trajectory(records) if records is not None else None
    arms_present = sorted({a for s0 in stages for a in s0.arms}, key=lambda a: "BGC".index(a) if a in "BGC" else 9)
    contrasts: Dict[str, object] = {}
    for x, yv in (("G", "B"), ("C", "G")):
        if x in arms_present and yv in arms_present:
            diffs = []
            for sid, sts in sorted(by_order.items()):
                both = [s0 for s0 in sts if s0.complete_for(x, yv)]
                if both and len(both) == len(sts):
                    diffs.append(float(np.mean([abs(s0.arms[x]["bias"]) for s0 in both]) - np.mean([abs(s0.arms[yv]["bias"]) for s0 in both])))
            contrasts[f"{x}-{yv}"] = dict(paired(diffs), estimand=f"paired {x}−{yv} of per-order mean |signed Marker bias| (complete order pairs for {x},{yv})",
                                          role_in_report="secondary (primary = C−B; 사용자 확정 2026-09-09 \"2번은 secondary 유지해\")")
    # 보조 지표(사용자 결정 2026-09-09): 실 통로 반폭(header.corridor_half_width_m, 0.25) 초과율 — 판정 한계(max_d_lateral_m 0.5) 와 별개로 보고
    corridor = None
    if records is not None:
        hdr = next((r for r in records if r.get("kind") == "session_header"), {})
        cw = hdr.get("corridor_half_width_m")
        if cw is not None:
            # Codex 17:55 R2: 성공 trial 만 세면 가장 큰 이탈(지속 이탈 terminal) 이 빠져 하향 편향 → terminal 의 departure_stats 도 포함, trial_uid 로 중복 제거,
            # 관측 가능 분모·결측 수를 별도 보고. 외생 censor(측정 실패) 는 forward 도달 여부 불명이라 결측이 아닌 **별도 제외 회계**(n_exogenous_censor_excluded).
            per_arm_c: Dict[str, Dict[str, object]] = {}
            seen: set = set()
            def _bucket(a):
                return per_arm_c.setdefault(a, {"n_observable": 0, "n_success": 0, "n_terminal": 0, "n_exceeded": 0, "n_missing_stats": 0,
                                                "n_exogenous_censor_excluded": 0, "max_abs_values_m": []})
            for r in records:
                k = r.get("kind")
                if k == "exogenous_censor":                   # Codex 18:12 R2b: forward 도달 여부 불명 → 결측이 아니라 **별도 제외** 회계
                    _bucket(str(r.get("condition")))["n_exogenous_censor_excluded"] += 1
                    continue
                if k not in ("trial_result", "safety_terminal"):
                    continue
                if k == "trial_result" and not r.get("success"):
                    continue
                a = str(r.get("condition")); uid = (a, r.get("sequence_id"), r.get("step_idx"), r.get("trial_uid"), k)
                if uid in seen:
                    continue
                seen.add(uid)
                d = _bucket(a)
                mx = r.get("max_abs_d_lateral_m") if k == "trial_result" else ((r.get("departure_stats") or {}).get("max_abs_d_lateral_m"))
                if mx is None:
                    d["n_missing_stats"] += 1
                    continue
                d["n_observable"] += 1; d["n_success" if k == "trial_result" else "n_terminal"] += 1
                d["n_exceeded"] += int(float(mx) > float(cw)); d["max_abs_values_m"].append(float(mx))
            for a, d in per_arm_c.items():
                d["exceedance_rate"] = (d["n_exceeded"] / d["n_observable"]) if d["n_observable"] else float("nan")
                d["max_abs_p50_m"] = float(np.median(d["max_abs_values_m"])) if d["max_abs_values_m"] else float("nan")
                d["max_abs_max_m"] = float(np.max(d["max_abs_values_m"])) if d["max_abs_values_m"] else float("nan")
                d["n"] = d["n_observable"]                                          # 호환 키
                del d["max_abs_values_m"]
            estimand = ("forward attempt 별 max|d_lateral| > 운용 통로 반폭 비율 — 분모(n_observable) = max 가 관측된 attempt(성공 trial + departure_stats 있는 action-induced terminal). "
                        "n_missing_stats = 성공/terminal 인데 stats 없음(합성 어댑터·구형 원장); n_exogenous_censor_excluded = 외생 censor(forward 도달 여부 불명, 분모·결측 어디에도 넣지 않음)")
            corridor = {"corridor_half_width_m": float(cw), "per_arm": per_arm_c, "estimand": estimand,
                        "available": any(d["n_observable"] for d in per_arm_c.values()),
                        "note": "운용 통로 초과 지표(알고리즘 terminal 판정과 별개; 초과는 양호로 간주하지 않는다). 판정은 max_d_lateral_m·K/T"}
            if not corridor["available"]:
                corridor["reason"] = "관측된 max|d_lateral| 이 없다(stats 전량 결측) — per_arm 의 missing/excluded 회계는 보존"
    per_arm_fail = {a: sorted({s0.sequence_id for s0 in stages if s0.arms.get(a, {}).get("status") == "safety_terminal"}) for a in arms_present}
    # terminal 의 의미(자세 전도 vs 측방 이탈) 는 원장 safety_terminal.terminal_kind 에서 — 사용자 승인 의미 분리(Codex 14:01 R3)
    per_arm_kinds: Dict[str, Dict[str, list]] = {a: {} for a in arms_present}
    if records is not None:
        for r in records:
            if r.get("kind") == "safety_terminal" and r.get("condition") in per_arm_kinds:
                per_arm_kinds[str(r["condition"])].setdefault(str(r.get("terminal_kind", "posture")), []).append(
                    {"sequence_id": r.get("sequence_id"), "step_idx": r.get("step_idx")})
    from collections import Counter
    label_counts = Counter(s.mass_label for s in stages if s.mass_label)
    label_complete = Counter(s.mass_label for s in stages if s.mass_label and s.complete)
    # 개수 공통 구간(step ≤ 8) 만 확정 규칙; 질량 공통 구간은 부록 A pending — 여기서 계산하지 않는다
    common_count = [abs(s.c_bias) - abs(s.b_bias) for s in stages if s.complete and s.step_idx <= 8]
    return {
        "secondary_full_run_rms": secondary_rms,
        "c_action_trajectory": (traj if traj is not None else {"available": False, "reason": "ledger records not supplied"}),
        "schema": ANALYSIS_SCHEMA, "role": role, "arms": arms_present, "arm_contrasts": contrasts,
        "corridor_exceedance": (corridor if corridor is not None else {"available": False, "reason": "header.corridor_half_width_m 없음(records 미제공 또는 구형 원장)"}),
        "mass_label_counts": dict(label_counts), "mass_label_counts_complete_stages": dict(label_complete),
        "mass_label_rule": "per step: cumulative adopted mass > DEV total mass (amendment §5)",
        "common_count_range_step_le_8": {"n_stages": len(common_count), "mean_diff_C_minus_B_m": (float(np.mean(common_count)) if common_count else float("nan")),
                                          "note": "기술적 요약 — 개수 공통 구간; 질량 공통 구간(부록 A) 은 규칙 미정이라 출력하지 않는다"},
        "mass_common_range": {"available": False, "reason": "amendment 부록 A pending — 규칙 고정 전 계산하지 않는다"},
        "unit": "order pair (physical sequence), not frame/row",
        "primary": {"estimand": "paired C−B of per-order mean |signed Marker bias| (complete pairs only)",
                    **paired(diffs_complete), "orders": complete_orders},
        "sensitivity_include_partial_pairs": {**paired(diffs_complete + diffs_common), "partial_orders": partial_orders,
                                              "note": "공통 stage 만으로 계산한 불완전 pair 포함 — 숨기지 않고 별도 보고"},
        "per_stage_diff_C_minus_B_m": {int(k): {"n": len(v), "mean": float(np.mean(v))} for k, v in sorted(per_stage.items())},
        "orders": order_rows,
        "accounting": {"n_orders": len(by_order), "complete_pairs": len(complete_orders), "partial_pairs": len(partial_orders),
                       "incomplete_pairs_no_common_stage": len(by_order) - len(complete_orders) - len(partial_orders),
                       "orders_with_action_induced_failure": failed_orders,
                       "c_failure_rate": (len([r for r in order_rows if r["c_action_failure"]]) / len(order_rows)) if order_rows else float("nan"),
                       "n_stage_exogenous_censor": int(sum(r["n_exogenous_censor"] for r in order_rows)),
                       "per_arm_action_failure_orders": per_arm_fail,
                       "per_arm_action_failure_kinds": per_arm_kinds,
                       "terminal_kind_note": "posture = 자세 전도(안전) / lateral_departure = 지속 측방 이탈(성능, 주행 후 판정) — 회계는 같은 action-induced terminal",
                       "note": "action-induced safety terminal = 실패(censor 아님); exogenous censor 는 별도 열"},
        "constraints": ["MIXED/UNSEEN 을 연 뒤 feature/model/seed/metric 을 바꾸지 않는다 (frozen-policy 평가; 선택에 쓰지 않는다)",
                        "4 order 는 균형 설계가 아니다 — 순서별 paired 결과와 제한을 함께 보고한다",
                        "pair-stage 는 같은 개체·순서 안에 중첩된 반복이다 — 독립 표본이 아니다",
                        "군 평균 차이를 '본 개체 효과' 로 인과 귀속하지 않는다; step 추가개체 분할은 기술적 탐색이다"],
    }
