#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 읽기 전용 모니터 — 이벤트 원장·pending·schedule 을 읽어 현재 위치와 파라미터를 표시한다.

표시(사용자 요구 09-03): sequence/step/phase, **지금 바구니에 있어야 하는 참외 ID·개수·예상 질량, 다음 참외**,
현재 carried_y, 이번 step 의 제안/적용 delta·target, 직전 step 값, 안전 문턱과 마지막 IMU 게이트, 회계 카운트.
아무 명령도 보내지 않는다. 원장이 정본이고 이 화면은 사본이다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Mapping, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_collect_v3 import EventLedgerV3   # noqa: E402
from payload_rl.melon_pending import PendingJournal      # noqa: E402
from payload_rl.melon_sequence_v3 import SequenceStepV3, read_schedule_csv  # noqa: E402


def _fmt(v, nd=4):
    return "—" if v is None else (f"{float(v):+.{nd}f}" if isinstance(v, (int, float)) else str(v))


def render(summary: Mapping[str, object], schedule: Sequence[SequenceStepV3], pending) -> List[str]:
    lines: List[str] = ["┌─ 참외 v3 모니터 (읽기 전용) ─────────────────────────────"]
    hdr = summary.get("header") or {}
    lines.append(f"│ run={hdr.get('run_id', '—')} role={hdr.get('role', '—')} schedule={str(hdr.get('schedule_sha256', ''))[:12]}…"
                 f" events={summary['n_events']} ended={summary['ended']}")
    thr = hdr.get("thresholds") or {}
    lines.append(f"│ 안전 문턱 roll≤{thr.get('hard_abort_roll_deg', '—')}° pitch≤{thr.get('hard_abort_pitch_deg', '—')}° "
                 f"imu_stale≤{thr.get('imu_stale_s', '—')}s   범위 {hdr.get('bounds', '—')}  anchor {_fmt(hdr.get('anchor_y'))}")
    last = summary.get("last_step") or {}
    cur = dict(summary.get("current_sequence") or {})
    # sequence_open 이 없어도(직접 run_step 호출·재개) step_open 에서 위치를 복원한다
    for k in ("sequence_id", "role", "condition"):
        cur.setdefault(k, last.get(k))
    step_idx = last.get("step_idx")
    n_steps = cur.get("n_steps")
    lines.append(f"│ 위치: sequence {cur.get('sequence_id', '—')} ({cur.get('role', '—')}, {cur.get('condition', '—')}"
                 f"{', ' + cur['pair_order'] if cur.get('pair_order') else ''})  step L{step_idx if step_idx is not None else '—'}"
                 f"/{(n_steps - 1) if n_steps else '—'}  저장 {summary['stored_steps']}")
    req = last.get("required_melons") or []
    lines.append(f"│ ▶ 지금 바구니: {len(req)}개 {'+'.join(req) if req else '(빈 바구니)'}  예상 총질량 "
                 f"{_fmt(last.get('logged_total_mass_kg'), 3)} kg")
    nxt = None
    if schedule and cur.get("sequence_id") is not None and step_idx is not None:
        cand = [r for r in schedule if r.sequence_id == cur["sequence_id"] and r.step_idx == step_idx + 1]
        nxt = cand[0] if cand else None
    lines.append(f"│ ▶ 다음 투입: {nxt.added_melon_id if nxt else '(없음 — 마지막 step 또는 schedule 없음)'}"
                 + (f"  → {len(nxt.cumulative_melon_ids)}개 {'+'.join(nxt.cumulative_melon_ids)}" if nxt else ""))
    # 적재 확인(load-ack) 상태 — 원장 melon_load_ack 가 정본. 입력은 이 화면이 아니라 collector 터미널에서 한다.
    la = summary.get("last_load_ack") or {}
    if nxt is not None:
        nxt_ack = bool(la and la.get("sequence_id") == nxt.sequence_id and la.get("step_idx") == nxt.step_idx)
        if nxt_ack:
            lines.append(f"│ ▶ 적재 확인됨: {nxt.added_melon_id} ({nxt.added_mass_g:.1f} g, 채택값) "
                         f"{str(la.get('ack_wall_kst', ''))[11:16]} req={str(la.get('request_id', ''))[:8]}")
            after = [r for r in schedule if r.sequence_id == nxt.sequence_id and r.step_idx == nxt.step_idx + 1]
            if after:
                lines.append(f"│ ▶ 지금 넣을 라벨(다음): {after[0].added_melon_id} ({after[0].added_mass_g:.1f} g, 채택값) — "
                             "대기 (이 step 이 끝나면 collector 터미널에서 두 자리 번호 입력)")
        else:
            lines.append(f"│ ▶ 지금 넣을 라벨: {nxt.added_melon_id} ({nxt.added_mass_g:.1f} g, 채택값) — "
                         "대기 (collector 터미널에서 두 자리 번호 입력)")
    if la:
        lines.append(f"│ 마지막 적재 확인: seq {la.get('sequence_id')} step {la.get('step_idx')} "
                     f"{la.get('melon_id') or '빈 바구니'} {la.get('ack_kind')} {str(la.get('ack_wall_kst', ''))[11:19]}"
                     f"  누계 ACK {summary.get('n_load_acks', 0)} · 실패 {summary.get('n_load_ack_failed', 0)}")
    lf = summary.get("last_load_ack_failed") or {}
    if lf and (not la or lf.get("event_seq", 0) > la.get("event_seq", 0)):
        lines.append(f"│ ⚠ 마지막 적재 확인 실패: seq {lf.get('sequence_id')} step {lf.get('step_idx')} 사유 {lf.get('reason')} 입력 {lf.get('operator_input')!r}")
    la, pa = summary.get("last_action") or {}, summary.get("prev_action") or {}
    lines.append(f"│ 이번 step: carried {_fmt(la.get('pre_y'))} → delta {_fmt(la.get('delta_y'))} → target {_fmt(la.get('post_y'))}"
                 f"  ({la.get('source', '—')}, {la.get('condition', '—')})")
    lines.append(f"│ 직전 step: carried {_fmt(pa.get('pre_y'))} → delta {_fmt(pa.get('delta_y'))} → target {_fmt(pa.get('post_y'))}"
                 f"  ({pa.get('source', '—')}, {pa.get('condition', '—')})")
    chains = summary.get("chains") or {}
    if chains:
        lines.append("│ chain: " + "  ".join(f"{k}={_fmt(v)}" for k, v in chains.items()))
    # 짝 평가(MIXED/UNSEEN): 팔 순서·마지막 stage 의 팔별 상태 — pair_stage.arms 가 정본(b_/c_ 는 호환 뷰)
    arms = cur.get("arms") or (list(cur["pair_order"]) if cur.get("pair_order") else [])
    ps = summary.get("last_pair_stage") or {}
    if arms or ps:
        parts = []
        for a in (arms or sorted((ps.get("arms") or {}).keys())):
            rec = (ps.get("arms") or {}).get(a) or {}
            st = rec.get("status", "—")
            b = rec.get("bias")
            parts.append(f"{a}:{st}" + (f"({float(b) * 100:+.1f}cm)" if isinstance(b, (int, float)) else ""))
        failed = summary.get("arms_failed") or []
        lines.append(f"│ 팔 순서 {''.join(arms) if arms else '—'} · stage {ps.get('step_idx', '—')}: " + "  ".join(parts)
                     + (f"  · 이 order 에서 실패한 팔 {failed}" if failed else "") + f"  · 누계 stage {summary.get('n_pair_stages', 0)}")
    if summary.get("lock_takeovers"):
        lines.append(f"│ ⚠ stale runner.lock 교체 {summary['lock_takeovers']}회 — 이전 runner 가 비정상 종료했다(원장 runner_lock_replaced_stale 확인)")
    lines.append(f"│ 회계: 저장 {summary['stored_steps']} · 행동 원인 terminal {summary['safety_terminals']}"
                 f"(자세 {summary.get('posture_safety_terminals', 0)} / 측방 이탈 {summary.get('lateral_performance_terminals', 0)}; 실패, censor 아님) · "
                 f"외생 censor {summary['exogenous_censors']} · 거부 행동 {summary['rejected_actions']}")
    if summary.get("terminals_detected_uncommitted"):
        lines.append(f"│ ⚠ terminal detected 뒤 commit 안 된 기록 {summary['terminals_detected_uncommitted']} — runner 재개 시 복구/차단 대상")
    lines.append(f"│ pending: {'있음 — 운영자 확인 필요 (seq ' + str(pending.sequence_id) + ' step ' + str(pending.step_idx) + ')' if pending else '없음'}")
    lines.append("└──────────────────────────────────────────────────────────")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result-dir", required=True, help="원장·pending 이 있는 결과 디렉터리 (읽기만)")
    ap.add_argument("--schedule", default="", help="schedule CSV (다음 참외 표시용)")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=1.0)
    args = ap.parse_args()
    ledger_path = os.path.join(args.result_dir, "melon_events_v3.jsonl")
    schedule = read_schedule_csv(args.schedule) if args.schedule else []
    journal = PendingJournal(args.result_dir)
    while True:
        recs = EventLedgerV3.replay(ledger_path)
        summary = EventLedgerV3.summary(recs)
        pending = None
        try:
            pending = journal.read()
        except Exception as exc:                        # noqa: BLE001
            pending = None
            print(f"pending 읽기 실패: {exc}")
        out = "\n".join(render(summary, schedule, pending))
        if args.once:
            print(out)
            return 0
        print("\033[2J\033[H" + out)
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
