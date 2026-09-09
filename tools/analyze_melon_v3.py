#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 pair 권위 분석 CLI — 평가 세션 원장(melon_events_v3.jsonl) → paired C−B(primary) + G−B·C−G(secondary) 보고 JSON.

  python tools/analyze_melon_v3.py --ledger DIR/melon_events_v3.jsonl --role UNSEEN|MIXED --out report.json

fail-closed: 원장이 session_end(complete=true) 로 끝나지 않으면 산출물을 만들지 않는다(`--allow-partial` 은 진행 중
모니터링용이며 산출물에 partial=true 를 박는다). 기존 산출물은 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_collect_v3 import EventLedgerV3      # noqa: E402
from payload_rl.melon_eval_v3 import analyze_pairs, stages_from_ledger  # noqa: E402
from payload_rl.melon_registry_v3 import sha256_file       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--role", required=True, choices=("MIXED", "UNSEEN"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"ERROR: {args.out} 가 이미 있다 — 덮어쓰지 않는다")
    recs = EventLedgerV3.replay(args.ledger)
    ended = [r for r in recs if r["kind"] == "session_end"]
    complete = bool(ended and ended[-1].get("complete"))
    if not complete and not args.allow_partial:
        sys.exit("ERROR: 원장이 session_end(complete=true) 로 끝나지 않았다 — 분석 산출물을 만들지 않는다 (fail-closed)")
    hdr = next((r for r in recs if r["kind"] == "session_header"), {})
    if hdr.get("role") not in (None, args.role):
        sys.exit(f"ERROR: 원장 role {hdr.get('role')} 이 --role {args.role} 과 다르다")
    stages = stages_from_ledger(recs)
    rep = analyze_pairs(stages, role=args.role, records=recs)
    rep.update({"ledger_path": os.path.abspath(args.ledger), "ledger_sha256": sha256_file(args.ledger),
                "session_complete": complete, "partial": not complete, "n_events": len(recs),
                "header": {k: hdr.get(k) for k in ("run_id", "schedule_sha256", "features", "bounds", "anchor_y", "thresholds", "provenance")}})
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=2, default=float)
    p = rep["primary"]
    if p.get("available"):
        print(f"[primary {args.role}] n_pairs={p['n_pairs']} C−B={p['estimate_m']*100:+.2f} cm  95% CI "
              f"[{p['ci95_m'][0]*100:+.2f}, {p['ci95_m'][1]*100:+.2f}]  sign-flip p={p['sign_flip_p_two_sided']:.4f}")
    else:
        print(f"[primary {args.role}] complete pair {p['n_pairs']} — 추정 불가")
    for name, c in (rep.get("arm_contrasts") or {}).items():
        if c.get("available"):
            print(f"[secondary {name}] n_pairs={c['n_pairs']} {name}={c['estimate_m']*100:+.2f} cm  95% CI "
                  f"[{c['ci95_m'][0]*100:+.2f}, {c['ci95_m'][1]*100:+.2f}]  sign-flip p={c['sign_flip_p_two_sided']:.4f}")
        else:
            print(f"[secondary {name}] 추정 불가 — {c.get('reason', 'complete pair 부족')}")
    if rep.get("arms"):
        print(f"[arms] {''.join(rep['arms'])}  per-arm action-failure orders: {rep['accounting'].get('per_arm_action_failure_orders')}")
    a = rep["accounting"]
    ce = rep.get("corridor_exceedance") or {}
    if ce.get("per_arm"):
        print(f"[corridor {ce['corridor_half_width_m']} m] " + "  ".join(
            f"{k}: {v['n_exceeded']}/{v['n_observable']}" + (f" ({v['exceedance_rate']:.0%}, max {v['max_abs_max_m']:.2f} m)" if v['n_observable'] else " (관측 없음)")
            + f" missing {v['n_missing_stats']} censor-excl {v['n_exogenous_censor_excluded']}" for k, v in ce["per_arm"].items()))
    if a.get("per_arm_action_failure_kinds"):
        print(f"[terminal kinds] {json.dumps(a['per_arm_action_failure_kinds'], ensure_ascii=False)}")
    print(f"[accounting] orders={a['n_orders']} complete={a['complete_pairs']} partial={a['partial_pairs']} "
          f"action_failure_orders={a['orders_with_action_induced_failure']} exogenous={a['n_stage_exogenous_censor']}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
