#!/usr/bin/env python3
"""R120 오프라인 후보 선택 (사전등록 §3, 구현 게이트 T2).

정본: `results/payload_rl/docs/phase1_r120_prereg_20260825.md`

이 도구가 하는 일 — **자료를 보기 전에 고정된 절차**를 그대로 실행한다.
  1. 시간순 3분할 P(0–71) / S(72–95) / H(96–119)
  2. S 의 비-cliff 행에 **3축 A-prime DM** 적합 (β=0.5 해석적 제거·복원, signed dm,
     full rank + 잔차 df ≥ 12 아니면 underdetermined → 승격 없음)
  3. 후보 정책의 **S 상태별 결정적 행동**으로 예측보상 **중앙값** 점수 → 순위(동률 0.02,
     tiebreak = cid 사전순 최소)
  4. 자격: 상태별 행동 **전부**가 3축 S 국소 support 를 만족해야 한다
  5. 외측 밴드 coverage 보고 (기술 지표)
  6. `--open-h` 일 때만 **H 를 한 번** 열어 동결 S-DM vs 동결 S-상수의 예측 MSE 를 비교한다.
     개봉 사실을 `h_opened.json` 으로 남기고 **두 번째 개봉을 거부**한다.

H 를 열지 않는 기본 실행은 몇 번이든 안전하다. `--open-h` 는 B·C 동결 **이후** 한 번이다.

사용:
  # 후보 ckpt 로 (torch 필요)
  python tools/select_by_reward_model.py --buffer <npz> --results-dir <dir> \
      --candidate seed11=<ckpt> --candidate seed12=<ckpt>
  # 이미 계산된 상태별 행동으로 (테스트·재현용, torch 불필요)
  python tools/select_by_reward_model.py --buffer <npz> --results-dir <dir> \
      --candidate-actions seed11=<json>
  # 선택이 끝난 뒤 딱 한 번
  python tools/select_by_reward_model.py ... --winner seed11 --open-h
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.offline_selection import (  # noqa: E402
    ACTION_COST_BETA, MIN_DF_RESID, TIE_MARGIN, Candidate, coverage_bands, fit_dm,
    h_gate, non_cliff_mask, rank_candidates, s_local_support_matrix, time_ordered_split,
)

H_MARKER = "h_opened.json"


def load_buffer(path: str) -> dict:
    with np.load(os.path.expanduser(path)) as d:
        out = {k: d[k] for k in d.files}
    for k in ("states", "actions", "rewards"):
        if k not in out:
            sys.exit(f"ERROR: buffer 에 '{k}' 가 없다: {sorted(out)}")
    if "d_laterals" not in out:
        sys.exit("ERROR: buffer 에 'd_laterals' 가 없다 — cliff 식별 기준이라 필수다 "
                 "(dones 는 밴딧이라 전부 True 여서 쓸 수 없다)")
    return out


def det_actions_from_ckpt(ckpt: str, states: np.ndarray) -> np.ndarray:
    """배포 경로와 동일한 결정적 행동. torch 가 필요하다."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import torch                                    # noqa: F401  (지연 import)
    from eval_policy_response import actor_forward
    ck = torch.load(os.path.expanduser(ckpt), map_location="cpu", weights_only=False)
    det, _norm = actor_forward(ck, states)
    return np.asarray(det, dtype=float)


def parse_kv(items, label):
    out = {}
    for it in items or []:
        if "=" not in it:
            sys.exit(f"ERROR: --{label} 은 cid=값 형식이어야 한다: {it!r}")
        cid, val = it.split("=", 1)
        if cid in out:
            sys.exit(f"ERROR: cid 중복: {cid}")
        out[cid] = val
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--results-dir", required=True,
                    help="H 개봉 표식(h_opened.json)과 보고서를 쓰는 곳")
    ap.add_argument("--candidate", action="append", metavar="cid=ckpt",
                    help="후보 정책 checkpoint")
    ap.add_argument("--candidate-actions", action="append", metavar="cid=json",
                    help="상태별 행동 (n_states, 3) JSON — torch 없이 재현·테스트용")
    ap.add_argument("--tie-margin", type=float, default=TIE_MARGIN)
    ap.add_argument("--beta", type=float, default=ACTION_COST_BETA)
    ap.add_argument("--min-df", type=int, default=MIN_DF_RESID)
    ap.add_argument("--winner", default="",
                    help="--open-h 와 함께: H 에서 채점할 승자 cid")
    ap.add_argument("--h-actions", default="",
                    help="--open-h 와 함께: 승자의 **H 상태별** 행동 (n_H, 3) JSON. "
                         "ckpt 를 --candidate 로 준 경우에는 H 상태로 자동 재계산한다")
    ap.add_argument("--open-h", action="store_true",
                    help="**H 를 한 번 연다.** B·C 동결 이후에만. 두 번째 실행은 거부된다")
    ap.add_argument("--report", default="",
                    help="보고서 JSON 경로 (기본 <results-dir>/selection_report.json)")
    args = ap.parse_args()

    data = load_buffer(args.buffer)
    n = len(data["rewards"])
    sp = time_ordered_split(n)
    A = np.asarray(data["actions"], dtype=float).reshape(n, -1)[:, :3]
    R = np.asarray(data["rewards"], dtype=float).reshape(-1)
    D = np.asarray(data["d_laterals"], dtype=float).reshape(-1)
    S_states = np.asarray(data["states"], dtype=float)[sp.S]

    keep = non_cliff_mask(D[sp.S])
    fit = fit_dm(A[sp.S][keep], R[sp.S][keep], beta=args.beta, min_df=args.min_df)
    print(f"[split] n={n}  P={len(sp.P)}  S={len(sp.S)}  H={len(sp.H)}(미개봉)")
    print(f"[S-DM] 비-cliff {int(keep.sum())}/{len(sp.S)}행  rank={fit.rank} "
          f"df={fit.df_resid}  resid_sd={fit.resid_sd:.4f}"
          + (f"  ⛔ underdetermined: {fit.reason}" if fit.underdetermined else ""))

    cands = []
    for cid, ck in parse_kv(args.candidate, "candidate").items():
        cands.append(Candidate(cid, det_actions_from_ckpt(ck, S_states)))
    for cid, jp in parse_kv(args.candidate_actions, "candidate-actions").items():
        with open(os.path.expanduser(jp)) as f:
            cands.append(Candidate(cid, np.asarray(json.load(f), dtype=float)))
    if not cands:
        sys.exit("ERROR: 후보가 없다 (--candidate 또는 --candidate-actions)")

    ranking = rank_candidates(fit, cands, A[sp.S][keep], tie_margin=args.tie_margin,
                              ps_actions=A[np.r_[sp.P, sp.S]])
    cov = coverage_bands(A[:, 1])
    report = {
        "buffer": os.path.realpath(os.path.expanduser(args.buffer)),
        "n": n, "split": sp.to_dict(),
        "s_dm": fit.to_dict(),
        "s_non_cliff_rows": int(keep.sum()),
        "ranking": ranking,
        "coverage": cov,
        "tie_margin": args.tie_margin,
        "h_opened": False,
    }
    for c in ranking.get("ranked", []):
        print(f"  [rank] {c['cid']:>10}  score={c['score']:+.4f}  "
              f"dy(중앙)={c['action_median'][1]:+.5f}  자격={c['eligible']}")
    for c in ranking.get("ineligible", []):
        worst = c.get("support", {}).get("worst_action", {}).get("per_axis", {})
        bad = [ax for ax, v in worst.items() if not (v.get("inside") and v.get("dense"))]
        print(f"  [부적격] {c['cid']:>10}  score={c['score']:+.4f}  "
              f"실패축={bad or '?'}  (채점 보고만, 승격 후보 아님)")
    print(f"[순위] 승자={ranking.get('winner')}  동률={ranking.get('tie_group')}")
    print(f"[coverage] +band={cov['n_pos_band']} −band={cov['n_neg_band']} "
          f"→ {cov['verdict']} (문턱 {cov['min_count']})")

    if args.open_h:
        marker = os.path.join(os.path.expanduser(args.results_dir), H_MARKER)
        if os.path.exists(marker):
            sys.exit(f"ERROR: H 는 이미 열렸다 ({marker}). **재개봉 금지** — 사전등록 §3.3. "
                     "선택 절차를 다시 하려면 새 사전등록 버전이 필요하다")
        winner = args.winner or ranking.get("winner")
        if not winner:
            sys.exit("ERROR: 승자가 없다 — H 를 열 이유가 없다")
        wc = next((c for c in cands if c.cid == winner), None)
        if wc is None:
            sys.exit(f"ERROR: 승자 cid 를 후보에서 못 찾았다: {winner}")
        H_states = np.asarray(data["states"], dtype=float)[sp.H]
        # S 상태로 만든 행동을 H 에 그대로 쓸 수 없다 — **H 상태로 계산한 행동**이 필요하다.
        ck = parse_kv(args.candidate, "candidate").get(winner)
        if ck:
            wh = det_actions_from_ckpt(ck, H_states)
        elif args.h_actions:
            with open(os.path.expanduser(args.h_actions)) as f:
                wh = np.asarray(json.load(f), dtype=float)
        else:
            sys.exit("ERROR: H 채점에는 승자의 **H 상태별 행동**이 필요하다 — "
                     "`--candidate <cid>=<ckpt>` 로 주거나 `--h-actions <json>` 을 줄 것 "
                     "(S 상태 행동을 H 에 재사용하면 안 된다)")
        if wh.shape[0] != len(sp.H):
            sys.exit(f"ERROR: H 상태별 행동 행 수가 다르다: {wh.shape[0]} != {len(sp.H)}")
        hkeep = non_cliff_mask(D[sp.H])
        gate = h_gate(fit, R[sp.S][keep], A[sp.H][hkeep], R[sp.H][hkeep],
                      winner_h_actions=wh, s_actions=A[sp.S][keep])
        report["h_gate"] = gate
        report["h_opened"] = True
        report["h_winner"] = winner
        os.makedirs(os.path.dirname(os.path.abspath(marker)), exist_ok=True)
        with open(marker, "w") as f:
            json.dump({"winner": winner, "pass": gate.get("pass"),
                       "mse_h_dm": gate.get("mse_h_dm"),
                       "mse_h_const": gate.get("mse_h_const"),
                       "note": "H 는 한 번만 연다 (사전등록 §3.3)"}, f, indent=2,
                      ensure_ascii=False)
        print(f"[H 개봉 1회] pass={gate.get('pass')}  "
              f"MSE_DM={gate.get('mse_h_dm'):.4f} vs MSE_const={gate.get('mse_h_const'):.4f}  "
              f"support_ok={gate.get('winner_support_ok')}")
        if not gate.get("pass"):
            print("  ⛔ H 게이트 실패 — **어떤 SAC 정책도 승격하지 않는다** (사전등록 §3.4). "
                  "1D 2차 argmax 를 C 자리 baseline 으로 승격하고 그 사실을 결과에 명시할 것")

    out = args.report or os.path.join(os.path.expanduser(args.results_dir),
                                      "selection_report.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, sort_keys=True)
    print(f"[보고서] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
