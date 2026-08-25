#!/usr/bin/env python3
"""R120 오프라인 후보 선택 (사전등록 §3, 구현 게이트 T2).

정본: `results/payload_rl/docs/phase1_r120_prereg_20260825.md`

절차는 **자료를 보기 전에 고정**돼 있고 이 도구는 그것을 그대로 실행한다.
  1. R120 계약 검사(정확히 120행·3축·유한값) + 시간순 3분할 P(0–71)/S(72–95)/H(96–119)
  2. S 비-cliff 행에 3축 A-prime DM (β=0.5 고정, signed dm, full rank + df ≥ 12)
  3. 후보의 **S 상태별 결정적 행동**으로 예측보상 **중앙값** 순위
     (동률 0.02 · tiebreak = **seed 번호 최소**)
  4. 자격: 상태별 행동 **전부**가 3축 S 국소 support 를 만족 (세 축 모두 fail-closed)
  5. 외측 밴드 coverage 보고
  6. `--open-h` 로 **H 를 한 번**: 동결 S-DM vs 동결 S-상수의 H 예측 MSE 비교

동결 계약 (2026-08-25, Codex `20260825_193212` F3·F4 반영)
  - 후보는 정확히 `seed11/seed12/seed13` 세 개여야 하고, 각 ckpt 는 hidden 128 ·
    update_count 15000 · normalized entropy · **final checkpoint**(`_best` 금지)여야 한다.
  - `tie_margin`·`beta`·`min_df` 는 **CLI 로 바꿀 수 없다** (동결 상수).
  - H 개봉은 buffer+사전등록 hash 로 만든 **전역 claim**(`O_CREAT|O_EXCL`)을 H 배열 접근
    **전에** 잡는다. results_dir 을 바꿔도 재개봉되지 않는다.
  - 순위 승자만 H 에 넣는다. `--winner` 는 **확인용**이며 다르면 거부한다.
  - H 가 열린 뒤에는 비-H 실행이 보고서를 덮어쓰지 못한다.
  - torch 없는 `--test-only-candidate-actions` 는 **격리 경로**다 — production artifact 를
    만들지 않고 `--open-h` 도 거부한다.

사용:
  python tools/select_by_reward_model.py --buffer <npz> --results-dir <dir> \
      --candidate seed11=<ckpt> --candidate seed12=<ckpt> --candidate seed13=<ckpt>
  # 선택이 끝난 뒤 딱 한 번
  python tools/select_by_reward_model.py ... --open-h
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.offline_selection import (  # noqa: E402
    ACTION_COST_BETA, MIN_DF_RESID, TIE_MARGIN, Candidate, assert_r120_buffer,
    cid_sort_key, coverage_bands, fit_dm, h_gate, non_cliff_mask, rank_candidates,
    time_ordered_split,
)

# ── 동결 계약 (CLI 로 바꿀 수 없다) ────────────────────────────────────────────
PREREG = os.path.join(ROOT, "results", "payload_rl", "docs",
                      "phase1_r120_prereg_20260825.md")
# 후보 식별의 **권위는 training manifest 의 seed** 다. cid·파일명은 증거가 아니다
# (Codex `20260825_202325` 조건 4).
PREREGISTERED_SEEDS = (11, 12, 13)
PREREGISTERED_CIDS = tuple(f"seed{n}" for n in PREREGISTERED_SEEDS)
# manifest exact-match 기대값. 하나라도 다르면 후보가 아니다.
MANIFEST_REQUIRED = {
    "mode": "offline_sac",
    "steps": 15000,
    "gamma": 0.0,
    "hidden": 128,
    "entropy_coords": "normalized",
    "val_split": "psh",
    "bounds_rows": 72,            # P-only action bounds
    "reward_clip": 0.0,           # 클리핑 금지
    "patience": 0,                # early stop 금지
    "require_beat_baseline": False,
    "obs_whiten": False,
}
CKPT_REQUIRED = {"hidden": 128, "update_count": 15000, "entropy_coords": "normalized"}
# claim·원장은 **저장소 안 고정 경로**다. 환경변수·CLI 로 바꿀 수 없다 —
# 경로를 바꿀 수 있으면 claim 이 우회되어 H 를 두 번 열 수 있다
# (Codex `20260825_200200` F4(a) 재현). 테스트는 CLI 가 아니라 `run_selection()` 에
# 임시 경로를 주입해 격리한다.
CLAIM_DIR = os.path.join(ROOT, "results", "payload_rl", "docs", "h_claims")
LEDGER = os.path.join(ROOT, "results", "payload_rl", "docs", "h_open_ledger.jsonl")
# 사전등록 정본 hash 잠금. 문서를 고치면 이 상수도 **의도적으로** 갱신해야 한다(= 버전 잠금).
# 빈 문자열이면 "hash 를 아직 못 박았다" 는 뜻이고, 그 상태에서는 H 개봉을 거부한다.
PREREG_SHA256 = "03504d3ff66cff5ad0014982cbae2f42fa61f4f10b451eb43240f03524e0d9b9"
PRE_H_MANIFEST = "pre_h_manifest.json"
H_RESULT = "h_result.json"
REPORT = "selection_report.json"
TEST_REPORT = "selection_report.test_only.json"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(os.path.expanduser(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def claim_key(buffer_sha: str, prereg_sha: str) -> str:
    """H 개봉 claim 키 — **buffer + 사전등록** 내용으로만 정한다.

    results_dir 에 묶으면 새 디렉토리에서 같은 H 를 다시 열 수 있다 (F4).
    """
    return hashlib.sha256((buffer_sha + ":" + prereg_sha).encode()).hexdigest()[:16]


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


def validate_ckpt(cid: str, path: str, *, buffer_sha: str, prereg_sha: str) -> dict:
    """후보 checkpoint 를 **training manifest exact match** 로 검증한다 (F3).

    ckpt 내부 manifest 와 sidecar `<ckpt>.manifest.json` 이 **같은 hash** 를 가져야 하고,
    학습 계약(mode·gamma·steps·split·bounds_rows·reward_clip·patience·baseline·hidden·
    entropy)과 **buffer/사전등록 SHA** 가 모두 맞아야 한다. cid·파일명은 증거가 아니다.
    """
    import torch
    sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
    from payload_rl.agent import manifest_sha256
    if "_best" in os.path.basename(path):
        sys.exit(f"ERROR: {cid}: `_best` checkpoint 는 승격 경로가 아니다 — "
                 "final checkpoint 만 채점한다 (사전등록 §3)")
    ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    arch = ck.get("arch", {}) or {}
    got = {
        "hidden": int(arch.get("hidden", -1)),
        "update_count": int(ck.get("update_count", -1)),
        "entropy_coords": ck.get("entropy_coords", "real (키 없음)"),
    }
    bad = {k: got[k] for k, want in CKPT_REQUIRED.items() if got[k] != want}
    if bad:
        sys.exit(f"ERROR: {cid}: checkpoint 계약 위반 {bad} (기대 {CKPT_REQUIRED})")

    man = ck.get("training_manifest")
    man_sha = ck.get("training_manifest_sha256")
    if not man or not man_sha:
        sys.exit(f"ERROR: {cid}: ckpt 에 training_manifest 가 없다 — 학습 provenance 없이는 "
                 "후보로 쓸 수 없다 (F3). `train.py` 를 갱신해 다시 학습할 것")
    if manifest_sha256(man) != man_sha:
        sys.exit(f"ERROR: {cid}: ckpt 내부 manifest hash 가 내용과 다르다")
    side_path = os.path.expanduser(path) + ".manifest.json"
    if not os.path.exists(side_path):
        sys.exit(f"ERROR: {cid}: sidecar manifest 가 없다: {side_path}")
    with open(side_path) as f:
        side = json.load(f)
    if side.get("training_manifest_sha256") != man_sha or side.get("training_manifest") != man:
        sys.exit(f"ERROR: {cid}: sidecar manifest 가 ckpt 내부와 다르다")
    mismatch = {k: (man.get(k), want) for k, want in MANIFEST_REQUIRED.items()
                if man.get(k) != want}
    if mismatch:
        sys.exit(f"ERROR: {cid}: training manifest 계약 위반 (실제, 기대) {mismatch}")
    if man.get("buffer_sha256") != buffer_sha:
        sys.exit(f"ERROR: {cid}: 학습 buffer 가 이 selector 의 buffer 와 다르다 "
                 f"({str(man.get('buffer_sha256'))[:12]}… vs {buffer_sha[:12]}…)")
    if man.get("prereg_sha256") != prereg_sha:
        sys.exit(f"ERROR: {cid}: 학습 시 사전등록 hash 가 현재 정본과 다르다 "
                 f"({str(man.get('prereg_sha256'))[:12]}… vs {prereg_sha[:12]}…)")
    seed = man.get("seed")
    if seed not in PREREGISTERED_SEEDS:
        sys.exit(f"ERROR: {cid}: manifest seed={seed} 가 사전등록 seed "
                 f"{list(PREREGISTERED_SEEDS)} 에 없다")
    if cid != f"seed{seed}":
        sys.exit(f"ERROR: cid={cid} 가 manifest seed={seed} 와 어긋난다 — 라벨과 실제 학습이 "
                 "다르면 후보 식별이 무의미하다")
    return {"path": os.path.realpath(os.path.expanduser(path)),
            "sha256": sha256_file(path), "manifest_sha256": man_sha,
            "seed": int(seed), "training_manifest": man, **got}


def main() -> int:
    """CLI 진입점 — **고정 경로만** 쓴다. 경로 주입은 `run_selection()` 의 테스트 경로다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--candidate", action="append", metavar="cid=ckpt",
                    help=f"후보 checkpoint. production 은 정확히 {list(PREREGISTERED_CIDS)}")
    ap.add_argument("--test-only-candidate-actions", action="append", metavar="cid=json",
                    help="torch 없는 **격리 경로**: 상태별 행동 JSON. production artifact 를 "
                         "만들지 않고 --open-h 도 거부한다")
    ap.add_argument("--h-actions", default="",
                    help="--open-h 와 함께(격리 경로 아님): 승자의 H 상태별 행동 JSON. "
                         "ckpt 를 준 경우 H 상태로 자동 재계산한다")
    ap.add_argument("--winner", default="",
                    help="확인용. 동결 순위 승자와 다르면 거부한다 (override 아님)")
    ap.add_argument("--open-h", action="store_true",
                    help="**H 를 한 번 연다.** 전역 claim 으로 재개봉을 막는다")
    args = ap.parse_args()
    return run_selection(args, claim_dir=CLAIM_DIR, ledger_path=LEDGER,
                         prereg=PREREG, prereg_sha=PREREG_SHA256)


def run_selection(args, *, claim_dir: str, ledger_path: str, prereg: str,
                  prereg_sha: str) -> int:
    """선택 절차 본체. 경로는 **주입 인자**로만 바뀐다 (CLI·환경변수로는 못 바꾼다).

    `prereg_sha` 가 비어 있으면 사전등록 hash 를 못 박은 상태이므로 H 개봉을 거부한다.
    """

    # ── 입력·계약 검사 ────────────────────────────────────────────────────
    data = load_buffer(args.buffer)
    err = assert_r120_buffer(data)                       # F2
    if err:
        sys.exit(f"ERROR: R120 계약 위반 — {err}")
    n = len(data["rewards"])
    sp = time_ordered_split(n)
    A = np.asarray(data["actions"], dtype=float)[:, :3]
    R = np.asarray(data["rewards"], dtype=float).reshape(-1)
    D = np.asarray(data["d_laterals"], dtype=float).reshape(-1)
    S_states = np.asarray(data["states"], dtype=float)[sp.S]

    buffer_sha = sha256_file(args.buffer)
    if not os.path.exists(prereg):
        sys.exit(f"ERROR: 사전등록 정본이 없다: {prereg} — 경로를 바꿀 수 없다")
    prereg_actual = sha256_file(prereg)
    if prereg_sha and prereg_actual != prereg_sha:
        sys.exit(f"ERROR: 사전등록 hash 불일치 — 기대 {prereg_sha[:12]}… / "
                 f"실제 {prereg_actual[:12]}…. 문서를 고쳤다면 잠금 상수를 함께 갱신할 것")
    key = claim_key(buffer_sha, prereg_actual)
    claim_path = os.path.join(claim_dir, f"{key}.claim")

    ck_meta = parse_kv(args.candidate, "candidate")
    test_actions = parse_kv(args.test_only_candidate_actions,
                            "test-only-candidate-actions")
    if ck_meta and test_actions:
        sys.exit("ERROR: production(--candidate) 과 격리 경로를 섞을 수 없다")
    production = bool(ck_meta)
    if not ck_meta and not test_actions:
        sys.exit("ERROR: 후보가 없다 (--candidate 또는 --test-only-candidate-actions)")

    cands, meta = [], {}
    if production:
        if tuple(sorted(ck_meta, key=cid_sort_key)) != PREREGISTERED_CIDS:
            sys.exit(f"ERROR: 후보 집합이 사전등록과 다르다: {sorted(ck_meta)} "
                     f"(기대 {list(PREREGISTERED_CIDS)})")
        for cid in sorted(ck_meta, key=cid_sort_key):
            meta[cid] = validate_ckpt(cid, ck_meta[cid], buffer_sha=buffer_sha,
                                      prereg_sha=prereg_actual)
            cands.append(Candidate(cid, det_actions_from_ckpt(ck_meta[cid], S_states)))
    else:
        print("[격리 경로] --test-only-candidate-actions — production artifact 를 만들지 "
              "않고 --open-h 도 거부한다")
        for cid, jp in test_actions.items():
            with open(os.path.expanduser(jp)) as f:
                act = np.asarray(json.load(f), dtype=float)
            if act.shape != (len(sp.S), 3):
                sys.exit(f"ERROR: {cid}: 상태별 행동이 ({len(sp.S)}, 3) 이어야 한다: "
                         f"{act.shape}")
            meta[cid] = {"test_only_actions": os.path.realpath(os.path.expanduser(jp)),
                         "sha256": sha256_file(jp)}
            cands.append(Candidate(cid, act))

    rdir = os.path.expanduser(args.results_dir)
    os.makedirs(rdir, exist_ok=True)

    # H 가 이미 열렸으면 비-H 실행이 산출물을 덮어쓰지 못한다 (F4)
    if not args.open_h and production and os.path.exists(claim_path):
        sys.exit(f"ERROR: 이 buffer+사전등록 조합의 H 는 이미 claim 됐다 ({claim_path}). "
                 "비-H 실행이 산출물을 덮어쓰지 않는다 — 보고서를 다시 만들려면 새 "
                 "사전등록 버전이 필요하다")

    # ── S-DM 적합 (동결 상수) ─────────────────────────────────────────────
    keep = non_cliff_mask(D[sp.S])
    fit = fit_dm(A[sp.S][keep], R[sp.S][keep], beta=ACTION_COST_BETA,
                 min_df=MIN_DF_RESID)
    print(f"[split] n={n}  P={len(sp.P)}  S={len(sp.S)}  H={len(sp.H)}(미개봉)")
    print(f"[S-DM] 비-cliff {int(keep.sum())}/{len(sp.S)}행  rank={fit.rank} "
          f"df={fit.df_resid}  resid_sd={fit.resid_sd:.4f}  β={ACTION_COST_BETA}(동결)"
          + (f"  ⛔ underdetermined: {fit.reason}" if fit.underdetermined else ""))

    # ⚠ pre-H 단계는 **P∪S 인덱스만** 만진다. 전체 buffer coverage 는 H 행을 읽으므로
    #   원자 claim 이후(post-H)로 옮겼다 — H 내용이 pre-H 보고서를 바꾸면 §3.3 위반이다
    #   (Codex `20260825_200200` F4(b) 재현: H 부호만 바꿔 coverage 39/21 ↔ 23/40).
    ranking = rank_candidates(fit, cands, A[sp.S][keep], tie_margin=TIE_MARGIN,
                              ps_actions=A[np.r_[sp.P, sp.S]])
    for c in ranking.get("ranked", []):
        print(f"  [rank] {c['cid']:>10}  score={c['score']:+.4f}  "
              f"dy(중앙)={c['action_median'][1]:+.5f}")
    for c in ranking.get("ineligible", []):
        worst = c.get("support", {}).get("worst_action", {}).get("per_axis", {})
        bad = [ax for ax, v in worst.items() if not (v.get("inside") and v.get("dense"))]
        print(f"  [부적격] {c['cid']:>10}  score={c['score']:+.4f}  실패축={bad or '?'}")
    print(f"[순위] 승자={ranking.get('winner')}  동률={ranking.get('tie_group')} "
          f"(tie_margin={TIE_MARGIN} 동결, tiebreak=seed 번호)")

    manifest = {
        "prereg": {"path": prereg, "sha256": prereg_actual,
                    "sha_locked": bool(prereg_sha)},
        "buffer": {"path": os.path.realpath(os.path.expanduser(args.buffer)),
                   "sha256": buffer_sha},
        "claim_key": key,
        "production": production,
        "frozen_constants": {"tie_margin": TIE_MARGIN, "beta": ACTION_COST_BETA,
                             "min_df_resid": MIN_DF_RESID,
                             "preregistered_cids": list(PREREGISTERED_CIDS)},
        "candidates": meta,
        "split": sp.to_dict(),
        "s_dm": fit.to_dict(),
        "s_non_cliff_rows": int(keep.sum()),
        "ranking": ranking,
        "coverage": None,          # post-H 에서만 채운다 (F4(b))
        "created_at": time.time(),
    }
    if production:
        with open(os.path.join(rdir, PRE_H_MANIFEST), "w") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False, sort_keys=True)

    report = dict(manifest, h_opened=False)

    # ── H 개봉 1회 (원자적 claim → H 접근 → finalize) ──────────────────────
    if args.open_h:
        if not production:
            sys.exit("ERROR: 격리 경로(--test-only-candidate-actions)에서는 H 를 열 수 없다")
        winner = ranking.get("winner")
        if not winner:
            sys.exit("ERROR: 동결 순위에 승자가 없다 — H 를 열 이유가 없다")
        if args.winner and args.winner != winner:
            sys.exit(f"ERROR: --winner={args.winner} 가 동결 순위 승자({winner})와 다르다 — "
                     "override 는 허용하지 않는다")
        if not prereg_sha:
            sys.exit("ERROR: 사전등록 hash 잠금 상수가 비어 있다 — H 를 열 수 없다. "
                     "`PREREG_SHA256` 을 정본 hash 로 박고 커밋할 것")
        os.makedirs(claim_dir, exist_ok=True)
        try:
            fd = os.open(claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            sys.exit(f"ERROR: H 는 이미 claim 됐다 ({claim_path}). **재개봉 금지** — "
                     "사전등록 §3.3. 다시 하려면 새 사전등록 버전이 필요하다")
        with os.fdopen(fd, "w") as f:                 # H 접근 **전에** claim 을 확정한다
            json.dump({"state": "claimed", "winner": winner, "claim_key": key,
                       "buffer_sha256": buffer_sha, "prereg_sha256": prereg_actual,
                       "results_dir": rdir, "claimed_at": time.time()},
                      f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        state, gate = "failed", None
        try:
            H_states = np.asarray(data["states"], dtype=float)[sp.H]
            ck = ck_meta.get(winner)
            if ck:
                wh = det_actions_from_ckpt(ck, H_states)
            elif args.h_actions:
                with open(os.path.expanduser(args.h_actions)) as f:
                    wh = np.asarray(json.load(f), dtype=float)
            else:
                raise SystemExit("ERROR: 승자의 H 상태별 행동이 필요하다 "
                                 "(--candidate 또는 --h-actions)")
            if wh.shape != (len(sp.H), 3):
                raise SystemExit(f"ERROR: H 행동이 ({len(sp.H)}, 3) 이어야 한다: {wh.shape}")
            hkeep = non_cliff_mask(D[sp.H])
            gate = h_gate(fit, R[sp.S][keep], A[sp.H][hkeep], R[sp.H][hkeep],
                          winner_h_actions=wh, s_actions=A[sp.S][keep])
            state = "finalized"
        finally:
            with open(claim_path, "w") as f:          # claimed → finalized/failed
                json.dump({"state": state, "winner": winner, "claim_key": key,
                           "buffer_sha256": buffer_sha, "prereg_sha256": prereg_actual,
                           "results_dir": rdir,
                           "pass": (gate or {}).get("pass"),
                           "mse_h_dm": (gate or {}).get("mse_h_dm"),
                           "mse_h_const": (gate or {}).get("mse_h_const"),
                           "finalized_at": time.time(),
                           "note": "H 는 한 번만 연다 (사전등록 §3.3)"},
                          f, indent=2, ensure_ascii=False)
            with open(ledger_path, "a") as f:         # append-only 전역 원장
                f.write(json.dumps({"claim_key": key, "state": state, "winner": winner,
                                    "buffer_sha256": buffer_sha,
                                    "prereg_sha256": prereg_actual, "results_dir": rdir,
                                    "pass": (gate or {}).get("pass"),
                                    "at": time.time()}, ensure_ascii=False) + "\n")
        # claim 이후에만 전체 R120 coverage 를 계산·기록한다 (기술 지표, 순위를 바꾸지 않는다)
        cov = coverage_bands(A[:, 1])
        report["coverage"] = cov
        print(f"[coverage] +band={cov['n_pos_band']} −band={cov['n_neg_band']} "
              f"→ {cov['verdict']} (문턱 {cov['min_count']}, **claim 이후 계산**)")
        report["h_gate"] = gate
        report["h_opened"] = True
        report["h_winner"] = winner
        with open(os.path.join(rdir, H_RESULT), "w") as f:
            json.dump({"winner": winner, "gate": gate, "claim_key": key},
                      f, indent=2, ensure_ascii=False)
        print(f"[H 개봉 1회] pass={gate.get('pass')}  "
              f"MSE_DM={gate.get('mse_h_dm'):.4f} vs MSE_const={gate.get('mse_h_const'):.4f}  "
              f"support_ok={gate.get('winner_support_ok')}  claim={claim_path}")
        if not gate.get("pass"):
            print("  ⛔ H 게이트 실패 — **어떤 SAC 정책도 승격하지 않는다** (사전등록 §3.4). "
                  "1D 2차 argmax 를 C 자리 baseline 으로 승격하고 결과에 명시할 것")

    out = os.path.join(rdir, REPORT if production else TEST_REPORT)
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, sort_keys=True)
    print(f"[보고서] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
