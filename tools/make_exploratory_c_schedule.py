#!/usr/bin/env python3
"""탐색적 C 물리시험의 30-cell 조건 스케줄을 **동결값 그대로** 재생성한다.

정본: `results/payload_rl/docs/exploratory_c_physical_prereg_20260901_v3.md` §5
      sha256 `7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c`

왜 도구인가 — 실행 중 사람이 순서를 정하지 않는다. 생성 규칙(seed·팔 목록·블록 구조)을 코드로
고정하고, 나온 시퀀스의 sha256 이 사전등록에 박힌 값과 **일치하지 않으면 죽는다**. 손으로 옮겨
적다 한 칸이 밀려도 알아채지 못하는 것을 막는다.

    블록마다 ["A1","A2","A3"] 를 numpy default_rng(SEED) 로 치환 → 10 블록 = 30 cell

사용:
  python tools/make_exploratory_c_schedule.py            # 검증만 (표준출력)
  python tools/make_exploratory_c_schedule.py --out <path>   # launcher 가 읽을 파일로 저장
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import exploratory_c as EXPC        # noqa: E402

# ── 사전등록 §5·§9 동결값 — 정본은 `payload_rl.exploratory_c` 한 곳이다 ──────
ARMS = EXPC.ARMS
SEED = EXPC.SEED
N_BLOCKS = EXPC.N_BLOCKS
SEQUENCE_SHA256 = EXPC.SEQUENCE_SHA256
PREREG = EXPC.PREREG_RELPATH
PREREG_SHA256 = EXPC.PREREG_SHA256


def build_blocks(seed: int = SEED, n_blocks: int = N_BLOCKS) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    return [list(rng.permutation(ARMS)) for _ in range(n_blocks)]


def sequence_sha256(flat: list[str]) -> str:
    return EXPC.sequence_sha256(flat)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="스케줄 JSON 저장 경로 (생략하면 검증만)")
    ap.add_argument("--print-flat", action="store_true",
                    help="평탄 시퀀스를 공백 구분으로 출력 (launcher 용)")
    args = ap.parse_args()

    # 상수만 대조하면 문서가 없어도·바뀌어도 그냥 성공한다 (Codex F4).
    # **실제 사전등록 bytes** 를 해시해 먼저 확인한다.
    err = EXPC.verify_prereg(ROOT)
    if err:
        sys.exit(f"ERROR: {err}")

    blocks = build_blocks()
    flat = [arm for block in blocks for arm in block]
    got = sequence_sha256(flat)
    seq_err = EXPC.verify_sequence(flat)
    if seq_err:
        sys.exit(f"ERROR: 생성된 시퀀스가 동결값과 다르다 — {seq_err}")

    # ── fail-closed: 사전등록 동결값과 다르면 진행하지 않는다 ────────────────
    if got != SEQUENCE_SHA256:
        sys.exit(f"ERROR: 시퀀스 sha256 이 사전등록 동결값과 다르다\n"
                 f"       기대 {SEQUENCE_SHA256}\n       실제 {got}\n"
                 "       생성 규칙(seed·팔 목록·블록 수)이 바뀌었다 — 계약을 먼저 고칠 것")
    counts = {a: flat.count(a) for a in ARMS}
    if len(set(counts.values())) != 1:
        sys.exit(f"ERROR: 팔별 횟수가 균형이 아니다: {counts}")
    for i, block in enumerate(blocks, 1):
        if sorted(block) != sorted(ARMS):
            sys.exit(f"ERROR: 블록 {i} 가 세 팔의 치환이 아니다: {block}")

    if args.print_flat:
        print(" ".join(flat))
        return 0

    print(f"탐색 C 조건 스케줄 (seed {SEED}, {N_BLOCKS} 블록 × {len(ARMS)}팔)")
    for i, block in enumerate(blocks, 1):
        print(f"  블록 {i:2d}: {' '.join(block)}")
    print(f"\n평탄 시퀀스: {' '.join(flat)}")
    print(f"팔별 횟수  : {counts}")
    print(f"sha256     : {got}  ← 사전등록 동결값과 일치")

    if args.out:
        payload = {
            "schema": "payload_rl/exploratory_c_schedule/1",
            "prereg": PREREG,
            "prereg_sha256": PREREG_SHA256,
            "seed": SEED,
            "arms": list(ARMS),
            "n_blocks": N_BLOCKS,
            "block_size": len(ARMS),
            "blocks": blocks,
            "sequence": flat,
            "sequence_sha256": got,
        }
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        tmp = out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
        print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
