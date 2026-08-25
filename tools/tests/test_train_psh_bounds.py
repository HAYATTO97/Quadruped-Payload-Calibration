#!/usr/bin/env python3
"""T1 회귀 — psh 학습 경로가 **P-only** action bounds 를 쓴다 (F1, Codex 조건 7).

15,000 update 를 돌리지 않는다. `train_offline_sac` 를 **spy 로 가로채** `main()` 이 넘기는
`buffer_data` 를 붙잡고, 그것이 P(0–71)뿐이며 **H 행만 극단으로 바꿔도 불변**임을 확인한다.

왜 이 테스트인가: `bd08997` 은 `train_val_split(mode="psh")` 가 P·S 만 돌려주는 것만 보고
"H 는 어디에도 없다" 고 적었다. 그런데 `main()` 이 전체 `data` 를 `buffer_data` 로 넘겨
`_action_bounds_from_data` 가 **H 포함 120행**에서 action scale/bias 를 만들었다
(Codex `20260825_193212` F1). action scale 은 actor 출력과 checkpoint 를 바꾼다.

검사 항목:
  1. psh: `buffer_data` 행 수 = 72, 값이 P 블록과 정확히 같다
  2. **H 행만 ±0.5 로 바꿔도** 넘겨지는 bounds 자료가 동일하다
  3. psh 에서 early stop·`--require-beat-baseline` 은 거부된다
  4. 비-psh(temporal)에서는 기존 동작(전체 buffer)이 유지된다
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl import train as T  # noqa: E402
from payload_rl.offline_selection import time_ordered_split  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  → {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def make_npz(path: str, h_extreme: float | None = None, n: int = 120) -> np.ndarray:
    rng = np.random.default_rng(4)
    A = rng.uniform([-0.04, -0.06, -2.0], [0.04, 0.06, 2.0], size=(n, 3))
    if h_extreme is not None:
        A[96:, :] = h_extreme                     # H 행만 극단값
    np.savez(path, states=rng.normal(size=(n, 35)).astype(np.float32),
             actions=A.astype(np.float32),
             rewards=rng.normal(size=n).astype(np.float32),
             next_states=rng.normal(size=(n, 35)).astype(np.float32),
             dones=np.ones(n, dtype=np.float32),
             d_laterals=np.abs(rng.normal(0.1, 0.02, n)).astype(np.float32))
    return A


def run_main(npz: str, out_dir: str, split: str = "psh", extra=None):
    """`main()` 을 spy 와 함께 돌린다. 반환: 가로챈 `buffer_data`."""
    captured = {}

    def spy(args, buffer_data, train_data, val_data):
        captured["bounds"] = {k: np.array(v) for k, v in buffer_data.items()}
        captured["train_n"] = len(train_data["rewards"])
        captured["val_n"] = len(val_data["rewards"])
        return None

    real = T.train_offline_sac
    T.train_offline_sac = spy
    argv = sys.argv
    sys.argv = ["train.py", "--mode", "offline_sac", "--buffer", npz,
                "--hidden", "128", "--steps", "1", "--patience", "0",
                "--val-split", split, "--ckpt-dir", out_dir, "--log-dir", out_dir,
                *(extra or [])]
    try:
        T.main()
        rc = 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if isinstance(e.code, str):
            captured["exit_msg"] = e.code
    finally:
        T.train_offline_sac = real
        sys.argv = argv
    captured["rc"] = rc
    return captured


def main() -> int:
    sp = time_ordered_split(120)
    print("1) psh — bounds 자료가 P(0–71) 뿐이다")
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "b.npz")
        A = make_npz(npz)
        cap = run_main(npz, td)
        check(cap["rc"] == 0, "main 정상 종료(spy)", f"rc={cap['rc']} {cap.get('exit_msg','')}")
        got = cap["bounds"]["actions"]
        check(got.shape[0] == len(sp.P) == 72, "bounds 자료 72행", str(got.shape))
        check(np.allclose(got, A[sp.P]), "**P 블록과 정확히 같다**")
        check(cap["train_n"] == 72 and cap["val_n"] == 24, "train=P / val=S",
              f"{cap['train_n']}/{cap['val_n']}")
        check(not np.allclose(got[:, 0].max(), A[:, 0].max())
              or got.shape[0] != A.shape[0], "전체 buffer 가 아니다")

    print("\n2) H 만 극단으로 바꿔도 bounds 자료 불변 (F1 회귀)")
    with tempfile.TemporaryDirectory() as td:
        n1, n2 = os.path.join(td, "a.npz"), os.path.join(td, "b.npz")
        A1 = make_npz(n1)
        A2 = make_npz(n2, h_extreme=+0.5)          # H 24행을 모두 +0.5 (상자 밖)
        check(np.allclose(A1[sp.P], A2[sp.P]) and not np.allclose(A1[sp.H], A2[sp.H]),
              "두 자료는 P 가 같고 H 만 다르다")
        c1 = run_main(n1, td)
        c2 = run_main(n2, td)
        check(np.allclose(c1["bounds"]["actions"], c2["bounds"]["actions"]),
              "**H 극단값이 bounds 자료를 바꾸지 않는다**")
        lo1, hi1 = T._action_bounds_from_data(c1["bounds"]["actions"])
        lo2, hi2 = T._action_bounds_from_data(c2["bounds"]["actions"])
        check(np.allclose(lo1, lo2) and np.allclose(hi1, hi2),
              "따라서 action bounds(→ scale·bias·checkpoint)도 불변",
              f"hi={np.asarray(hi1).round(4).tolist()}")
        lo_all, hi_all = T._action_bounds_from_data(A2)
        check(not np.allclose(hi2, hi_all),
              "전체 buffer 로 계산하면 달라진다 (이전 판의 누출 경로)",
              f"P-only {np.asarray(hi2).round(3).tolist()} vs 전체 "
              f"{np.asarray(hi_all).round(3).tolist()}")

    print("\n3) psh 는 승격 자유도를 거부한다")
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "b.npz")
        make_npz(npz)
        c = run_main(npz, td, extra=["--patience", "10"])
        check(c["rc"] != 0 and "early stop" in str(c.get("exit_msg", "")),
              "early stop 거부", str(c.get("exit_msg", ""))[:40])
        c2 = run_main(npz, td, extra=["--require-beat-baseline"])
        check(c2["rc"] != 0 and "require-beat-baseline" in str(c2.get("exit_msg", "")),
              "--require-beat-baseline 거부", str(c2.get("exit_msg", ""))[:44])

    print("\n4) psh 가 아니면 기존 동작 (전체 buffer)")
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "b.npz")
        A = make_npz(npz)
        c = run_main(npz, td, split="temporal")
        check(c["rc"] == 0 and c["bounds"]["actions"].shape[0] == 120,
              "temporal 은 전체 120행을 넘긴다 (레거시 보존)",
              str(c["bounds"]["actions"].shape))

    print("\n5) R120 계약 — psh 는 120행이 아니면 거부")
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "b.npz")
        make_npz(npz, n=100)
        c = run_main(npz, td)
        check(c["rc"] != 0 and "R120" in str(c.get("exit_msg", "")),
              "100행 psh 거부", str(c.get("exit_msg", ""))[:40])

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_train_psh_bounds")
    sys.exit(main())
