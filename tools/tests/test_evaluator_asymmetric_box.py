#!/usr/bin/env python3
"""x±0.04 / y±0.06 비대칭 탐색 상자에서 평가기가 옳은 반폭을 쓰는지 검증한다.

왜 필요한가 (2026-08-24 감사):
  `eval_policy_response.py --box-half` 기본값은 **0.04 대칭 가정**이다. 축을 분리한
  ckpt(`action_scale = [0.04, 0.06, 2.0]`)를 그 기본값으로 채점하면
    - `box_edge_frac` 이 |dy| > 0.04 를 "경계" 로 오판한다 (실제 경계는 0.06)
    - `q_sweep` 격자가 ±0.04 만 훑어 **새로 넓힌 [0.04, 0.06] 구간을 아예 안 본다**
  실측: 같은 ckpt 가 box_half 0.04 에서 edge 1.0, ckpt 실제 상자에서 0.0 이었다.

검사 항목:
  1. `--box-half` 음수 sentinel 이 ckpt `action_scale[1]`(y) 을 읽는다
  2. 비대칭 ckpt(y=0.06)에서 반폭이 0.06 이 되고 x(0.04) 를 쓰지 않는다
  3. 양수는 그대로 쓰고 `box_half_source` 가 구분된다
  4. `0` 과 상한 초과는 fail-closed 로 거부한다 (sentinel 은 음수만)
  5. q_sweep 격자가 그 반폭까지 뻗는다 (새 구간을 훑는다)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
EVAL = os.path.join(PROJ, "tools", "eval_policy_response.py")

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def _make_ckpt(path: str, scale, state_dim: int = 4, hidden: int = 8, dy_norm: float = -0.9):
    """dy 의 tanh 출력이 `dy_norm` 으로 고정된 최소 ckpt 를 만든다."""
    g = torch.Generator().manual_seed(0)
    sd = {
        "net.0.weight": torch.zeros(hidden, state_dim),
        "net.0.bias": torch.ones(hidden),
        "net.2.weight": torch.zeros(hidden, hidden),
        "net.2.bias": torch.ones(hidden),
        "mean_head.weight": torch.zeros(3, hidden),
        "mean_head.bias": torch.tensor([0.0, float(np.arctanh(dy_norm)), 0.0]),
    }
    # q_sweep(--sweep-xm buffer) 는 critic 을 부른다 — 최소 twin Q 를 같이 넣는다.
    # 입력 차원은 state_dim + action_dim 이고 critic_min 은 net.{0,2,4} 를 읽는다.
    cin = state_dim + 3
    csd = {}
    for q in ("q1", "q2"):
        csd[f"{q}.0.weight"] = torch.zeros(hidden, cin)
        csd[f"{q}.0.bias"] = torch.ones(hidden)
        csd[f"{q}.2.weight"] = torch.zeros(hidden, hidden)
        csd[f"{q}.2.bias"] = torch.ones(hidden)
        csd[f"{q}.4.weight"] = torch.zeros(1, hidden)
        csd[f"{q}.4.bias"] = torch.zeros(1)
    ck = {
        "actor": sd,
        "critic": csd,
        "action_scale": torch.tensor(scale, dtype=torch.float32),
        "action_bias": torch.zeros(3),
        "arch": {"hidden": hidden, "state_dim": state_dim, "action_dim": 3},
        "entropy_coords": "normalized",
        "update_count": 1,
    }
    torch.save(ck, path)
    _ = g


def _run(ckpt: str, buf: str, box_half: str, out: str, sweep: str = "none"):
    r = subprocess.run(
        [sys.executable, EVAL, "--ckpt", ckpt, "--buffer", buf, "--states", "all",
         "--sweep-xm", sweep, "--box-half", box_half, "--out-json", out],
        capture_output=True, text=True)
    return r


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="evalbox_")
    buf = os.path.join(tmp, "b.npz")
    n, sd = 40, 4
    rng = np.random.RandomState(0)
    acts = np.column_stack([rng.uniform(-0.04, 0.04, n),
                            rng.uniform(-0.06, 0.06, n),
                            rng.uniform(-2.0, 2.0, n)]).astype(np.float32)
    np.savez(buf, states=rng.randn(n, sd).astype(np.float32), actions=acts,
             rewards=rng.randn(n).astype(np.float32),
             next_states=np.zeros((n, sd), np.float32),
             dones=np.ones(n, bool), d_laterals=np.abs(rng.randn(n)) * 0.1)

    ASym = [0.04, 0.06, 2.0]
    ck_a = os.path.join(tmp, "asym.pt"); _make_ckpt(ck_a, ASym)

    print("1) 음수 sentinel 이 ckpt action_scale[1] 을 읽는다")
    o = os.path.join(tmp, "s.json")
    r = _run(ck_a, buf, "-1", o, sweep="buffer")
    check(r.returncode == 0, "sentinel 실행 성공", r.stderr.strip()[-120:])
    if r.returncode == 0:
        j = json.load(open(o))
        # ckpt 는 float32 라 0.06 이 0.059999998 로 왕복한다 — float32 허용오차를 쓴다
        check(abs(j["box_half_m"] - 0.06) < 1e-6,
              "반폭이 y 축 0.06 이다", f"{j['box_half_m']}")
        check(abs(j["box_half_m"] - 0.04) > 1e-6,
              "x 축 0.04 를 쓰지 않는다")
        check(j["box_half_source"] == "ckpt_action_scale_y",
              "box_half_source = ckpt_action_scale_y")
        print("\n5) q_sweep 격자가 새 구간까지 뻗는다")
        g = j["q_sweep"]["grid"]
        check(abs(g[0] + 0.06) < 1e-6 and abs(g[-1] - 0.06) < 1e-6,
              "격자가 ±0.06 까지 뻗는다", f"[{g[0]:.4f}, {g[-1]:.4f}]")
        check(max(abs(x) for x in g) > 0.04 + 1e-6,
              "±0.04 를 넘어 새로 넓힌 구간을 훑는다")

    print("\n2) 대칭 기본값 0.04 로 채점하면 경계 판정이 달라진다 (오판 재현)")
    o4 = os.path.join(tmp, "s04.json")
    r4 = _run(ck_a, buf, "0.04", o4)
    check(r4.returncode == 0, "0.04 실행 성공")
    if r4.returncode == 0 and r.returncode == 0:
        j4 = json.load(open(o4)); j6 = json.load(open(o))
        check(j4["box_edge_frac"] == 1.0,
              "0.04 기준에서는 경계 100% 로 보인다", f"{j4['box_edge_frac']}")
        check(j6["box_edge_frac"] == 0.0,
              "실제 상자(0.06) 기준에서는 경계 0% 다", f"{j6['box_edge_frac']}")
        check(j4["box_half_source"] == "cli", "양수는 cli 로 표기된다")

    print("\n3) 포화율은 상자와 무관하게 tanh 기준이다 (교차 확인)")
    if r4.returncode == 0 and r.returncode == 0:
        check(json.load(open(o4))["saturation_frac"] == json.load(open(o))["saturation_frac"],
              "saturation_frac 이 반폭에 무관하다")

    print("\n4) fail-closed: 0 과 상한 초과는 거부, sentinel 은 음수만")
    for bad in ("0", "0.5", "1.0"):
        rb = _run(ck_a, buf, bad, os.path.join(tmp, "x.json"))
        check(rb.returncode != 0, f"--box-half {bad} 거부", f"rc={rb.returncode}")
    rneg = _run(ck_a, buf, "-5.0", os.path.join(tmp, "n.json"))
    check(rneg.returncode == 0, "다른 음수도 sentinel 로 동작한다")

    # (구 6절 제거) meta 계약은 정적 문자열 검색이 아니라
    # `tools/tests/test_session_contract.py` 가 **실제 반환 값**을 검사한다.
    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_evaluator_asymmetric_box")
    sys.exit(main())
