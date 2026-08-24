#!/usr/bin/env python3
"""엔트로피 좌표계 회귀 (ROS·로봇 없이, CPU).

왜 필요한가 — 2026-08-21 O100 조건 C 가 상수 정책(dy=-0.0041)으로 붕괴한 원인이다.

    target_entropy = -action_dim      # 정규화 좌표(tanh ∈ [-1,1]) 기준값
    GaussianPolicy.sample(action_scale=...) -> 실좌표 log_pi

둘을 섞으면 alpha 목표가 공학 단위에 의존한다. 정규화 좌표에서 달성 가능한 log_pi 의
**하한**은 -action_dim·log2 (= box 전체 균등분포) 인데, 실좌표로 바꾸면 그 하한이
-sum(log action_scale) 만큼 올라간다. O100 의 box(±0.04,±0.04,±2.0)에서는

    하한 = -3·log2 + 5.7446 = +3.665  >  정지 문턱 -target_entropy = +3.0

이라 **어떤 정책도 정지 조건을 만족할 수 없어** alpha 가 상한 없이 커지고(실측 0.300→0.663),
엔트로피 항이 ΔQ(0.364)의 9배가 되어 actor 가 box 중심으로 눌린다.

검사 항목:
  1. 소스 계약 — 엔트로피용 log_pi 는 네 곳 모두 `_logp_scale()` 을 쓴다
  2. 기본값이 normalized 이고, 잘못된 값은 거부한다
  3. 정규화 좌표의 alpha 목표는 **달성 가능**하다 (해석적 하한 대조)
  4. 실좌표의 alpha 목표는 O100 box 에서 **달성 불가**하다 (결함 재현)
  5. 단위 불변성 — action_scale 을 50배 바꿔도 alpha 갱신 방향이 같다 (normalized)
     그리고 real 에서는 달라진다
  6. 확산 정책에서 alpha 가 normalized 면 내려가고 real 이면 올라간다 (실제 update 로)
  7. ckpt 가 entropy_coords 를 기록하고, 불일치 load 는 경고한다
"""

import inspect
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "payload_rl"))

from payload_rl.agent import SACAgent, CQLAgent          # noqa: E402

O100_SCALE = np.array([0.04, 0.04, 2.0], dtype=np.float32)
FAILED = []


def check(ok: bool, label: str, detail: str = ""):
    print(("  OK   " if ok else "  FAIL ") + label + (f"  — {detail}" if detail else ""))
    if not ok:
        FAILED.append(label)


def agent(scale=O100_SCALE, coords="normalized", hidden=16, state_dim=4, seed=0):
    torch.manual_seed(seed)
    return SACAgent(state_dim=state_dim, action_dim=len(scale), hidden=hidden,
                    gamma=0.0, init_alpha=0.2, action_low=-scale, action_high=scale,
                    entropy_coords=coords, device="cpu")


def batch(a, n=64, state_dim=4, seed=0):
    rng = np.random.RandomState(seed)
    return {
        "states": rng.randn(n, state_dim).astype(np.float32),
        "actions": (rng.uniform(-1, 1, (n, 3)) * O100_SCALE).astype(np.float32),
        "rewards": rng.randn(n).astype(np.float32) * 0.45 - 0.7,
        "next_states": rng.randn(n, state_dim).astype(np.float32),
        "dones": np.ones(n, dtype=bool),
    }


def main() -> int:
    # ── 1. 소스 계약 ──────────────────────────────────────────────
    for cls in (SACAgent, CQLAgent):
        src = inspect.getsource(cls.update)
        n_scale = src.count("action_scale=self.action_scale)")
        n_helper = src.count("action_scale=self._logp_scale()")
        check(n_scale == 0 and n_helper == 2,
              f"{cls.__name__}.update 의 엔트로피 log_pi 가 _logp_scale() 을 쓴다",
              f"_logp_scale {n_helper}곳 / 직접 action_scale {n_scale}곳")

    # ── 2. 기본값과 입력 검증 ────────────────────────────────────
    check(agent().entropy_coords == "normalized", "기본 entropy_coords 는 normalized")
    check(agent().  _logp_scale() is None, "normalized 면 _logp_scale() 이 None")
    check(agent(coords="real")._logp_scale() is not None, "real 이면 action_scale 을 준다")
    try:
        agent(coords="bogus")
        check(False, "잘못된 entropy_coords 를 거부한다")
    except ValueError:
        check(True, "잘못된 entropy_coords 를 거부한다")

    # ── 3~4. 달성 가능성 (해석적) ────────────────────────────────
    # 정규화 좌표에서 log_pi 하한 = box 전체 균등분포 = -d·log2
    d = len(O100_SCALE)
    lower_norm = -d * np.log(2.0)
    log_vol = float(np.log(O100_SCALE).sum())          # = -5.7446
    lower_real = lower_norm - log_vol
    threshold = -agent().target_entropy                # = +3.0
    check(threshold >= lower_norm,
          "normalized: alpha 목표가 달성 가능하다",
          f"문턱 {threshold:+.4f} >= 하한 {lower_norm:+.4f}")
    check(threshold < lower_real,
          "real: O100 box 에서 alpha 목표가 달성 불가다 (결함 재현)",
          f"문턱 {threshold:+.4f} < 하한 {lower_real:+.4f}")

    # ── 5. 단위 불변성 ───────────────────────────────────────────
    # 같은 seed·같은 구조 → 같은 가중치. scale 만 50배 다르게.
    small, big = O100_SCALE, O100_SCALE * 50.0
    for coords, want_same in (("normalized", True), ("real", False)):
        dirs = []
        for sc in (small, big):
            a = agent(scale=sc, coords=coords, seed=7)
            s = torch.FloatTensor(batch(a, seed=1)["states"])
            with torch.no_grad():
                _, log_pi = a.actor.sample(s, action_scale=a._logp_scale())
                dirs.append(float((log_pi + a.target_entropy).mean()))
        same_sign = (dirs[0] > 0) == (dirs[1] > 0)
        close = abs(dirs[0] - dirs[1]) < 1e-5
        ok = (same_sign and close) if want_same else not close
        check(ok, f"{coords}: action_scale 50배 변화에 alpha 갱신량이 "
                  f"{'불변' if want_same else '달라진다'}",
              f"{dirs[0]:+.4f} vs {dirs[1]:+.4f}")

    # ── 6. 실제 update 로 alpha 방향 ─────────────────────────────
    for coords, want in (("normalized", "down"), ("real", "up")):
        a = agent(coords=coords, seed=3)
        a0 = float(a.alpha)
        for i in range(60):
            a.update(batch(a, seed=i), batch_size=64)
        a1 = float(a.alpha)
        ok = (a1 < a0) if want == "down" else (a1 > a0)
        check(ok, f"{coords}: 확산 정책에서 alpha 가 {'내려간다' if want=='down' else '올라간다'}",
              f"{a0:.4f} → {a1:.4f}")

    # ── 7. ckpt 기록과 불일치 경고 ───────────────────────────────
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        agent(coords="normalized", seed=5).save(path)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        check(ck.get("entropy_coords") == "normalized",
              "ckpt 가 entropy_coords 를 기록한다", str(ck.get("entropy_coords")))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            agent(coords="real", seed=5).load(path)
        msgs = [str(w.message) for w in caught if w.category is RuntimeWarning]
        check(any("entropy_coords" in m for m in msgs),
              "좌표계 불일치 load 는 경고한다", f"{len(msgs)}건")

        # 구 ckpt(키 없음) = real 로 간주
        del ck["entropy_coords"]
        old = os.path.join(tmp, "old.pt")
        torch.save(ck, old)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            agent(coords="normalized", seed=5).load(old)
        check(any("entropy_coords=real" in str(w.message) for w in caught),
              "entropy_coords 키가 없는 구 ckpt 는 real 로 간주하고 경고한다")

    print("\n전부 통과" if not FAILED else f"\n실패 {len(FAILED)}건: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    print("test_entropy_coords")
    sys.exit(main())
