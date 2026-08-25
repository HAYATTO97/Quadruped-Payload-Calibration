#!/usr/bin/env python3
"""축별 탐색 상자(x/y 분리) 계약 회귀 — ROS·로봇 없이.

왜 필요한가 (2026-08-21) — 사용자가 "y만 ±0.06" 을 요청했다. 원문은 `+-0.6` 이었고 문맥상
0.06 m 로 해석했다(0.6 m 는 현행 0.04 m 의 15배). 두 가지가 조용히 깨질 수 있다:

  1. **단위 오입력** — 0.6 이 그대로 들어가면 기동해서는 안 된다.
  2. **축 누출** — y 만 넓히려는데 x 까지 넓어지면 회귀다. 08-10 실측에서
     `d_lateral_limit` 4건이 전부 y>=+0.0508 이고 음수쪽·x축 실패는 0건이라
     축·방향별 위험이 다르다.

검사 항목:
  1. 축별 override 가 MDP 범위에 그대로 반영되고 서로 누출되지 않는다
  2. override 없으면 구 `delta_xy_range` 가 양축에 적용된다 (기존 launcher 호환)
  3. `random_action` / `clip_action` 이 축별 범위를 지킨다
  4. agent `action_scale` 이 MDP 범위에서 유도되고 ckpt 에 기록된다 (split-brain 금지)
  5. `_resolve_delta_ranges` 가 0.6·0·음수를 **거부**하고, x±0.04/y±0.06 은 통과
  6. Site-A 계약값에서 x 는 0.04 로 남는다 (축 누출 회귀 검사)
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.mdp import make_stationary_mdp          # noqa: E402
from payload_rl.agent import SACAgent                    # noqa: E402

SRC = os.path.join(ROOT, "payload_rl", "payload_rl", "sac_calibrator.py")
src = open(SRC).read()
FAILED = []


def check(ok, label, detail=""):
    print(("  OK   " if ok else "  FAIL ") + label + (f"  — {detail}" if detail else ""))
    if not ok:
        FAILED.append(label)


# ── sac_calibrator 의 해석기만 ROS 없이 떼어 온다 ──────────────
ns = {}
start = src.index("    def _resolve_delta_ranges(self)")
end = src.index("    def _learning_starts(self)", start)
exec("SS_DELTA_XY_MAX = %s\nSS_DELTA_MASS_MAX = %s\nclass _M:\n"
     % (src.split("SS_DELTA_XY_MAX = ")[1].split()[0],
        src.split("SS_DELTA_MASS_MAX = ")[1].split()[0]) + src[start:end], ns)


class FakeNode:
    # 2026-08-25 배선: 노드가 시행별 검열 원장을 기록한다.
    #   이 fake 는 호출만 모아둔다 (원장 파일은 쓰지 않는다).
    def record_attempt(self, outcome, *, trial_idx=0, condition=None,
                       commanded=None, apply_ok=None, note=""):
        self.attempts = getattr(self, "attempts", [])
        self.attempts.append((outcome, trial_idx, note))

    def ensure_collection_provenance(self):
        return ""

    def action_schedule_provenance(self):
        return {}

    def __init__(self, **vals):
        base = {"ss_delta_xy_range": 0.08, "ss_delta_x_range": -1.0,
                "ss_delta_y_range": -1.0, "ss_delta_mass_range": 2.0}
        base.update(vals)
        self._vals = base

    def _p(self, k):
        return self._vals[k]


FakeNode._resolve_delta_ranges = ns["_M"]._resolve_delta_ranges


def main() -> int:
    # 1) 축별 override 와 누출 없음
    m = make_stationary_mdp(delta_xy_range=0.08, delta_x_range=0.04,
                            delta_y_range=0.06, delta_mass_range=2.0)
    check(m.delta_x_range == (-0.04, 0.04), "x 범위가 override 대로",
          str(m.delta_x_range))
    check(m.delta_y_range == (-0.06, 0.06), "y 범위가 override 대로",
          str(m.delta_y_range))
    check(m.delta_x_range != m.delta_y_range, "축이 서로 누출되지 않는다")

    # 2) 구 파라미터 호환
    old = make_stationary_mdp(delta_xy_range=0.08, delta_mass_range=2.0)
    check(old.delta_x_range == old.delta_y_range == (-0.08, 0.08),
          "override 없으면 구 delta_xy_range 가 양축에 적용", str(old.delta_x_range))

    # 3) random_action / clip_action
    rng_ok = True
    np.random.seed(0)
    for _ in range(2000):
        a = m.random_action()
        if not (-0.04 <= a[0] <= 0.04 and -0.06 <= a[1] <= 0.06
                and -2.0 <= a[2] <= 2.0):
            rng_ok = False
            break
    check(rng_ok, "random_action 이 축별 범위를 지킨다")
    dx, dy, dm = m.clip_action(0.5, 0.5, 9.0, 0.0, 0.0, 8.0)
    check(abs(dx - 0.04) < 1e-9 and abs(dy - 0.06) < 1e-9,
          "clip_action 이 축별 상한으로 자른다", f"dx={dx} dy={dy}")

    # 4) agent action_scale 이 MDP 에서 유도되고 ckpt 에 남는다
    lo = np.array([m.delta_x_range[0], m.delta_y_range[0], m.delta_mass_range[0]],
                  dtype=np.float32)
    hi = np.array([m.delta_x_range[1], m.delta_y_range[1], m.delta_mass_range[1]],
                  dtype=np.float32)
    ag = SACAgent(state_dim=35, action_dim=3, hidden=16, gamma=0.0,
                  action_low=lo, action_high=hi, device="cpu")
    sc = ag.action_scale.detach().cpu().numpy()
    check(np.allclose(sc, [0.04, 0.06, 2.0]), "agent action_scale 이 축별 범위와 일치",
          str(np.round(sc, 4).tolist()))
    import tempfile
    import torch
    with tempfile.TemporaryDirectory() as tmp:
        pth = os.path.join(tmp, "c.pt")
        ag.save(pth)
        ck = torch.load(pth, map_location="cpu", weights_only=False)
        check(np.allclose(ck["action_scale"].numpy(), [0.04, 0.06, 2.0]),
              "ckpt 가 축별 action_scale 을 기록한다",
              str(np.round(ck["action_scale"].numpy(), 4).tolist()))

    # 5) fail-closed
    ok_case = FakeNode(ss_delta_x_range=0.04, ss_delta_y_range=0.06)
    try:
        got = ok_case._resolve_delta_ranges()
        check(got == (0.04, 0.06, 2.0), "Site-A 계약 x±0.04 / y±0.06 통과", str(got))
    except Exception as e:
        check(False, "Site-A 계약 x±0.04 / y±0.06 통과", repr(e))
    for label, kw in (("y=0.6 (단위 오입력)", {"ss_delta_y_range": 0.6}),
                      ("x=0.6", {"ss_delta_x_range": 0.6}),
                      ("y=0.2 (상한 초과)", {"ss_delta_y_range": 0.2}),
                      ("구 파라미터 0.6", {"ss_delta_xy_range": 0.6}),
                      ("mass=9.0", {"ss_delta_mass_range": 9.0})):
        try:
            FakeNode(**kw)._resolve_delta_ranges()
            check(False, f"{label} 를 거부한다")
        except ValueError:
            check(True, f"{label} 를 거부한다")
    # 0 이하는 구 파라미터로 폴백하는 자리이므로 거부가 아니라 폴백이어야 한다
    fb = FakeNode(ss_delta_xy_range=0.08, ss_delta_y_range=-1.0)._resolve_delta_ranges()
    check(fb == (0.08, 0.08, 2.0), "-1 은 거부가 아니라 구 파라미터 폴백", str(fb))
    try:
        FakeNode(ss_delta_xy_range=0.0)._resolve_delta_ranges()
        check(False, "구 파라미터 0 은 거부한다")
    except ValueError:
        check(True, "구 파라미터 0 은 거부한다")

    # 6) 축 누출 회귀 — y 를 넓혀도 x 는 0.04
    site_a = FakeNode(ss_delta_x_range=0.04, ss_delta_y_range=0.06)._resolve_delta_ranges()
    check(site_a[0] == 0.04, "y 를 0.06 으로 넓혀도 x 는 0.04 로 남는다", str(site_a))
    mm = make_stationary_mdp(delta_x_range=site_a[0], delta_y_range=site_a[1],
                             delta_mass_range=site_a[2])
    check(mm.delta_x_range == (-0.04, 0.04) and mm.delta_y_range == (-0.06, 0.06),
          "Site-A 계약이 MDP 까지 그대로 전달된다")

    # 6b) 0 은 sentinel 이 아니다 (2026-08-21 Codex 교차검증 지적)
    for label, kw in (("x=0", {"ss_delta_x_range": 0.0}),
                      ("y=0", {"ss_delta_y_range": 0.0})):
        try:
            FakeNode(**kw)._resolve_delta_ranges()
            check(False, f"{label} 은 폴백이 아니라 거부한다")
        except ValueError:
            check(True, f"{label} 은 폴백이 아니라 거부한다")
    neg = FakeNode(ss_delta_xy_range=0.08, ss_delta_x_range=-5.0)._resolve_delta_ranges()
    check(neg == (0.08, 0.08, 2.0), "음수는 sentinel 로 폴백", str(neg))

    # 6c) 탐색 상자 불일치 경고 — **arch 가 같아도** 잡아야 한다
    #     (구 ckpt [0.04,0.04,2.0] vs 새 MDP [0.04,0.06,2.0])
    start2 = src.index("    def _rebuild_agent_for_ckpt(self")
    end2 = src.index("\n    # ═══", start2)
    ns2 = {"np": np, "os": os}
    exec("from payload_rl.agent import checkpoint_arch\nclass _R:\n" + src[start2:end2], ns2)

    class FakeLog:
        def __init__(self): self.warns = []
        def warn(self, m): self.warns.append(m)
        def info(self, m): pass

    class FakeAgent:
        def __init__(self, scale):
            import torch
            self.action_scale = torch.tensor(scale)
            self.action_bias = torch.zeros(3)
        def arch(self):
            return {"hidden": 128, "state_dim": 35, "action_dim": 3}

    class FakeCk:
        def __init__(self, scale):
            self.mdp = make_stationary_mdp(delta_x_range=0.04, delta_y_range=0.06,
                                           delta_mass_range=2.0)
            self.agent = FakeAgent(scale)
            self._log = FakeLog()
        def get_logger(self): return self._log
        def _p(self, k): return {"lr": 3e-4, "tau": 0.005, "init_alpha": 0.2}[k]
    FakeCk._rebuild_agent_for_ckpt = ns2["_R"]._rebuild_agent_for_ckpt

    import torch as _t
    same_arch_ckpt = {"actor": {"net.0.weight": _t.zeros(128, 35),
                                "mean_head.weight": _t.zeros(3, 128)},
                      "arch": {"hidden": 128, "state_dim": 35, "action_dim": 3},
                      "action_scale": _t.tensor([0.04, 0.04, 2.0]),
                      "action_bias": _t.zeros(3)}
    node = FakeCk([0.04, 0.06, 2.0])
    node._rebuild_agent_for_ckpt(same_arch_ckpt, "old_box.pt")
    hit = [w for w in node._log.warns if "탐색 상자" in w]
    check(bool(hit), "arch 가 같아도 구 탐색 상자 ckpt 를 경고한다",
          (hit[0][:60] + "…") if hit else "경고 없음")
    node2 = FakeCk([0.04, 0.06, 2.0])
    ok_ckpt = dict(same_arch_ckpt, action_scale=_t.tensor([0.04, 0.06, 2.0]))
    node2._rebuild_agent_for_ckpt(ok_ckpt, "same_box.pt")
    check(not [w for w in node2._log.warns if "탐색 상자" in w],
          "같은 탐색 상자면 경고하지 않는다")

    # 7) 소스 계약 — 배너가 세 축을 각각 출력한다
    check("Δx=±" in src and "Δy=±" in src and "Δmass=±" in src,
          "배너가 세 축을 각각 출력한다")
    check("_resolve_delta_ranges()" in src, "MDP 생성이 해석기를 거친다")

    print("\n전부 통과" if not FAILED else f"\n실패 {len(FAILED)}건: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    print("test_action_range_axes")
    sys.exit(main())
