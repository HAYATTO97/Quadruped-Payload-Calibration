#!/usr/bin/env python3
"""학습 시작 문턱이 이름을 갖고, 순서가 뒤집히면 경고하는지 (ROS 없이).

왜 필요한가 — 이 노드에는 성격이 다른 문턱이 **두 개** 있는데 하나만 이름이 있었다:

    warmup_steps    언제부터 정책이 *행동* 하나 (그 전엔 랜덤 액션)
    (이름 없음)      언제부터 *학습* 하나

후자는 `_do_sac_updates` 의 `if n < batch_size: return` 이 만든 부작용이었다. 그래서
batch_size 를 안정성이나 메모리 때문에 올리면 학습 시작 시점이 조용히 같이 밀렸고,
warmup_steps 를 넘기면 **학습된 적 없는 정책이 행동을 시작**하는데 아무 데서도 티가
안 났다.

실제로 문서 2곳이 이 둘을 섞어 쓰고 있었다 (2026-08-06 정정):
  config: "학습 시작은 max(warmup, batch) = 32, 즉 trial 33부터"
          → 코드는 batch 만 본다. 08-05 세션 실측 갱신 시작은 trial 16.
  _do_sac_updates: "warmup 직후 1~2 update 한정"
          → warmup 직후가 아니라 학습 시작 직후이고, 3 episode x 30 = 90 updates.

검증 항목:
  1. learning_starts=0 이면 실효 문턱 = batch_size (기존 동작 유지)
  2. learning_starts > batch_size 면 그 값이 이긴다 (더 늦출 수 있다)
  3. learning_starts < batch_size 면 batch_size 가 이긴다 (앞당길 수는 없다)
  4. 실효 문턱 > warmup_steps 면 경고한다
  5. 실효 문턱 <= warmup_steps 면 경고하지 않는다
  6. 소스 검사: _do_sac_updates 가 batch_size 를 직접 비교하지 않는다
"""
import os
import re
import sys

SRC = os.path.expanduser(
    "~/payload_rl_project/payload_rl/payload_rl/sac_calibrator.py")
src = open(SRC).read()


class FakeLogger:
    def __init__(self): self.warns = []
    def warn(self, m): self.warns.append(m)
    def info(self, m): pass
    def error(self, m): pass


class Node:
    """두 메서드만 소스에서 떼어 온 최소 재현체."""
    def __init__(self, batch_size, learning_starts, warmup_steps):
        self._vals = {"batch_size": batch_size,
                      "learning_starts": learning_starts,
                      "warmup_steps": warmup_steps}
        self._log = FakeLogger()
    def _p(self, k): return self._vals[k]
    def get_logger(self): return self._log


def _extract(name, end_marker):
    start = src.index(f"    def {name}(self")
    end = src.index(end_marker, start)
    return src[start:end]


block = (_extract("_learning_starts", "    def _warn_if_policy_acts_untrained")
         + _extract("_warn_if_policy_acts_untrained", "    def _do_sac_updates"))
ns = {}
exec("class _M:\n" + block, ns)
Node._learning_starts = ns["_M"]._learning_starts
Node._warn_if_policy_acts_untrained = ns["_M"]._warn_if_policy_acts_untrained


def main():
    ok = True

    # 1~3) 실효 문턱 계산
    cases = [
        # (batch, learning_starts, 기대 실효값, 설명)
        (16, 0, 16, "learning_starts=0 → batch_size 그대로 (기존 동작)"),
        (16, 40, 40, "learning_starts 가 크면 그 값이 이긴다"),
        (16, 8, 16, "learning_starts 가 작아도 batch_size 아래로는 못 간다"),
        (256, 0, 256, "batch_size 가 크면 그만큼 늦어진다"),
    ]
    for batch, ls, want, desc in cases:
        got = Node(batch, ls, 32)._learning_starts()
        if got == want:
            print(f"  실효 문턱 {got:3d}  — OK  ({desc})")
        else:
            print(f"  실효 문턱 {got:3d}, 기대 {want} — 실패 ({desc})")
            ok = False

    # 4) 순서가 뒤집히면 경고
    n = Node(batch_size=64, learning_starts=0, warmup_steps=32)
    n._warn_if_policy_acts_untrained()
    if n._log.warns and "학습된 적 없는 정책" in n._log.warns[0]:
        print("  batch 64 > warmup 32 → 경고 발생 — OK")
    else:
        print(f"  실패: 경고가 없다 (warns={n._log.warns})")
        ok = False

    # 5) 정상 설정이면 조용하다
    n = Node(batch_size=16, learning_starts=0, warmup_steps=32)
    n._warn_if_policy_acts_untrained()
    if not n._log.warns:
        print("  batch 16 < warmup 32 → 경고 없음 — OK")
    else:
        print(f"  실패: 정상 설정인데 경고했다 ({n._log.warns})")
        ok = False

    # 5b) 경계 — 같으면 경고하지 않는다 (마지막 랜덤 step 직후 학습이 붙는다)
    n = Node(batch_size=32, learning_starts=0, warmup_steps=32)
    n._warn_if_policy_acts_untrained()
    if not n._log.warns:
        print("  batch 32 == warmup 32 → 경고 없음 — OK")
    else:
        print(f"  실패: 경계에서 경고했다 ({n._log.warns})")
        ok = False

    # 6) 소스 검사 — _do_sac_updates 가 batch_size 를 직접 문턱으로 쓰지 않는다
    body = _extract("_do_sac_updates", "    # ═══")
    if re.search(r"if\s+n\s*<\s*batch_size", body):
        print("  실패: _do_sac_updates 가 아직 batch_size 를 직접 비교한다")
        ok = False
    elif "self._learning_starts()" in body:
        print("  _do_sac_updates 가 _learning_starts() 를 쓴다 — OK")
    else:
        print("  실패: _do_sac_updates 의 문턱 검사를 못 찾았다")
        ok = False

    print("전부 통과" if ok else "실패 있음")
    return 0 if ok else 1


if __name__ == "__main__":
    print("test_learning_starts")
    sys.exit(main())
