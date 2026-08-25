#!/usr/bin/env python3
"""모니터 진행도가 평가 설계(스케줄 54칸)를 반영하는지 (ROS 없이).

왜 필요한가 — 평가 세션에서 모니터가 `trial 7/90` 을 띄우고 있었다. 분자·분모가 둘 다
실험과 다르다:

    분모 ss_n_trials(90)  = 폐기 재시행 **여유 상한**. 설계 크기는 스케줄 길이 54.
    분자 _trial_idx       = warm-up + 폐기 재시행까지 포함한 **총 시도 횟수**.

폐기된 trial 은 스케줄을 소비하지 않으므로(`stationary_fsm._sched_pos`) 시도 횟수와
완료 칸수가 벌어진다. 08-05 실측 폐기율 21% 면 54칸을 채우는 데 약 68 시도가 든다 —
그동안 화면의 분자는 실제 진행보다 계속 앞서 간다.

`done_count` 에 `_total_episodes` 를 쓰던 것도 같은 종류의 오류다. 평가는
`resume:=true` 로 도는데 그 값은 이전 수집 세션분까지 누적이라 세션 진행도가 아니다.

검증 항목:
  1. 스케줄이 없으면 None (수집 세션은 기존 동작 유지)
  2. warm-up 중에는 warm-up 진행도로 표시하고 스케줄을 소비하지 않는다
  3. 본 세션은 done = _sched_pos, total = 스케줄 길이
  4. 폐기 재시행으로 시도 > 완료 일 때 둘을 구분해 보여준다
  5. done 이 total 을 넘지 않게 clamp
  6. 소스 검사: 평가 경로의 done_count 가 _total_episodes 가 아니다
"""
import os
import sys

SRC = os.path.expanduser(
    "~/payload_rl_project/payload_rl/payload_rl/sac_calibrator.py")
src = open(SRC).read()


class FakeFSM:
    def __init__(self, sched, sched_pos, trial_idx, is_warmup, block_idx, cond):
        self._sched = sched
        self._sched_pos = sched_pos
        self._trial_idx = trial_idx
        self._is_warmup = is_warmup
        self._block_idx = block_idx
        self._condition = cond

    def _schedule(self):
        return self._sched

    def _schedule_block_size(self):
        labels = set(self._sched)
        return 4 if labels.intersection({"P", "O"}) else 3

    def _condition_offsets(self, cond):
        return {"A": (0.0, 0.0, 8.0), "B": (0.0, -0.03, 9.0),
                "C": (0.0, -0.02, 9.0)}[cond]


class Node:
    def __init__(self, fsm, n_warm=5):
        self._stationary = fsm
        self._vals = {"ss_warmup_trials": n_warm}

    def _p(self, k):
        return self._vals[k]


def _extract(name, end_marker):
    start = src.index(f"    def {name}(self")
    end = src.index(end_marker, start)
    return src[start:end]


ns = {}
exec("class _M:\n"
     + _extract("_schedule_progress", "    def _condition_start_offsets")
     + _extract("_condition_start_offsets", "    def _publish_marker_state"), ns)
Node._schedule_progress = ns["_M"]._schedule_progress
Node._condition_start_offsets = ns["_M"]._condition_start_offsets

SCHED54 = ["A", "B", "C"] * 18


def main():
    ok = True

    def check(desc, got, want):
        nonlocal ok
        if got == want:
            print(f"  OK    {desc}")
        else:
            print(f"  실패  {desc}\n        기대 {want}\n        실제 {got}")
            ok = False

    # 1) 수집 세션 — 스케줄 없음
    check("스케줄 없으면 None (수집 세션)",
          Node(FakeFSM([], 0, 7, False, -1, None))._schedule_progress(), None)
    check("_stationary 가 None 이면 None",
          Node(None)._schedule_progress(), None)

    # 2) warm-up — 스케줄 미소비
    p = Node(FakeFSM(SCHED54, 0, 3, True, -1, "C"))._schedule_progress()
    check("warm-up 라벨", p["label"], "warm-up 3/5 · 조건 C")
    check("warm-up 은 스케줄을 소비하지 않는다", p["done"], 0)
    check("warm-up 중 남은 칸은 전부", p["remaining"], 54)

    # 3) 본 세션 — 폐기 없이 진행
    p = Node(FakeFSM(SCHED54, 12, 17, False, 5, "B"))._schedule_progress()
    check("총 칸수는 스케줄 길이", p["total"], 54)
    check("완료는 _sched_pos", p["done"], 12)
    check("남은 칸", p["remaining"], 42)

    # 4) 폐기 재시행 — 시도(17)와 완료(12)가 벌어진 것이 라벨에 드러나야 한다
    check("라벨이 완료와 시도를 구분한다",
          p["label"], "blk 5/18 · 조건 B · 스케줄 12/54 (시도 17)")

    # 진행도가 ss_n_trials(90) 이나 _trial_idx 에 오염되지 않는다
    check("분모가 90 이 아니다", 90 in (p["total"], p["remaining"]), False)
    check("분자가 시도 횟수가 아니다", p["done"] == 17, False)

    # 5) clamp — _sched_pos 가 넘쳐도 total 을 안 넘는다
    p = Node(FakeFSM(SCHED54, 60, 80, False, 20, "A"))._schedule_progress()
    check("done clamp", p["done"], 54)
    check("remaining 은 음수가 안 된다", p["remaining"], 0)

    # 6) 소스 검사 — 평가 경로가 _total_episodes 를 진행도로 쓰지 않는다
    # `if sched_prog is not None:` 은 이 메서드에 두 번 나온다 (앞은 ui_label 분기).
    # 진행도를 채우는 뒤쪽 블록을 앵커 주석으로 집는다 — 첫 번째를 잡으면 엉뚱한
    # 구간을 검사하고도 통과해 버린다 (실제로 처음 작성 때 그랬다).
    blk = _extract("_publish_marker_state", "    def _update_live_ui")
    eval_branch = blk[blk.index("# 평가 세션: 진행도는 스케줄 소비량이다"):]
    eval_branch = eval_branch[:eval_branch.index("else:")]
    check("평가 경로 done_count 가 _total_episodes 가 아니다",
          "_total_episodes" in eval_branch, False)
    check("평가 경로가 sched_prog 를 쓴다",
          'sched_prog["done"]' in eval_branch, True)

    # 7) 복귀 대기 화면이 예고하는 "다음 조건" (stationary_fsm 쪽)
    FSRC = os.path.expanduser(
        "~/payload_rl_project/payload_rl/payload_rl/stationary_fsm.py")
    fsrc = open(FSRC).read()
    st = fsrc.index("    def _next_condition_preview(self")
    body = fsrc[st:fsrc.index("    def _condition_offsets(self", st)]
    ns2 = {}
    exec("class _F:\n" + body, ns2)

    class FS:
        def __init__(self, sched, sched_pos, trial_idx, n_warm=5):
            self._sched, self._sched_pos = sched, sched_pos
            self._trial_idx = trial_idx
            self.node = type("N", (), {"_p": staticmethod(
                lambda k: {"ss_warmup_trials": n_warm,
                           "ss_eval_condition": ""}[k])})()
        def _schedule(self): return self._sched
    FS._next_condition_preview = ns2["_F"]._next_condition_preview

    # warm-up 5칸은 A,B,C,A,B 로 순환한다 (스케줄 미소비)
    for trial_done, want in [(0, "A"), (1, "B"), (2, "C"), (3, "A"), (4, "B")]:
        check(f"warm-up 다음 조건 (trial {trial_done} 완료 후)",
              FS(SCHED54, 0, trial_done)._next_condition_preview(), want)
    # 본 세션: 다음은 _sched_pos 가 가리키는 칸
    check("본 세션 다음 조건 = 스케줄[_sched_pos]",
          FS(SCHED54, 7, 12)._next_condition_preview(), SCHED54[7])
    # 폐기 재시행: _sched_pos 가 안 올라갔으므로 같은 조건이 다시 나온다
    check("폐기 후엔 같은 조건이 다시 나온다",
          FS(SCHED54, 7, 13)._next_condition_preview(), SCHED54[7])
    # 스케줄 소진: 예고할 것이 없다 (다음 호출에서 세션 종료)
    check("스케줄 소진이면 빈 문자열",
          FS(SCHED54, 54, 70)._next_condition_preview(), "")

    print("\n" + ("통과" if ok else "실패"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
