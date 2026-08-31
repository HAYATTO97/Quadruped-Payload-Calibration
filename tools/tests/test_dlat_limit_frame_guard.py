#!/usr/bin/env python3
"""d_lateral 한계 가드가 poll 이 아니라 **검출 프레임** 을 세는지 (ROS 없이).

왜 필요한가 — `ss_dlat_limit_consec_frames` 는 "AprilTag pose ambiguity flip 같은
단발 outlier 로 trial 이 잘못 종료되는 것" 을 막으려고 넣은 값이다. 그런데 카운터를
poll 마다 올리면 그 목적이 무너진다:

  전진 poll        10 Hz  (0.10s)
  마커 검출        ~3.5 Hz (0.28s)  ← get_current_d_lateral() 은 새 검출이 올 때까지
                                     같은 프레임의 같은 값을 계속 돌려준다

즉 나쁜 검출 **하나**가 약 2.8 poll 을 채운다. consec=3 이 사실상 consec=1 이 되어
가드가 없는 것과 같아진다.

2026-08-05 세션 uid=93 이 이렇게 죽었다:
    d_lat  +0.221 → −1.250 → +0.295   (한 프레임만 튐)
    횡방향 5.51 m/s = 전진 속도(0.3 m/s)의 18배 → 물리적으로 불가능
    그런데 trial 이 종료되고 보상 −132.29 를 받았다. 같은 세션의 나머지 20건은
    0.11~0.68 m/s 로 서서히 밀린 **진짜** 한계 초과였다.

검증 항목:
  1. 한 프레임만 한계를 넘고 poll 이 여러 번 그 값을 읽어도 abort 하지 않는다
     (수정 전 코드면 여기서 실패한다)
  2. 서로 다른 검출 프레임 3개가 연속 초과하면 abort 한다 (진짜 초과는 그대로 잡는다)
  3. 중간에 한계 아래로 돌아오면 카운터가 초기화된다
  4. 소스 수준: 카운터 증가가 프레임 신선도 검사 안에 있다
  5. d_lateral 과 detection_time 을 한 원자 스냅샷에서 읽는다

소스에서 판정 블록을 잘라 오므로 메서드/변수 이름이 바뀌면 여기서 ValueError 가 난다.
"""
import os
import sys

SRC = os.path.expanduser(
    "~/payload_rl_project/payload_rl/payload_rl/stationary_fsm.py")
src = open(SRC).read()


class FakeLogger:
    def __init__(self): self.lines = []
    def warn(self, m): self.lines.append(m)
    def info(self, m): self.lines.append(m)
    def error(self, m): self.lines.append(m)


class FakeTracker:
    """검출 프레임을 하나씩 앞으로 넘긴다. poll 은 그 사이에 여러 번 읽는다."""
    def __init__(self): self.d_lat = float("nan"); self.det_t = 0.0
    def push(self, d_lat, det_t):
        self.d_lat = d_lat; self.det_t = det_t
    def get_current_motion_snapshot(self):
        return {"d_lateral": self.d_lat, "detection_time": self.det_t}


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

    def __init__(self, consec=3, max_d=0.5):
        self.marker_tracker = FakeTracker()
        self._p_vals = {"max_d_lateral_m": max_d,
                        "ss_dlat_limit_consec_frames": consec}
        self._log = FakeLogger()
    def _p(self, k): return self._p_vals[k]
    def get_logger(self): return self._log


class Guard:
    """소스의 판정 블록만 떼어 낸 최소 재현체."""
    def __init__(self, node):
        self.node = node
        self._dlat_over_count = 0
        self._dlat_last_det_t = 0.0
        self.aborted = None
    def _abort_forward_with_penalty(self, reason, d_lat=None):
        self.aborted = (reason, d_lat)


# 소스에서 판정 블록 추출 → Guard.poll 로 만든다
_BEGIN = '        d_lat_now = marker_snap["d_lateral"]'
_END = "        # NaN(일시 미검출) 프레임은 카운터를 유지한다."
if _BEGIN not in src or _END not in src:
    raise ValueError("판정 블록을 못 찾았다 — stationary_fsm.py 가 바뀌었다")
block = src[src.index(_BEGIN):src.index(_END)]
ns = {"math": __import__("math")}
exec("class _P:\n    def poll(self):\n"
     "        marker_snap = self.node.marker_tracker.get_current_motion_snapshot()\n"
     + block + "\n        return None", ns)
Guard.poll = ns["_P"].poll


def run(frames, polls_per_frame=3, consec=3):
    """frames: [(d_lat, det_t), ...] 를 순서대로 넣고 프레임마다 여러 번 poll."""
    g = Guard(FakeNode(consec=consec))
    for d, t in frames:
        g.node.marker_tracker.push(d, t)
        for _ in range(polls_per_frame):
            g.poll()
            if g.aborted:
                return g
    return g


def main():
    ok = True

    # 1) 단발 outlier — 한 프레임만 초과, poll 은 3번 읽는다
    g = run([(+0.221, 1.00), (-1.250, 1.28), (+0.295, 1.56)])
    if g.aborted is None:
        print("  1) 단발 outlier(1프레임) 로는 종료 안 함 — OK")
    else:
        print(f"  1) 실패: 단발 outlier 로 종료됨 {g.aborted} "
              f"(poll 을 세고 있다 = 수정 전 동작)")
        ok = False

    # 2) 진짜 초과 — 서로 다른 프레임 3개 연속
    g = run([(+0.44, 1.00), (+0.52, 1.28), (+0.55, 1.56), (+0.58, 1.84)])
    if g.aborted is not None:
        print(f"  2) 연속 3프레임 초과는 종료함 {g.aborted[0]} — OK")
    else:
        print("  2) 실패: 진짜 초과인데 종료 안 함")
        ok = False

    # 3) 중간에 한계 아래로 복귀하면 카운터 초기화
    g = run([(+0.52, 1.00), (+0.55, 1.28), (+0.30, 1.56), (+0.52, 1.84),
             (+0.55, 2.12)])
    if g.aborted is None:
        print("  3) 중간 복귀 시 카운터 초기화 — OK")
    else:
        print(f"  3) 실패: 복귀했는데 종료됨 {g.aborted}")
        ok = False

    # 4) poll 을 아무리 많이 해도 프레임 수가 기준이다
    g = run([(-1.250, 1.00)], polls_per_frame=50)
    if g.aborted is None:
        print("  4) 같은 프레임 50 poll 로도 종료 안 함 — OK")
    else:
        print(f"  4) 실패: 같은 프레임 반복 읽기로 종료됨 {g.aborted}")
        ok = False

    # 5) 소스 검사 — 카운터 증가가 프레임 신선도 검사 안에 있다
    if "is_new_frame" in block and "self._dlat_over_count += 1" in block:
        i_new = block.index("is_new_frame")
        i_inc = block.index("self._dlat_over_count += 1")
        if i_new < i_inc:
            print("  5) 카운터 증가가 프레임 신선도 검사 뒤에 있다 — OK")
        else:
            print("  5) 실패: 신선도 검사보다 카운터 증가가 먼저다"); ok = False
    else:
        print("  5) 실패: is_new_frame 가드가 사라졌다"); ok = False

    # 6) 안전 판정값은 callback interleave 가 불가능한 단일 스냅샷에서 온다.
    poll_src = src[src.index(
        "        marker_snap = self.node.marker_tracker.get_current_motion_snapshot()"
    ):src.index(_END)]
    poll_code = "\n".join(
        line for line in poll_src.splitlines()
        if not line.lstrip().startswith("#"))
    old_reads = ("get_current_d_lateral()", "get_last_detection_time()",
                 "get_current_distance_to_marker()", "get_current_forward_dist()")
    if ("get_current_motion_snapshot()" in poll_code
            and not any(read in poll_code for read in old_reads)):
        print("  6) 안전 판정이 단일 원자 스냅샷을 사용함 — OK")
    else:
        print("  6) 실패: 안전 판정에 분리 getter 호출이 남아 있음"); ok = False

    print("전부 통과" if ok else "실패 있음")
    return 0 if ok else 1


if __name__ == "__main__":
    print("test_dlat_limit_frame_guard")
    sys.exit(main())
