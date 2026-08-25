#!/usr/bin/env python3
"""_marker_img_cb 가 detector 동시 진입을 막는지 (ROS 없이).

왜 필요한가 — pupil_apriltags 의 Detector 는 thread-safe 가 아니다. 여러 thread 가
하나뿐인 C detector 에 동시 진입하면 힙이 깨지고 프로세스가 SIGSEGV 로 죽는다.
예외가 아니라 세그폴트라 try/except 로 못 잡고, 세션 전체가 날아간다.

2026-08-04 실제 크래시 스택 (재현):
    Thread 0x...bfff120  → pupil_apriltags/bindings.py:477 in detect
    Thread 0x...88e95120 → pupil_apriltags/bindings.py:477 in detect
    Thread 0x...896a5120 → pupil_apriltags/bindings.py:477 in detect
세 thread 가 동시에 detect 안에 있었다. 원인은 이미지 구독이 ReentrantCallbackGroup 에
붙어 있고 executor 가 MultiThreadedExecutor(num_threads=3) 라서다.

검증 항목:
  1. N thread 가 동시에 콜백을 때려도 detector 진입은 항상 1개 (동시 진입 0회)
  2. 검출 중 들어온 프레임은 버린다 (기다렸다 처리하지 않는다 — 오래된 프레임이 쌓인다)
  3. 동시 호출 중에도 rate limit(marker_detect_hz) 이 지켜진다
     (약한 검사다 — read-modify-write 경합 창이 좁아 매번 잡히지는 않는다)
  4. 소스 수준: 이미지 구독이 marker 전용 callback group 을 쓴다 (Reentrant 가 아니다)

소스에서 함수 본문을 잘라 오므로(rclpy/numpy import 를 피하려고) 메서드 이름이 바뀌면
여기서 ValueError 가 난다 — 그때는 아래 SRC/함수명을 같이 고친다.
"""
import os
import re
import sys
import threading
import time

SRC = os.path.expanduser(
    "~/payload_rl_project/payload_rl/payload_rl/sac_calibrator.py")

src = open(SRC).read()
start = src.index("    def _marker_img_cb(self, msg")
end = src.index("    def _start_episode_service_cb")
body = src[start:end]

ns = {"time": time, "np": None, "cv2": None, "Image": object}
exec("class _F:\n" + body, ns)
_F = ns["_F"]          # _marker_img_cb + _marker_img_cb_locked 둘 다 들어 있다


class FakeLogger:
    def __init__(self): self.lines = []
    def info(self, m, **kw): self.lines.append(("info", m))
    def warn(self, m, **kw): self.lines.append(("warn", m))
    def error(self, m, **kw): self.lines.append(("error", m))


class FakeDetector:
    """detect 안에 머무는 동안 다른 thread 가 들어오면 기록한다."""
    def __init__(self, dwell=0.02):
        self.dwell = dwell
        self.inside = 0
        self.max_inside = 0
        self.overlaps = 0
        self.calls = 0
        self._m = threading.Lock()

    def detect(self, gray, **kw):
        with self._m:
            self.inside += 1
            self.calls += 1
            if self.inside > 1:
                self.overlaps += 1
            self.max_inside = max(self.max_inside, self.inside)
        time.sleep(self.dwell)
        with self._m:
            self.inside -= 1
        return []          # 미검출 — 아래 lost 경로만 탄다


class FakeNode(_F):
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

    def __init__(self, hz=0.0, dwell=0.02):
        self._marker_detector = FakeDetector(dwell)
        self._marker_detect_lock = threading.Lock()
        self._marker_camera_params = (1133.3, 1133.3, 960.0, 540.0)
        self._marker_last_detect_t = 0.0
        self._marker_consec_lost = 0
        self._fsm = "IDLE"
        self._logger = FakeLogger()
        self._params = {
            "marker_detect_hz": hz,
            "marker_size": 0.5,
            "marker_grace_lost_frames": 10**9,   # terminal 로 새지 않게
            "enable_viz": False,
            "marker_debug_image": False,
        }
        self.marker_tracker = self
        self.n_missed = 0

    # node API
    def get_logger(self): return self._logger
    def _p(self, name): return self._params[name]
    def _raw_image_to_gray(self, msg): return _FakeGray()
    def _finish_episode(self, reason): raise AssertionError("호출되면 안 된다")

    # tracker API
    def note_missed_detection(self, t): self.n_missed += 1


class _FakeGray:
    shape = (1080, 1920)


def _hammer(node, n_threads=8, n_calls=6):
    """n_threads 개가 동시에 콜백을 호출한다."""
    barrier = threading.Barrier(n_threads)

    def worker():
        barrier.wait()
        for _ in range(n_calls):
            node._marker_img_cb(object())

    ts = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()


def test_no_concurrent_detect():
    node = FakeNode(hz=0.0)          # rate limit 없음 = 최악 조건
    _hammer(node)
    d = node._marker_detector
    assert d.overlaps == 0, f"detector 동시 진입 {d.overlaps}회 — SIGSEGV 조건"
    assert d.max_inside == 1, f"detect 안에 동시에 {d.max_inside}개"
    assert d.calls > 0, "detect 가 한 번도 안 불렸다 — 테스트가 무의미하다"
    print(f"  1) 동시 진입 0회 (detect {d.calls}회, 최대 동시 {d.max_inside}) — OK")


def test_busy_frames_are_dropped():
    """검출 중 들어온 프레임은 대기가 아니라 폐기여야 한다."""
    node = FakeNode(hz=0.0, dwell=0.05)
    n_threads, n_calls = 8, 3
    t0 = time.time()
    _hammer(node, n_threads, n_calls)
    elapsed = time.time() - t0
    d = node._marker_detector
    total = n_threads * n_calls
    # 전부 직렬로 처리했다면 total * dwell 이 걸린다. 폐기하면 그보다 훨씬 짧다.
    serial = total * 0.05
    assert d.calls > 0, "detect 가 한 번도 안 불렸다 — 테스트가 무의미하다"
    assert d.calls < total, f"폐기가 안 됐다 ({d.calls}/{total} 전부 처리)"
    assert elapsed < serial * 0.8, f"직렬 대기처럼 걸렸다 ({elapsed:.2f}s vs {serial:.2f}s)"
    print(f"  2) {total}건 중 {d.calls}건만 검출, {elapsed:.2f}s "
          f"(전부 처리 시 {serial:.2f}s) — OK")


def test_rate_limit_inside_lock():
    """rate limit 이 lock 밖이면 두 thread 가 같은 창에서 같이 통과한다."""
    node = FakeNode(hz=5.0, dwell=0.01)   # 0.2s 창
    t0 = time.time()
    _hammer(node, n_threads=8, n_calls=4)
    elapsed = time.time() - t0
    d = node._marker_detector
    # 0.2s 창이므로 elapsed 동안 최대 (elapsed/0.2 + 1) 회만 통과해야 한다
    assert d.calls > 0, "detect 가 한 번도 안 불렸다 — 테스트가 무의미하다"
    allowed = int(elapsed / 0.2) + 1
    assert d.calls <= allowed, f"rate limit 초과: {d.calls}회 > 허용 {allowed}회"
    print(f"  3) hz=5 에서 {elapsed:.2f}s 동안 {d.calls}회 (허용 {allowed}) — OK")


def test_subscription_uses_marker_group():
    """이미지 구독이 Reentrant 가 아닌 전용 group 을 쓰는지 (소스 검사)."""
    m = re.search(r"Image, marker_topic, self\._marker_img_cb, img_qos,\s*"
                  r"callback_group=self\.(\w+)", src)
    assert m, "이미지 구독 코드를 못 찾았다 — 테스트를 갱신할 것"
    group = m.group(1)
    assert group == "_marker_cb_group", \
        f"이미지 구독이 {group} 를 쓴다 — 전용 _marker_cb_group 이어야 한다"
    assert re.search(r"self\._marker_cb_group = MutuallyExclusiveCallbackGroup\(\)", src), \
        "_marker_cb_group 이 MutuallyExclusiveCallbackGroup 이 아니다"
    print("  4) 구독 group = _marker_cb_group (MutuallyExclusive) — OK")


if __name__ == "__main__":
    print("test_marker_detect_serialization")
    fails = 0
    for fn in (test_no_concurrent_detect, test_busy_frames_are_dropped,
               test_rate_limit_inside_lock, test_subscription_uses_marker_group):
        try:
            fn()
        except AssertionError as e:
            fails += 1
            print(f"  FAIL {fn.__name__}: {e}")
    if fails:
        print(f"{fails}건 실패")
        sys.exit(1)
    print("전부 통과")
