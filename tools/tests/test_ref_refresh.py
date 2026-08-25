#!/usr/bin/env python3
"""_refresh_reference_line 로직 테스트 (ROS 없이).

StationaryFSM 을 import 하지 않고 메서드만 떼어 fake node/tracker 에 bind 한다.
소스에서 함수 본문을 문자열로 잘라 오므로(rclpy/numpy import 를 피하려고) 메서드 이름이
바뀌면 여기서 IndexError 가 난다 — 그때는 아래 SRC/함수명을 같이 고친다.
검증 항목:
  1. min_frames 도달 시 timeout 을 기다리지 않고 즉시 finalize
  2. timeout 까지 미달 + discard_on_low=true → trial 폐기 (WAIT_RETURN, stop_collecting 호출)
  3. 미달 + discard_on_low=false → 기존 동작 (finalize 시도, 실패해도 전진)
  4. refresh_sec<=0 → 재고정 자체를 건너뛴다
  5. 대기 중 abort (state 이탈) → 전진 취소, WAIT_RETURN 로 가지 않는다
  6. finalize 가 숫자 문제로 실패 → ref_refreshed=False 지만 전진은 한다
"""
import sys, time, types, importlib.util, os

SRC = os.path.expanduser("~/payload_rl_project/payload_rl/payload_rl/stationary_fsm.py")

# stationary_fsm 은 numpy/rclpy 를 import 하므로 모듈 전체를 로드하지 않고
# 소스에서 _refresh_reference_line 함수 본문만 뽑아 컴파일한다.
src = open(SRC).read()
start = src.index("    def _refresh_reference_line")
end = src.index("    def _begin_forward")
body = src[start:end]
ns = {"time": time, "SS_DECIDE": "SS_DECIDE"}
exec("class _F:\n" + body, ns)
_refresh = ns["_F"]._refresh_reference_line
SS_DECIDE = "SS_DECIDE"


class FakeLogger:
    def __init__(self): self.lines = []
    def info(self, m): self.lines.append(("info", m))
    def warn(self, m): self.lines.append(("warn", m))
    def error(self, m): self.lines.append(("error", m))
    def debug(self, m): self.lines.append(("debug", m))


class FakeTracker:
    """검출 프레임이 rate 개/초 로 쌓이는 tracker."""
    def __init__(self, rate, finalize_ok=True):
        self.rate = rate
        self.finalize_ok = finalize_ok
        self.t0 = None
        self.n_start = 0
        self.n_stop = 0
        self.n_finalize = 0
        self.n_flush = 0

    def start_collecting(self, phase):
        assert phase == "init"
        self.n_start += 1
        self.t0 = time.time()

    def get_reference_init_frames(self):
        if self.t0 is None:
            return 0
        return int((time.time() - self.t0) * self.rate)

    def stop_collecting(self):
        self.n_stop += 1
        return (None, None, 0)

    def flush_frame_log(self, path, append=True):
        self.n_flush += 1
        return 0

    def finalize_reference_line(self):
        self.n_finalize += 1
        self.n_stop += 1          # 실제 구현도 내부에서 stop_collecting 을 부른다
        return self.finalize_ok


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

    def __init__(self, params, tracker):
        self.params = params
        self.marker_tracker = tracker
        self._trial_uid = 7
        self._marker_frames_csv = "/dev/null"
        self.logger = FakeLogger()
        self.events = []
    def _p(self, k): return self.params[k]
    def get_logger(self): return self.logger
    def _log_event(self, tag, msg): self.events.append((tag, msg))


class FakeFSM:
    def __init__(self, node, state=SS_DECIDE, abort_after=None):
        self.node = node
        self._state = state
        self._trial_idx = 3
        self._ref_refreshed = False
        self._ref_n_frames = -1
        self.wait_return_called = 0
        self._abort_after = abort_after   # 초 — 이 시각 이후 state 를 IDLE 로 바꾼다
        self._t0 = time.time()
    def _to_wait_return(self):
        self.wait_return_called += 1
        self._state = "SS_WAIT_RETURN"
    def _censor_and_return(self, reason, note=""):
        # 2026-08-25 배선: 폐기 경로가 검열 사유를 원장에 남기고 돌아간다.
        # 이 fake 는 사유만 기록하고 실제 원장은 쓰지 않는다.
        self.censor_reasons = getattr(self, "censor_reasons", [])
        self.censor_reasons.append(reason)
        self._to_wait_return()
    # abort 시뮬레이션: state 프로퍼티를 읽는 시점에 시간이 지났으면 IDLE 로 바꾼다
    @property
    def _state(self): return self.__state
    @_state.setter
    def _state(self, v): self.__state = v
    def maybe_abort(self):
        if self._abort_after is not None and time.time() - self._t0 > self._abort_after:
            self.__state = "SS_IDLE"
    def _check_safety(self):
        return False        # 이 테스트에서는 항상 안전


def run(params, rate, finalize_ok=True, state=SS_DECIDE, abort_after=None):
    tr = FakeTracker(rate, finalize_ok)
    node = FakeNode(params, tr)
    fsm = FakeFSM(node, state=state, abort_after=abort_after)
    if abort_after is not None:
        # 대기 루프가 state 를 읽을 때마다 abort 판정을 걸기 위해 감시 스레드 대신
        # tracker 폴링 훅을 이용한다 (get_reference_init_frames 가 매 루프 호출된다)
        orig = tr.get_reference_init_frames
        def hooked():
            fsm.maybe_abort()
            return orig()
        tr.get_reference_init_frames = hooked
    t0 = time.time()
    ok = _refresh(fsm)
    return ok, fsm, tr, node, time.time() - t0


P = {"ss_ref_refresh_sec": 2.0, "ss_ref_refresh_min_frames": 5,
     "ss_ref_discard_on_low": True, "ss_walk_settle_sec": 0.0}
fails = []


def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else f"  <- {extra}"))
    if not cond:
        fails.append(name)


# 1. min_frames 도달 → 즉시 탈출 (rate 20/s → 5프레임 = 0.25s, timeout 2.0s 훨씬 전)
print("1) min_frames 도달 시 조기 finalize")
ok, fsm, tr, node, el = run(P, rate=20.0)
check("전진 허용", ok is True)
check("ref_refreshed=True", fsm._ref_refreshed is True)
check("n_frames >= 5", fsm._ref_n_frames >= 5, fsm._ref_n_frames)
check("timeout 전에 끝남", el < 1.0, f"{el:.2f}s")
check("finalize 1회", tr.n_finalize == 1, tr.n_finalize)
check("폐기 안 함", fsm.wait_return_called == 0)
check("SS_REF_REFRESH 이벤트", any(e[0] == "SS_REF_REFRESH" for e in node.events), node.events)

# 2. 표본 미달 + discard=true → 폐기
print("2) timeout 까지 미달 → trial 폐기")
ok, fsm, tr, node, el = run(P, rate=1.0)   # 2s 에 2프레임 < 5
check("전진 거부", ok is False)
check("WAIT_RETURN 1회", fsm.wait_return_called == 1)
check("finalize 호출 안 함", tr.n_finalize == 0, tr.n_finalize)
check("stop_collecting 호출", tr.n_stop >= 1, tr.n_stop)
check("timeout 만큼 대기", el >= 2.0, f"{el:.2f}s")
check("SS_REF_REFRESH_LOW 이벤트", any(e[0] == "SS_REF_REFRESH_LOW" for e in node.events), node.events)
check("n_frames 기록", 0 <= fsm._ref_n_frames < 5, fsm._ref_n_frames)
check("프레임 로그 flush (검출률 진단용)", tr.n_flush == 1, tr.n_flush)

# 3. 표본 미달 + discard=false → finalize 시도. 그래도 실패하면 대체 기준선이 없어 폐기
print("3) discard_on_low=false → 부족한 표본으로라도 확정 시도")
P2 = dict(P, ss_ref_discard_on_low=False)
ok, fsm, tr, node, el = run(P2, rate=1.0, finalize_ok=True)
check("전진 허용 (확정 성공)", ok is True)
check("폐기 안 함", fsm.wait_return_called == 0)
check("finalize 시도함", tr.n_finalize == 1, tr.n_finalize)
check("ref_refreshed=True", fsm._ref_refreshed is True)

print("3b) discard_on_low=false + finalize 실패 → 대체 기준선 없음 → 폐기")
ok, fsm, tr, node, el = run(P2, rate=1.0, finalize_ok=False)
check("전진 거부", ok is False)
check("WAIT_RETURN 1회", fsm.wait_return_called == 1)
check("ref_refreshed=False", fsm._ref_refreshed is False)
check("SS_REF_FAIL 이벤트", any(e[0] == "SS_REF_FAIL" for e in node.events), node.events)

# 4. refresh_sec <= 0 → 기준선을 정할 단계가 없다 → 폐기 (예전엔 skip 이었다)
print("4) ss_ref_refresh_sec=0 → 설정 오류로 폐기 (정지 구간 기준선 폐지됨)")
ok, fsm, tr, node, el = run(dict(P, ss_ref_refresh_sec=0.0), rate=20.0)
check("전진 거부", ok is False)
check("WAIT_RETURN 1회", fsm.wait_return_called == 1)
check("수집 시작 안 함", tr.n_start == 0, tr.n_start)
check("SS_REF_CONFIG_BAD 이벤트", any(e[0] == "SS_REF_CONFIG_BAD" for e in node.events), node.events)
check("즉시 반환", el < 0.1, f"{el:.2f}s")

# 5. 대기 중 abort
print("5) 대기 중 abort → 전진 취소, WAIT_RETURN 아님")
ok, fsm, tr, node, el = run(dict(P, ss_ref_refresh_sec=3.0), rate=0.5, abort_after=0.3)
check("전진 거부", ok is False)
check("WAIT_RETURN 호출 안 함", fsm.wait_return_called == 0)
check("timeout 전에 빠져나옴", el < 2.0, f"{el:.2f}s")
check("finalize 안 함", tr.n_finalize == 0, tr.n_finalize)

# 6. 표본 충족했지만 finalize 실패 (수치 문제) → 대체 기준선이 없으므로 폐기
print("6) min_frames 충족 + finalize 실패 → 폐기 (구 동작은 그대로 전진이었다)")
ok, fsm, tr, node, el = run(P, rate=20.0, finalize_ok=False)
check("전진 거부", ok is False)
check("ref_refreshed=False", fsm._ref_refreshed is False)
check("WAIT_RETURN 1회", fsm.wait_return_called == 1)
check("SS_REF_FAIL 이벤트", any(e[0] == "SS_REF_FAIL" for e in node.events), node.events)

# 7. walk 정착 대기
print("7) ss_walk_settle_sec → 수집 시작 전에 대기하고 안전을 확인한다")
ok, fsm, tr, node, el = run(dict(P, ss_walk_settle_sec=0.6), rate=20.0)
check("전진 허용", ok is True)
check("대기만큼 늘어남", el >= 0.6, f"{el:.2f}s")
check("수집은 대기 후 시작", tr.t0 is not None and (tr.t0 - fsm._t0) >= 0.6,
      None if tr.t0 is None else f"{tr.t0 - fsm._t0:.2f}s")

print("7b) walk 정착 대기 중 abort → 전진 취소, 수집 시작 안 함")
ok, fsm, tr, node, el = run(dict(P, ss_walk_settle_sec=0.6), rate=20.0, state="SS_IDLE")
check("전진 거부", ok is False)
check("수집 시작 안 함", tr.n_start == 0, tr.n_start)
check("WAIT_RETURN 호출 안 함", fsm.wait_return_called == 0)

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("모든 검증 통과")
