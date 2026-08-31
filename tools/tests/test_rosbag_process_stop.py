#!/usr/bin/env python3
"""Rosbag shutdown escalates and cannot be interrupted by a second Ctrl+C."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "payload_rl"))

import payload_rl.sac_calibrator as calibrator  # noqa: E402


class FakeStream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeProc:
    def __init__(self, wait_results):
        self.pid = 43210
        self.wait_results = list(wait_results)
        self.timeouts = []

    def wait(self, timeout):
        self.timeouts.append(timeout)
        result = self.wait_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeNode:
    _stop_rosbag = calibrator.SACCalibratorNode._stop_rosbag

    def __init__(self, wait_results):
        self._bag_proc = FakeProc(wait_results)
        self._bag_log_stream = FakeStream()


def run_stop(monkeypatch, wait_results):
    sent = []
    monkeypatch.setattr(calibrator.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(calibrator.os, "killpg", lambda pgid, sig: sent.append(sig))
    node = FakeNode(wait_results)
    proc = node._bag_proc
    stream = node._bag_log_stream
    node._stop_rosbag()
    assert node._bag_proc is None
    assert node._bag_log_stream is None and stream.closed
    return sent, proc.timeouts


def test_clean_sigint_exit(monkeypatch):
    sent, waits = run_stop(monkeypatch, [0])
    assert sent == [signal.SIGINT]
    assert waits == [5.0]


def test_stuck_after_sigint_escalates_to_term(monkeypatch):
    sent, waits = run_stop(
        monkeypatch, [subprocess.TimeoutExpired("rosbag", 5.0), 0])
    assert sent == [signal.SIGINT, signal.SIGTERM]
    assert waits == [5.0, 5.0]


def test_second_ctrl_c_does_not_escape_cleanup(monkeypatch):
    sent, waits = run_stop(monkeypatch, [KeyboardInterrupt(), 0])
    assert sent == [signal.SIGINT, signal.SIGTERM]
    assert waits == [5.0, 5.0]


def test_stuck_after_term_escalates_to_kill(monkeypatch):
    timeout = subprocess.TimeoutExpired("rosbag", 5.0)
    sent, waits = run_stop(monkeypatch, [timeout, timeout, 0])
    assert sent == [signal.SIGINT, signal.SIGTERM, signal.SIGKILL]
    assert waits == [5.0, 5.0, 2.0]


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main(["-q", __file__]))
