#!/usr/bin/env python3
"""SIGHUP/SIGTERM must enter the calibrator's graceful rosbag cleanup path."""
from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "payload_rl"
SOURCE = ROOT / "payload_rl/payload_rl/sac_calibrator.py"


@pytest.mark.parametrize("signum", [signal.SIGHUP, signal.SIGTERM])
def test_signal_sets_stop_event_instead_of_killing_process(signum):
    code = r'''
import signal
import threading
from payload_rl.process_lifecycle import (
    install_graceful_shutdown_handlers, restore_signal_handlers,
)
stop = threading.Event()
previous, state = install_graceful_shutdown_handlers(stop)
print("READY", flush=True)
if not stop.wait(5.0):
    raise SystemExit(7)
print(f"STOP {state['signal']}", flush=True)
restore_signal_handlers(previous)
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PKG)
    proc = subprocess.Popen(
        [sys.executable, "-c", code], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "READY"
        os.kill(proc.pid, signum)
        stdout, stderr = proc.communicate(timeout=8.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, stderr
    assert f"STOP {int(signum)}" in stdout


def test_calibrator_installs_handlers_before_rosbag_and_cleans_in_finally():
    src = SOURCE.read_text()
    install = "previous_handlers, shutdown_signal = install_graceful_shutdown_handlers(stop)"
    construct = "node = SACCalibratorNode()"
    assert install in src and construct in src
    assert src.index(install) < src.index(construct)
    assert "if node is not None:\n                node.shutdown()" in src
    assert "restore_signal_handlers(previous_handlers)" in src


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))
