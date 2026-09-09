# LiDAR Braking Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Draw a fixed LiDAR reference line at departure, stop without approaching the wall dangerously, and record the settled endpoint's lateral and heading errors against that same line.

**Architecture:** Keep wall-identity and consecutive-sample decisions in the pure `lidar_wall_guard.py` module. Keep ROS Twist commands and trial accounting in `stationary_fsm.py`, using an internal LiDAR phase (`forward` or `braking`) so existing `SS_FORWARD` row tagging continues through the final settled measurement. Use a fixed two-speed pilot protocol: 0.3 m/s far approach, 0.1 m/s from 2.5 m, zero-Twist request at 1.7 m after three distinct LiDAR samples, then a stable-window gate that requires a safe final wall distance of 1.0–2.0 m. Compute final `d_lat` and heading change against the line through the actual forward-start pose and heading, not the earlier standstill reference origin.

**Tech Stack:** Python 3, ROS 2 Humble/rclpy, NumPy, standalone hardware-free test scripts.

## Global Constraints

- Do not move the robot during implementation or automated verification.
- Preserve LiDAR as stop authority; ZED marker remains comparison measurement only.
- Keep the wall RMS threshold at 0.05 m and require three distinct bad LiDAR samples before aborting.
- Count distinct sensor samples by `LidarWallSnapshot.recv_time`, never by the 10 Hz FSM poll count.
- A schedule slot is consumed only by a stable final distance in the predeclared 1.0–2.0 m collision-safe measurement band, valid final `d_lat`/heading error, and final `|d_lat|≤0.5 m`.
- Treat 1.5 m as the controller aim, not the scientific dependent variable; always retain the measured final distance so path length is auditable.
- Keep `--window 0.3` for the LiDAR room estimator during long-range tests.
- Require v3 room state with finite epoch-relative `yaw_delta`; absolute sensor mounting yaw is not a room-frame heading.
- Anchor both sensor start windows to the recorded first-forward-Twist wall time and both endpoint windows to the recorded settled-PASS time; fail official analysis when either endpoint comparison is incomplete.
- Do not commit the dirty shared worktree; verify only the files in this plan and request cross-review.

---

### Task 1: Distinct-frame approach and RMS guard

**Files:**
- Modify: `payload_rl/payload_rl/lidar_wall_guard.py`
- Test: `tools/tests/test_lidar_wall_guard.py`

**Interfaces:**
- Consumes: `LidarWallSnapshot.recv_time`, `LidarWallConfig`.
- Produces: `LidarWallGuard.update(...) -> LidarWallDecision` actions `continue`, `slow`, `finish`, or `abort`.

- [x] Add failing tests proving duplicate polls cannot fill stop, d-lateral, or RMS counters.
- [x] Add failing tests proving 2.5 m produces one `slow` decision and three distinct samples at or below 1.7 m produce `finish`.
- [x] Add failing tests proving a single RMS excursion recovers while three distinct excursions abort.
- [x] Implement timestamp de-duplication, two-stage distance decisions, and RMS confirmation.
- [x] Run `python tools/tests/test_lidar_wall_guard.py` and confirm all cases pass.

### Task 2: Stable final-pose monitor

**Files:**
- Modify: `payload_rl/payload_rl/lidar_wall_guard.py`
- Test: `tools/tests/test_lidar_settle_monitor.py`

**Interfaces:**
- Produces: `LidarSettleConfig`, `LidarSettleMonitor.start(...)`, and `LidarSettleMonitor.update(...)` with `continue`, `success`, or `fail`.

- [x] Add failing tests for a stable 1.52 m success, stable 0.90 m safety failure, duplicate-sample rejection, heading-change calculation, and timeout.
- [x] Implement a minimum 3 s braking observation, 1 s stable window, 0.06 m span bound, 7 s timeout, 1.0–2.0 m safe band, 0.5 m d-lateral bound, and 0.05 m median wall-RMS bound.
- [x] Recompute endpoint lateral error against the actual forward-start pose/heading line.
- [x] Run `python tools/tests/test_lidar_settle_monitor.py` and confirm all cases pass.

### Task 3: FSM braking phase and result accounting

**Files:**
- Modify: `payload_rl/payload_rl/stationary_fsm.py`
- Modify: `payload_rl/payload_rl/sac_calibrator.py`
- Modify: `payload_rl/config/sac_stationary_config.yaml`
- Test: `tools/tests/test_lidar_braking_fsm.py`

**Interfaces:**
- Consumes: guard `slow`/`finish` decisions and settle-monitor results.
- Produces: events `SS_LIDAR_SLOW`, `SS_LIDAR_STOP`, `SS_LIDAR_FINAL_PASS`, `SS_LIDAR_FINAL_FAIL`; explicit final distance, `d_lat`, and initial-heading error fields; success stats only after final PASS.

- [x] Add a failing hardware-free contract test for speed change, zero Twist before monitoring, continued timer polling, and final success accounting.
- [x] Add parameters for slow distance/speed, stop lead, RMS confirmation, and settling gates.
- [x] Implement forward→slow→braking behavior without leaving `SS_FORWARD` until final classification.
- [x] Record command distance separately from settled final median/time and write `lidar_stop_success` only for final PASS.
- [x] Run the contract test, Python compilation, and existing LiDAR analysis tests.

### Task 4: Operator launch protocol and deployment

**Files:**
- Modify: `scripts/s2_lidar_stop_test.sh`
- Modify: `scripts/s2_eval_lidar_rcb.sh`
- Modify: `scripts/tomorrow_lidar_longrange.sh`
- Modify: `results/payload_rl/docs/lidar_longrange_test_schedule_20260814.md`

**Interfaces:**
- Produces: a pilot-only 4 m/8 m command sequence using `lidar_room_node --window 0.3`; official RCB remains blocked until both pilots pass.

- [x] Update printed parameters and commands with the fixed two-stage/braking protocol.
- [x] Mark the 11:36 4 m and 11:39 8 m runs as excluded braking pilots.
- [x] Add same-trial endpoint output for LiDAR and ZED marker departure-line d-lateral/heading errors.
- [x] Run shell syntax checks and all relevant hardware-free tests.
- [x] Sync/build `payload_rl` into `chamdog_ws` and verify source parity.
- [x] Request independent code review before giving the next movement command.
