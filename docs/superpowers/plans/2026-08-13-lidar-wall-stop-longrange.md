# LiDAR Wall-Stop Long-Range Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the existing stationary FSM with a fail-closed LiDAR front-wall stop mode shared by 4 m/8 m one-shot tests and an A/B/C long-range pilot.

**Architecture:** `SACCalibratorNode` exposes a parsed LiDAR snapshot, while a small pure-Python guard evaluates start and forward safety state. `StationaryFSM` selects the guard only when `ss_forward_distance_source=lidar_wall`; existing marker behavior remains the default. Dedicated launchers configure one-shot A testing and A/B/C evaluation, and read-only tools handle preflight and post-run analysis.

**Tech Stack:** Python 3.10, ROS 2 Humble/rclpy, NumPy, Bash, existing `pytest`-style tests runnable directly or through pytest.

## Global Constraints

- Do not execute any command that moves the robot during implementation verification.
- Default marker collection/evaluation behavior must remain unchanged.
- LiDAR-wall mode must never fall back to marker or odometry after LiDAR failure.
- Every motion trial requires explicit operator start and must publish zero Twist on every termination path.
- Test mode writes no replay transition and performs no learning.
- Preserve all existing user changes and experimental data.

---

### Task 1: Pure LiDAR Wall Guard

**Files:**
- Create: `payload_rl/payload_rl/lidar_wall_guard.py`
- Create: `tools/tests/test_lidar_wall_guard.py`

**Interfaces:**
- Consumes: snapshots containing `recv_time`, `valid`, `x`, `d_lat`, `ref_epoch`, `rms_front`, and `rms_side`.
- Produces: `LidarWallConfig`, `LidarWallGuard.start(snapshot, now)`, and `LidarWallGuard.update(snapshot, now)` returning a decision with `action` in `continue|finish|abort` and a concrete reason.

- [ ] Write tests for start-distance acceptance/rejection, three-frame stop confirmation, stale/invalid grace, epoch change, distance jump, lateral limit, and backup travel.
- [ ] Run the test directly and confirm failure because `lidar_wall_guard` does not exist.
- [ ] Implement the minimal state-independent guard and typed decision records.
- [ ] Run the guard tests and confirm all pass.

### Task 2: Node Snapshot and Parameters

**Files:**
- Modify: `payload_rl/payload_rl/sac_calibrator.py`
- Modify: `payload_rl/config/sac_stationary_config.yaml`
- Create: `tools/tests/test_lidar_wall_node_contract.py`

**Interfaces:**
- Consumes: `/lidar_room/state` array emitted by `tools/lidar_room_node.py`.
- Produces: `node._lidar_snapshot()` returning the guard snapshot; declares all `ss_forward_distance_source` and `ss_lidar_*` parameters.

- [ ] Write source/behavior tests for safe parameter defaults and snapshot parsing, including short/missing arrays.
- [ ] Run tests and confirm expected missing-interface failures.
- [ ] Add parameters and snapshot parsing without altering default marker mode.
- [ ] Run tests and existing syntax checks.

### Task 3: FSM Integration

**Files:**
- Modify: `payload_rl/payload_rl/stationary_fsm.py`
- Create: `tools/tests/test_lidar_wall_fsm_contract.py`

**Interfaces:**
- Consumes: node parameters, `_lidar_snapshot()`, and `LidarWallGuard`.
- Produces: start gating in standstill and LiDAR decisions during forward polling; existing marker path remains intact.

- [ ] Write regression tests proving marker mode still uses marker termination and LiDAR mode ignores marker loss/distance.
- [ ] Write tests proving each LiDAR abort decision calls stop and cannot transition into another trial.
- [ ] Run tests and confirm they fail on missing integration.
- [ ] Integrate the guard at forward start/poll and record LiDAR finish/abort reasons.
- [ ] Run new and existing stationary FSM tests.

### Task 4: One-Shot Stop-Test Launcher and Preflight

**Files:**
- Create: `scripts/s2_lidar_stop_test.sh`
- Create: `tools/longrange_preflight.py`
- Create: `tools/tests/test_longrange_cli.py`

**Interfaces:**
- Consumes: `START_M [STOP_M=1.5]`, ROS topics, installed config.
- Produces: a single A-condition evaluation trial configured with the common LiDAR wall guard; preflight exits 0 only on a safe start state.

- [ ] Write CLI tests for numeric/range validation and generated ROS parameters.
- [ ] Run tests and confirm launchers are absent.
- [ ] Implement read-only preflight and launcher with explicit motion warnings and no auto-start.
- [ ] Run `bash -n`, CLI tests, and `--help` checks without ROS motion.

### Task 5: A/B/C Long-Range Launcher

**Files:**
- Create: `scripts/s2_eval_lidar_longrange.sh`
- Create: `tools/tests/test_longrange_eval_launcher.py`

**Interfaces:**
- Consumes: `START_M [STOP_M=1.5]`, required `EVAL_CKPT`, optional pilot schedule.
- Produces: balanced nine-trial A/B/C pilot using the common LiDAR guard and existing checkpoint architecture/action-scale safeguards.

- [ ] Write tests for checkpoint requirement, legacy checkpoint rejection, balanced schedule, A/B/C offsets, evaluation mode, and LiDAR parameters.
- [ ] Run tests and confirm launcher is absent.
- [ ] Implement launcher using existing `_settle_args.sh` and `_artifacts.sh` patterns.
- [ ] Run source tests and `bash -n`.

### Task 6: Long-Range Analyzer

**Files:**
- Create: `tools/stats_lidar_longrange.py`
- Create: `tools/tests/test_stats_lidar_longrange.py`

**Interfaces:**
- Consumes: LiDAR CSV/JSON plus optional marker and FSM event/stats CSV.
- Produces: trial/condition metrics, stop acceptance, LiDAR validity/fit quality, lateral metrics, and marker comparison.

- [ ] Write synthetic-data tests for epoch separation, travel/overshoot, validity, lateral drift/end/max, and marker comparison.
- [ ] Run tests and confirm analyzer is absent.
- [ ] Implement CSV analysis with loud schema/time-overlap failures.
- [ ] Run analyzer tests and a read-only smoke test on the 2026-08-11 paired logs.

### Task 7: Tomorrow Schedule and Full Verification

**Files:**
- Create: `results/payload_rl/docs/lidar_longrange_test_schedule_20260814.md`
- Create: `scripts/tomorrow_lidar_longrange.sh`

**Interfaces:**
- Consumes: completed tools and launchers.
- Produces: exact terminal-by-terminal commands for build, sensor startup, 4 m test, 8 m test, checkpoint retraining/loading, nine-trial pilot, and analysis. The helper prints commands only.

- [ ] Write source tests/checks that the helper contains all stages and never invokes a motion script.
- [ ] Implement the Korean operator schedule with PASS/STOP gates and recovery actions.
- [ ] Run all focused tests, `compileall`, `bash -n`, and `git diff --check`.
- [ ] Inspect the final diff for accidental changes to existing experimental results.

