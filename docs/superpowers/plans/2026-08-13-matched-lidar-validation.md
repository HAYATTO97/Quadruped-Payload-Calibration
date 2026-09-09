# Matched 4 m/8 m LiDAR Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a qualified, reproducible LiDAR pipeline for equal-size 4 m and 8 m A/B/C RCB evaluations using one frozen seed-42 checkpoint.

**Architecture:** Pure Python modules perform window qualification, schedule/manifest generation, and joined trial analysis. ROS-facing scripts only acquire state and launch the existing FSM. The 4 m and 8 m launchers share one schedule and parameter builder so condition counts and safety settings cannot diverge.

**Tech Stack:** Python 3, NumPy, CSV/JSON, ROS 2 Humble/rclpy, Bash, existing `StationaryFSM` and LiDAR room node.

## Global Constraints

- Never move the robot from an automated test.
- 4 m A qualification must pass before 8 m motion; 8 m A qualification must pass before 8 m RCB.
- Both official distance sessions use A/B/C 18 times each and the exact existing balanced 54-position schedule.
- A=`[0,0,8]`, B=`[0,-0.02,8]`, C=seed-42 frozen checkpoint from `[0,0,8]`.
- LiDAR failure never falls back to marker or odometry.
- Evaluation mode never trains or writes replay transitions.
- Existing marker-default collection behavior remains unchanged.

---

### Task 1: Seed-42 Checkpoint Manifest

**Files:**
- Create: `tools/checkpoint_manifest.py`
- Create: `tools/tests/test_checkpoint_manifest.py`
- Modify: `scripts/s3_offline.sh`
- Modify: `scripts/wait_bandit_retrain.sh`

**Interfaces:**
- Consumes: `checkpoint_manifest.build(buffer_path, checkpoint_path, seed, hidden, steps, early_stop_step=None)`.
- Produces: `<checkpoint>.manifest.json` with SHA-256, seed, hidden, sample count, action scale/bias and paths.

- [ ] **Step 1: Write failing manifest tests** covering deterministic hashes, `seed=42`, sample count, hidden mismatch rejection, and missing checkpoint rejection.
- [ ] **Step 2: Run `python tools/tests/test_checkpoint_manifest.py` and confirm failure because the module does not exist.**
- [ ] **Step 3: Implement the pure manifest builder and checkpoint metadata reader without importing ROS.**
- [ ] **Step 4: Add `--seed` to `s3_offline.sh`, default it explicitly to 42, pass it to `train.py`, and invoke the manifest writer only after a checkpoint exists.**
- [ ] **Step 5: Change `wait_bandit_retrain.sh` to document mean-OPE argmax, call `s3_offline.sh --seed 42`, and refuse to create `selected_hidden` before the final JSON exists.**
- [ ] **Step 6: Run manifest tests and shell syntax checks; confirm all pass.**

### Task 2: Continuous LiDAR Preflight

**Files:**
- Create: `payload_rl/payload_rl/lidar_preflight.py`
- Create: `tools/tests/test_lidar_preflight.py`
- Modify: `tools/longrange_preflight.py`

**Interfaces:**
- Consumes: `qualify(samples: Sequence[LidarWallSnapshot], expected_start_m: float, window_sec=3.0) -> PreflightReport`.
- Produces: `PreflightReport(passed, reasons, n, valid_rate, x_mean, x_sd, rms_front_median, rms_side_median, epochs, max_step)`.

- [ ] **Step 1: Write failing tests** for 90% validity, finite RMS, 5 cm median RMS, fixed epoch, 50 cm jump, 5 cm distance SD, start tolerance, and insufficient window duration.
- [ ] **Step 2: Run the test and verify expected failures.**
- [ ] **Step 3: Implement `PreflightReport` and `qualify` as pure functions.**
- [ ] **Step 4: Change the ROS probe to collect for 3 s, print every metric/reason, and exit nonzero on any failed joint criterion.**
- [ ] **Step 5: Run new tests and compile checks.**

### Task 3: Trial Integrity Analyzer

**Files:**
- Create: `payload_rl/payload_rl/lidar_trial_analysis.py`
- Create: `tools/tests/test_lidar_trial_analysis.py`
- Modify: `tools/stats_lidar_longrange.py`

**Interfaces:**
- Consumes: LiDAR rows, stats rows, event rows, optional joined marker rows keyed by `trial_uid`.
- Produces: one `TrialResult` per UID with stop reason, epoch continuity, zero-stop evidence, valid rate, RMS, distance error, lateral metrics and acceptance reasons.

- [ ] **Step 1: Write failing synthetic tests** proving an epoch split stays one failed trial, timeout cannot pass, missing zero Twist cannot pass, invalid-rate denominator includes invalid rows, and marker sign conversion yields known slope/intercept/MAE/RMSE.
- [ ] **Step 2: Run tests and confirm failures against the current epoch-only analyzer.**
- [ ] **Step 3: Implement UID-based joins and acceptance as a conjunction of termination, stop, epoch, validity, RMS and Twist evidence.**
- [ ] **Step 4: Compute `d_lat_mean`, bias, detrended residual SD, drift, endpoint, max, span and sensor agreement for each accepted trial.**
- [ ] **Step 5: Make the CLI require stats and event inputs for official PASS; retain a clearly labeled LiDAR-only exploratory mode.**
- [ ] **Step 6: Run synthetic tests and the analyzer against one historical file as a smoke test.**

### Task 4: Matched RCB Launcher and Session Manifest

**Files:**
- Create: `scripts/s2_eval_lidar_rcb.sh`
- Create: `tools/make_lidar_session_manifest.py`
- Create: `tools/tests/test_lidar_rcb_contract.py`
- Modify: `scripts/s2_eval_lidar_longrange.sh`
- Modify: `scripts/s2_eval_rcb.sh`

**Interfaces:**
- Launcher: `EVAL_CKPT=/abs/best.pt bash scripts/s2_eval_lidar_rcb.sh START_M 1.5`.
- Manifest: records distance, exact schedule, 18 counts/condition, warm-up sequence, checkpoint manifest and thresholds.

- [ ] **Step 1: Write failing source/behavior tests** requiring 54 balanced slots, five warm-ups, exact B values, evaluation mode, no replay writes, LiDAR wall stop, checkpoint manifest, and numeric start/stop validation.
- [ ] **Step 2: Run tests and verify the current nine-trial launcher fails the contract.**
- [ ] **Step 3: Implement the common 54-trial launcher and immutable pre-run session manifest.**
- [ ] **Step 4: Make the old nine-trial launcher print `PILOT ONLY` and prevent it being confused with official validation.**
- [ ] **Step 5: Correct stale B values in `s2_eval_rcb.sh` comments/operator output and the RCB protocol without changing the actual schedule.**
- [ ] **Step 6: Run contract tests and `bash -n` on every modified launcher.**

### Task 5: Hardware-Free FSM Regression and Operating Guide

**Files:**
- Create: `tools/tests/test_lidar_fsm_modes.py`
- Modify: `results/payload_rl/docs/lidar_longrange_test_schedule_20260814.md`
- Modify: `scripts/tomorrow_lidar_longrange.sh`

**Interfaces:**
- Tests use a fake node/marker/LiDAR snapshot and call real FSM methods.
- Guide prints commands but never invokes a motion launcher itself.

- [ ] **Step 1: Write failing regression tests** showing marker loss is ignored only in LiDAR mode, every LiDAR abort stops Twist and returns WAIT_RETURN, A-only tests do not call policy/write buffer, and marker-default behavior is unchanged.
- [ ] **Step 2: Run tests and verify any uncovered behavior fails.**
- [ ] **Step 3: Apply only the minimal FSM fixes required by the tests and add explicit zero-Twist event logging.**
- [ ] **Step 4: Rewrite the operator guide in gated order: build, sensors, static tape checks, 4 m preflight/A, 8 m preflight/A, sensor agreement, 4 m 54 RCB, 8 m 54 RCB, analysis.**
- [ ] **Step 5: Run the full relevant test suite, compileall, shell syntax, and `git diff --check`.**

### Task 6: Executed LiDAR Analysis Notebook

**Files:**
- Create: `notebooks/lidar_matched_validation.ipynb`
- Create: `scripts/run_lidar_notebook.sh`
- Create: `tools/tests/test_analysis_notebooks.py`

**Interfaces:**
- Notebook parameter cell accepts 4 m/8 m manifest and joined-trial paths.
- Notebook imports production analyzers; it does not duplicate metric formulas.

- [ ] **Step 1: Write a failing notebook-contract test** requiring concise Markdown purpose cells, a parameter cell, production-module imports, saved outputs, and no ROS motion calls.
- [ ] **Step 2: Run the test and verify the notebook is absent.**
- [ ] **Step 3: Create the notebook with cells for qualification, integrity checks, condition summaries, block-aware comparisons, 4 m/8 m descriptive interaction and figures.**
- [ ] **Step 4: Add a background `jupyter nbconvert --execute --inplace` wrapper with an explicit log path and nonzero failure propagation.**
- [ ] **Step 5: Execute against synthetic fixtures, confirm outputs are embedded, and rerun the contract test.**
