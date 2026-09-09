# LiDAR Wall-Stop Long-Range Evaluation Design

## Goal

Extend the existing stationary evaluation FSM so the robot can start at a
command-line-selected distance from a fixed front wall (first 4 m, then 8 m),
walk automatically, and stop at 1.5 m using LiDAR rather than AprilTag distance.
After both stop tests pass, use the same distance controller for an A/B/C
long-range evaluation starting near 8 m.

The 8 m test means approximately 6.5 m of travel: start with the front wall at
8 m and stop with it at 1.5 m.

## Scope

This work adds:

- a LiDAR-wall distance mode to the existing stationary FSM;
- an A-only, one-shot stop test parameterized by start and stop distance;
- an A/B/C long-range evaluation launcher using the same controller;
- a read-only preflight checker;
- a post-run analyzer and an operator schedule with exact commands;
- hardware-free unit and source-level regression tests.

It does not replace the official approximately 2.5 m marker-based RCB
evaluation. The long-range run is a separate robustness evaluation. It does
not collect training data or update the policy.

## Architecture

### Reuse the existing FSM

`StationaryFSM` remains the sole owner of condition application, walking,
fall handling, Twist stop, operator-controlled trial start, and return-to-start
workflow. A new explicit distance-source setting selects LiDAR wall distance
for forward progress and stopping. Default behavior remains marker-based so
existing collection and evaluation scripts do not change behavior.

The LiDAR state already received by `SACCalibratorNode` becomes a small typed
snapshot API for the FSM. The snapshot contains receive age, validity, front
wall distance `x`, lateral displacement `d_lat`, yaw, and wall-quality fields
available on `/lidar_room/state`.

### Shared controller for test and evaluation

Both launchers use exactly the same FSM LiDAR stopping path:

- `scripts/s2_lidar_stop_test.sh START_M [STOP_M]` runs one A-condition trial,
  with policy learning and replay-buffer writes disabled;
- `scripts/s2_eval_lidar_longrange.sh START_M [STOP_M]` runs A/B/C evaluation
  with a supplied, newly trained checkpoint.

No separate motion controller is introduced. This prevents a successful stop
test from exercising different code than the real evaluation.

## Parameters and Command-Line Contract

New ROS parameters are namespaced with `ss_lidar_` and have safe defaults that
leave legacy behavior disabled:

- `ss_forward_distance_source`: `marker` by default; `lidar_wall` enables this
  feature.
- `ss_lidar_expected_start_m`: expected front-wall distance, supplied by the
  launcher as `4.0` or `8.0`.
- `ss_lidar_stop_distance_m`: normal stop threshold, default `1.5`.
- `ss_lidar_start_tolerance_m`: maximum start-distance error, default `0.5`.
- `ss_lidar_max_age_sec`: freshness limit, default `0.5`.
- `ss_lidar_invalid_grace_sec`: maximum continuous invalid/missing interval,
  default `1.0`.
- `ss_lidar_stop_confirm_frames`: consecutive valid below-threshold samples,
  default `3`.
- `ss_lidar_max_step_m`: maximum plausible change between samples, default
  `0.5`; a larger jump is treated as a wall-identity failure.
- `ss_lidar_dlat_limit_m`: lateral emergency threshold, default `0.5`.
- `ss_lidar_dlat_confirm_frames`: consecutive lateral-limit samples, default
  `3`.

Launcher interfaces:

```bash
bash scripts/s2_lidar_stop_test.sh 4.0
bash scripts/s2_lidar_stop_test.sh 8.0 1.5

EVAL_CKPT=/absolute/path/to/new_best.pt \
  bash scripts/s2_eval_lidar_longrange.sh 8.0 1.5
```

Both launchers reject missing, nonnumeric, or unsafe distances. `START_M` must
be greater than `STOP_M` by at least 1 m. The evaluation launcher refuses a
missing checkpoint and retains the existing legacy-checkpoint guard.

## Preflight and Start Gate

Before motion, the FSM requires all of the following for a continuous settling
window:

- `/lidar_room/state` is fresh;
- both reference walls are valid;
- front-wall distance is within the configured start tolerance;
- front-wall and side-wall fits satisfy the configured quality limits;
- the per-trial LiDAR reference has been established at `SS_STANDSTILL`;
- the robot is not in a fall state.

Failure leaves the robot stopped and returns a concrete reason. It never falls
back to marker or odometry for forward motion.

`tools/longrange_preflight.py` provides the same checks before launching the
FSM and prints PASS/FAIL with the observed distance, state age, validity, wall
RMS, and reference epoch. It performs no motion and changes no parameters.

## Forward Control and Stop Rules

At forward start, the FSM records `x_start` and `ref_epoch`. During forward
motion it polls LiDAR state and applies these rules in priority order:

1. Existing fall handling stops immediately.
2. Stale or invalid LiDAR longer than the grace period stops immediately and
   marks the trial invalid.
3. A reference-epoch change during motion stops immediately.
4. A front-distance jump larger than the configured maximum stops immediately;
   the FSM must not continue after probable wall switching.
5. Consecutive lateral-limit violations stop immediately.
6. Consecutive samples with `x <= stop_distance` complete the trial normally.
7. A travel backup at `x_start - x >= expected_travel + 0.3 m` stops the robot
   and marks the trial invalid rather than allowing further motion.
8. The existing forward timeout remains a final safety stop. Launchers set it
   from requested travel and configured speed with explicit margin.

Marker detection, loss, distance, and heading do not control stopping in this
mode. Marker frames are still logged when available for LiDAR comparison.

The stop result records target distance, first threshold time, Twist-stop time,
final LiDAR distance, overshoot, validity rate, reference epoch, maximum
absolute lateral displacement, and termination reason.

## Trial Modes

### One-shot A stop test

- Force condition A `(0, 0, 8.0 kg)`.
- Do not load or call a policy.
- Do not add transitions to the replay buffer or train.
- Require an explicit operator start command.
- Run exactly one trial and exit after writing results.
- Test order is fixed: 4 m to 1.5 m first, then 8 m to 1.5 m.

### A/B/C long-range pilot

- Use evaluation mode so no training data are written.
- A is `(0, 0, 8.0 kg)`.
- B is `(0, -0.02, 8.0 kg)` unless a newly fitted GP value is deliberately
  supplied and recorded.
- C starts at `(0, 0, 8.0 kg)` and uses the explicitly supplied new checkpoint.
- Start with a balanced randomized nine-trial pilot: three trials per
  condition. Do not immediately run the 54-trial short-range schedule.
- Each trial requires manual physical return to the configured start line and
  explicit restart.

## Acceptance and Abort Criteria

The 4 m stop test must pass before the 8 m test is attempted. The 8 m test must
pass before the A/B/C pilot.

A stop test passes only when:

- final front-wall distance is `1.5 m +/- 0.15 m`;
- LiDAR valid-window rate is at least 90%;
- median front/side wall-fit RMS is at most 5 cm;
- no reference-epoch change or wall-distance jump occurred;
- an explicit zero Twist was published at termination;
- the termination reason is the confirmed LiDAR threshold, not timeout or
  backup travel.

Any fall, LiDAR loss, wall switch, lateral limit, or operator abort fails the
trial. Failure produces a report but must not automatically begin another
trial.

## Analysis

`tools/stats_lidar_longrange.py` consumes LiDAR CSV/JSON, marker frames when
available, and the FSM stats/event log. It reports per trial and per condition:

- front-wall start, stop, travel, and stop overshoot;
- LiDAR valid rate and wall-fit RMS;
- signed lateral bias, residual standard deviation, `drift_cm_per_m`,
  `d_lat_end`, and `d_lat_max_abs`;
- termination and safety-failure counts;
- time-overlapped LiDAR-versus-marker slope, intercept, correlation, MAE, and
  RMSE for the portion where marker measurements exist.

Epochs are never mixed. Analysis fails loudly when required columns, time
overlap, or reference history are missing.

## Tomorrow's Operating Schedule

A checked-in schedule document and a command-printing helper cover:

1. synchronize project to the ROS workspace using the repository build helper;
2. start LiDAR driver and `lidar_room_node` in separate terminals;
3. run read-only preflight at the 4 m line;
4. run the one-shot 4 m stop test and analyze it;
5. move to the 8 m line, repeat preflight, stop test, and analysis;
6. verify the newly trained checkpoint loads and reports its architecture and
   action scale;
7. run the nine-trial A/B/C long-range pilot;
8. analyze LiDAR validity, stopping, lateral metrics, and marker agreement;
9. proceed to more repetitions only after reviewing the pilot acceptance
   criteria.

All commands that move the robot are visibly labeled. The schedule never runs
motion commands automatically; the operator copies or invokes each stage.

## Testing

Hardware-free tests cover:

- start/stop argument validation;
- start-distance gate pass/fail;
- confirmed three-frame threshold stopping;
- stale/invalid LiDAR abort;
- epoch-change and distance-jump abort;
- lateral-limit abort;
- marker loss being ignored only in explicit LiDAR-wall mode;
- default marker behavior remaining unchanged;
- one-shot mode never writing replay data or starting a second trial;
- analyzer calculations on synthetic trial logs.

Source-level tests verify launcher parameters and safety defaults. Actual robot
motion is not executed during implementation verification.
