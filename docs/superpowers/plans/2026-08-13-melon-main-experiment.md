# Melon Main Experiment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Provide reproducible G2 observability, 120-trial melon collection, frozen A/P/O/C held-out validation, and analysis for unknown trial-level payload adaptation.

**Architecture:** A checked-in melon registry generates immutable collection and validation schedules. A pure G2 tool audits proprioceptive load observability before collection. Separate fitting tools produce pooled GP, contextual oracle GP, and seed-42 SAC artifacts, while the evaluation FSM receives a four-condition schedule and never exposes true mass to SAC.

**Tech Stack:** Python 3, NumPy, scikit-learn in `yolo_env`, PyTorch in `torch_env`, ROS 2 Humble, Bash, CSV/JSON.

## Global Constraints

- Payload is fixed during every trial and may change only in WAIT_RETURN.
- `true_mass_kg` is logging/oracle-only and never enters SAC observations.
- Training uses melon IDs 1-7; melon 8 and held-out combinations never enter training.
- The logging baseline is always 9.000 kg.
- Evaluation conditions are frozen A/P/O/C and write no replay data.
- Primary held-out validation is four loads x ten blocks x four conditions = 160 trials.
- Same-mass diagnostic is 20 trials; extrapolation 2 is a separate 40-trial extension.

---

### Task 1: Melon Registry and Deterministic Schedules

**Files:**
- Create: `experiments/melon_202608/melons.json`
- Create: `payload_rl/payload_rl/melon_protocol.py`
- Create: `tools/make_melon_schedule.py`
- Create: `tools/tests/test_melon_protocol.py`

**Interfaces:**
- `load_registry(path) -> MelonRegistry` validates masses and baseline.
- `training_levels(registry) -> list[LoadLevel]` returns L0-L7 with 15 valid trials each.
- `validation_schedule(registry, seed) -> list[TrialSpec]` returns two five-block passes per four held-out loads.

- [ ] **Step 1: Write failing tests** for exact eight masses, total 2471.1 g, L0-L7 cumulative values, exclusion of #8 from training, four held-out masses, 10 A/P/O/C blocks per load, and same-mass pair difference 0.3 g.
- [ ] **Step 2: Run tests and confirm the module is missing.**
- [ ] **Step 3: Implement immutable dataclasses, validation, schedule generation and CSV/JSON output.**
- [ ] **Step 4: Generate checked-in schedules with a recorded seed and verify counts/order constraints.**
- [ ] **Step 5: Run tests and `git diff --check`.**

### Task 2: G2 Proprioceptive Observability Gate

**Files:**
- Create: `tools/g2_capture.py`
- Create: `tools/g2_analyze.py`
- Create: `tools/tests/test_g2_analyze.py`
- Create: `scripts/melon_g2.sh`

**Interfaces:**
- Capture writes 16 labeled 20 s windows grouped into eight empty/full cycles.
- `analyze(windows) -> G2Report` returns balanced accuracy, exact paired permutation p, per-feature Hedges g and direction stability.

- [ ] **Step 1: Write failing synthetic tests** for leakage-column exclusion, window medians, leave-one-cycle-out grouping, all 256 label swaps, and the joint pass thresholds `accuracy>=0.70`, `p<=0.05`, `|g|>=0.8` with 6/8 stable signs.
- [ ] **Step 2: Run tests and verify expected failures.**
- [ ] **Step 3: Implement the pure analyzer with a fixed standardized L2 logistic classifier and deterministic solver seed.**
- [ ] **Step 4: Implement read-only capture prompts; it must not apply robot parameters or start walking.**
- [ ] **Step 5: Add a wrapper that prints the alternating load order and refuses to proceed to collection on FAIL.**
- [ ] **Step 6: Run tests in `yolo_env` and a synthetic end-to-end smoke test.**

### Task 3: 120-Transition Collection Contract

**Files:**
- Create: `scripts/s2_melon_collect.sh`
- Create: `tools/melon_session_monitor.py`
- Create: `tools/tests/test_melon_collection_contract.py`
- Modify: `payload_rl/payload_rl/sac_calibrator.py`
- Modify: `payload_rl/payload_rl/stationary_fsm.py`

**Interfaces:**
- Launcher consumes the generated training schedule and G2 PASS report.
- Monitor verifies expected load level, melon IDs, true-mass acknowledgment and valid-transition count before allowing the next level.

- [ ] **Step 1: Write failing tests** requiring 15 valid transitions per level rather than 15 attempts, WAIT_RETURN-only load changes, baseline 9.000 kg, #8 rejection, and true mass excluded from `_build_obs`.
- [ ] **Step 2: Run tests and confirm current generic collection lacks this contract.**
- [ ] **Step 3: Add melon metadata parameters/log columns without changing default non-melon behavior.**
- [ ] **Step 4: Implement launcher and monitor; the monitor gives instructions but never moves the robot.**
- [ ] **Step 5: Add resume checks so registry/schedule mismatch is fatal and valid counts persist across node restarts.**
- [ ] **Step 6: Run collection tests, existing session-state tests, compileall and shell syntax checks.**

### Task 4: Pooled GP, Contextual Oracle GP, and Frozen SAC Artifacts

**Files:**
- Create: `payload_rl/payload_rl/melon_models.py`
- Create: `tools/fit_melon_models.py`
- Create: `tools/tests/test_melon_models.py`
- Modify: `scripts/s3_offline.sh`

**Interfaces:**
- `fit_pooled(buffer, metadata) -> FixedCorrection` ignores true mass.
- `fit_contextual(buffer, metadata) -> ContextualGP` uses added mass only as privileged context.
- SAC uses 35D proprioception/agent state, selected hidden width and fixed seed 42.

- [ ] **Step 1: Write failing synthetic tests** proving pooled GP is mass-invariant, contextual GP changes with mass, SAC input excludes true mass, held-out melon IDs never appear in fit rows, and manifests bind every artifact to the audited buffer.
- [ ] **Step 2: Run tests and verify failures.**
- [ ] **Step 3: Implement fits, action-bound/OOD reports, serialization, and manifests.**
- [ ] **Step 4: Add the melon mode to the offline wrapper with explicit `--seed 42` and no automatic selection from robot results.**
- [ ] **Step 5: Run tests and a synthetic fitting smoke test in both environments.**

### Task 5: Four-Condition Frozen Validation Launcher

**Files:**
- Create: `scripts/s2_eval_melon_rcb.sh`
- Create: `tools/tests/test_melon_eval_contract.py`
- Modify: `payload_rl/payload_rl/stationary_fsm.py`
- Modify: `payload_rl/payload_rl/sac_calibrator.py`

**Interfaces:**
- Conditions: A no correction, P fixed pooled GP, O contextual GP queried by logging mass, C frozen SAC that cannot access logging mass.
- Launcher consumes one generated held-out schedule and all three artifact manifests.

- [ ] **Step 1: Write failing tests** for exact A/P/O/C counts, 10 blocks/load, two-pass load order, frozen eval/no buffer writes, O-only true-mass access, checkpoint/registry mismatch rejection, and failure logging without silent exclusion.
- [ ] **Step 2: Run tests and verify current A/B/C FSM cannot satisfy the contract.**
- [ ] **Step 3: Generalize evaluation condition dispatch to named fixed, contextual-GP and policy actions while preserving existing A/B/C behavior.**
- [ ] **Step 4: Implement the launcher and per-session immutable manifest.**
- [ ] **Step 5: Add a 20-trial A/C same-mass diagnostic schedule and separate 40-trial extrapolation-2 generator.**
- [ ] **Step 6: Run new and existing FSM/session tests plus shell syntax checks.**

### Task 6: Melon Statistical Report and B-Place Guide

**Files:**
- Create: `tools/stats_melon_rcb.py`
- Create: `tools/tests/test_stats_melon_rcb.py`
- Create: `results/payload_rl/docs/melon_experiment_guide_20260814.md`
- Modify: `scripts/tomorrow_lidar_longrange.sh`

**Interfaces:**
- Analyzer consumes joined trial metrics and registry/schedule manifests.
- Produces load-by-condition tables, block-aware primary P-C contrast, condition-load interaction, interpolation/extrapolation separation, recovery ratio uncertainty, and failure rates.

- [ ] **Step 1: Write failing synthetic tests** for block pairing, P-C primary contrast, P-O information value, interaction direction, zero/negative denominator handling, interpolation/extrapolation split, and inclusion of aborted trials in failure rates.
- [ ] **Step 2: Run tests and verify the analyzer is absent.**
- [ ] **Step 3: Implement the analyzer with effect sizes and bootstrap/block confidence intervals; label O as privileged oracle.**
- [ ] **Step 4: Write the terminal-by-terminal guide for G2, 120 collection, audit/fitting, 160 validation, 20 diagnostic and optional 40 extrapolation trials.**
- [ ] **Step 5: Include expected durations, charging breaks, physical composition checks, photos, and explicit robot-motion labels.**
- [ ] **Step 6: Run all relevant tests, compileall, shell syntax checks and `git diff --check`.**

### Task 7: Executed Melon Training and Results Notebook

**Files:**
- Create: `notebooks/melon_main_experiment.ipynb`
- Create: `scripts/run_melon_notebook.sh`
- Modify: `tools/tests/test_analysis_notebooks.py`

**Interfaces:**
- Notebook parameter cell selects `g2`, `train`, or `results` stage and artifact paths.
- Cells call `g2_analyze`, `melon_models`, and `stats_melon_rcb`; reusable algorithms remain in tested modules.

- [ ] **Step 1: Extend the failing contract test** for concise cell roles, fixed seeds, manifest display, embedded tables/figures and absence of robot-motion commands.
- [ ] **Step 2: Create sections for registry audit, G2 gate, buffer QC, seed/width results, model fitting diagnostics, held-out inference, failure analysis and visualization.**
- [ ] **Step 3: Add the background execution wrapper with per-run timestamped logs and executed notebook preservation.**
- [ ] **Step 4: Execute all non-hardware cells on synthetic fixtures and confirm outputs appear directly under their cells.**
- [ ] **Step 5: Run notebook contracts and include exact execution commands in the B-place guide.**
