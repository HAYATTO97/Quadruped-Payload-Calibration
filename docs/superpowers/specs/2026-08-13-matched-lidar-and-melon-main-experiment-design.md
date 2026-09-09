# Matched LiDAR Validation and Melon Main Experiment Design

## 1. Research Scope

This design separates two experiments that answer different questions.

1. **Fixed-payload distance validation** asks whether no correction, pooled GP,
   and frozen offline SAC can be evaluated reliably at both 4 m and 8 m using
   the same LiDAR measurement and stopping path.
2. **Melon main experiment** asks whether a frozen proprioception-conditioned
   SAC policy can adapt to unknown trial-level payload changes better than a
   deployable fixed GP correction, while a true-mass contextual GP provides an
   oracle upper reference.

Payload does not change during a trial. Melons are added or rearranged only
while the robot is stopped between trials. All evaluation policies are frozen:
evaluation never updates the actor, critic, GP, or replay buffer.

## 2. Final SAC Training Seed

Network width is selected from the fixed B-place buffer by the existing
five-fold, three-training-seed OPE sweep. The exact width-selection rule is the
largest mean OPE among the predeclared widths `16,32,64,128,256`; fold and seed
dispersion are reported but do not alter the selection rule.

After selecting the width, the deployable checkpoint is trained once with the
predeclared seed `42`. This seed is not selected by robot results or by choosing
the best of several final checkpoints. Additional training seeds may be run as
offline sensitivity analysis, but they are not substituted into the field
evaluation after results are observed.

The checkpoint manifest must record:

- training seed `42`;
- selected hidden width;
- exact replay-buffer path, sample count, and SHA-256;
- training step limit and early-stop step;
- action scale and bias;
- checkpoint path and SHA-256;
- creation timestamp and code revision when available.

The same frozen checkpoint is used for fixed-payload 4 m, fixed-payload 8 m,
and melon evaluation unless a later experiment is explicitly registered as a
different policy study. A load, architecture, or action-scale mismatch is a
fatal preflight failure.

## 3. LiDAR Measurement Qualification

LiDAR may become the authoritative distance and lateral metric only after all
qualification gates pass. Failure at any gate prevents the matched 4 m/8 m
evaluation; it does not silently fall back to marker or odometry.

### 3.1 Static geometry gate

At the B place, measure the front-wall distance externally at the 4.0 m,
8.0 m, and 1.5 m marks. Record the external measurement and LiDAR estimate.
Verify that the selected front and side surfaces are planar, continuous over
the travel corridor, and not changed by pillars, obstacles, people, or the
robot arm shadow.

### 3.2 Continuous preflight gate

Preflight uses a continuous 3 s observation window rather than a single
message. It requires:

- a versioned LiDAR state with reference epoch;
- at least 90% valid samples;
- finite front and side RMS on every accepted sample;
- median front and side RMS no greater than 5 cm;
- no reference-epoch change;
- no front-distance jump greater than the configured limit;
- mean start distance within 0.50 m of the requested start;
- start-distance standard deviation no greater than 5 cm;
- fresh messages throughout the window.

### 3.3 Motion and sensor-agreement gate

Run an A-condition 4.0 m to 1.5 m stop trial first and an A-condition 8.0 m to
1.5 m trial second. Each trial passes only if:

- termination reason is confirmed LiDAR threshold;
- final externally checked and LiDAR distances are both `1.50 +/- 0.15 m`;
- LiDAR valid rate is at least 90%;
- median wall-fit RMS is at most 5 cm;
- reference epoch never changes;
- no wall-distance jump, timeout, fall, lateral-limit, or backup abort occurs;
- zero Twist publication is recorded at termination.

Where marker and LiDAR overlap, compare signed lateral displacement after the
predeclared sign conversion. Report slope, intercept, Pearson correlation,
MAE, RMSE, and paired sample count. The prior exploratory `valid >= 95%`
subset is not the sole acceptance analysis; all valid trials and a
predeclared `valid >= 95%` sensitivity subset are both reported.

## 4. Fixed-Payload Matched 4 m and 8 m Evaluation

After LiDAR qualification, conduct two separate randomized complete-block
sessions using the same LiDAR metric and stop controller.

### 4.1 Conditions

- **A — no correction:** `(0.0, 0.0, 8.0 kg)`.
- **B — B-place pooled GP fixed correction:** `(0.0, -0.02, 8.0 kg)`.
- **C — frozen offline SAC:** starts at `(0.0, 0.0, 8.0 kg)` and uses the
  seed-42 selected-width checkpoint.

Documentation, launcher parameters, and operator display must show these exact
values. Historical A-place B settings `(0.0, -0.03, 9.0 kg)` are not used.

### 4.2 Repetitions and schedule

- 4 m session: 18 blocks x A/B/C = 54 analyzed trials.
- 8 m session: 18 blocks x A/B/C = 54 analyzed trials.
- Both sessions use the same predeclared 54-position balanced RCB schedule.
- Five A/B/C/A/B cycling warm-up trials precede analyzed trials and are logged
  with `warmup=1` but excluded from the primary comparison.
- Measurement failures are retried without consuming their scheduled slot and
  are still counted by condition and reason.
- Safety failures are outcomes, not silently discarded observations.

Separate sessions are chosen because physically alternating 4 m and 8 m every
block would impose excessive repositioning and handling. Consequently each
distance supports a valid within-distance A/B/C comparison, but the difference
between 4 m and 8 m is a secondary session-confounded comparison rather than a
pure causal distance effect.

### 4.3 Fixed-payload outcomes

The primary outcome at each distance is trial-level mean absolute LiDAR
lateral displacement, `d_lat_mean`. Secondary outcomes are signed bias,
detrended residual SD, `drift_cm_per_m`, terminal displacement, maximum
absolute displacement, valid rate, wall RMS, stop error, completion rate, and
safety-failure rate.

Within each distance, analyze the three conditions by block-aware Friedman and
paired Wilcoxon tests with three-pair Bonferroni correction. Report paired
effect sizes and 95% confidence intervals. Do not interpret a nonsignificant
result as equivalence without a separately declared equivalence margin and
test.

The 4 m versus 8 m comparison reports descriptive interaction estimates and
confidence intervals, explicitly retaining the session-confounding caveat.

## 5. Melon Main Experiment

### 5.1 Main question and information structure

The real deployment premise is that the robot does not know individual melon
mass. Frozen SAC receives only deployment-available proprioception plus its
declared agent state; `true_mass_kg` is logging-only and must not enter SAC
observations. The main head-to-head comparison is therefore deployable pooled
GP versus deployable proprioception-conditioned SAC.

The four evaluation conditions are:

- **A — no correction:** performance floor.
- **P — GP-pooled:** fixed correction learned without true mass; deployable.
- **O — GP-contextual oracle:** correction conditioned on logged true added
  mass; not deployable under the unknown-mass premise.
- **C — frozen SAC:** proprioception-conditioned, true mass hidden; deployable.

Primary contrast: `P versus C`. Secondary contrasts: A versus each correction,
and P versus O as the value of true mass information. The descriptive recovery
ratio is `(P - C) / (P - O)` on a lower-is-better outcome and is reported only
when the denominator is meaningfully positive, with uncertainty and without
clipping to `[0,1]`.

### 5.2 G2 observability gate

Before collecting 120 training trials, record stationary proprioception windows
for empty basket and maximum planned training load. The analysis excludes
declared `payload_mass`, offsets, true-mass logging, trial index, and other
leakage features. It evaluates whether the physical 29D proprioception contains
repeatable load information, with special attention to joint positions.

Collect eight paired cycles of `empty 20 s -> full 20 s`, reversing the order
for every second cycle. Use one median feature vector per 20 s window rather
than treating autocorrelated frames as independent observations. Cross-validation
leaves out both windows of one cycle at a time, and a fixed regularized logistic
classifier is fit only on the other seven cycles. Report per-feature Hedges'
effect sizes, leave-one-cycle-out balanced accuracy, and an exact paired-label
permutation p-value over the 256 possible within-cycle label swaps.

G2 passes only if balanced accuracy is at least 0.70, permutation `p <= 0.05`,
and at least one physical proprioception feature has `|Hedges' g| >= 0.8` with
the same effect direction in at least six of eight cycles. These are joint
requirements. Failure means the contextual-SAC premise is not supported and
the 120-trial collection is paused for redesign; the threshold is not changed
after viewing G2 data.

### 5.3 Measured melon masses

The eight measured melons are:

| ID | Mass (g) |
|---|---:|
| 1 | 273.4 |
| 2 | 266.3 |
| 3 | 284.8 |
| 4 | 312.1 |
| 5 | 334.6 |
| 6 | 322.9 |
| 7 | 343.3 |
| 8 | 333.7 |

The sum is 2471.1 g. The logging baseline remains exactly `9.000 kg`; it is a
stable reference constant, not a claim that the fixed equipment was weighed at
9 kg. Changing this baseline between training and validation is prohibited.

### 5.4 Training collection

Melons 1 through 7 form eight cumulative training levels. Melon 8 is prohibited
from training and reserved for held-out validation compositions.

| Level | Basket composition | Added mass (g) | Logged true mass (kg) | Trials |
|---:|---|---:|---:|---:|
| L0 | empty | 0.0 | 9.0000 | 15 |
| L1 | #1 | 273.4 | 9.2734 | 15 |
| L2 | #1-#2 | 539.7 | 9.5397 | 15 |
| L3 | #1-#3 | 824.5 | 9.8245 | 15 |
| L4 | #1-#4 | 1136.6 | 10.1366 | 15 |
| L5 | #1-#5 | 1471.2 | 10.4712 | 15 |
| L6 | #1-#6 | 1794.1 | 10.7941 | 15 |
| L7 | #1-#7 | 2137.4 | 11.1374 | 15 |

Total training collection is 120 trials in one session. One melon is added
only at a WAIT_RETURN boundary after the preceding level has 15 valid training
transitions. `set_true_mass` is updated and confirmed before the next trial.
Attempted, measurement-failed, and safety-failed trials are logged separately;
the target is 15 valid training transitions per level, not merely 15 attempts.

Training collection may learn online as currently configured, but the final P,
O, and C models are refit offline from the frozen, audited melon buffer. All
filter rules and exclusions are recorded before fitting.

### 5.5 Held-out validation loads

The primary validation uses four held-out loads:

| Role | Composition | Added mass (g) |
|---|---|---:|
| interpolation 1 | #5 + #7 | 677.9 |
| interpolation 2 | #4 + #6 + #7 + #8 | 1312.0 |
| interpolation 3 | #3 through #8 | 1931.4 |
| extrapolation 1 | #1 through #8 | 2471.1 |

At each held-out load, run 10 randomized complete blocks containing A/P/O/C
once each: 40 trials per load and 160 trials total. Keep the melon composition
fixed within a block and randomize condition order. To reduce load-time
confounding, split validation into two five-block passes whose load order is
pre-randomized independently; do not complete all ten blocks for every load in
strict ascending order.

Optional extrapolation 2 uses melons 1 through 8 plus one or two newly bought,
individually weighed, validation-only melons. It adds 10 A/P/O/C blocks = 40
trials and is analyzed separately because its mass is not yet fixed.

### 5.6 Same-mass, different-composition diagnostic

Use two nearly equal-mass compositions:

- #1 + #5 = 608.0 g;
- #3 + #6 = 607.7 g.

Run A and C five times for each composition, for 20 trials total. This is a
diagnostic of placement/composition sensitivity, not part of the primary
four-condition test. Record basket placement using a fixed placement rule and
photograph each composition. A difference indicates that total mass alone is
insufficient and that spatial load distribution contributes to the context.

### 5.7 Melon outcomes and analysis

Primary outcome is trial-level `d_lat_mean`, analyzed with load and condition
as fixed effects and acquisition block as a blocking/repeated factor. Include
the condition-by-load interaction: adaptation requires C to change relative to
P across held-out loads, not merely have a lower global mean.

Report interpolation and extrapolation separately. Secondary outcomes are
signed bias, residual SD, drift, endpoint, maximum deviation, completion and
safety-failure rates, applied correction, and OOD/action-coverage diagnostics.
The oracle O condition is labeled privileged-information reference, not a
deployable competitor.

## 6. Time and Data Budget

Expected rates use the observed B-place throughput of approximately 1.50
trials per minute and add handling margin.

- G2 observability gate: 15-20 minutes.
- Melon training: 120 valid trials, approximately 80 minutes of trial cycle
  time plus 12-20 minutes handling, about 1 h 40 min total.
- Offline audit, SAC training, and GP fits: approximately 20-40 minutes.
- Primary melon validation: 160 trials, approximately 2 h to 2 h 40 min.
- Same-mass diagnostic: 20 trials, approximately 15-20 minutes.
- Optional extrapolation 2: 40 trials, approximately 30-40 minutes.

The primary melon program without optional extrapolation 2 is 300 robot trials
(120 training + 160 validation + 20 diagnostic), approximately 3 h 55 min to
4 h 40 min excluding charging and fault recovery. With optional extrapolation
2 it is 340 trials, approximately 4 h 25 min to 5 h 20 min.

Fixed-payload matched LiDAR validation is separate: 108 analyzed trials plus
10 warm-up trials and two A stop gates. It is not counted in the melon totals.

## 7. Logging and Reproducibility

Every trial must carry a unique trial UID and record:

- experiment family, distance, condition, block, within-block position, and
  warm-up flag;
- melon IDs, composition ID, load level, added mass, and logged true mass;
- applied offsets, declared payload mass, policy checkpoint and seed;
- LiDAR reference epoch, valid rate, wall quality, start/stop distance, and
  termination reason;
- marker metrics where available;
- operator discard, measurement failure, fall, and safety abort reasons.

Each session writes an immutable manifest containing the schedule, checkpoint
manifest, sensor thresholds, code/config hashes, external distance checks,
lighting, battery changes, basket placement rule, and operator notes.

## 8. Safety and Stop Rules

- The operator explicitly starts every trial and manually restores the start
  line.
- No automatic next trial begins after a finish or failure.
- A fall, LiDAR reference change, wall jump, stale/invalid LiDAR, excessive
  lateral displacement, obstacle, or operator abort stops motion immediately.
- 4 m A stop qualification must pass before 8 m motion.
- 8 m A stop qualification must pass before either 8 m RCB session.
- Extrapolation loads proceed only after stationary posture and G2/safety
  checks at the new load.
- The known possibility that fixed equipment plus melons exceeds the nominal
  V60 payload limit is reported as an explicit safety and external-validity
  limitation; prior operator experience is not treated as a measured safety
  certification.

## 9. Interpretation Boundaries

- Fixed-payload results demonstrate correction performance at the tested B
  place; they do not by themselves establish the value of state-conditioned RL.
- The melon condition-by-load result is the main evidence for or against
  proprioceptive adaptation.
- A successful 8 m session demonstrates long-range robustness under the tested
  geometry, not environment-independent generalization.
- The separate 4 m and 8 m sessions do not identify a pure causal distance
  effect.
- OPE selects a candidate; untouched robot trials provide the external test.
- Nonsignificance is not equivalence.
- Failed or aborted trials and sensor qualification failures remain visible in
  all reports.
