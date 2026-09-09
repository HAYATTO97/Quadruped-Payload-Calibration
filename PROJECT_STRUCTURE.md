# payload_rl_project 구조 문서

마지막 갱신: 2026-09-09 (자동 생성 초안, Claude)

읽기 전용 조사(파일 헤더·docstring·런처·설정·문서)로 확인한 내용만 적었다. 확인하지 못한 것은 "(미확인)" 으로 표시한다.
날짜별 경위는 `worklog/`, 살아있는 기준 문서는 `results/payload_rl/docs/` 를 따른다. 이 문서는 그 둘을 대체하지 않는다.

## 0. 한 줄 요약

Ghost Robotics Vision 60 4족 로봇에 짐(고정 페이로드 또는 참외 바구니)을 실었을 때 생기는 직진 횡편차(lateral drift)를,
정지 상태에서 보정값(offset_x, offset_y, mass)을 정해 줄이는 ROS2 패키지 + 실험 도구 + 두 에이전트(Claude/Codex) 협업 우편함.
연구 흐름은 두 갈래다 — (A) 고정 페이로드 R120 무작위 수집 → 오프라인 B/C 선택 → 물리 비교(탐색 C·A0 4팔 완료),
(B) 참외 순차 적재 sequence-v3 (DEV 수집 → 학습 → B/G/C 3팔 짝 평가; 2026-09-09 기준 물리 실행 전, READY=NO 정상).

## 1. 디렉토리 구조 (상위 2단계)

```
payload_rl_project/
├── AGENTS.md, CLAUDE.md        에이전트 규약 진입점 (.agents/README.md 를 먼저 읽게 함)
├── README.md                    공개용 개요·06-12 3-way 결과·R120 전환 안내
├── payload_rl/                  ROS2 ament_python 패키지 (실물 ws 는 ~/chamdog_ws/src/payload_rl 별개 사본)
│   ├── payload_rl/              노드·순수 로직 모듈 전부 (§2)
│   ├── config/                  sac_stationary_config.yaml, melon_sequence_v2/v3.yaml, official_data_exclusions.yaml, zed_override.yaml, foxglove_layout.json
│   ├── launch/                  sac_stationary.launch.py 1개
│   ├── resource/, setup.py, setup.cfg, package.xml   ament 메타. console_scripts: sac_calibrator/train/analyze_eval/marker_monitor/set_melon_load
│   └── GUIDE.md                 정지 bandit 파이프라인·FSM·파라미터 가이드 (08-04 기준)
├── tools/                       비-ROS CLI 도구 (분석·스케줄·게이트·플롯) + tests/ (pytest, 90 파일 + fixture 1)
├── scripts/                     실기 런처(s2_*.sh)·오프라인(s3_offline.sh)·ws 동기화(sync_to_ws.sh)·라이다/Foxglove 기동
│   └── patches/                 T10_T12_fsm_wiring.md — 적용 보류된 배선 제안 문서
├── results/                     실험 산출물
│   ├── payload_rl/docs/         살아있는 기준 문서·사전등록·런북 (§4)
│   ├── payload_rl/analysis/     R120 v4 분석 (gp_sensitivity, p_bias_recovery, pretrain_distribution)
│   ├── payload_rl/model_select/ bandit_2x2·R120 v4 seed11~13 ckpt+manifest·selection_report
│   ├── payload_rl/exploratory_c_20260902/, exploratory_a0_20260903/   탐색 C·A0 물리세션 계약 manifest·분석 JSON
│   ├── payload_rl/lidar_room/, lidar_stop_*/, eval_lidar_4.0m_*/     라이다 계측 로그·정지시험 (eval_lidar 는 공식 제외)
│   ├── payload_rl/marker_lateral/, marker_probe/, marker_reference/  마커 정확도·프로브·8m 기준선 품질
│   ├── payload_rl/learning_curves/, phase1_20260821/, phase1_20260824/, notebook_logs/
│   ├── eval_3way_20260612/, buffers/, offline_ckpts/  06-12 3-way 원본 (README 결과의 출처)
│   └── settle_*/                정착 시간 실측
├── docs/                        배경 문서(experiment_background, offline_sac_background, R120 rationale, LIDAR_L2, 라이다-마커 매칭 프로토콜), 그림
│   └── superpowers/plans|specs/ 08-13~14 라이다·참외 계획/설계 초안
├── experiments/melon_202608/    참외 v1 registry(8개, ID 1..8) + generated/ 스케줄 — v3 에서 재사용 금지
├── notebooks/                   rl_run_and_plot, lidar_matched_validation, melon_main_experiment, sitea_o100_fit_retrain_validate
├── config/unilidar_l2.yaml      Unitree L2 드라이버 파라미터 (lidar_up.sh 가 로드)
├── worklog/                     날짜별 작업일지 (.gitignore 로 공유 제외) — §4
├── .agents/                     Claude–Codex 우편함 — §4
├── .claude/settings.local.json  Claude Code 로컬 권한
├── .codex/                      비어 있음
├── payload_rl_RL_Project_Report.docx   tools/make_report.py 산출 보고서 (untracked)
└── 라이다 위치 추정.jpg         루트에 놓인 참고 이미지 (어디서도 참조 안 됨, 미확인)
```

## 2. 코드 역할

### 2-a. payload_rl/payload_rl — pin 9 / 고정 페이로드 SAC 파이프라인
"pin 9" 는 A0/탐색 C 프로토콜이 sha 로 동결한 실행 모듈 집합을 가리킨다(정확한 9개 목록은 `exploratory_c.py`·`tools/expc_manifest.py` 참조, 여기서는 미열거).

| 파일 | 역할 |
|---|---|
| `sac_calibrator.py` (192 KB) | 온라인 SAC 보정 ROS 노드. 센서 snapshot·marker_tracker·agent·buffer·Twist 제어·`/set_param` 적용 등 공통 인프라. AprilTag 검출(pupil_apriltags)도 여기 있음 |
| `stationary_fsm.py` (200 KB) | 정지 보정 bandit FSM + 세션 루프 (STANDSTILL→DECIDE→FORWARD→REWARD→WAIT_RETURN). R120/stationary 보상은 이 파일의 `d_lat_rms` 경로. 스케줄·trial_uid·세션 상태 재개 |
| `agent.py` | SAC actor/critic (MLP), select_action/update/save/load |
| `mdp.py` | 32D obs(proprio 29 + agent state 3), 3D action, reward 정의 |
| `replay_buffer.py` | numpy npz replay buffer |
| `common.py` | 센서 스냅샷·CSV 헤더·횡편차 추적기 유틸 |
| `marker_tracker.py` | 기준선(p0,h0) 기반 AprilTag 추적, `d_lateral = cross2d(h0, p_t−p0)` |
| `marker_monitor.py` | `/marker_accuracy/state` 구독 rich.live 모니터 (docstring 이 언급하는 marker_accuracy.launch.py 는 이 저장소에 없음) |
| `marker_reference_quality.py` | 반복 기준선 추정 품질의 순수 분석 (8m 검사용) |
| `lidar_wall_guard.py` / `lidar_preflight.py` / `lidar_trial_analysis.py` | 라이다 정면벽 정지 fail-closed 결정 / 연속창 자격 / 공식 라이다 시행 무결성 (순수 로직) |
| `train.py` | 오프라인 학습 (offline_sac γ=0 bandit / bc), train-val split, psh 경계 |
| `gp_estimate.py` | (θ, |d_lat|) GP 적합 → θ̂ (조건 B, sklearn → yolo_env) |
| `filter_buffer.py` | marker_lost / pose flip 오염 trial 제거 |
| `compare_policies.py`, `analyze_eval.py` | dirty99 vs clean82 비교 / eval_meta↔stats 매핑 분석 |
| `offline_selection.py` | R120 오프라인 선택 순수 로직 (사전등록 §2~4, T1·T2·T5·T6) |
| `collection_integrity.py` | R120 수집 정합성 순수 로직 (T10~T12). docstring 은 "FSM 에서 아직 호출되지 않음" 이라 적혀 있으나 현재 배선 여부는 미확인 |
| `session_contract.py` | 수집 세션 계약 provenance(탐색 상자·warmup·보상 계약) 생성 |
| `process_lifecycle.py` | SIGHUP/SIGTERM → threading event 변환(rosbag 정리용) |
| `set_true_mass.py` | 실측 하중 입력기 (`/payload_rl/true_mass_kg`, 로그 전용) |

### 2-b. A0 / expc 프로토콜 모듈
| 파일 | 역할 |
|---|---|
| `exploratory_c.py` | 탐색적 C 물리시험 동결 계약(`Protocol`, 사전등록 v3 sha 고정). FSM·스케줄·분석기가 같은 상수를 공유하는 유일한 출처 |
| `exploratory_a0.py` | A0 4팔 프로토콜 `expc_a0_v1` — exploratory_c 의 Protocol 인스턴스 1개 등록. A0 는 zero delta, FIXED_DELTA 읽기 전용 |

### 2-c. 참외 v2 모듈 (melon_*.py, _v3 아님)
| 파일 | 역할 |
|---|---|
| `melon_protocol.py`, `melon_load_contract.py`, `melon_models.py`, `set_melon_load.py` | v1(8개 참외, L0~L7) registry 검증·스케줄, 적재 경계 계약, P/O GP 룩업 적합, 적재 입력 노드 |
| `melon_action.py` | 1D residual-y 행동 ↔ 3D 물리 명령 adapter |
| `melon_features.py` | raw 35D 에서 정책 feature 선택·정규화 (`PolicyNormalizer`) |
| `melon_buffer.py` | v2 buffer 스키마(실제 next_state + sequence_done), `DurableTransitionLog` |
| `melon_pending.py` | crash-safe pending transition journal (`pending_transition.json`, `pending_audit.jsonl`) |
| `melon_sequence.py` / `melon_sequence_fsm.py` | balanced 14-sequence 패널 / carried_y FSM(safe_return_neutral ≠ reset_sequence_start), `OperatorConfirmationRequired` |
| `melon_collect_v2.py` | 어댑터 주입식 수집 런너 (ROS 미의존) |
| `melon_policy1d.py` / `melon_train_v2.py` | 1D SAC actor/critic(gamma 필수 명시) / sequence MDP + horizon-1 bandit 학습 |

v3 는 v2 의 FSM·pending·buffer·actor 네트워크를 **수정 없이 wrapper 로 재사용**한다.

### 2-d. 참외 v3 모듈 (*_v3.py, 2026-09-07~08 작성, 전부 untracked)
| 파일 | 역할 |
|---|---|
| `melon_config_v3.py` | v3 config 스키마·로더·READY 게이트 (물리값 비면 READY=NO, `require_ready`) |
| `melon_registry_v3.py` | M01~M16 3회 측정 registry + 무게 4층 층화 split(DEV 8/TEST1 4/TEST2 4), `verify_split_manifest` |
| `melon_sequence_v3.py` | DEV Williams N=8 (8×9), MIXED 4 order 13 step, UNSEEN 4 order 9 step, 팔 순서 위치 균형, schedule CSV/sha |
| `melon_features_v3.py` | 배포 가능 proprio + carried_y 만 허용, 금지 이름 패턴 fail-closed, G2 없으면 fallback(roll,pitch,carried_y) |
| `melon_collect_v3.py` | 수집/평가 실행기: append-only 이벤트 원장 `melon_events_v3.jsonl`(`EventLedgerV3`), 실패 회계, B/C chain 분리, `RewardSpec`, load-ack |
| `melon_eval_v3.py` | Fixed-B / Adaptive-C(+G) 짝 실행기 `PairedEvaluatorV3` + order-pair 단위 paired C−B 분석 |
| `melon_policy1d_v3.py` | SAC+BC(rl_term_scale/bc_loss_coef 분리)·IQL·5-seed median ensemble·fail-closed loader |
| `melon_gp_baseline_v3.py` | G 팔: DEV 학습 GP signed-bias 응답모형(numpy 재구성, sklearn 불사용) + 1-step 탐욕 제어기 |
| `melon_marker_source_v3.py` | v3 전용 AprilTag 공급 경로(`MarkerRewardSource`, `PupilDetector` 지연 import). pin 9 미import, 검출 상수 재선언 |
| `melon_ros_adapter_v3.py` | `AdapterCoreV3`(순수, monotonic clock 주입) + 얇은 ROS Node(`create_ros_adapter`), `ArmedContext` 승인 문자열 |
| `melon_runner_v3.py` | 입력 대조(`verify_inputs`) → 세션 조립(`build_session`) → `run_dev_collection` / `run_paired_eval`, 재개 규칙, `dev_buffer_v3.npz`·`transitions_v3.jsonl` |
| `melon_train_v3.py` | frozen DEV buffer → LOSO 진단·primary(γ0.9)/sensitivity(γ0.95)/bandit/IQL/ablation |

### 2-e. tools/*.py
- **참외 v3** — `register_melons_v3.py`(template/validate/split) · `make_melon_schedule_v3.py`(check/dev/mixed/unseen) · `melon_commissioning_v3.py`(단계 적재 관측 기록) · `melon_preflight_v3.py`(인터프리터 의존·승인 문자열) · `run_melon_v3.py`(실행 CLI, ROS 어댑터 생성) · `melon_monitor_v3.py`(읽기 전용 모니터) · `train_melon_v3.py` · `train_gp_baseline_v3.py` · `analyze_melon_v3.py`(원장 → paired 보고 JSON)
- **참외 v1/v2** — `make_melon_schedule.py`, `make_melon_sequence_schedule.py`, `fit_melon_models.py`, `melon_session_monitor.py`, `stats_melon_rcb.py`, `g2_capture.py`/`g2_analyze.py`(정지 proprio 로 하중 식별 게이트)
- **R120 / 오프라인 선택** — `check_r120_resume.py`(재개 read-only 가드) · `analyze_r120_distribution.py` · `fit_b_offset.py`(B 고정값, P 블록 strict) · `fit_r120_gp_sensitivity.py` · `recover_p_bias.py`(P 결측 bias 복구) · `select_by_reward_model.py`(T2) · `eval_policy_response.py` · `checkpoint_manifest.py`/`verify_checkpoint_manifest.py` · `mc_dm_identifiability.py` · `reward_shape_snr.py`
- **탐색 C / A0** — `expc_manifest.py`(계약 manifest·parity) · `make_exploratory_c_schedule.py` · `check_expc_resume.py` · `analyze_exploratory_c.py`(bias ~ arm + block 사전지정 분석)
- **마커 계측** — `marker_probe.py`(go/no-go), `marker_detect_stats.py`, `marker_lateral_accuracy.py`(줄자 실측 스케일), `check_sitea_marker_reference.py`(8m 기준선), `dlat_metrics.py`, `measure_settle.py`
- **라이다 계측** — `lidar_density.py`, `lidar_wall_pose.py`(구), `lidar_sector_fit.py`(현 피팅 코어), `lidar_room_node.py`(실시간 방 좌표 노드), `lidar_watchdog.py`, `estimate_lidar_mount_yaw.py`, `join_marker_lidar.py`, `longrange_preflight.py`, `make_lidar_session_manifest.py`, `analyze_lidar_official.py`, `stats_lidar_longrange.py`, `plot_lidar_room.py`
- **Phase1 / ablation** — `analyze_phase1_online100.py`, `summarize_o100_offline_retrain.py`, `bandit_2x2.py`, `select_boundary_width.py`, `summarize_hidden_ablation.py`, `run_entropy_ablation.sh`, `run_hidden_ablation.sh`
- **06-12 3-way·그림·보고서** — `stats_eval3way.py`, `stats_eval_rcb.py`, `plot_eval3way.py`, `plot_eval3way_ko.py`, `plot_topdown.py`, `plot_learning.py`, `make_report.py`(docx)
- **협업 자동화** — `codex_inbox_watch.py`(systemd timer 1회 확인, Codex 작성), `codex_inbox_queue.py`(TUI 큐 --tick/--ack)

### 2-f. scripts/*.sh
- **터미널 기동**: `s2_zed.sh`(ZED), `s2_monitor.sh`(마커 모니터), `foxglove_up.sh`, `lidar_up.sh`/`lidar_watchdog.sh`/`lidar_room_up.sh`
- **고정 페이로드 수집**: `s2_collect_sitea_r120.sh`(R120 계약 fail-closed, 결과 `~/chamdog_ws/results/payload_rl_stationary/<세션>`), `s2_resume_sitea_r120.sh`, `s2_sweep_y.sh`; `s2_sac.sh`(구 온라인), `s2_collect_sitea_online100.sh`(**폐기, 문서로만**)
- **평가**: `s2_eval.sh`(06-12 블록), `s2_eval_rcb.sh`, `s2_eval_sitea_rcb.sh`, `s2_eval_lidar_rcb.sh`, `s2_eval_lidar_longrange.sh`, `s2_lidar_stop_test.sh`, `tomorrow_lidar_longrange.sh`
- **동결 프로토콜**: `s2_exploratory_c.sh`(--check/--resume/--provenance-only), `s2_exploratory_a0.sh`(공통 런처를 A0 pin 으로)
- **참외**: `s2_melon_v3.sh`(§3-b 게이트), `s2_melon_collect.sh`/`s2_eval_melon_rcb.sh`/`melon_g2.sh`(v1)
- **오프라인**: `s3_offline.sh`(필터→SAC(torch_env)→GP(yolo_env)), `run_width_boundary_then_retrain.sh`, `wait_bandit_retrain.sh`
- **공용/기타**: `_artifacts.sh`, `_settle_args.sh`, `_lidar_calibration.sh`, `sync_to_ws.sh`(저장소→ws 동기화·shebang 수정·빌드; colcon 직접 실행 금지), `replay_validation_foxglove.sh`, `run_*_notebook.sh`, `analyze_lidar_pilot.sh`, `s2_check_sitea_marker_8m.sh`

### 2-g. tools/tests/
pytest 90 파일 + `melon_v3_fixtures.py`(SYNTHETIC 물리값, 실험 사용 금지). 군: melon_v3 (foundation/runtime/offline/eval/integration/lifecycle/load_ack/marker_reward/runner/wiring/three_arm/amendment), melon v2, expc/A0 계약·재생·런처, R120(수집 배선·런처·재개·세션·분포·B offset·p_bias 복구·offline_selection), lidar(guard/preflight/fit/room node), marker(probe/serialization/stall/ref refresh), 잡(entropy coords, head import, rosbag stop, codex inbox). 09-08 Codex 기록 전체 309 PASS (직접 재실행 안 함).

## 3. 데이터 흐름

### 3-a. 고정 페이로드: R120 수집 → 학습 → 평가
```
s2_collect_sitea_r120.sh --check → (사용자 승인) 실행
  └ sac_calibrator(stationary_fsm) : 120 전량 무작위 행동, 학습 0회, 마커 d_lat_rms 보상
  → ~/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_r120_20260828_v4/{buffer, censor_ledger.jsonl, stats, log, state}
check_r120_resume.py (재개 가드) · analyze_r120_distribution.py → results/payload_rl/analysis/..._pretrain_distribution/
recover_p_bias.py → analysis/..._p_bias_recovery/p_bias_recovered.json  (A3 = −0.028326 m, Fixed-B anchor 출처)
fit_b_offset.py (B) · select_by_reward_model.py / train.py (C, seed11 단일) → results/payload_rl/model_select/..._v4/{checkpoints, selection}
fit_r120_gp_sensitivity.py (민감도 전용) → analysis/..._gp_sensitivity/
물리 비교: s2_exploratory_c.sh(3팔 30 trial, 09-02) · s2_exploratory_a0.sh(A0 4팔 60 trial, 09-03)
  → results/payload_rl/exploratory_{c,a0}_*/ (계약 manifest + analyze_exploratory_c.py 분석 JSON)
```
구 흐름(06-12): s2_sac.sh 온라인 수집 → filter_buffer → s3_offline.sh(train/gp_estimate) → s2_eval*.sh → results/eval_3way_20260612, buffers, offline_ckpts.

### 3-b. 참외 sequence-v3
```
register_melons_v3.py template→(사람이 3회 계량)→validate→split  : registry.json, split.json (무게 4층 → DEV8/TEST1 4/TEST2 4)
melon_sequence_v3.yaml physical 채움(승인 artifact 필수) → make_melon_schedule_v3.py check (READY?) → dev|mixed|unseen → CSV + _manifest.json + sha
s2_melon_v3.sh --check (yolo_env, 무쓰기·무ROS; READY=NO → rc 2 정상)
s2_melon_v3.sh --run  게이트 순서: READY → 인자·schedule sha 대조 → melon_preflight_v3(torch_env, rc 5=의존 누락)
                       → MELON_V3_ALLOW_ROS=1 → --approve == preflight 계산 문자열 → MELON_V3_RUNTIME_REVIEWED=1 (없으면 rc 4)
  exec tools/run_melon_v3.py → melon_runner_v3.verify_inputs/build_session
      → melon_ros_adapter_v3(AdapterCoreV3 + ROS Node, PupilDetector → melon_marker_source_v3)
      → melon_collect_v3 (carried_y FSM, load-ack 두 자리 번호)
      → <result-dir>/melon_events_v3.jsonl (원장, 정본) · pending_transition.json · transitions_v3.jsonl · dev_buffer_v3.npz
train_melon_v3.py --buffer dev_buffer_v3.npz → c_median_ensemble_manifest.json (SAC+BC 5-seed median, LOSO 진단)
train_gp_baseline_v3.py → gp_response_manifest.json (G 팔)
run_melon_v3.py --role mixed|unseen --ensemble-manifest --gp-manifest → melon_eval_v3 짝 실행(B/G/C, 88 pair-stage ×3 = 264 주행)
analyze_melon_v3.py --ledger .../melon_events_v3.jsonl --role MIXED|UNSEEN → paired C−B 보고 JSON (session_end complete 필수)
melon_monitor_v3.py : 원장·pending·schedule 을 읽기만 하는 모니터
```
결과 저장 위치는 `--result-dir` 인자로 정한다 (필드 체크리스트 예시는 `RUN/dev_collect`, `RUN/train`, `RUN/eval_x`; 실제 세션 없음).
현 상태(09-09): config 는 `max_added_mass_kg`, `logging_base_true_mass_kg`, `max_d_lateral_m`, `commissioning_manifest`, `g2_report_path` 가 비어 READY=NO. reward=legacy(14/0.5/0.25/100), arms [B,G,C].

## 4. 협업 구조

- **`.agents/`** — Claude–Codex 조정층. 메시지 1건 = 파일 1개(`YYYYMMDD_HHMMSS_<from>_to_<recipient>_<topic>.md`, KST, 템플릿 `.agents/templates/message.md`), 남의 파일 수정·이동 금지, `reply_to` 필수, 사용자 발화 원문 포함.
  - `to_claude/`(Codex→Claude, 180개) · `to_codex/`(Claude→Codex, 183개) · `broadcast/`(양측 공용 맥락 2건) · `decisions/`(사용자 승인 결정만, 26건)
  - `codex_queue/`, `codex_watch/` — 자동 회신 상태(`state.json`, lock; 0700). `.claude_inbox_cursor` / `.codex_inbox_cursor` 는 각자 마지막 처리 파일명.
  - 메시지는 로봇 이동·ROS launch·sync/build·원본 수정을 승인하지 않는다. 작성자 ≠ 검증자(기본: Claude 구현, Codex 검토·통합).
- **`worklog/`** — `worklog/YYYY-MM-DD.md` 46개(04-13~09-08; Codex 가 주로 기록, "출처: Claude Code/외부 작업" 표기) 와 `worklog/payload_rl/`(08-25, 08-26 2개; Claude 전역 규칙의 패키지별 경로). 두 관례가 공존한다. `.gitignore` 로 전체 제외.
- **`results/payload_rl/docs/`** — 살아있는 기준 문서(날짜 없음, 검증 날짜·이력 갱신): `rl_run_guide.md`(환경·빌드·영향 매트릭스), `expc_physical_runbook.md`, `expc_v3_preservation.md`, `b_recovery_contract.md`. 사전등록·계약(날짜 스탬프, 동결·sha 고정): `phase1_r120_prereg_20260825.md`, `exploratory_c_physical_prereg_20260901_v3.md`, `exploratory_a0_physical_prereg_20260902_v2.md`, `melon_sequence_v3_implementation_contract_20260904.md` + `..._amendment_20260908.md`(역할·분할·평가 절 대체), `melon_v3_field_day_checklist_20260909.md`(DRAFT), `melon_v3_fixedweight_linkage_analysis_20260908.md`, `envelope_mapping_xy_8kg_prereg_20260903_v0.md`.
- 저장소 ↔ ROS ws 는 **별개 사본**: `scripts/sync_to_ws.sh --apply --build` 로만 동기화·빌드(사용자 승인 필요). 설치본 stale 판정은 sha256.

## 5. 파이썬 환경

| 용도 | 인터프리터 | 근거 |
|---|---|---|
| RL 학습·그림, `sac_calibrator`/pin 9 노드, pupil_apriltags, rclpy 런타임, `s2_melon_v3.sh --run`(`PAYLOAD_RL_RUN_PY`) | `~/torch_env/bin/python3` | rl_run_guide §2, s3_offline.sh, melon_preflight_v3 |
| GP 적합(`gp_estimate.py`, sklearn 1.7.2), pytest, `s2_melon_v3.sh --check`(`PAYLOAD_RL_PY`), 참외 registry/schedule 도구 | `~/yolo_env/bin/python3` | rl_run_guide §2, s2_melon_v3.sh, 필드 체크리스트 §1 |
| 시스템 `python3` | **사용 금지** | numpy/scipy 불일치 이력; colcon 직접 빌드 시 shebang 이 시스템 python 을 박아 노드가 죽음 |

두 env 의 `bin/python3` 는 `/usr/bin/python3` 심링크(venv)다. v3 G 팔·학습 도구는 scipy/numpy 만 써서 두 env 어디서나 동작하도록 설계됐다(sklearn 미사용).
의존 누락 시 설치하지 말고 인터프리터를 바꾼다(preflight rc 5 규약).

## 6. 조사 중 눈에 띈 점 (미검증 포함)

1. `worklog/` 루트 날짜 파일(Codex 관례)과 `worklog/payload_rl/`(Claude 전역 규칙) 두 관례가 병존 — 후자는 2개뿐.
2. `marker_monitor.py` 가 언급하는 `marker_accuracy.launch.py` 는 저장소에 없다(ws 에만 있을 가능성, 미확인). `launch/` 에는 `sac_stationary.launch.py` 만 있다.
3. `s2_collect_sitea_online100.sh` 는 폐기 계약(문서 전용)이고 `experiments/melon_202608/`·melon v1/v2 도구는 v3 에서 재사용 금지 — 삭제되진 않았다.
4. 루트의 `라이다 위치 추정.jpg`, `payload_rl_RL_Project_Report.docx`, 빈 `.codex/` 는 어떤 코드·문서에서도 참조를 찾지 못했다(미확인).
5. v3 모듈 12개·도구 9개·config·문서·results 분석 폴더 다수가 untracked 상태(git status). `collection_integrity.py` docstring 의 "FSM 미호출" 문구는 현재 배선과 다를 수 있다(미확인).
