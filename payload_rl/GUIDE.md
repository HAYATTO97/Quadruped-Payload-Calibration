# payload_rl — 정지 보정 bandit (SAC + BO) 가이드

V60 4족 로봇에 짐을 실었을 때 생기는 직진 횡편차를 줄이는 **정지 보정**(stationary calibration)
파이프라인 가이드다. 로봇이 **정지한 상태에서 보정값(offset_x, offset_y, payload_mass)을
한 번 정하고** 출발한 뒤, 마커까지 직진하면서 잰 횡편차로 그 보정값이 좋았는지 평가한다.
trial 하나가 결정 한 번으로 끝나는 **horizon=1 bandit** 구조다.

## 전체 파이프라인

```
┌────────────┐  buffer .npz  ┌──────────────┐  정제 buffer  ┌──────────────┐
│  Online    │──────────────>│ marker_lost  │──────────────>│ Offline      │
│  SAC 수집   │               │ 필터 (정제)   │               │ SAC + BO(GP) │
│ (로봇, 정지)│               │ filter_buffer│               │  (PC)        │
└────────────┘               └──────────────┘               └──────┬───────┘
                                                                    │ θ̂ / policy
                                                                    v
                                                            ┌──────────────┐
                                                            │ 실기 평가     │
                                                            │ 3-way (A/B/C)│
                                                            └──────────────┘
```

1. **Online SAC 수집** — 로봇에서 정지 보정 trial을 반복하며 `(θ=offset/mass, |d_lateral|)` buffer를 쌓는다
2. **marker_lost 필터** — 마커가 끊겨 보상이 오염된 trial을 가려내 정제한다 (`filter_buffer.py`)
3. **Offline 학습** — 고정 buffer로 PC에서 재학습한다:
   - **SAC** (`train.py --mode offline_sac`, γ=0 — [offline_sac_background.md](../../docs/offline_sac_background.md) 참조)
   - **BO/GP** (`gp_estimate.py`) — `(θ, |d_lat|)` 에 GaussianProcess를 적합해 최적 보정값 θ̂ 와 불확실성을 얻는다
4. **실기 평가** — 무보정(A), GP θ̂(B), SAC actor(C)를 3-way로 비교한다 (`analyze_eval.py`)

## Trial 상태 머신 (bandit, horizon=1)

`stationary_fsm.py` 가 관리하고, `sac_calibrator.py` 의 공통 인프라(센서 snapshot,
marker_tracker, agent, buffer, twist 제어)를 그대로 가져다 쓴다.

```
   ┌──────────────┐
   │  STANDSTILL  │ 4s 정지: obs 여러 프레임 평균 수집 + 마커 기준선(p0,h0) 고정
   └──────┬───────┘
          v
   ┌──────────────┐
   │   DECIDE     │ SAC actor → action (Δoffset_x, Δoffset_y, Δmass) → /set_param 적용
   └──────┬───────┘  (eval/warmup: 고정값 또는 random)
          v
   ┌──────────────┐  마커 1.5m 근접 → 정지 (= 2.5m 이동, 4m 출발 기준)
   │   FORWARD    │  진행 중 d_lateral 측정 (마커 frame 기준선)
   └──────┬───────┘  d_lat>0.5m(연속 3) → abort / 마커 lost(연속) → 분류
          v
   ┌──────────────┐  d_lateral RMS → reward = -α·d_lat² - β·|Δ| - boundary
   │   REWARD     │  → replay buffer push → (학습 trial이면) SAC update ×30
   └──────┬───────┘
          v
   ┌──────────────┐  offset/mass init 복귀 → 다음 trial standstill 위치로 복귀
   │ WAIT_RETURN  │
   └──────────────┘
```

## MDP

`mdp.py` 에 정의돼 있다. (정지 bandit은 `history_k=1`, 즉 단일 프레임이다.)

- **Observation (32D)**: attitude roll/pitch(2) + angular rate gyro xyz(3) + joint pos×12 + joint vel×12.
  odom velocity는 뺐고(센서 장애 위험), yaw도 뺐다(drift). d_lateral도 obs에서 제외했다(reward 계산에만 쓰고, 배포 환경에선 GPS가 없다).
- **Agent state (3D)**: offset_x, offset_y, payload_mass (에이전트가 직접 정한 값)
- **Action (3D)**: Δoffset_x, Δoffset_y, Δpayload_mass
- **Reward**: `-α·d_lat² - β·|Δ| - C·max(0, |d_lat| - S)²`
  (α=14 직진 페널티, β=0.5 action 절약, S=0.25m soft boundary, hard limit 0.5m 초과 시 terminal -10)

## 주요 파라미터 (정지 모드, `config/sac_stationary_config.yaml`)

### Stationary session
| 파라미터 | 값 | 설명 |
|---|---|---|
| `mode` | `stationary` | 정지 bandit 모드 활성화 |
| `ss_n_trials` | 100 | 세션당 trial 수 (≈2h 연속 운용) |
| `ss_standstill_duration_sec` | 4.0 | 정지 obs 평균 + 마커 기준선 수집 |
| `ss_forward_lin_x` | 0.3 | 전진 속도 (m/s) |
| `ss_min_marker_dist_m` | 1.5 | 마커 근접 정지 지점 (4m 출발 → 2.5m 이동) |
| `ss_delta_xy_range` | 0.08 | action Δoffset 범위 (high payload라 축소) |
| `ss_delta_mass_range` | 1.0 | action Δmass 범위 |
| `ss_reset_offset_each_trial` | true | 매 trial offset init 복귀 (true one-shot bandit) |
| `ss_walk_settle_sec` | 1.0 | walk 진입 후 기준선 잡기 전 대기 (전이 과도분 감쇠). 임시값 |
| `ss_ref_refresh_sec` | 4.0 | 기준선 수집 **최대** 대기 (검출 수 채우면 조기 종료). 0 이하 거부 |
| `ss_ref_refresh_min_frames` | 5 | 기준선 확정에 필요한 마커 검출 프레임 수 |
| `ss_ref_discard_on_low` | true | 위 수를 못 채우면 trial 폐기 (false = 부족한 표본으로 확정 시도) |

기준선(`d_lateral` 의 0점)은 **walk 진입·정착 후 한 번만** 정한다. 정지 구간 확정은 폐지했고,
정지 구간에서는 마커 가시성만 본다(검출 3장 미만 → trial 폐기).

### 세션 조작 (정지 모드)

| 입력 | 서비스 | 동작 |
|---|---|---|
| `[f]` / Enter | `/payload_rl/start_episode` | 세션 시작, 또는 **중단·전도 후 이어서 재개** |
| `[d]` | `/payload_rl/discard_trial` | **현재 trial 만 버린다** — 스케줄 미소비, 같은 조건 재시행 |
| `[s]` | `/payload_rl/abort` | 진행 중단 → IDLE. 스케줄 위치는 보존되고 `[f]` 로 재개 |
| `[n]` 두 번 | `/payload_rl/new_session` | 스케줄을 **1번부터** 새로 시작 (진행 위치를 버린다) |
| `[q]` | — | 저장 후 종료 |

`[f]` 는 진행 중인 세션이 있으면 스케줄 위치를 유지한 채 이어간다 — RCB 에서 위치가 리셋되면
조건 순서가 처음부터 반복돼 블록 균형이 깨지기 때문이다. 처음부터 다시 하려면 `[n]` 두 번을
써야 하고(오타 방지로 10초 안에 두 번), 그때는 로그에 `SS_SESSION_RESET` 이 남는다.

**노드가 죽어도 이어갈 수 있다** — 스케줄 위치·trial 번호·`trial_uid` 를 매 trial
`{results_dir}/stationary_session_state.json` 에 쓴다. 재기동 시 같은 스케줄이면 위치를
복원하고(자동 진행은 안 한다) `[f]` 로 이어간다. 세션이 정상 종료되면 `done=true` 가 찍혀
다음 기동에서 재개하지 않는다.

### Reward / Robot
| 파라미터 | 값 | 설명 |
|---|---|---|
| `reward_alpha` | 14.0 | d_lateral² 가중치 |
| `reward_beta` | 0.5 | action 크기 페널티 |
| `init_offset_x` / `init_offset_y` | 0.0 / -0.02 | 초기 offset (y는 GP θ̂ 재중심) |
| `payload_mass` | 9.0 | 초기 mass base (박스 [8,10]) |

### SAC Hyperparameters (bandit)
| 파라미터 | 값 | 설명 |
|---|---|---|
| `hidden_dim` | 128 | bandit이라 작게 (state_dim=35, 과파라미터 방지) |
| `lr` | 0.0003 | SAC 표준. 소버퍼 critic over-fit 방지 |
| `init_alpha` | 0.3 | bandit exploration 좀 더 오래 |
| `batch_size` | 16 | buffer 16개부터 update |
| `warmup_steps` | 32 | random 탐색 (GP 씨앗) → trial 33부터 policy |
| `updates_per_step` | 30 | 고UTD (γ=0이라 bootstrap 폭주 없음, REDQ/DroQ 관행) |

### Safety
| 파라미터 | 값 | 설명 |
|---|---|---|
| `max_roll_deg` / `max_pitch_deg` | 8.0 | 넘어짐 감지 (~9kg payload 기준, 관측 5.8°×1.4) |
| `max_d_lateral_m` | 0.5 | 전진 중 초과 시 terminal abort |
| `ss_fall_reward` | -50.0 | fall 감지 penalty |

> payload가 가벼워지면 `ss_delta_xy_range`(0.12~0.15), `max_roll/pitch_deg`(12~15)를 완화할 수 있다.

### Marker (AprilTag)
| 파라미터 | 값 | 설명 |
|---|---|---|
| `marker_topic` | `/zed/zed_node/rgb/image_rect_color` | raw (JPEG ringing 제거) |
| `marker_size` / `marker_family` | 0.50 / tag36h11 | |
| `marker_detect_hz` | 10.0 | forward 중 빠른 샘플링 (d_lat RMS 품질↑) |

## 명령어 모음

세션 실행 스크립트는 `scripts/s2_*.sh` 에 모아 뒀다 (터미널 4개 구성).

```bash
# 터미널 1 — ZED 카메라 (payload_rl override)
bash scripts/s2_zed.sh

# 터미널 2 — SAC 메인 (fresh 정지 세션 시작)
bash scripts/s2_sac.sh <param초> <walk초> <stop초>
#   정착 시간 3종은 measure_settle.py 실측값 필수, 0 이하·비숫자면 실행 거부
#   (수집에서 지배적인 값은 post_action — 짧으면 큰 액션일수록 과도분이 남아 보상이 치우친다)
#   이어서: -p resume:=true 추가  /  야간 검출: -p detector_profile:=day

# 터미널 3 — 마커 모니터 (배치 확인: 검출● / d≈4m / |y|<0.3 / |yaw|<3°)
bash scripts/s2_monitor.sh
```

직접 실행 (스크립트 없이):
```bash
source ~/torch_env/bin/activate
source <ws>/install/setup.bash
ros2 run payload_rl sac_calibrator --ros-args \
  --params-file $(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p auto_continue:=false -p resume:=false
```

### 오프라인 학습 / 분석 (PC)
```bash
source ~/torch_env/bin/activate

# marker_lost 오염 buffer 정제
python3 -m payload_rl.filter_buffer --mode marker_lost

# offline SAC 재학습 (γ=0 bandit)
python3 -m payload_rl.train --mode offline_sac

# BO/GP 보정값 θ̂ 추출
python3 -m payload_rl.gp_estimate

# dirty vs clean 정책 비교 (오염 순효과 정량화)
python3 -m payload_rl.compare_policies

# 실기 평가 결과 분석 (eval_meta ↔ stats 자동 매핑)
python3 -m payload_rl.analyze_eval --date 20260612
```

### 실기 3-way 평가 (학습 결과 검증)
```bash
# 06-12 방식 — 조건별로 세션을 몰아서 실행 (시간 효과와 조건 효과가 교락된다)
bash scripts/s2_eval.sh A   # 무보정 (0, 0, 8.0)
bash scripts/s2_eval.sh B   # GP θ̂  (0, -0.03, 9.0)
bash scripts/s2_eval.sh C   # SAC clean82 actor (deterministic)

# RCB 방식 — trial 마다 조건을 바꿔 시간 효과를 블록으로 흡수 (권장)
bash scripts/s2_eval_rcb.sh <param초> <walk초> <stop초>   # 실측값 필수, 0 이하면 실행 거부
```

정착 시간 인자 셋은 수집·평가가 `scripts/_settle_args.sh` 로 공유한다. 출처는
`tools/measure_settle.py` 의 세 모드다:

```
param → ss_pre_standstill_settle_sec, ss_post_action_settle_sec
walk  → ss_walk_settle_sec
stop  → ss_post_forward_settle_sec
```

### 계측 검증 (세션 전)
```bash
# 검출 go/no-go — 여백(quiet zone) 셀 수. 배치 거리에서 볼 것
~/torch_env/bin/python tools/marker_probe.py --seconds 10

# d_lateral 스케일·선형성 — 줄자로 잰 횡 offset 계단에 회귀. 기울기 ≈ 1 이어야 한다
~/torch_env/bin/python tools/marker_lateral_accuracy.py
#   프롬프트에 '횡cm [거리m]' 를 넣는다. 예)  -5.0 4.26   (거리 생략 가능)
#   거리를 같이 넣으면 스케일 검사가 더 예민해진다 — 태그 크기 오차는 횡과 거리를 같은
#   비율로 스케일하는데 레버가 4m 대 10cm 로 40배 길고, 거리는 원점이 실재해서 station
#   하나로도 비(ratio)가 나온다. 5% 오차 = 횡 0.5cm vs 거리 20cm.
~/torch_env/bin/python tools/marker_lateral_accuracy.py --selftest   # 하드웨어 없이
```

**프레임 표준편차를 오차로 보고하지 말 것.** 10Hz 프레임 간 오차는 독립이 아니어서
(같은 태그 자세 모호성·내부 파라미터·조명·태그 기울기) σ/√N 로 줄지 않고, 계통 오차는
표준편차에 아예 안 나타난다. 태그 크기나 초점거리가 어긋나 있으면 모든 프레임이 같은
비율로 틀리고 표준편차는 작게 나온다. `marker_lateral_accuracy.py` 가 내는 **잔차 sd** 가
보고에 쓸 값이고, **기울기**가 개선폭(−44% 등)의 스케일을 보증한다.
`MarkerReferenceLineTracker` 를 직접 불러 쓰므로 재구현이 아니라 실제 계측 경로를 검증한다.

### 평가 분석
```bash
# 프레임 단위 지표 (치우침·잔차sd·드리프트·종점·최대) — 06-12 데이터에도 소급 적용
~/torch_env/bin/python3 tools/dlat_metrics.py <marker_frames.csv> --stats <training_stats.csv>

# 사전확정 분석 계획 실행 (Friedman + Wilcoxon + 이월/위치 효과 + 기준선 층화)
~/torch_env/bin/python3 tools/stats_eval_rcb.py --stats <training_stats.csv>
~/torch_env/bin/python3 tools/stats_eval_rcb.py \
    --stats A=<statsA.csv> B=<statsB.csv> C=<statsC.csv> \
    --frames A=<framesA.csv> B=<framesB.csv> C=<framesC.csv>   # 06-12 형식
```

**stats CSV 지표 컬럼 주의** — 정지 모드에서 `d_lat_max` 는 최댓값이 아니라 **RMS** 다
(`d_max=d_lat_rms` 로 기록해 왔고 06-12 파일도 그렇다. walking 모드 파일은 실제 max).
새 이름을 쓸 것: `d_lat_rms`(같은 값) / `d_lat_max_abs`(진짜 최댓값).
주 지표는 `d_lat_mean`, 보조는 `d_lat_bias`(치우침) · `d_lat_resid_sd`(흔들림) ·
`drift_cm_per_m` · `d_lat_end`(종점) · `span_m`.

## 파일 구조

```
payload_rl/                      # ROS2 패키지
├── config/
│   ├── sac_stationary_config.yaml   # 정지 모드 파라미터
│   ├── zed_override.yaml            # ZED 카메라 override
│   └── foxglove_layout.json         # 시각화 레이아웃
├── launch/
│   └── sac_stationary.launch.py
└── payload_rl/
    ├── sac_calibrator.py        # ROS 노드 (공통 인프라 + 모드 분기)
    ├── stationary_fsm.py        # 정지 bandit FSM + 세션 루프
    ├── marker_tracker.py        # 마커 기준선 기반 d_lateral 추적
    ├── marker_monitor.py        # 별도 터미널 마커/배치 모니터
    ├── mdp.py                   # obs(32D)/action(3D)/reward 정의
    ├── agent.py                 # SAC (actor/critic/auto-α, online+offline)
    ├── replay_buffer.py         # numpy replay buffer
    ├── common.py                # 센서 스냅샷, CSV
    ├── train.py                 # 오프라인 학습 (offline_sac / bc)
    ├── gp_estimate.py           # BO 1단계: GP 적합 → θ̂
    ├── filter_buffer.py         # marker_lost 오염 buffer 정제
    ├── compare_policies.py      # dirty vs clean 정책 비교
    └── analyze_eval.py          # 실기 평가 분석

results/                         # (핵심 결과만 동봉)
├── eval_3way_20260612/          # 3-way 검증 stats/log/meta
├── buffers/                     # replay + 정제 buffer (.npz)
└── offline_ckpts/               # dirty99 / clean82 offline checkpoint
```
