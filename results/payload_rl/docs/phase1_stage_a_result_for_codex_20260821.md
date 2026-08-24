# 2026-08-21 Phase 1 Stage A 결과 보고 — Codex 인계

> **2026-08-24 상태 보정(Codex):** 이 보고서의 실행 사실·수치는 그대로 유효하지만 이후 결정과
> 구현 상태는 갱신됐다. LiDAR OFF는 이탈이 아니라 사용자 승인 연구 구성이고, 새 O100 launcher와
> x/y 축 분리 테스트가 구현·독립 검증됐다. 다음 행동 계약은 `x±0.04/y±0.06/mass±2.0`,
> `warmup_steps=32`, `ss_n_trials=100`, fresh `resume=false`다. V54는 보류하며 설치 workspace에는
> 아직 축 분리가 반영되지 않았다. 아래의 G40/V54 권고와 “미작성” 표는 8월 21일 당시 기록이다.

작성자: Claude Code
대상 독자: Codex (다음 작업자)
상위 문서: `results/payload_rl/docs/phase1_online_sac_gp_handoff_20260821.md` (Codex 작성 작업지시서)
상세 시간순 기록: `worklog/2026-08-21.md`
기계판독 결과: `results/payload_rl/docs/phase1_20260821/stage_a_report.json`

---

## 0. 한 줄 요약과 대기 중인 결정

O100 은 계약대로 정확히 100 valid transition 에서 끝났다. **두 게이트 모두 FAIL 이고 원인이
서로 다르다** — C 는 상수 정책으로 붕괴했고(SAC 실패), coverage FAIL 의 원인은 표본 부족이
아니라 **세션 내 비정상성**이다. 후자는 지시서 §4.3 이 상정한 처방(G40)으로 고쳐지지 않는다.
**§10 의 "코드 작업 완료" 조건은 충족되지 않았다** (전용 launcher·테스트 미작성, §9 항목 중 1/6).

**당시 사용자 결정 대기 항목**: 아래 §9 의 (a) 사전등록대로 G40 / (b) B 를 시간항 모형의 후반값으로
정의 / (c) V54 직행 중 하나. 현재는 위 상태 보정대로 V54 보류이며 이 문단은 역사 기록이다.

---

## 1. 실제로 실행된 것

사용자가 터미널에서 직접 기동했고 Claude 는 읽기 전용 점검만 했다. 전용 launcher 를 쓰지 않고
`ros2 run` 직접 호출이다. **실제 파라미터 전문**(ps 캡처):

```
ros2 run payload_rl sac_calibrator --ros-args
  --params-file <install>/payload_rl/share/payload_rl/config/sac_stationary_config.yaml
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true
  -p auto_continue:=false -p rich_display:=false -p ss_checkpoint_every_trials:=1
  -p results_dir:=<ws>/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1
  -p resume:=false -p resume:=false          # 중복 지정(무해)
  -p ss_n_trials:=120                        # ← 지시서는 100 (§2 이탈 1)
  -p warmup_steps:=32
  -p ss_buffer_success_only:=false
  -p ss_delta_xy_range:=0.04 -p ss_delta_mass_range:=2.0
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0
  -p ss_forward_distance_source:=marker -p ss_min_marker_dist_m:=1.5
  -p enable_rosbag:=true
```

- 세션: 2026-08-21 13:40:08 시작, 15:03:13 마지막 측정, 15:03 `q` 종료. 100 trial / 83 분
  (약 50 s/trial). 장소 Site-A 4 m, 상부 바구니 장착, declared mass 8.0 kg, `offset_x` init 0.
- 동시 기동: ZED wrapper(zed2i), marker_monitor, rosbag record. **라이다 드라이버·room node 없음**
  (§2 이탈 2).
- `_apply_action` 은 `offset += delta` 이지만 정지 밴딧은 trial 마다 init 으로 복귀하므로
  `init=0` + `ss_delta_xy_range=0.04` ⇒ **절대 offset box = ±0.04 m** 이다. 실측 offset_y 범위
  −0.0388~+0.0389, 포화·클립 없음.

---

## 2. 지시서 대비 준수/이탈 전수 대조

| 지시서 항목 | 요구 | 실제 | 판정 |
|---|---|---|---|
| §1.4 fresh 시작 | 새 경로 + `resume:=false` + 빈 buffer | 신규 경로, resume false, buffer 0 에서 시작 | 준수 |
| §1.5 실기 권한 | Claude 는 코드·점검만 | 사용자가 기동, Claude 읽기 전용 | 준수 |
| §3.1 행동 정책 | 1~32 random, 33~100 SAC, `warmup_steps=32` | `_total_steps<32` 로 분기, SS_DECIDE 32→33 전환 확인 | 준수 |
| §3.1 학습 순서 | 학습된 적 없는 정책이 행동하지 말 것 | `batch_size=16`, `learning_starts=0` → episode 16 부터 학습. 33 시점에 17 step 학습됨 | 준수 |
| §3.1 공식 C | transition 100 직후 final ckpt | `ep_0100.pt` (update_count 2550) | 준수 |
| §3.1 마일스톤 | 25/50/75/100 snapshot | `ss_checkpoint_every_trials:=1` 로 전 trial 저장 | 준수(초과) |
| §3.2 100 valid | 100 에서 정지, 101 금지 | **`ss_n_trials:=120`** 이었으나 사용자가 trial 100 직후 `q` 로 수동 정지. SS_DECIDE 100 / SS_MEASURE 100 | **이탈 1 — 수동 완화됨** |
| §3.2 미소비 규칙 | 실패는 transition 소비 안 함 | 100행 전부 `success`, abort 0건. 검증 기회 없었음 | 검증 불가 |
| §3.2 동결 | buffer·ckpt·stats·frames·rosbag·meta + SHA256 manifest | manifest 생성(§3 참조). rosbag `metadata.yaml` + "Recording stopped" 정상 종결 | 준수 |
| §3.3 행동 한계 | `0.04` 권장, 선택값을 manifest 에 기록 | `0.04` 사용. launcher/session manifest 는 없고 ckpt manifest 에는 `action_scale=[0.04,0.04,2.0]` 로 남음 | 부분 |
| §3.3 clip 전/후 저장 | 정책 출력과 적용 action 둘 다 | buffer 에는 clip 후 action 만. clip 전 원값 미저장 | **미충족** |
| §3.4 전용 launcher `--check` | opt-in launcher 신규 작성 | **미작성** — `ros2 run` 직접 호출 | **미충족** |
| §4.1 C 판정 보고서 | JSON/MD 로 저장 | `tools/analyze_phase1_online100.py` 신규 + 보고서 저장 | 준수 |
| §4.2 B 후보 산출 | GP·선형·2차·CV·전후반·histogram | 전부 산출(§5) | 준수 |
| §4.3 coverage gate | 5항 사전 고정 | 5항 코드 상수로 고정, 판정 FAIL | 준수 |
| §11 실기 전 점검 | 센서 1개씩·rate·freshness | Marker 3.67 Hz, ZED 25~29 Hz 확인. **라이다 계열 부재** | 부분 |
| §10 완료 조건 | 테스트·`--check`·모의 실행 전부 PASS | launcher·테스트 미작성 | **미충족** |

### 이탈 1 — `ss_n_trials:=120`
지시서는 100 에서 자동/명시 정지를 요구했다. 실제로는 120 으로 기동돼 수동 정지에 의존했다.
결과적으로 buffer 는 정확히 100 이고 101번째 행동은 없다(SS_DECIDE 100건으로 확인). 다음
세션에서는 launcher 가 target 을 강제해야 한다.

### 이탈 2 — 라이다 드라이버·room node 미기동
`lidar_t`, `lidar_valid`, `lidar_x/y/yaw/dlat` **전 컬럼 nan**. 지시서 머리말의 물리 구성은
"LiDAR L2 장착·가동"이고, 커밋 `8a43171` 운용 노트는 **라이다 구동 진동이 obs 에 들어간다**고
기록한다. 따라서 이 O100 의 obs 분포는 드라이버 ON 구성과 다르다. Marker 가 공식 권위이므로
측정 자체는 유효하지만, **V54 와 Phase 2 는 같은 OFF 구성으로 맞추는 것이 일관**된다.
반대로 ON 으로 가려면 C 를 그 구성에서 다시 수집해야 한다.

### 부수 발견 — config 에 `seed` 항목이 없다
`sac_stationary_config.yaml` 에 seed 파라미터가 없어 온라인 세션은 재현 불가다. manifest 에
`seed: -1` 로 기록했다. 지시서 §2 "seed 를 바꾸지 않는다" 는 재현 가능성을 전제하는데 그
전제가 성립하지 않는다. 다음 수집 전 seed 파라미터 추가 필요.

### 미해결로 남은 기존 결함 (08-20 발견, 이번에 안 고침)
`ss_warmup_trials=5` 는 성공 5회가 아니라 첫 5 *시도*를 warm-up 으로 소진한다. abort 된
warm-up 뒤 trial 6 이 곧바로 공식 구간이 된다. V54 에 들어가기 전에 고쳐야 한다.

---

## 3. 산출물과 해시

세션 루트: `/home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1`

| 산출물 | 값 |
|---|---|
| `buffer/replay_buffer.npz` | 100×35 states, 100×3 actions. sha256 `d10332e940f20ecd702aa046e9cb09471f4e2818b03ac9743470ab339ff22f70` |
| `checkpoints/ep_0100.pt` (**공식 C**) | sha256 `3f126ce16ad0f65015a7636b339e7ab9dee3c6a18ef7d259573b00df6dd54aeb`, hidden 128, state 35, action 3, update_count 2550, action_scale `[0.04,0.04,2.0]`, bias `[0,0,0]` |
| `checkpoints/latest.pt` | sha 는 다르지만 **actor·critic 가중치 차이 0.0**, update_count 동일 → 직렬화 차이. C 는 모호하지 않다 |
| `20260821/stats/training_stats_20260821_134008.csv` | 100행 전부 `success` |
| `20260821/log/sac_20260821_134008.csv` | START 1, SS_SESSION_START 1, SS_TRIAL_START 100, SS_DECIDE 100, SS_REF_REFRESH 100, SS_MEASURE 100 |
| `20260821/log/marker_frames_20260821_134008.csv` | 15,420 프레임 / 72.2 분 |
| `20260821/rosbag/sac_bag_20260821_134008` | 488 MB, `metadata.yaml` 기록, "Recording stopped" |
| freeze manifest | `results/payload_rl/docs/phase1_20260821/c_online100_manifest.json` |
| Stage A 보고서 | `results/payload_rl/docs/phase1_20260821/stage_a_report.{json,md}` |

세션 위생: Marker 3.67 Hz(중앙 dt 0.272 s, 최대 0.38 s), `ref_refreshed`=1·`ref_n_frames`=5
전 trial, 측정 표본 n=27~30(B장소 게이트 14 상회), 살아있는 state 차원 29/35(상수 6).

---

## 4. Stage A — C 정책 판정 (`C_LEARNING_GATE = FAIL`)

### C 는 무작위가 아니라 **상수**다
`ep_0100` 의 결정적 행동(배포 경로와 동일하게 `scale*tanh(mean_head)+bias`)을 학습에 쓴
100개 상태 전부에 대해 뽑은 값:

| 차원 | 평균 | sd | 범위 |
|---|---|---|---|
| dx | −0.0036 | 0.0003 | [−0.0042, −0.0029] |
| **dy** | **−0.0041** | **0.0004** | [−0.0047, −0.0032] |
| dmass | −0.0909 | 0.0085 | [−0.1142, −0.0748] |

상태가 100가지로 달라도 출력 sd 가 0.0004 다 = **상태를 보지 않는다**. tanh 포화 0%,
behavior support 내부 100%(OOD 아님). 마일스톤 25/50/75/100 의 dy 는 −0.0019/−0.0036/
−0.0034/−0.0041 로 정체. alpha 는 0.328→0.423→0.534→0.663 으로 계속 상승하고 행동 sd 는
random 0.0220 → policy 0.0227 로 **좁아지지 않았다** — 수렴이 아니라 엔트로피 보너스에 눌려
원점 근처에 머문 것이다.

같은 세션 자료의 최적점이 −0.0246 이므로 **온라인 SAC 는 100 상호작용으로 이동한 최적점의
약 17% 지점까지만 갔다.**

이것은 [[payload-rl-c-arm-was-random]] 의 hidden 불일치 버그와 **다른 현상**이다. 이번 ckpt 는
`arch`(hidden 128)와 `action_scale/bias` 를 저장하고 있어 정상 복원된다.

### 상태 무정보성 — 신규 온라인 자료에서 독립 재현
hold-out 보상모형 5-fold (γ=0 이라 Q≡r), 상수 기준선 RMSE 0.4554:

| 입력 | RMSE | R² |
|---|---|---|
| action_y + y² | 0.3857 | **+0.283** |
| action 3D + y² | 0.3936 | +0.253 |
| state(29 live) + action 3D + y² | 0.3951 | +0.247 |
| state only | 0.4446 | +0.047 |

행동만으로 설명되고 상태를 넣으면 떨어진다. 08-11 오프라인 결론(obs CV R² −0.677)이
신규 온라인 자료에서 재확인됐다. **고정무게에서 C 에 표본을 더 쌓을 근거는 없다.**
(참고: 학습된 critic 의 표본내 R² 은 0.818 이지만 학습 자료라 hold-out 이 아니다 — 진단용.)

### 지시서 §4.1 의 처분
`C_LEARNING_GATE=FAIL` 이지만 final C 의 action 은 학습 support 내부이고 물리 한계 안이며
포화·OOD·manifest 불일치가 없다. 따라서 §4.1 단서에 따라 **사용자 명시 확인 후 V54 의
진단 조건으로 투입 가능**하다. "유효하게 학습된 정책" 이라고 서술해서는 안 된다.

---

## 5. Stage A — B 후보와 coverage gate (`GP_COVERAGE_GATE = FAIL`)

문턱은 `tools/analyze_phase1_online100.py` 상단 상수로 고정돼 있다.

| # | 검사 | 값 | 문턱 | 판정 |
|---|---|---|---|---|
| 1 | y\* 95% CI 반폭 | 0.0054 | 0.005 | **FAIL** (근소) |
| 2 | GP − 선형 zero crossing 차 | 0.0003 | 0.005 | PASS |
| 3 | 후보 ±0.02 양쪽 표본 | 21 / 25 | 각 5 | PASS |
| 4 | first/last half y\* 차 | 0.0148 | 0.005 | **FAIL** |
| 5 | 후보의 box 여유 | 0.0158 | 0.002 | PASS |

추정치:
- 선형 `bias = −0.07374 − 3.00210·y`, slope SE 0.249, resid sd 0.0579, R² 0.597
- **y\* (선형) = −0.0246 ± 0.0028** (95% CI 반폭 0.0054)
- y\* (GP, RBF+White, 표집 CI) = −0.0242, 95% CI [−0.0378, +0.0144] — 표집 CI 가 넓은 것은
  사후 추출 곡선의 교차점이 꼬리에서 크게 흔들리기 때문이며, gate1 은 선형 delta-method 를 쓴다
- 2차항 +4.50 (t=+0.38) → **곡률 근거 없음**. 08-10 에서 유의했던 2차항은 재현되지 않았다
- 5-fold CV: resid sd 0.0592, R² 0.574
- 전반 50 y\* = −0.0330 ± 0.0048 / 후반 50 y\* = −0.0182 ± 0.0031
- offset_y histogram (0.01 폭, −0.045~+0.045): 8, 10, 8, 13, 10, 7, 17, 5, 7 — 전 구간 채움
- 3D 보조모형 `bias ~ y + x + mass`: y −2.986(t=−11.3), x −0.207(**t=−0.72**),
  mass −0.0068(**t=−1.07**) → x·mass 는 무의미. **y\* 추정에는 잡음만 더한다.**
  이것이 gate1 이 근소 FAIL 한 기전이다(resid sd 0.058 = 08-20 고정구성 평가의 약 2배).

---

## 6. gate4 의 원인 — coverage 가 아니라 세션 내 비정상성 (이 보고서의 핵심)

### 증거
- `bias ~ y + time` 에서 **time 계수 +0.01717 ± 0.00560 (t=+3.06)**, resid sd 0.0556
  (y 단독 0.0579 에서 감소)
- y 효과 제거 후 잔차의 trial 기울기 **+0.000586 ± 0.000192 m/trial (t=+3.05)**
  → 100 trial 누적 +0.059 m
- 사분위 잔차 평균 **−0.0177 / −0.0128 / +0.0032 / +0.0273** (단조 증가)
- 환산: **83분 동안 y\* 가 −0.031 → −0.019, 약 1.8 cm 이동** (시간당 약 1.3 cm).
  알려진 세션 *간* 이동 1.1 cm 보다 크다.
- 정책 전환(trial 33) 때문이 아니다 — 1·2 분위가 모두 음수이고 변화 대부분이 trial 50 이후다

### 기각한 교락 후보 (다시 세우지 말 것)
| 후보 | 검정 | 결과 |
|---|---|---|
| roll 표류 | roll 은 +0.414°→−0.067° 로 유의(t=−6.9)하게 움직임 | 잔차와 상관 **−0.004**. `bias~y+roll` 에서 roll t=−0.04. time 과 함께 넣을 때만 t=+2.07 로 부호가 뒤집혀 유의해지는 **억제 효과**. roll 기준 y\* 는 +0.44°/0/−0.04° 에서 −0.0247/−0.0246/−0.0245 로 불변 |
| pitch | 상관 +0.033, 세션 추세 t=+1.19 | 아님 |
| mass / offset_x | 상관 −0.096 / −0.017 | 아님 |
| **출발 자세 표류** (조작자 복귀 위치) | marker init 구간에서 trial 별 `robot_pos_marker_y`·yaw·거리 산출. init_y +0.0119 m/100trial(t=+1.01), init_dist +0.143 m/100trial(t=+3.35), init_yaw +8.9°/100trial(t=+1.16) | 세 공변량을 모두 넣어도 **time 이 t=+2.53 으로 살아남는다** (init_y t=−0.56, init_yaw t=−0.23, init_dist t=+1.18). 기각 |
| 전·후반 설계 분포 차이 | y mean +0.0015/−0.0026, sd 0.0247/0.0215, mass 8.10/8.01 | 차이가 작고 2차항이 무의미하므로 모형 오지정으로 설명 안 됨 |

**결론: 기록된 어떤 공변량으로도 설명되지 않는 단조 표류가 있다.** 남은 후보는 기록에 없는
것들이다 — 배터리 전압 강하, 페이로드/구조물의 점진적 이동, 보행 파라미터의 열적 변화.
다음 세션에서 **배터리 전압과 구조물 체결 상태를 trial 단위로 기록**하면 판별 가능하다.

### 과거 세션 재검 (같은 검정)
| 세션 | n | time 계수 | 초반 y\* → 후반 y\* |
|---|---|---|---|
| 08-10 수집 | 96 | t=+1.93 (1SD당 +0.0041 m) | −0.0376 → −0.0295 |
| 08-20 평가 | 53 | t=+0.65 | −0.0224 → −0.0197 (블록별 y\* 는 −0.030/−0.014/−0.014/−0.033/−0.020 로 비단조) |
| 08-21 O100 | 100 | **t=+3.06** (1SD당 +0.0059 m) | −0.0312 → −0.0194 |

두 세션에서 같은 부호가 나왔다. → **메모리 `payload-rl-ystar-drifts` 의 "세션 간 이동" 표는
세션 내 표류를 언제 표집했는지에 일부 오염돼 있다.** 표의 값을 세션 대표값으로 그대로 쓰면
안 된다. (메모리 갱신 완료.)

### 설계 함의
- **G40 은 이 문제를 못 고친다.** coverage 처방이므로 gate1(CI 폭)은 개선되지만 gate4 는
  40 trial × 표류율 → 약 0.7 cm 로 문턱 0.5 cm 를 여전히 넘길 공산이 크다.
- **V54 는 유효하다.** 18 randomized complete block 이라 느린 표류가 블록에 흡수돼
  block-paired 비교는 편향되지 않는다.
- 즉 **"B 라는 한 숫자를 식별"하기는 어렵고 "A 대비 B 가 낫다"는 비교는 가능하다.**
  Phase 2 승격 판단(§8)에 필요한 것은 후자다.

---

## 7. V54 사전 예측 (실행 전에 고정할 값)

모형 M1 `bias = −0.07374 − 3.00210·y` (전 세션, resid sd 0.0579) 기준. 조건당 18 success
이므로 조건 평균 bias 의 SE ≈ 0.0579/√18 = 0.0137.

| 조건 | y | 예측 signed bias | 예측 \|평균 bias\| |
|---|---|---|---|
| A | 0.0000 | −0.0737 ± 0.0137 | 0.074 |
| B | −0.0246 | +0.0001 ± 0.0137 | 0.00~0.02 |
| C (상수 정책) | −0.0041 | −0.0614 ± 0.0137 | 0.061 |
| (참고) 구 B | −0.0400 | +0.0463 | 0.046 |

관측 참고값: y∈[−0.030,−0.020] 표본의 \|bias\| 평균 0.0508 (n=9), C 근방 y∈[−0.008,+0.002]
의 \|bias\| 평균 0.0691 (n=17).

**검정력 주의**: block-paired 차 A−B ≈ 0.074 는 SE 약 0.019 로 충분히 검출된다. 반면
**A−C ≈ 0.012 는 SE 0.019 로 검출 불가**다. "C 가 A 와 다르지 않다" 는 결과가 나와도
그것은 검정력 부족과 구분되지 않으므로, C 에 대해서는 §4 의 상수 정책 증거(dy=−0.0041,
sd 0.0004)를 주 근거로 쓰고 V54 는 확인용으로만 인용해야 한다.

표류를 고려한 대안 B 값(§9(b) 채택 시): 후반 50행 단독 −0.0182, 마지막 25행 −0.0155,
M2 의 세션 끝 −0.0152, M2 의 후반 50 평균시점 −0.0202.

---

## 8. 코드 — 만든 것과 안 만든 것

### 신규 작성 (Claude, 미커밋)
- **`tools/analyze_phase1_online100.py`** — Stage A 전용. 게이트 문턱 6개를 모듈 상수로 고정
  (`CI_HALF_MAX`, `GP_LIN_DIFF_MAX`, `BRACKET_WINDOW`, `BRACKET_MIN`, `SPLIT_DIFF_MAX`,
  `EDGE_MARGIN`). 선형 delta-method CI, GP(RBF+White) 사후 표집 교차점 CI, 2차 민감도,
  5-fold CV, 전후반 분할, histogram, bracketing, C 마일스톤 결정적 행동·포화·support,
  보상모형 4종 ablation, JSON+MD 출력. `py_compile` PASS.
  실행 env 는 **`~/yolo_env`** (torch+sklearn 동시 필요 — `~/torch_env` 에는 sklearn 없음).

### 지시서 §9 요구 대비 진척
| # | 요구 | 상태 |
|---|---|---|
| 1 | `scripts/s2_collect_sitea_online100.sh` + `--check` | **미작성**. O100 은 `ros2 run` 수동 실행으로 이미 종료됨 |
| 2 | `tools/analyze_phase1_online100.py` | **완료** |
| 3 | `scripts/s2_sweep_y.sh` 에 `--blocks` | **미수정**. 현재 `BLOCKS=10` 하드코딩(30행) + 칸수 100 고정 검사(42행)라 4블록/40칸 불가 |
| 4 | `tools/make_sweep_y_schedule.py` 4/8 block 계약 테스트 | 스크립트는 이미 `--blocks` 지원(60행). **테스트 미작성** |
| 5 | V54 opt-in wrapper | **미작성** |
| 6 | `tools/tests/` 신규 7종 | **미작성** |

### 실기 미검증 항목
- §3.2 "실패는 transition 을 소비하지 않는다" — 이번 세션에 실패가 0건이라 경로가 안 밟혔다
- §3.3 "clip 전 정책 출력 저장" — 미구현. buffer 에는 clip 후 action 만 있다
- G40 경로 전체 (sweep FSM 이 설치본에 반영됐는지 미확인)
- sync/build 는 수행하지 않았다. 설치 workspace 는 손대지 않았다

---

## 9. 결정 필요 — 세 갈래와 각각의 사전등록 영향

| 안 | 내용 | 사전등록 | 비용 | 위험 |
|---|---|---|---|---|
| **(a)** | 지시서 §4.3 대로 G40 (10수준×4블록, x=0·mass=8 고정) 수행 후 게이트 재평가 | **준수** | 30~40분 + 재평가 | gate1 은 통과하겠지만 gate4 는 다시 FAIL 할 공산이 크다. §5 대로면 G80 까지 가서 "현재 B 식별 불안정" 으로 종료 |
| **(b)** | B 를 시간항 포함 모형의 후반값(−0.015~−0.020)으로 정의 | **위반** — 자료를 본 뒤 추정량 변경 | 없음 | 보고서에 명시 필요. 다음 세션 시각과 매칭되는 값이 무엇인지 정당화가 어렵다 |
| **(c)** | V54 직행, B = −0.0246 고정. gate FAIL 을 기록하고 "블록 설계가 표류를 흡수한다"를 근거로 명시 | 부분 위반(§4.3 문면상 G40 발동 상태에서 V54 진입) | 45~60분 | 오늘 안에 A/B/C 비교 결론이 나온다. Phase 2 승격 판단에 필요한 것이 이 비교다 |

**Claude 권고: (c).** gate4 의 원인이 표본 수가 아니라고 §6 에서 확인됐으므로 추가 수집에
1시간 이상 쓸 근거가 사라졌다. 다만 (a) 가 규칙 준수라는 점은 분명하며, 규칙 준수를 우선하면
(a) 가 합당하다. 어느 쪽이든 **선택과 근거를 실행 전에 문서에 남기고 그 뒤 바꾸지 않는다.**

### (c) 를 택할 경우 V54 전에 반드시 처리할 것
1. `ss_warmup_trials` 결함 (성공 5회 ≠ 첫 5 시도) 수정 — 안 고치면 08-20 처럼 공식 슬롯이
   abort 로 소비된다
2. B/C manifest 고정: B=−0.0246(출처 stats sha, GP 보고서 sha), C=`ep_0100.pt` sha `3f126ce1…`
3. 라이다 구성을 O100 과 동일하게(드라이버 OFF) 맞출지 결정 — §2 이탈 2
4. 새 결과 경로. 08-20 `eval_sitea_4.0m_20260820_basket_on_diag` 를 덮지 않는다
5. §7 의 예측치를 실행 전에 문서에 고정 (이 문서 §7 이 그 역할)

---

## 10. 다음 작업자가 실행할 명령

```bash
# Stage A 재현 (읽기 전용, 로봇 불필요)
cd /home/cv_test/payload_rl_project
~/yolo_env/bin/python3 tools/analyze_phase1_online100.py \
  --result-dir /home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1 \
  --out-json results/payload_rl/docs/phase1_20260821/stage_a_report.json \
  --out-md   results/payload_rl/docs/phase1_20260821/stage_a_report.md

# manifest 검증 (2026-08-21 실행 결과: PASS)
R=/home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1
~/yolo_env/bin/python3 tools/verify_checkpoint_manifest.py \
  --checkpoint $R/checkpoints/ep_0100.pt \
  --manifest results/payload_rl/docs/phase1_20260821/c_online100_manifest.json \
  --buffer $R/buffer/replay_buffer.npz --seed -1 --hidden 128

# 세션 내 표류 재검 (다른 세션에 같은 검정 적용 시)
#   bias ~ offset_y + normalized(episode 또는 trial_uid) 의 time 계수 t 값을 본다
```

주의: `~/torch_env` 에는 sklearn 이 없어 GP 가 돌지 않는다. **`~/yolo_env` 를 쓴다.**
시스템 `python3` 는 금지.

---

## 11. 참조

- 작업지시서: `results/payload_rl/docs/phase1_online_sac_gp_handoff_20260821.md`
- 시간순 기록: `worklog/2026-08-21.md` (15:10 / 15:20 / 15:35 항목), `worklog/2026-08-20.md`
- 설계 서술 초안: `results/payload_rl/docs/experiment_design_writeup_draft.md`
- 메모리 갱신분: `payload-rl-online-sac-o100`(신규), `payload-rl-ystar-drifts`(세션 내 표류 절 추가)
