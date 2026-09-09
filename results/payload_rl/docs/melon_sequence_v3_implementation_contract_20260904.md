# 참외 추가 실험 sequence-v3 구현·방법 계약 — D10 개발 + T6 외부시험

> **amendment 2026-09-08** — 역할·분할·schedule·평가 절(D10/T6/T-U/T-X, 2층 5/3 분할, 110/84 계획량)은 `melon_sequence_v3_amendment_20260908.md` 가 대체한다(DEV 8 / TEST1 4 / TEST2 4, 무게 4층 층화, MIXED·UNSEEN 88 pair-stage, load-ack). 이 문서의 나머지 절(reward HOLD, Marker 권위, 안전 terminal 회계, 정책 입력 금지 등)은 유효하다.


- 상태: **METHOD CONTRACT v1 — 코드 구현 가능, 물리 실행 불허**
- 작성일: 2026-09-04
- 사용자 확정 결정: `.agents/decisions/20260903_132442_melon_v3_design_user_decisions.md`
- 배경 설계: `melon_sequence_10dev_6test_design_20260903.md`
- 이 문서는 ROS launch, 로봇 이동, sync/build, 질량값 임의 입력, 기존 실험 원본 수정을 승인하지 않는다.

## 1. 질문과 estimand

새 참외가 빈 바구니부터 순차적으로 추가될 때, 적재 직후 한 번만 상태 기반 residual `delta_y`를
적용하는 `Adaptive-C-1D`가 같은 적재상태의 `Fixed-B`보다 다음 4 m 직진의 Marker 횡오차를
줄이는지 평가한다. 보행 중 action은 바꾸지 않는다. Marker가 reward와 공식 성능의 권위이며 LiDAR는
사용하지 않는다.

- `Fixed-B`: 고정무게 실험에서 정한 하나의 y anchor. x와 controller-declared mass는 명목값 0과
  8.0을 유지한다.
- `Adaptive-C-1D`: 배포 가능한 proprioception과 현재 `carried_y`에서 residual `delta_y` 하나를 낸다.
- 정책 state에 Marker, 거리, 실제 질량, 참외 ID, 개수, 추가 순서, step/sequence index를 넣지 않는다.
- B 또는 C가 나쁘면 그것이 결과다. OPE·training loss·G2로 물리 승자를 미리 정하지 않는다.

## 2. 새 참외 registry와 누출 방지

과거 8개 registry와 산출물은 보존하고 재사용하지 않는다. 새 16개를 `M01`~`M16`으로 등록한다.

1. 저울 식별자, 단위(g), 분해능, 영점 확인 시각을 기록한다.
2. 각 개체를 3회 측정해 원값과 중앙값을 보존한다.
3. 한 triplicate의 범위가 `2 × resolution_g`보다 크면 그 triplicate는 채택하지 않고 새 triplicate를
   추가한다. 이전 측정은 삭제하지 않는다. 채택 round를 명시한다.
4. 유한·양수·ID 유일성·16개 완전성을 fail-closed 검증한다.
5. 질량 정렬 후 아래 8개/위 8개의 두 층으로 나누고, 고정 seed `20260903`으로 각 층에서 D10 5개,
   T6 3개를 뽑는다. 동률은 ID 순으로 안정 정렬한다.
6. registry 원문 hash, split 알고리즘 버전, seed, D10/T6 ID와 질량 요약을 split manifest에 남긴다.

D10은 feature·hyperparameter·seed ensemble·수집 추가 여부 결정에만 쓴다. T6의 질량 metadata는
schedule 생성에 쓸 수 있지만, 주행 결과는 모든 정책과 분석 계약을 동결할 때까지 열지 않는다.

## 3. D10 개발 수집

한 sequence는 빈 바구니 L0와 D10 하나씩 추가한 L1~L10의 11 step이다. sequence 시작에서만
Fixed-B anchor로 reset한다. 중간에는 이전 `carried_y`를 유지한다. 복귀용 neutral을 썼다면 다음
관측 전에 carried 값을 재적용하고 정착해야 한다.

- 짝수 N Williams balanced square를 사용한다. N=10 한 panel은 10 order이고, 각 개체가 각 위치에
  1회 등장하며 모든 ordered first-order carryover pair가 1회 등장해야 한다.
- 첫 공식 block: `10 sequence × 11 step = 110` planned transitions.
- pilot 2~4 sequence는 별도 session/schema로 보존하고 공식 buffer에 합치지 않는다.
- 두 번째 110 block은 외생 중단 뒤 valid row 또는 `(step × behavior-grid level)` 계획 셀이 부족한
  경우에만, 사람 검토 후 전체 balanced block으로 추가한다. reward·OPE·C의 성능이 나쁘다는 이유로
  추가하지 않는다. 상한은 220이다.
- action-induced safety terminal은 penalty를 포함한 음의 결과로 저장하고 episode를 끝낸다. 이것은
  censor가 아니며 자동으로 두 번째 block을 시작할 이유도 아니다. 범위 재검토 전 자동 진행 금지다.
- Marker/기록 실패, operator discard, 적용 전 set-param 실패는 외생 실패로 기록하며 step을 소비하지
  않는다. pending/durable ledger로 중복·건너뛰기를 막는다.

수집 중 policy action과 gradient update는 0회다. 승인된 absolute `behavior_target_y_grid`를
step×level에 균형 배정하고 학습 action은 `target_y - current_y`로 저장한다.

## 4. 안전·행동 범위 계약

기존 8 kg base mapping의 ceiling `|y|≤0.09`, `|x|≤0.06`은 시험 천장일 뿐 참외 하중의 운용범위가
아니다. ballast 검증이 없으므로 참외에 임의 margin으로 이전하지 않는다.

v3 config의 다음 필드는 빈 값이면 schedule 생성·collector·evaluator·`--check`가 실패해야 한다.

- `fixed_b_anchor_y`와 provenance artifact/hash
- `behavior_target_y_grid`
- `absolute_y_min`, `absolute_y_max`, `delta_y_limit`
- `max_melon_count`, `max_added_mass_kg`, `max_total_logged_mass_kg`
- 보행 `hard_abort_roll_deg`, `hard_abort_pitch_deg`, `imu_stale_s`
- D10 실제 하중 staged-commissioning manifest/hash

staged commissioning은 D10 실제 개체만 사용해 사전 고정한 count/mass stage에서 정지→저속보행을
확인한다. y 범위는 하중이 늘수록 유지 또는 축소만 가능하고 자동 확대하지 않는다. warning/abort 시
즉시 중단한다. 각 물리 point와 threshold는 실행 직전 정확한 숫자 승인이 필요하다. 범위 밖 action은
clip하지 않고 raw proposal과 reject reason을 기록한 뒤 실행을 거부한다.

## 5. state와 Marker frame

- actor input: G2-v3에서 D10만으로 선택한 deployable proprioception + current `carried_y`.
- fallback: 사전 정의한 `roll`, `pitch`, `carried_y`; fallback 사용 사실을 manifest에 기록한다.
- forbidden metadata: `true_mass*`, `added_mass*`, melon ID/list/count, order/step/sequence/trial index,
  Marker `d_lateral*`, Marker distance/range/bin, reward/return/outcome/terminal fields.
- forward Marker frame은 reward·trajectory segmentation·보조 response 분석에만 사용한다. frame을 새
  RL transition이나 독립 표본으로 세지 않는다.
- forward proprio logger는 참외 전용 새 노드에 둔다. timestamp freshness와 중복 frame을 검사하고,
  trial별 총 가중치를 같게 한다. actor manifest와 loader가 forbidden 교집합을 fail-closed 검사한다.

G2-v3는 D10만으로 빈 바구니와 낮음/중간/높음/최대 개발 하중의 정적 창을 여러 cycle 교차 수집한다.
정확한 ID와 load stage는 registry 이후 schedule artifact에서 정한다. G2는 관측 가능성·feature 선택
진단이지 C 물리 성능 gate가 아니다.

## 6. offline 학습과 동결 정책

동일한 frozen D10 buffer만 사용한다. transition random split은 금지하고 sequence 단위
leave-one-sequence-out grouped validation을 쓴다. normalizer는 각 training fold에서만 fit한다.

1. Primary C: 1D sequence SAC+BC, 실제 next state와 done, `gamma=0.9`, seeds `[0,1,2,3,4]`.
2. Sensitivity: 같은 SAC+BC의 `gamma=0.95`; IQL 1D; horizon-1 `gamma=0` residual bandit; GP/ensemble
   response baseline. GP target/action 의미가 buffer schema로 확인되지 않으면 추측 구현하지 않고
   명시적으로 blocked 처리한다.
3. Ablation: state-blind와 load-blind.
4. 최종 Adaptive-C는 primary 5개 seed를 D10 전체에 다시 학습한 deterministic policy들의
   step별 median action ensemble이다. T6 결과로 seed/checkpoint를 고르지 않는다.

SAC+BC actor loss에서 SAC/Q 항과 behavior-cloning 항의 계수 이름·식을 manifest에 그대로 쓴다.
기존 v2 `bc_weight` 이름과 실제 수식이 다르게 읽힐 수 있으므로 v3에서는 `rl_term_scale`과
`bc_loss_coef`를 분리하고, 테스트로 `bc_loss_coef` 증가가 behavior action 쪽으로 당기는지 확인한다.
학습 손실·OPE는 진단이며 물리 C 실행 취소 기준이 아니다. 다만 artifact/normalizer/support/safety
계약 위반은 실행을 차단한다.

## 7. T6 외부시험

### T-U: unseen-object/composition

T6 여섯 개의 N=6 Williams panel을 서로 다른 고정 seed로 두 번 생성한다. 이는 같은 6개체에 중첩된
12 order-pair이지 12개의 독립 개체 표본이 아니다. 각 order의 L0~L6에서 같은 적재상태에 Fixed-B와
Adaptive-C를 짝지으며 BC/CB 순서를 균형화한다.

- C는 자신의 carried chain을 별도로 보존한다.
- C 관측은 반드시 C carried target을 재적용하고 정착한 뒤 fresh observation으로 얻는다.
- C가 action-induced safety terminal이면 penalty와 episode failure를 저장하고 이후 C stage는
  structurally unavailable로 기록한다. B는 운영 목적으로 계속할 수 있으나 continuous pair는 incomplete다.
- 결론은 이 6개체와 사전 고정 order에서의 paired estimate와 CI로 제한한다. powered population
  generalization을 주장하지 않는다.

### T-X: larger-load

T6에 사전 고정 seed로 선택한 D10 5~7개를 더해 총 11~12개, 현장 확인 시 최대 13개까지 확장한다.
`tx_extra_dev_ids`, 순서와 panel 반복 수는 T6 결과를 보기 전에 manifest에 고정한다. 실측 added mass가
D10 열 개 전체 질량을 넘을 때만 mass extrapolation이라 부르고, 아니면 count/composition
generalization으로 쓴다. T-X는 exploratory estimate로 보고한다.

## 8. 분석

- 독립/군집 단위는 frame이나 row가 아니라 physical sequence/order pair다.
- 주 지표: order별 sequence mean absolute signed Marker bias의 paired `C-B`.
- 보조: stage별 차이, full-run RMS, worst/final stage, 안전 terminal/실패율, C action trajectory.
- BC/CB randomization을 반영한 paired CI와 sign-flip/randomization summary를 낸다.
- incomplete pair, action-induced failure, 외생 censor를 서로 다른 필드와 표로 보고한다.
- T6를 연 뒤 feature/model/seed/metric을 바꾸지 않는다.

## 9. 2D/3D 후속

1D가 완료된 뒤 D10만으로 별도 space-filling action coverage를 수집하는 exploratory 경로로 보존한다.
1D buffer는 `delta_x=delta_mass=0` 단면일 뿐 x/mass 효과를 식별하지 못한다. T6 결과를 본 뒤 만든
2D/3D는 사후 exploratory이며 confirmatory 주장을 하지 않는다.

## 10. 구현 파일 경계

기존 v2와 A0 pin 모듈·실험 원본을 수정하지 않는 opt-in v3를 만든다.

- `payload_rl/payload_rl/melon_registry_v3.py`
- `payload_rl/payload_rl/melon_sequence_v3.py`
- `payload_rl/payload_rl/melon_features_v3.py`
- `payload_rl/payload_rl/melon_collect_v3.py`
- `payload_rl/payload_rl/melon_policy1d_v3.py`
- `payload_rl/payload_rl/melon_train_v3.py`
- `payload_rl/payload_rl/melon_eval_v3.py`
- `payload_rl/payload_rl/melon_ros_adapter_v3.py`
- `payload_rl/config/melon_sequence_v3.yaml`
- `tools/register_melons_v3.py`, `tools/make_melon_schedule_v3.py`,
  `tools/train_melon_v3.py`, `tools/analyze_melon_v3.py`, `tools/melon_monitor_v3.py`
- `scripts/s2_melon_v3.sh`: default/`--check`는 비이동·무쓰기. 실제 모드는 별도 명시 flag와 정확한
  숫자 승인 없이는 거부한다.

공통 pending/buffer helper를 재사용해야 한다면 schema/version wrapper로 사용하고 v2 동작을 바꾸지
않는다. `sac_calibrator.py`, `stationary_fsm.py`, `exploratory_*`, `marker_tracker.py`, 기존 v2 config와
7+1 schedule은 수정 금지다. `setup.py`는 새 config/entry point 설치에 필요한 최소 변경만 허용한다.

## 11. 구현 검증

최소 adversarial test:

1. registry triplicate/resolution/중복/누락/NaN, deterministic 2층 5/3 split과 hash.
2. N=10/N=6 Williams Latin position과 모든 ordered first-order pair count=1; 홀수 입력 거부 또는
   명시적 double-square 계약; schedule determinism/hash.
3. D10 11-step done, T-U 7-step, T-X 11~13 count와 실측 mass label 판정.
4. 빈/TBD safety 필드, stale/mismatched registry·schedule·commissioning hash, 범위 밖 raw action,
   silent clipping, T6 outcome-before-freeze 모두 fail-closed.
5. forbidden actor key/인덱스 누출과 checkpoint loader 거부.
6. carried 재적용→settle→fresh observe 순서, stale observation 거부, B/C chain 분리.
7. set-param/measurement/operator/safety terminal/pending crash의 소비·저장·resume 계약.
8. grouped split 누출 0, fold-only normalization, 5-seed median ensemble, SAC+BC 계수 방향성.
9. action-induced failure와 exogenous censor를 분석에서 구분하고 incomplete pair를 숨기지 않음.
10. launcher syntax, `--check` 무쓰기/무ROS/무로봇, clean archive import, 기존 melon v2와 A0 회귀.

검증 결과는 명령, exit code, test 수, 파일별 hash와 함께 보고한다. source PASS, clean-archive PASS,
installed parity, live sensor readiness, physical safety, scientific performance는 별도 gate다. 이번 구현에서
sync/build·설치본 검사·ROS launch·로봇 이동은 수행하지 않는다.

## 12. 완료 정의와 다음 물리 입력

코드 완료는 모든 hardware-free test와 clean archive import가 PASS하고, 빈 물리값에서 fail-closed하며,
실제 질량 registry 예제 없이도 synthetic fixture로 전체 schedule/train/eval dry-run이 재현되는 상태다.

그 뒤 사람이 별도로 제공·승인해야 할 것은 새 참외 16개 측정값, 저울 metadata, 실제 바구니 최대 개수,
Fixed-B provenance, D10 staged-commissioning 결과, y grid/절대범위/residual 한계, 보행 roll·pitch·IMU stale
문턱이다. 이 값들이 없으면 물리 `READY=NO`가 정상이다.
