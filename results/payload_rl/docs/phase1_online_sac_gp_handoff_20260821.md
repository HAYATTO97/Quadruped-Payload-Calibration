# 2026-08-21 Phase 1 온라인 SAC 재수집·GP 재식별 작업지시서

> **2026-08-24 정본 보정(Codex):** 아래 문서는 2026-08-21 실행 전 계약을 보존한 역사 기록이다.
> 이후 사용자 결정으로 LiDAR는 연구 범위에서 제외됐으며, 다음 fresh O100의 행동 범위는
> `x±0.04 m / y±0.06 m / mass±2.0 kg`로 고정됐다. literal `y±0.6 m`는 코드가 거부한다.
> terminal 안전 실패는 원 reward와 `done=True`로 보존하고 reward clipping은 적용하지 않는다.
> 2026-08-24 사용자는 다음 fresh O100에서도 현행 RMS 보상과 h128 baseline을 유지하고
> endpoint/drift는 진단 전용으로 고정했다. 아래의 `warmup_steps=32` 온라인 질문은 역사 계약이며,
> 현재 fresh O100의 32/120 선택은 별도 사용자 결정 전 미확정이다.
> 이 보정은 sync/build, ROS 실행, 물리 실험 또는 V54 승인을 뜻하지 않는다.

대상 작업자: Claude Code  
프로젝트: `/home/cv_test/payload_rl_project`  
실험 장소/권위 센서: Site-A 4 m / ZED2i Marker  
물리 구성(당시 사전 문서): 상부 바구니 장착, LiDAR L2 장착·가동, `offset_x=0`, declared mass 기준 `8.0 kg`

## 0. 목적과 이번에 답할 질문

2026-08-10 자료로 정한 고정 최적점은 `y≈-0.033~-0.040 m`였지만, 2026-08-20 공식 54행의
현재 구성 추정은 `y*=-0.0204±0.0021 m`로 이동했다. 이번 실험은 아래 두 질문을 순서대로 답한다.

1. 현재 구성에서 **온라인 SAC가 100번의 상호작용 안에 이동한 최적점을 다시 찾는가?**
2. SAC가 안정적으로 찾지 못하더라도, 충분한 행동 coverage를 확보한 **1D GP/회귀는 현재의
   고정 최적점 B를 식별하고 독립 검증에서 개선하는가?**

Phase 1에서 검증된 B만 참외 sequence 실험의 시작 anchor로 승격한다. GP 산출물만 좋아 보인다는
이유로 승격하지 않고, 별도 A/B/C RCB에서 B가 A를 개선해야 한다.

## 1. 작업 시작 전 정본과 외부 변경 보존

1. `AGENTS.md`, `worklog/2026-08-20.md`, 이 문서를 먼저 읽는다.
2. `git status --short`, `git log -5 --oneline`을 기록한다. 현재 worktree에는 Claude Code와
   Codex의 대규모 미커밋 변경 및 신규 파일이 있다. 임의 reset/checkout/덮어쓰기를 금지한다.
3. 기존 원본은 수정하거나 합치지 않는다.
   - 역사 자료: `buffer_20260811_115432`의 2026-08-10 Site-A 100표본
   - 역사 검증: `eval_sitea_4.0m_20260820_basket_on_diag` 공식 54행
4. 새 수집은 반드시 새 결과 경로와 `resume:=false`에서 시작한다. 기존 buffer/checkpoint를
   archive한 뒤 빈 replay buffer임을 hash·size로 확인한다.
5. Claude는 코드·테스트·dry-run까지만 수행한다. 로봇 주행, ROS 실기 기동, background job,
   sync/build는 사용자 승인 없이 실행하지 않는다.

## 2. 사전 고정된 전체 흐름

```text
Stage O100: 온라인 SAC fresh 100 transition
  1~32   = random behavior
  33~100 = 현재 online SAC behavior
        ↓ transition 100에서 C를 동결
Stage A: 같은 새 100개로 SAC/coverage/GP 진단
        ↓ GP 식별 gate PASS면 추가수집 없음
        ↓ gate FAIL이면 Stage G40
Stage G40: 정책 미사용 1D 균형 탐색 40개
        ↓ 필요 시 동일 40개 블록을 한 번 더 추가, 최대 G80
Stage V54: 동결된 A/B/C로 독립 RCB 54 success slots
        ↓
B의 Phase 2 anchor 승격 또는 기각
```

결과를 본 뒤 임의로 seed, checkpoint, GP 범위, 표본 수 또는 성공 기준을 바꾸지 않는다.

## 3. Stage O100 — 온라인 SAC 100 transition

### 3.1 행동 정책

- fresh session에서 `warmup_steps=32`를 명시한다.
- transition 1~32는 `mdp.random_action()`, 33~100은 현재 온라인 SAC가 행동을 선택해야 한다.
- `warmup_steps=120`으로 전부 random으로 만드는 것은 이번 O100의 질문과 다르므로 금지한다.
- 주 C는 **transition 100 직후 final online checkpoint**다. 물리 결과를 보고 이전 checkpoint를
  고르거나 offline 재학습본으로 교체하지 않는다.
- 25/50/75/100 milestone checkpoint와 policy action을 별도 snapshot하면 학습곡선 진단에 쓴다.
  단 공식 C는 100 checkpoint로 고정한다.

### 3.2 표본 수 계약

- 목표는 100 attempts가 아니라 **100 valid RL transitions**다.
- Marker/recording 실패, 사용자 abort, 적용 전 `/set_param` 실패는 transition을 소비하지 않는다.
- `d_lateral_limit`/fall처럼 행동 결과로 발생한 안전 terminal은 penalty와 함께 보존한다.
- replay buffer size가 정확히 100일 때 자동 또는 명시적 정상 종료한다. 101개째 행동을 금지한다.
- 종료 직후 buffer, checkpoint, stats, marker frames, rosbag, meta를 동결하고 SHA256 manifest를 만든다.

### 3.3 행동 한계 — 실기 전 사용자 확인 필수

2026-08-10에는 `offset_y>=+0.05 m`의 4표본이 모두 `d_lateral_limit`로 끝났다. 기존
`ss_delta_xy_range=0.08`을 조용히 재사용하지 않는다.

- 권장 시작값: `ss_delta_xy_range=0.04` (`x,y∈[-0.04,+0.04]`), mass range는 기존 명시값 유지.
- 정확한 구 프로토콜 복제 때문에 `0.08`을 쓰려면 알려진 실패 이력과 예상 동작을 화면에 출력하고
  사용자에게 별도 확인을 받는다.
- 선택한 범위는 launcher, session manifest, checkpoint manifest에 모두 기록한다.
- action clip 전 정책 출력과 실제 적용 3D action을 둘 다 저장한다.

### 3.4 전용 launcher 요구사항

기존 범용 스크립트를 조용히 바꾸지 말고 예를 들어
`scripts/s2_collect_sitea_online100.sh` 같은 전용 opt-in launcher를 만든다.

필수 동작:

- `--check`는 로봇을 움직이지 않고 fresh 결과 경로, 기존 process 부재, config/parameter 계약,
  output 충돌, 예상 warmup 경계와 artifact 저장 위치만 검사한다.
- 결과 폴더는 날짜/시각을 포함하고 기존 O100과 겹치면 거부한다.
- `resume=false`, `warmup_steps=32`, transition target 100을 배너에 출력한다.
- old buffer가 섞였거나 `_total_steps!=0`이면 fail-closed한다.
- transition 32와 33의 behavior source가 random→policy로 실제 바뀌었음을 로그/테스트로 남긴다.

## 4. Stage A — O100 종료 직후 분석과 동결

### 4.1 C 온라인 정책 판정

다음을 한 JSON/Markdown 보고서로 저장한다.

- transition 25/50/75/100의 deterministic action과 실제 적용 action 분포
- final C의 100개 학습 state 출력 평균·표준편차·범위
- critic hold-out MSE와 train-mean constant baseline, R²
- stateful / state-blind ablation 결과
- seed를 바꾼 offline 재학습은 **진단용**으로만 수행하고 공식 C를 교체하지 않는다.
- policy 출력의 behavior support 내부 비율, saturation, OOD 거리
- first/last third의 action coverage와 reward 변화

critic이 기준선을 못 이기면 `C_LEARNING_GATE=FAIL`로 기록한다. 이 경우에도 final C action이
학습 support·물리 한계 안이면 사용자의 명시 확인 후 V54의 **진단 조건**으로 넣을 수 있으나,
“유효하게 학습된 정책”으로 표현하지 않는다. action OOD, saturation 또는 manifest 불일치면
C 실기 투입을 금지하고 A/B만 검증한다.

### 4.2 같은 O100에서 B 후보 산출

GP/회귀의 주 입력은 `offset_y`, 주 반응은 signed Marker bias다. `offset_x`와 declared mass는
계수·불확실성을 보고하되, 기존 미식별 근거 때문에 B에서는 `x=0`, mass=`8.0`으로 고정한다.

반드시 함께 산출:

- 1D GP posterior와 `y*`, 95% CI
- 선형 zero crossing과 95% CI
- 선택적 2차모델 민감도
- 5-fold CV residual
- first 50 / last 50의 별도 `y*`
- 행동 y histogram과 최적점 양쪽 support 수

### 4.3 추가 GP 수집 gate — SAC 성패와 분리

아래 중 하나라도 해당하면 `GP_COVERAGE_GATE=FAIL`이고 Stage G40을 수행한다.

1. GP `y*` 95% CI 반폭이 `0.005 m`보다 큼.
2. GP `y*`와 선형 zero crossing의 차이가 `0.005 m`보다 큼.
3. 후보 `y*±0.02 m` 범위에서 양쪽에 각각 5개 미만의 표본만 있음.
4. first 50과 last 50의 `y*` 차이가 `0.005 m`보다 큼.
5. 후보가 관측 action support 밖이거나 box 경계에 붙음.

추가 수집은 “SAC가 실패했기 때문”이 아니라 이 사전 고정 coverage gate가 실패했기 때문에
발동한다. SAC가 실패해도 gate가 PASS면 추가 GP 자료를 수집하지 않는다. SAC가 성공해도 gate가
FAIL이면 B 식별을 위해 G40을 수행한다.

## 5. Stage G40 — 조건부 GP용 균형 탐색

O100과 별도의 결과 경로에서 정책을 호출하지 않는다.

- 10수준: `[-0.06,-0.05,-0.04,-0.03,-0.02,-0.01,0.00,0.01,0.02,0.03]`
- 4 randomized complete blocks = 40 valid transitions
- `offset_x=0`, declared mass=`8.0`
- 각 block에서 10수준이 정확히 한 번씩 등장
- Marker/recording/사용자 abort는 미소비, 안전 terminal은 별도 보존·보고
- `y>=+0.045`는 known-risk라 schedule에서 제외

현재 `scripts/s2_sweep_y.sh`는 10 block/100회로 고정돼 있다. Claude는 blocks/result path를
명시적으로 받을 수 있게 만들고, 4 block이면 정확히 40칸인지 테스트한다. sweep FSM 변경이 아직
설치본에 없다면 코드 테스트 완료 후 사용자 승인 아래 `bash scripts/sync_to_ws.sh --apply --build`를
사용한다. 실험 프로세스가 하나라도 살아 있을 때 sync/build하지 않는다.

G40 단독으로 같은 GP gate를 재평가한다. 실패하면 동일 4 block을 사전 고정 seed로 한 번 더 추가해
G80까지 확장할 수 있다. G80도 실패하면 그날 공식 V54를 진행하지 않고 “현재 B 식별 불안정”으로
종료한다. O100과 G40/G80을 단순 concatenate하지 않는다. 두 세션 `y*` 차이를 보고하고,
안정성이 확인될 때만 session effect를 명시한 보조 pooled 분석을 낸다. 공식 B는 더 최근의 균형
자료에서 정한다.

## 6. Stage V54 — 새 A/B/C 독립 검증

학습/식별 자료와 다른 결과 폴더에서 18개 randomized blocks를 실행한다.

| 조건 | 정의 |
|---|---|
| A | `(x=0, y=0, mass=8.0)` |
| B | GP gate를 통과한 새 `y*`, x=0, mass=8.0 |
| C | O100 transition 100에서 동결한 final online SAC |

- A/B/C 각 18 success slots, 총 54. warm-up은 기존 계약대로 통계 제외 5 attempts.
- B와 C는 V54 시작 전에 경로·SHA·action scale/bias·buffer provenance를 manifest로 고정한다.
- V54 결과를 본 뒤 B나 C를 교체하지 않는다.
- 주 지표: signed bias에서 계산한 `|bias|`. 부지표: `d_lat_rms`, residual SD.
- block-paired 차이, CI, Wilcoxon/Friedman을 보고한다.
- Marker가 공식 권위이며 LiDAR는 유효률이 충분하지 않으면 진단용으로만 쓴다.
- 오늘 2026-08-20의 54행은 역사 결과이며 새 V54에 합치지 않는다.

## 7. 사전 해석 규칙

| 관측 | 허용되는 결론 |
|---|---|
| B 개선, C 실패 | 100-interaction 온라인 SAC는 이동한 최적점을 안정적으로 찾지 못했고, coverage를 확보한 1D GP는 해결했다. 사용 표본 수를 각각 명시한다. |
| B·C 모두 개선 | 기존 실패는 stale optimum/구 checkpoint 영향이 컸다. |
| state-blind는 성공, stateful C 실패 | RL 자체보다 무정보·노이즈 상태 조건화가 주원인이다. |
| B·C 모두 실패 | 수집→검증 사이 비정상성 또는 응답 불안정 가능성이 크다. |
| C가 B보다 개선 | 고정무게에서도 상태에 유효한 정보가 있는지 재분석한다. |

GP가 G40/G80의 추가 자료를 사용했다면 “동일 표본 수에서 GP 우월”이라고 쓰지 않는다. 대신
`SAC O100`, `GP O100+G40`처럼 총 물리 transition 수와 behavior policy를 정확히 밝힌다.

## 8. Phase 2 초기값 승격 계약

B를 참외 sequence의 `sequence_start_y`로 쓰려면 다음을 모두 만족해야 한다.

1. GP coverage gate PASS.
2. V54에서 B가 A보다 개선 방향이고, B의 `|bias|`가 사전 목표 범위 안임.
3. basket/LiDAR/battery/구조물 체결 구성이 Phase 2의 L0와 동일함.
4. `phase1_b_anchor_20260821.json`에 y, CI, source stats/hash, GP/hash, V54/hash, 물리 구성,
   생성 시각을 기록함.

Phase 2에서 sequence 시작 때만 이 B를 적용하고 중간 step에서는 0이나 B로 reset하지 않는다.
다른 날 또는 재장착 뒤에는 L0에서 B 유효성을 다시 확인하고, `|bias|>0.055 m`이면 참외 수집을
시작하지 않고 재식별한다.

## 9. Claude가 구현할 파일과 범위

권장 신규/수정 범위:

1. `scripts/s2_collect_sitea_online100.sh` — O100 전용 launcher와 `--check`.
2. `tools/analyze_phase1_online100.py` — C 학습·support + GP coverage gate 보고서.
3. `scripts/s2_sweep_y.sh` — `--blocks 4` 또는 명시적 환경변수 지원, 결과 경로 충돌 거부.
4. `tools/make_sweep_y_schedule.py` — 기존 결정성/안전 gate 유지, 4/8 block 계약 테스트.
5. 새 V54 wrapper 또는 기존 Site-A wrapper의 **새 artifact를 받는 opt-in 모드**. 기존 08-20
   재현 경로와 checkpoint/hash를 덮어쓰지 않는다.
6. `tools/tests/`에 fresh-buffer, 32→33 behavior 전환, exact-100 stop, artifact freeze,
   GP gate, G40 schedule, old A/B/C 회귀 테스트를 추가한다.

기존 sequence-v2 파일은 이 Phase 1 구현 때문에 동작을 바꾸지 않는다. 공용 파일을 수정하면
Site-A 3D 회귀와 melon sequence-v2 통합 smoke를 모두 다시 실행한다.

## 10. 완료 조건과 보고 형식

Claude의 코드 작업 완료는 다음을 모두 만족할 때만 선언한다.

- Python compile, shell `bash -n`, 관련 hardware-free test 전부 PASS.
- `--check`가 기존 결과 폴더, non-fresh buffer, 잘못된 warmup, 누락 artifact를 fail-closed.
- O100 모의 실행에서 transition 1~32 random, 33~100 policy, 100에서 정확히 stop.
- G40 스케줄이 10수준×4블록이며 정책을 호출하지 않음.
- 분석 mock에서 GP gate PASS/FAIL 양쪽과 조건부 G40 분기가 재현됨.
- 새 V54 wrapper가 새 B/C manifest 없이는 시작하지 않음.
- 설치 workspace에는 사용자 승인 전 반영하지 않음.

최종 보고에는 다음을 분리한다.

- Claude가 수정한 파일
- 기존 외부 변경으로 이미 존재했던 파일
- 실행한 테스트와 실제 출력
- 빌드/sync 여부
- 실기 미검증 항목
- 사용자가 복사해 실행할 명령과 예상 물리 동작/중단 방법

## 11. 실기 직전 안전·운영 체크

코드 READY와 로봇 READY를 구분한다. 실제 실행 직전에는 다음을 읽기 전용으로 확인하고 사용자에게
보고한다.

- 정확히 하나의 calibrator/Marker/ZED/LiDAR driver/room node/recorder
- Marker/ZED/LiDAR topic rate와 freshness
- 새 results path, fresh state/buffer, recorder 실제 기록 증가
- basket, LiDAR, battery, 구조물 체결과 출발선/거리
- `/set_param` 적용·정착, timeout, Ctrl+C, `q`, collision/fall, rosbag cleanup 경로
- 물리 E-stop을 최우선으로 유지

예상 시간은 O100 약 75~90분, 분석·artifact 고정 15~30분, 조건부 G40 약 30~40분,
V54 약 45~60분이다. 준비·재시도를 포함하면 추가 GP 수집이 없을 때 약 2.5~3.5시간,
G40이 발동하면 약 3~4.5시간으로 안내한다.
