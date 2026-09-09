# 참외 sequence-v3 계약 amendment (2026-09-08) — DEV8 / TEST1 4 / TEST2 4, 혼합군·미관측군, 무게 층화, 적재 확인 기록

- 상태: **v2 — Codex 문서 검토 PASS(15:26) · §8 구현 hardware-free 기준선 Codex 수용(16:42, R1~R4 해소) / 미결 HOLD 포함(§9)**. 문서 PASS 는 프로토콜 승인·코드 PASS·실물 준비 완료가 아니다. 대체 대상: `melon_sequence_v3_implementation_contract_20260904.md` 의 역할·분할·schedule·평가 절, `melon_sequence_16_design_20260903.md` 의 D10/T6/T-U/T-X 구성.
- 작성: Claude(작성자). 검증: Codex(검증자 ≠ 작성자). 사용자 결정은 아래 §0 원문에 근거하며, 이 문서는 결정을 **기록**할 뿐 추가 결정을 만들지 않는다.
- 변경 없음: pin 9 런타임 모듈, v2 참외 코드/config, setup.py, 물리 실행·sync/build·commit/push.

## 0. 사용자 결정 원문 (2026-09-08)
- ≈14:20 "16개를 다 넣을 수 없기 때문에 8개만 개발에 사용하고 4개를 테스트에 쓸게. 그리고 개발과 테스트 참외를 조합해서 검증하는 그룹도 좋을 것 같아."
- ≈14:30 "바구니 용량은 최대 13개까지 적재 가능(참외 크기 및 모양에 따라 변동 가능), 남는 4개는 그냥 미사용(고려하지 않음), 그리고 모니터링 터미널에서 사전에 정의된 참외 라벨(번호) 중 지금 시점에 들어가야 되는 라벨을 보여주고 적재되었는지 체크(사람이 단축키 눌러서 회신)하도록 해줘. 참외 적재를 사람이 승인하면 데이터 기록하는 곳에도 무슨 참외가 적재되었는지 참외 라벨과 무게 등 정보를 같이 넣도록 가능해?"
- ≈14:38 "1. 바구니 실제 용량은 참외를 최대 13개까지 적재 가능. 단, 참외 크기와 모양을 고려해 12개까지 가능한 것으로 가정하고 8개를 학습용, 4개를 테스트용1, 4개를 테스트용2로 구분하고 정책 성능 검증은 혼합군(학습용 8개+테스트용1 4개를 조합)과 외삽군(테스트용1 4개+테스트용2 4개를 조합)해서 실험 2. 1번에서 답변함 3. 혼합군의 역할은 훈련에서 봤던 데이터가 섞였을 때와 완전 처음보는 데이터였을 때를 비교 분석하기 위함. 그리고 단순 참외 개체를 기준으로 하지 말고 모양이나 크기도 중요하지만 무게의 영향이 중요하기 때문에 무게를 기준으로 참외를 그룹화해야 함. 4. 1번 혼합군의 역할을 단순 검증만으로 했는데 혹시 정책이나 보상을 선택하는 것에 쓰이는 게 나은지 추천해줘. 5. 적재 확인 입력 방식은 두 자리 번호가 좋겠어. 6. reward 식은 어떤 후보가 있지?" (14:38 결정이 14:30 의 "남는 4개 미사용" 을 대체)
- ≈15:08 "그룹화는 A로, 예산은 88쌍으로 진행해"

## 1. 확정 / 제안 / 구현 선택
| 항목 | 내용 | 분류 |
|---|---|---|
| 역할 | DEV 8 · TEST1 4 · TEST2 4 (M01~M16 전량) | 사용자 확정 |
| 평가군 | MIXED = DEV8 + TEST1 (12개, L0 포함 13 step) · UNSEEN = TEST1 + TEST2 (8개, 9 step) | 사용자 확정 (명칭 "외삽군"→"미관측군" 은 Claude 제안, §6) |
| 바구니 | 최대 13 (크기·모양 변동) | 사용자 진술 — 안전 commissioning 아님 |
| 운용 가정 | schedule 참외 수 ≤ 12 | 사용자 가정 |
| `max_melon_count` | 13 을 config 에 기입 — **승인된 설정값·명목 용량**(사용자 진술). 운용 schedule 은 ≤ 12. 실물 commissioning 검증은 pending 이며 이 값은 안전 용량 인증이 아니다 | 사용자 승인(설정값) / 실물 검증 pending |
| 무게 그룹화 | A 안: 층화 (§2) | 사용자 확정 (15:08) |
| 평가 주행 규모 | 88 pair-stage = 176 B/C 주행 (§4) | 사용자 확정 (15:08) |
| MIXED·UNSEEN 역할 | frozen-policy 평가만, 선택에 사용 금지 | **사용자 확정 (2026-09-08 "혼합군 및 미관측군은 평가 전용")** |
| 적재 확인 입력 | 두 자리 번호 + Enter | 사용자 확정 |
| reward kind·계수 | legacy, 계수 14.0 / 0.5 / 0.25 / 100.0 (고정무게 계승) | **사용자 확정 (2026-09-08 "reward는 legacy 사용")** — 결정 기록  |
| IMU/Marker 문턱·Fixed-B 근거 | imu_stale_s 0.5 · marker_stale_s 0.9 · min_marker_frames_forward 14 · fixed_b_anchor_y = A3(−0.028326, provenance p_bias_recovered.json) · max_melon_count 13 | **사용자 승인 (2026-09-08 "물리값 및 문턱값 승인")** — 값이 제시된 항목만 |
| 절대 y 범위·행동 grid·delta 한계·roll/pitch abort | −0.06/0.00 · [−0.05..−0.01] · 0.02 · 8°/8° | **사용자 승인 (2026-09-08 17:35 · 17:44)** — §9 참조 |
| 측방 이탈 한계 `max_d_lateral_m` + 지속 조건 K/T | 값 없음(실측 후 제공) | **분류 계약 사용자 확정(2026-09-09 "1번은 권고대로")**: 지속 이탈 = 행동 원인 terminal(−50), 주행 후 판정, marker 상실보다 우선(§4b). 값은 HOLD(코스 폭·Marker 시야 근거, 고정무게 0.5 상속 금지) |
| 질량 상한·기준 실하중 | **미검사·미계량(사용자 결정 2026-09-09 17:25)** `mass_caps_enforced: false` | 반복 실험에서 true 로 복원 가능. logged_total_mass 는 추가 질량만 |
| commissioning | 값 없음 | HOLD — 시운전 후 승인 artifact(사용자 "준비되면") |

## 2. 무게 층화 분할 (A 안)
1. registry 채택 질량(3회 측정 중앙값) 오름차순, 동률은 ID 순.
2. 연속 4개씩 4층(S1 최경량 … S4 최중량).
3. 층별로 고정 seed(`split_seed`, config) 의 순열로 DEV 2 · TEST1 1 · TEST2 1 배정.
4. 검사(fail-closed): 16 ID 정확히 1회, 역할 수 8/4/4, 층별 2/1/1, 재현(같은 registry sha + seed → 같은 분할, manifest body hash 대조).
5. manifest 에 군별 질량 합·평균·범위와 층 경계를 **실측 보고**. 층화는 개별 질량 분포 차이를 줄이는 장치이며 군 간 총질량·경로 동일을 보장하지 않는다.

## 3. DEV 수집 (학습 데이터)
- N=8 Williams 단일 정방(짝수: 자리 균형 + 모든 순서쌍 1회) → 8 order × 9 step = 72 transition. 두 번째 block 은 기존 규칙(무결성 + 셀 완전성 트리거만, 최대 144) 유지.
- target 배정 균형 규칙(amendment 승인 대기): step 별 도달 가능 level 안 균형(도수 차 ≤ 1) + 전체 grid coverage 게이트 fail-closed + step 별 도수표 manifest 기록. 유효 조건: **실제 승인값으로 `build_dev_schedule` 이 경로 제약·균형·coverage 를 모두 통과해 schedule 을 실제 생성**. `check` 명령 통과는 대체가 아니다.
- 선택: DEV8 오프라인 LOSO(순서 holdout) + 5-seed median ensemble (기존). 한계: 같은 개체를 공유하는 순서 holdout 이라 미관측 개체 검증을 대신하지 않는다.

## 4. 평가 schedule (88 pair-stage)
| 군 | 개체 | step | 순서 수 | 순서 생성 | pair_order | pair-stage | 주행 |
|---|---|---|---|---|---|---|---|
| MIXED | DEV8 + TEST1 | 13 | 4 | 군내 seed 순열 → 군 연결. dev-first 2 · test-first 2 | BC/CB 를 dev-first/test-first 와 **2×2 완전 교차** | 52 | 104 |
| UNSEEN | TEST1 + TEST2 | 9 | 4 | N=8 Williams 정방에서 seed 로 4행 선택 | BC 2 · CB 2 | 36 | 72 |
- 근거: Williams 전량(12+8 order = 228 쌍) 은 과다. 4 순서는 **균형 설계가 아니며** 독립 표본으로 세지 않는다. Williams 부분행에 dev-first 를 요구하지 않는 이유: 현 무작위 ID 매핑에서는 후보 존재가 보장되지 않고 직접 생성이 단순하다(기호 배정을 제약하면 가능하나 채택하지 않음).
- 순열 seed·행 선택 seed 는 config 에 사전 고정. 결과를 보기 전에 확정한다.
- 각 step 에서 모든 팔은 같은 적재 상태를 공유한다. 적재 확인은 step 당 1회.

### 4a. 평가 팔 3개 — 사용자 결정 2026-09-08 18:0x (a)
| 팔 | 정의 | 입력 | 학습/동결 |
|---|---|---|---|
| B | 고정 anchor A3 (delta 0) | — | — |
| G | DEV 72 전이로 학습한 GP signed-bias 응답모형 f(상태, y) 의 1-step 탐욕 제어기: delta·절대 범위 안 후보 y(1 mm) 중 |예측 평균 bias| 최소, 동률은 현재 y 에 가까운 쪽. 분산은 기록만 | C 와 동일(FeatureSpec: 배포 가능 proprio + carried_y). 참외 개수·질량 금지 | DEV 후 학습(커널 상수×ARD-RBF+잡음, 로그 주변 우도, scipy L-BFGS-B seed 고정), JSON 내보내기(numpy 전용 재구성, hash), 동결 |
| C | SAC+BC 5-seed median ensemble | 동일 | 동일 |
- 주행: 88 pair-stage × 3 = **264**. 팔 실행 순서는 order 마다 3글자 문자열(예 BGC). 4 order 에 6 순열의 완전 균형은 불가 → **위치 균형**(순환 3배열 + seed 1개; 각 팔이 각 위치에 ≥1회) 으로 사전등록하고 manifest 에 `arm_order_balance=position_balanced_not_full_permutation` 로 기록. MIXED 는 group_order 2:2 이고 군별로 서로 다른 팔 순서 2개(팔 순서 6가지와의 완전 교차는 아님).
- 어느 팔의 안전 terminal 도 그 팔의 이후 stage 만 structurally_unavailable 로 만든다(다른 팔은 계속).
- 오라클 G+(질량 입력) 는 오프라인 보고만(물리 팔 아님).
- 08-25 "GP 는 민감도 전용" 결정은 고정무게 A0 팔에 한정. 이 amendment 로 참외 평가에 G 팔을 신설.

## 5. 분석 프레임
- 팔 대비: primary 는 기존대로 **C−B**. G−B 와 C−G 는 같은 order-pair 정의로 함께 보고(현재 표기 "secondary"; 3팔 동등 격상 여부는 Codex 방법론 의견 후 사용자 확인). 팔별 안전 terminal order 목록을 회계에 포함.
- 주 지표(단위 고정): **완전한 order pair**(같은 order 에서 B·C 가 모든 stage 를 완주) 를 단위로, ① order 안에서 stage |signed bias| 의 평균을 B·C 각각 구해 C−B 를 만들고 ② order 간 평균·구간을 보고한다(기존 `analyze_pairs` 의 primary). 88 stage 를 독립 표본으로 집계하지 않는다. partial order 의 공통 stage 를 넣는 결과는 별도 **sensitivity**. 안전 terminal(저장되는 실패)·외생 censor 는 별도 회계 유지.
- 공통 구간: **개수** 공통 구간(step ≤ 8) 은 규칙 확정. **질량** 공통 구간 분석은 규칙 미정 → **부록 A(pending)** 로 분리: 결과를 보기 전에 overlap/매칭 또는 구간화·가중·집계·비교 불가 처리 규칙을 고정한 뒤에만 실행하며, 코드는 자의적 보간·매칭을 고르지 않는다(규칙 미정이면 해당 분석을 출력하지 않고 pending 으로 표기). MIXED 의 9~12개 추가 하중 구간은 분리 보고.
- 군 평균 차이를 "본 개체 효과" 로 인과 귀속하지 않는다. step 의 추가 개체가 DEV/TEST1 인지에 따른 |bias| 분할은 기술적 탐색으로만.
- `mass_extrapolation` 라벨은 **step 단위**: 그 step 의 누적 실적재 질량(채택값 합) > DEV 8개 총질량인 step 만. 나머지 `count_composition_generalization`. 현 구현(순서 단위 단일 라벨) 을 변경하는 항목이다.

## 6. 명칭
역할 DEV / TEST1 / TEST2, 군 MIXED / UNSEEN. 구 D10 / T6 / T-U / T-X 는 폐기하고 manifest 에 `legacy_role_alias` 로만 남긴다. "외삽군" 은 사용자 용어로 기록하되 문서 명칭은 UNSEEN(미관측군) — 질량 외삽은 §5 라벨로만 표시.

## 7. 적재 확인(load-ack)
- **적재 위치(사용자 결정 2026-09-08 ≈17:08)**: 바구니 내 배치 규칙은 두지 않는다(임의 적재). 배치 위치는 기록하지 않으며, x 방향 하중 이동은 비통제 요인으로 보고에 명시한다. R120 에서도 빈 바구니가 장착돼 있었다(사용자 확인) — L0 장착 구성은 R120 과 같다.
- 위치: **운영 터미널 = collector 터미널**. 확인 요청 시 모니터 `render()` 블록(지금 바구니·넣을 라벨·채택 질량·step) 을 같은 터미널에 출력한 뒤 입력을 받는다. 별도 모니터는 읽기 전용 유지, 원장의 `melon_load_ack` 로 "확인됨 HH:MM / 대기" 표시. 모니터 → collector 입력 채널은 만들지 않는다.
- 입력: 라벨의 두 자리 번호 + Enter (`M07` → `07`). 일치 시에만 ACK. 빈 입력·불일치·EOF·KeyboardInterrupt 는 ACK 가 아니며 `melon_load_ack_failed` 기록 후 기존 `OperatorConfirmationRequired` 경로. 번호 입력은 라벨 일치 확인이며 실물 개체·질량의 센서 검증이 아니다(원장 note 고정).
- 의미: 적재 사실의 운영자 확인. 주행 승인이 아니다.
- 원장 `melon_load_ack` 필드(구현자 결정, Codex 검토): run_id, schedule_sha256, registry_sha256, sequence_id, step_idx(적재 후 도달 step), request_id(uuid), melon_id, adopted_mass_g(registry 사전 채택값, 재측정 아님), cumulative_melon_ids, cumulative_added_mass_g, logged_total_mass_kg, ack_wall_kst, ack_monotonic, operator_input. 다른 세션·이전 단계·중복 request_id 의 ACK 는 무효.
- L0: sequence 시작 시 "빈 바구니 확인" ACK 1회(melon_id none). 유효 입력은 **`00`**(M01~M16 과 겹치지 않음, 구현 제안) — 빈 입력은 계속 무효. 표시 문구 "빈 바구니 확인: 00 입력".
- 재개: 원장의 마지막 `melon_load_ack` 로 바구니 상태를 재표시하고 **새 request_id** 로 현재 물리 적재를 재확인, 기록에 `resumes_request_id`(이전 ACK 참조) 를 남긴다 — "중복 request_id 무효" 규칙과 충돌하지 않는다. 거부·ACK 원장 기록 실패 시 진행 금지를 테스트에 포함.
- 순서: ACK 원장 append **성공 후에만** `begin_next_step`/set_offset. append 실패 → 미확인 유지·예외.
- 결합: ACK 는 next_step(적재 후 step) 의 pending/buffer metadata `load_ack` {request_id, ack_wall_kst, operator_input} 에 붙인다(현 `run_step` 은 현 step pending 기록 후 next_step 확인을 받으므로 대상 단계 결합 필수). 원장↔pending↔buffer 에 request_id 동일 기록.
- 정책 입력 분리: `FeatureSpecV3.select` 는 raw index 선택(metadata 미참조) 유지. FORBIDDEN 에 `load_ack*`, `request_id`, `operator_input` 추가. 회귀 테스트: 동일 raw 상태에서 ACK 필드를 바꿔도 `select()` 결과·actor manifest 바이트 동일. checkpoint 로드 시 `assert_actor_manifest_clean` 유지.

## 8. 코드 영향 (실패 테스트 선행)
`melon_registry_v3.py` split 10/6 → 층화 4×(2/1/1)·역할 3종·검사; `melon_sequence_v3.py` D10_STEPS·ROLE 명명·`build_dev_schedule(N=8)`·`build_mixed_schedule`(직접 생성 2×2)·`build_unseen_schedule`(N=8 4행)·step 단위 mass label·manifest williams N 역할별·`legacy_role_alias`; `melon_config_v3.py` `max_melon_count ≥ dev_count(8)` 게이트·mixed 개체 수 ≤ max_melon_count·seed 필드(`split_seed`, `mixed_perm_seeds`, `unseen_row_seed`) ·`tu_panel_seeds`/`tx_extra_dev_ids` 폐기; `melon_collect_v3.py` `melon_load_ack`/`melon_load_ack_failed` KINDS·ACK 순서·metadata `load_ack`·L0 ACK·재개 복원; `melon_ros_adapter_v3.py` `prompt_add_melon` 2자리 입력·render 블록 출력; `melon_features_v3.py` FORBIDDEN 확장; `melon_eval_v3.py` step 당 ACK 1회 유지·군별 분석·공통 구간·라벨 도수; `tools/melon_monitor_v3.py` ACK 상태 표시; `tools/make_melon_schedule_v3.py` 서브커맨드 dev/mixed/unseen; `tools/analyze_melon_v3.py`; fixture·테스트 5 파일 갱신 + 신규 테스트(층화 재현·fail-closed, 2×2 교차, 부분행 비균형 표기, ACK 결합·순서·무효 입력, select() 불변).

## 부록 A. 질량 공통 구간 분석 (pending)
규칙 후보: (i) 두 군의 누적 질량 overlap 구간을 실측으로 구해 그 안의 stage 만 비교, (ii) 질량 구간화 후 구간별 paired 집계, (iii) 최근접 질량 매칭. 어느 것도 결과를 보기 전에 사용자·Codex 합의로 고정하며, 고정 전에는 분석기가 이 항목을 출력하지 않는다.

## 9. 미결 (HOLD) — 2026-09-08 16:52 사용자 결정 반영 후 상태
**해소(사용자 결정, §1 표 참조)**: reward kind·계수(legacy 계승) · MIXED/UNSEEN frozen-only 역할 · imu/marker 문턱·min frames · Fixed-B anchor(A3, provenance) · max_melon_count 설정값 13. 값 기입 승인과 실물 안전 검증은 별개다.

**설계로 정할 수 있으나 승인 전(HOLD)**
- §3 target 균형 amendment 승인(실제 승인값으로 `dev` schedule 실제 생성 성공 조건부).
- `behavior_target_y_grid` — 승인된 절대 범위·delta 안에서 균형·coverage·실제 생성 가능성을 만족하도록 설계 가능. 단 절대 범위·delta 가 먼저 승인돼야 한다.
- 부록 A(질량 공통 구간) 규칙.

**안전 항목 — 2026-09-08 17:4x 사용자 승인(후보 그대로)**: `absolute_y_min/max` −0.06/0.00, `delta_y_limit` 0.02, `behavior_target_y_grid` [−0.05..−0.01], `hard_abort_roll_deg/pitch_deg` 8.0/8.0(17:5x 재승인 — 고정무게 관측 기반 8°/8° 와 동일, 근거 재기술) (결정 기록 `.agents/decisions/20260908_17…_design_ranges_grid_abort_approved.md`). 근거는 참외 없는 R120 관측 범위 안쪽이며 참외 하중 인증 실험은 별도 수행하지 않음을 한계로 보고. **미승인**: `max_d_lateral_m`(코스 폭·Marker 시야 근거 필요; 고정무게 0.5 상속 금지).

**실측·실물 산출물 필요(pending)**: `logging_base_true_mass_kg`(기준 실하중), 16개 registry 질량, `max_added_mass_kg`·`max_total_logged_mass_kg`(측정 합계 + 장비 허용 하중 + commissioning 근거의 안전 상한), `commissioning_manifest`(승인된 실제 점검 산출물 뒤에만 기입).

**코드·검증 pending(09-09 갱신)**: ~~runner 의 마지막 ACK 선택/FSM 복원~~(09-08 저녁 구현) · ~~중복 실행 차단~~(09-09 `RunnerLock`) · ~~검증된 registry/split 지문→provenance 배선~~(09-08 `verify_inputs`) · ~~이미지 기반 Marker parity 도구~~(09-09 `tools/melon_marker_parity_v3.py`; **실제 bag 대조는 ROS 승인 뒤**) — 위 4건은 Codex 독립 검토 대기. 남은 pending: 설치본/live sensor, 물리 검증, 실제 parity 실행. 런처 `--run` 은 rc 4 유지.

## 10. 변경 이력
- 2026-09-08 v1 DRAFT (Claude). Codex 검토 전.
- 2026-09-08 v2 DRAFT (Claude): Codex 15:17 4항 반영 — §1 frozen 역할 '이견 없으면 확정' 삭제→HOLD, §5 주 지표 단위 = 완전한 order pair(stage 평균→order 집계)·partial 은 sensitivity, §5 질량 공통 구간 → 부록 A pending, §7 L0 입력 `00`·재개 새 request_id + resumes_request_id·기록 실패 진행 금지 테스트.
- 2026-09-08 v2 Codex 문서 검토 PASS(15:26). 상태 줄만 갱신(본문 무변경). 이후 §8 구현은 실패 테스트 선행, 구현 검토 요청 시 소스 hash·테스트 증거·HOLD 동봉.
- 2026-09-08 §8 구현(hardware-free, Claude, Codex 코드 검토 대기): 역할 DEV/MIXED/UNSEEN(구 D10/TU/TX 폐기, manifest `legacy_role_alias`), `split_stratified` 4층×(2/1/1)·`verify_split_manifest` 구 알고리즘 거부,
  `build_dev_schedule`(8×9)·`build_mixed_schedule`(직접 생성 2×2)·`build_unseen_schedule`(N=8 4행), step 단위 `mass_label`, config 키 `dev_order_seed/dev_target_seed/mixed_perm_seed/unseen_row_seed`(폐기 키 존재 시 거부)·`max_melon_count ≥ 8` 게이트·`LOAD_ACK_L0_CODE="00"`·`load_ack_code`,
  collector `request_load_ack`(원장 `melon_load_ack`/`melon_load_ack_failed`, 결합 키, L0·resume, append 성공 후 전이, metadata `load_ack`), adapter `prompt_load_input`(collector 터미널 표시+입력), 평가기 step 당 ACK 1회·L0 1회, 분석기 `mass_label_counts`·개수 공통 구간(질량 공통 구간은 부록 A pending 으로 미출력), 모니터 ACK 상태 표시, FORBIDDEN 확장.
  신규 테스트 `test_melon_v3_amendment.py`(6)·`test_melon_v3_load_ack.py`(8); 기존 8 파일 갱신. 실제 config READY=NO 유지(`--check` rc 2, 19 미결정). pin 9·setup.py·v2 무변경.
- 2026-09-08 Codex 16:04 REVISE(R1~R3) 반영: R1 `run_step` 진입 게이트 `_require_valid_ack`(run_id·schedule·registry·sequence·step·적재 구성 일치, 없으면 첫 장치 호출 전 거부 + `melon_load_ack_failed reason=no_valid_ack_at_step_entry`; 다른 run_id 세션 캐시 무효; B/C 는 같은 step ACK 공유), R2 resume 참조는 보존 원장에서 실제 ACK 를 찾아 schedule/registry/sequence/step/누적 목록 일치 검증 후에만 입력 요청(불일치 `invalid_resume_reference`), resume 화면은 "이미 적재된 전체 목록 재확인·추가 투입 아님", R3 `provenance.registry_sha256`(64 hex) 이 없으면 collector 생성 거부, ACK 기록·유효성 검사에 registry 지문 결합. ACK 는 `open_session` 이후에만. 회귀 테스트 3개 추가(load_ack 11).
- 2026-09-08 Codex 16:29 R4 반영: 같은 step 에 새 확인 요청(resume 재확인 포함) 이 **시작**되면 이전 성공 ACK 캐시는 실행 자격을 잃는다 — 빈 입력·오입력·EOF·인터럽트·참조 불일치·원장 기록 실패 어느 경로로 끝나도 새 성공 ACK 전까지 `run_step` 거부. 정상 B/C 의 같은 stage ACK 공유는 유지. 회귀 테스트 추가(load_ack 12).
- 2026-09-08 16:42 Codex: R4 독립 검토 PASS, R1~R4 해소 — hardware-free 구현 기준선 수용(collector f1618e6ea609). 전체 실행 시스템 완성·설치본 parity·물리 검증 PASS 아님. pending: runner 의 마지막 ACK 선택/FSM 복원/중복 실행 차단, 검증된 registry/split→provenance 배선, Marker·설치본/live/물리 검증.
- 2026-09-08 사용자 결정 3건 반영(reward legacy 계수 계승 · MIXED/UNSEEN 평가 전용 확정 · 문턱값/Fixed-B/max_melon_count 승인). config 에 기입, 나머지 physical 은 null 유지(READY=NO). 결정 기록 .agents/decisions/20260908_165400_melon_v3_reward_legacy_frozen_roles_thresholds.md
- 2026-09-08 Codex 16:55 정합성 보완: §1 max_melon_count 행을 '승인된 설정값 13(명목)·schedule ≤12·실물 commissioning pending·안전 용량 인증 아님' 으로 통일, §9 를 해소/설계 HOLD/안전 승인 HOLD/실측 pending/코드 pending 으로 재분류(과거 이력은 보존).
- 2026-09-08 사용자 확인 2건 반영: R120 빈 바구니 장착 / 바구니 내 적재 위치 규칙 없음(임의 적재) — §7 에 기록.
- 2026-09-08 (저녁) 실행 런너·commissioning 기록 도구 구현(hardware-free, Codex 검토 대기): `payload_rl/melon_runner_v3.py`(입력 대조 fail-closed: registry load·split verify·schedule CSV 행/파일 hash·manifest(split/registry/role/config/anchor/max_melon_count)·registry 질량 일치 → 검증 지문을 provenance 로; 세션 조립; DEV 수집 루프; 재개 = 완료 sequence 건너뜀·중단 sequence 는 운영자 명시 선택(L0 재시작 / 마지막 소비 step+1 부터 계속: FSM carried·step 복원 + 원장 마지막 ACK 참조 resume ACK); pending 잔존 시 시작 거부(`--discard-pending 사유` 로만 폐기); 다른 schedule 원장 혼입 거부; 학습용 buffer 는 원장 채택표(sequence_end 있는 sequence 의 (seq, step) 별 마지막 채택 trial) 로 durable log 에서 재구성; 짝 평가 루프(중단 order 는 L0 재시작만)), `tools/run_melon_v3.py`(CLI: 게이트 재검사·승인 문자열·MELON_V3_ALLOW_ROS·의존 검사 후 ROS 어댑터+executor 스레드; `--dry-run` 은 무쓰기), `tools/melon_commissioning_v3.py`(운영자 관측 기록 → manifest+sha, 판정 규칙 없음), 런처는 승인 일치 후 `MELON_V3_RUNTIME_REVIEWED=1` 없으면 rc 4 유지·있으면 runner exec. **새 물리 필드 `physical.max_d_lateral_m`**(forward 측방 이탈 한계, AdapterCoreV3 필수 인자) 를 PHYSICAL_REQUIRED 에 추가(승인 필요; 미결정 11 → 12), 승인 문자열에 `max_dlat=` 세그먼트 추가. collector metadata 에 `run_id`. 테스트 `test_melon_v3_runner.py`(7).
- 2026-09-08 17:4x 사용자 승인 반영: 절대 y 범위·delta·행동 격자·roll/pitch abort 를 config 에 기입(미결정 12→6). §9 갱신.
- 2026-09-08 18:0x 사용자 결정 (a): 평가 팔 3개 B/G/C·순서 4/4 유지·264 주행. §4a·§5 추가. 구현: `melon_gp_baseline_v3.py`(numpy GP+탐욕 제어기), `arm_orders` 위치 균형, config `design.arms`, collector `policies`(C/G), 평가기 N팔, 분석기 `arm_contrasts`, runner `--gp-manifest`. 테스트 `test_melon_v3_three_arm.py`(4).
- 2026-09-09 02:5x (Claude, 사용자 "물리 작업 이외에 결정된 사항은 가능한 전부 구현해" 지시) hardware-free 구현 4건: (1) **중복 실행 차단** `melon_runner_v3.RunnerLock` — result_dir 당 `runner.lock`(O_EXCL, pid/run_id/host/시각) 을 실행 루프 동안만 잡는다; 같은 호스트의 살아있는 pid → 거부, 다른 호스트/손상 → 거부(운영자 확인 후 삭제), 같은 호스트의 죽은 pid → stale 교체 + 원장 `runner_lock_replaced_stale`(새 이벤트 종류) 기록; 정상/예외 종료 모두 해제. (2) **3팔 운영 도구 정합**: 런처 `GP_MANIFEST`→`--gp-manifest` 전달, 원장 summary 에 `arms/last_pair_stage/n_pair_stages/arms_failed/lock_takeovers`, 모니터에 팔 순서·stage 별 팔 상태·stale lock 경고, 분석 CLI 가 secondary G−B·C−G 출력. (3) **이미지 기반 Marker parity 도구** `tools/melon_marker_parity_v3.py`(`replay`: rosbag2/npz → v3 `MelonMarkerSourceV3`+`PupilDetector` 전 프레임 검출 기록, throttle 기본 off; `compare`: pinned `marker_frames_*.csv`(wall clock·tag_id 없음 → **pose_t 단조 최근접 매칭**, rvec 은 cv2.Rodrigues) 또는 다른 v3 기록(index+stamp) 과 대조, exact/tolerance 둘 다 보고, `acceptance=user_decision_pending`, 덮어쓰기 거부, 검출기 없는 env 는 rc 5). pin 9 import 없음. (4) 테스트 `test_melon_v3_parity_and_lock.py`(4). 결정 대기 항목(측방 이탈 분류, G 팔 격상, max_d_lateral_m, 실측 6항) 은 건드리지 않았다.
- 2026-09-09 03:3x (Claude) Codex 02:36 검토 반영 — **3팔 R1~R6**: 런처 GP/TRAINING manifest 전달, 모든 팔(B 포함) terminal→dead 전이, frozen training manifest(`tools/freeze_training_artifacts_v3.py`; MIXED/UNSEEN 은 `--training-manifest` 필수, 파일 hash 재계산 대조), buffer meta `features/g2_source_sha256` + 학습 CLI `assert_buffer_bound_to_config`, GP 진단(경계·LOSO·지원 거리 → 원장 `policy_diagnostics`), manifest `arm_position_counts/arm_orders_by_sequence`. **runner R1~R5**: 승인 identity = CSV 파일 sha 하나(`schedule_file_sha256`), Fixed-B/commissioning artifact 실제 검증(commissioning 은 config **core sha** 결합 — 도구 `--config`), schedule 결정론 재생성 대조, L0 재시작 시 과거 채택 절단·continue 는 prefix 유지, 마지막 step 후 sequence_end 없는 sequence 는 운영자 확인 뒤 명시 종결. 이 항목들은 Codex 재검토 대기이며 `MELON_V3_RUNTIME_REVIEWED` 는 비활성 유지. 측방 이탈 분류·G 격상·max_d_lateral_m 은 사용자 결정 대기.
- 2026-09-09 13:4x (Claude) **측방 이탈 계약 구현**(사용자 결정 "1번은 권고대로"): 새 물리 필드 `lateral_departure_consecutive_frames`(K)·`lateral_departure_min_duration_s`(T) — null → READY=NO; `MarkerRewardSource.finish_forward` 가 forward 프레임 로그에서 한계 초과 최대 연속 수·지속 시간을 세어 K 또는 T 충족 시 `LateralDepartureExceeded`(프레임 부족 검사보다 먼저 → marker 상실이 결과를 지우지 않음); collector 는 `safety_terminal(terminal_kind=lateral_departure, departure_stats)` 로 −50 저장(회계는 posture terminal 과 동일: 그 팔만 structurally_unavailable), 즉시 정지 없음(주행 후 판정); adapter manifest `lateral_departure{K,T,immediate_stop:false}` 와 config 결합(fail-closed), 승인 문자열 `;lat_k=K;lat_t=T`. G 팔 지위 = secondary 유지(사용자 확답 대기). 현장 입력 양식 `results/payload_rl/melon_v3_field_inputs/`. 테스트 `test_melon_v3_lateral_departure.py`(3).
- 2026-09-09 15:25 사용자 결정: **G 팔 지위 = secondary 유지**("2번은 secondary 유지해"). primary C−B 단일, G−B·C−G secondary 확정. 코드·분석 표기 변경 없음.
- 2026-09-09 15:3x 사용자 결정 "복구 규약 2건도 권고대로 구현해" → 구현: (1) DEV `--abandon-attempt SEQ:사유`(런처 `ABANDON_ATTEMPT`) — 차단 상태(detected terminal 에 durable 없음 / 열린 terminal 증거 불완전 / 소비 prefix durable 결손) 의 시도만, 운영자 확인 뒤 원장 `attempt_abandoned{reason, blocked_state}` 기록 후 L0 재시작(과거 채택 절단); 종결됨·정상 중단·미시작·없는 sequence 는 거부. (2) 평가 order 의 intent-only/committed-unclosed terminal — 운영자 확인 뒤 (intent 면 commit 복구 후) **해당 팔 실패로 확정 종결**(`sequence_end failed, arms_failed=[팔]`, terminal stage pair_stage 없으면 합성: 실패 팔 safety_terminal·미실행 팔 not_run_after_crash), 남은 stage 재실행 없음(`remaining_stages_not_rerun`). 거절 시 차단 유지.
- 2026-09-09 17:2x 사용자 결정: (a) `max_d_lateral_m 0.5`·K 3·T 1.0 확정 기입(통로 반폭 0.25 는 너무 좁아 실패 step 과다) (b) 기준 실하중 미계량·질량 상한 미검사 — `physical.mass_caps_enforced: false`(필수 bool; true 면 3값 필수+정합 검사), schedule/commissioning 상한 검사 skip, `logged_total_mass_kg` = 추가 질량만(manifest `logged_total_mass_semantics`) (c) 보조 지표 `design.corridor_half_width_m 0.25`: trial_result `max_abs_d_lateral_m/corridor_exceeded`, 분석 `corridor_exceedance`(팔별 초과율) — 판정 아님. 실제 config READY 잔여 = commissioning 2 필드만. 테스트 `test_melon_v3_mass_caps_corridor.py`(3). Codex 검토 대기.
