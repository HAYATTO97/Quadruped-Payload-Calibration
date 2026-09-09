# x·y 안전범위 mapping (8 kg base 구성 전용) 사전등록 — **v0 DRAFT (2026-09-03)**

- 상태: **DRAFT** — 수치 TBD 항목이 남아 있어 동결하지 않는다. 동결 시 이 파일의 sha256 이 campaign manifest 에 pin 된다.
- 작성: Claude, 2026-09-03. Codex 검토 `20260903_135613`(REVISE 7건, 전부 수용) · `20260903_140847`(명칭·scope·참외 이전 정정, 전부 수용).
- 사용자 결정: `.agents/decisions/20260903_13*_envelope_mapping_xy_only_and_monitor_reqs.md`(x·y 만, 배수 증가, 모니터, 미실행=미검증),
  `.agents/decisions/20260903_14*_envelope_mapping_3x_cap_ballast_reps.md`(3배 등간격, cap 0.09/0.06, ballast 불가, 점당 3회).
- 이 문서는 ROS 실행·로봇 이동·sync/build 를 승인하지 않는다. A0 물리 세션(`expa0_*`)의 경로·manifest·자료와 **섞지 않는다**.

## 1. 답하는 것 / 답하지 못하는 것

**질문** — 고정 페이로드 실물(선언 `PAYLOAD_MASS=8.0`; 실물 ≈9 kg 추정·미계량) 구성에서, `PC_PEXTB_Y`(1차: x=0 단면) 와 `PC_PEXTB_X`(2차: y=anchor 단면)
를 사전 승인 시험 천장 안에서 0.03 m 간격으로 바깥으로 넓힐 때, **점당 3회 연속 PASS 가 유지되는 가장 바깥 점**은 어디인가.

**산출물 명칭(고정)** — `qualified_8kg_single_session_{y_min,y_max,x_min,x_max}`. 일반 `certified_absolute` 나 melon-safe 로
**승격 금지**. manifest 에 다음 limitation 을 강제 기록한다: 단일 일자 · 단일 물리구성(8 kg base, ballast 없음) · 단일 배치 ·
controller 도메인(층 1) 미확인.

**답하지 못하는 것** — 참외 하중(+3~4 kg)에서의 안전범위(ballast 불가 → §11), 2D box 내부의 안전(ray 와 모서리는 box 를
인증하지 않음), 일자/배치 반복성, Marker 성능(이 campaign 의 d_lateral 은 STOP 분류에만 쓰고 성능 최적화에 쓰지 않는다).

## 2. 명칭 계약 — 세 상자를 섞지 않는다

| 이름 | 값 | 뜻 |
|---|---|---|
| `historically_explored_domain` | x ±0.0397 · y [−0.0557, +0.0594] · 선언 6.0~9.9 | R120 v4 120 valid 의 탐색 영역. fall 0 이나 **d_lateral_limit 12/120** — 안전 상자가 아니다. 부호별: y ≥ +0.0508 **8/8 terminal**, y ≤ −0.05 9/9 success, x ≥ +0.03 18/19 success, x ≤ −0.03 18/18 success |
| `inner_baseline`(후보) | y [−0.0581, −0.0259] · x [−0.0071, +0.0400] | v3 09-02 30/30 success(안전 terminal 0) hull. 같은 고정 페이로드 실물(선언 8.0). 참고용 시작 정보이며 이 campaign 에서 다시 3회씩 PASS 해야 qualified 에 든다 |
| `test_ceiling_y` / `test_ceiling_x` | **0.09 / 0.06** (절댓값) | 사용자 승인 **unverified test ceiling**. 어떤 point 도 넘지 않는다. 안전범위·운용범위가 **아니다**. cap 도달 의무 없음 |
| `max_jump` | 0.03 | 연속 point 간 절대 이동 상한 |

## 3. 물리 구성·코스

- 고정 페이로드 실물(A0 세션과 동일 실물, ≈9 kg 추정·미계량), 바구니 비어 있음. 선언 `[x, y, 8.0]` — 산출 명칭의 "8kg" 은 **선언값**이다.
- 코스: A0/v3 와 같은 4 m 마커 코스, 출발선·마커 배치 동일. 마커는 `d_lateral_limit` 분류와 기록용.
- 물리구성 확인(사람): 페이로드 고정 상태, 배터리, E-stop, 외부 clearance, anti-fall 대책 → campaign_events 에 `config_confirmed`.

## 4. 점 후보 생성 규칙 (후보일 뿐, 실행 권위는 승인된 점 목록)

- 기본 증분 0.01 × 3 = **0.03 등간격**(사용자 "3배 간격 등간격"). 각 방향은 **neutral(0, anchor) 에서 출발**해 안쪽→바깥쪽 단조.
- **+y ray (x=0)**: 0 → +0.03 → **[필수 refinement +0.045]** → +0.06 → +0.09.
  +0.06 은 `historically_explored_domain` 의 **알려진 terminal 구역(y ≥ +0.0508: 8/8 d_lateral_limit)** 안이다. 따라서
  +0.03 PASS 뒤 곧바로 +0.06 을 띄우지 않고 +0.045 를 먼저 승인·실행한다. +0.06 승인문에는 이 사실을 화면과 원장에 표시한다.
- **−y ray (x=0)**: 0 → −0.03 → −0.06 → −0.09. (−0.0581 → −0.09 는 0.0319 라 max_jump 위반 — 중간 −0.06 을 거친다.)
- **±x ray (y=anchor, anchor 값은 A0 결과의 B 설정 또는 0 — TBD)**: 0 → ±0.03 → ±0.06. 2D 참고용(§1). y 와 조합해 box 로 간주하지 않는다.
- **refinement**: 어떤 STOP 뒤에도 직전 PASS 와 STOP 사이의 중간점(간격 0.015) 1회를 새 point 로 제안할 수 있다. 같은 승인 gate.
- 모서리/조합 점은 **이번 campaign 범위 밖**(Codex 5: 단조성·직사각형 가정 근거 없음).

## 5. point 실행 gate (런처 책임, 모니터는 사본)

1. 런처가 콘솔에 출력: 방향 · point 번호 · **정확한 (x, y, 8.0)** · 직전 PASS 점 · 이 point 가 known-terminal 구역인지 ·
   hard abort 문턱 · test ceiling. 사용자가 **숫자를 그대로 타이핑**해 승인(y/N 아닌 숫자 재입력) → `point_approved` 이벤트.
2. 승인 없이는 노드를 띄우지 않는다. **자동 다음 point 금지**.
3. point 당 trial **3회**. 3/3 PASS 만 PASS. 1회라도 STOP/abort → point = STOP, **그 방향 campaign terminal**.
4. STOP/abort 뒤에는 별도 검토(Codex/사용자) 없이 다른 방향이나 다음 point 로 계속하지 않는다. refinement 도 검토 후.
5. 점을 띄웠으나 trial 0회로 종료 → `not_run`(PASS 도 STOP 도 아님). qualified 는 직전 완료 3/3 PASS 점.

## 6. 안전 문턱·분류 (수치 TBD 는 사용자 승인 전 비어 있음)

| 항목 | 값 | 비고 |
|---|---|---|
| hard abort roll (보행) | **TBD** | 정지 선례 5°(07-28). 8°/30° 상속 금지. 노드 `max_roll_deg` 도 같은 값으로 **명시 pin** |
| hard abort pitch (보행) | **TBD** | roll 과 별도 검사 |
| IMU stale / no-sample | **TBD s** | 초과 시 fail-closed abort(측정 불가 = 진행 불가) |
| d_lateral 한계 | 현행 `max_d_lateral_m` 0.5 | 초과 = 행동 결과 안전 terminal → STOP |
| 사용자 육안 STOP | 즉시 | 이미 위험 명령이 적용된 뒤이므로 그 point 는 STOP. 범위가 아니다 |

trial 분류: `PASS`(success, warning 없음) · `STOP_visual` · `STOP_d_lateral` · `ABORT_roll` · `ABORT_pitch` · `ABORT_imu_stale` ·
`ABORT_fall` · `CENSOR_exogenous`(마커/기록 실패 — step 재시도, PASS 계수 안 함).

## 7. 데이터·원장

- **campaign manifest**(결과 디렉터리 밖): 이 문서 sha, test ceilings, max_jump, 물리구성, 승인된 점 목록과 순서, 문턱값, 도구 sha.
- **campaign_events.jsonl**(append-only, 정본): `config_confirmed` · `point_proposed` · `point_approved`(정확한 숫자, 승인 시각) ·
  `session_launched`(설치본 세션명) · `trial_result`(분류, roll/pitch 피크·p95, d_lat_max) · `point_class` · `direction_terminal` ·
  `campaign_end`. 모니터는 이 원장과 IMU 를 **읽기만** 한다.
- point 별 설치본 세션: `eval_mode:=true ss_eval_condition:=A ss_eval_offsets_a:=[x,y,8.0] ss_n_trials:=3` + 문턱 pin.
  세션명 `envxy_<dir>_<pointidx>_<YYYYMMDD>`(A0 접두 `expa0_` 와 분리).
- IMU recorder(pin 9 밖): `/mcu/state/imu` 전량 CSV + trial 시각 join → 피크·p95. 실측 발행률을 첫 세션에서 기록(11 Hz vs 50 Hz 불일치 해소).

## 8. 분석·산출

방향별 `qualified_8kg_single_session_*` = 안쪽 모든 점과 자신이 3/3 PASS 인 가장 바깥 점. STOP 점·refinement 결과·not_run 목록·
trial 별 피크 표를 함께 낸다. 성능 지표(d_lat bias 등)는 **보고하지 않는다**(성능 최적화와 분리).

## 9. 구현 범위 (새 파일만 — A0 pin 9 모듈 무변경)

`tools/make_envelope_points.py`(후보 생성·max_jump·ceiling 검증·known-terminal 표시) · `scripts/s2_envelope_point.sh`(승인 gate,
설치본 노드 파라미터, `--check` 무쓰기) · `tools/envelope_monitor.py`(IMU recorder + 상태 표시, roll·pitch 각각·stale fail-closed) ·
`tools/analyze_envelope.py` · `tools/tests/test_envelope_*.py`(후보 생성·jump 위반·ceiling 초과·not_run·STOP terminal·명칭 강제).

## 10. 미결 (동결 전 필수)

hard abort roll/pitch(보행) · IMU stale 초 · ±x ray 의 anchor y · refinement 간격 확정(0.015) · 세션명 규칙 최종 · 예상 시간(계획 가정:
point 당 3 trial ≈ 2.5 분 + 재기동 → +y 5점·−y 3점·±x 4점 ≈ 12점 ≈ 40~50 분, 실측 후 갱신).

## 11. 참외로의 이전 제한 (Codex 6 수용)

이 8 kg map 은 참외 안전범위가 **아니며** 임의 "하중 margin" 으로 변환하지 않는다. 참외 D10 은 T6 전에 **D10 실제 개체로 별도
staged safety commissioning** 을 한다: D10 에서 사전 고정한 inner y 만 사용, 하중 증가에 따라 범위를 **유지/축소만**, warning/abort 시
축소 또는 중단(확대 금지), Marker 성능 최적화와 분리. D10 최대보다 큰 T6 하중은 사전 certify 불가 → D10 동결 범위로 fail-closed 평가.

## 변경 이력
| 날짜 | 내용 |
|---|---|
| 2026-09-03 | v0 초안 — Codex 13:56/14:08 정정 반영, 수치 TBD |
