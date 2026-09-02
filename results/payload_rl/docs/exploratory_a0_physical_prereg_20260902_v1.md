# 무보정 대비 개선 물리시험(A0 4팔) 사전등록 — **v1 — SUPERSEDED by v2 (초안 표기 잔존, hash 07e2fb17… 무효)**

- 작성: 2026-09-02 · 초안 v0→v0.3 은 Codex 검토(`20260902_183433` REVISE → `194835` substantive PASS)
  를 거쳤다. 상태: **FROZEN** — 이 파일의 sha256 이 계약 hash 다(코드 상수·manifest·이벤트 header 가 pin).
  코드 미구현: 구현은 v3 보존 게이트 뒤 별도 검토 단계다.
- 선행 결과: 탐색 C v3 세션 `expc_sitea_20260902_v1`(30/30, 주 대조 +7.20 cm, p=0.0037).
  이 시험은 그 결과와 **섞지 않는 별도 프로토콜**이다.
- 사용자 결정: `.agents/decisions/*_user_chose_a0_4arm_8block_single_primary.md`
  ("4팔 8블록 + 단일 판정 A0 vs A3" → 사용자 후속 발화로 10블록 → 검정력 정정 후 **15블록**으로 확정). Codex 방향 승인·정의 정정: `20260902_181659`.

## 1. 이 시험이 답하는 것과 답하지 못하는 것

**질문(확증, 단일)** — 고정 B 설정(A3, y*)이 **무보정(A0)** 보다 trial 수준 횡방향 편향의
절댓값을 줄이는가. **estimand** 는 블록 내 쌍차의 기대값
\(D = E[\,|bias_{A0}| - |bias_{A3}|\,]\) (cm), 양수면 개선. 이것은 부호 있는 평균의
절댓값 차 \(|E\,bias_{A0}| - |E\,bias_{A3}|\) 와 **다르다** — 편향이 0 근처여도 trial 절댓값의
기대값은 0 이 아니다(오늘 v3 의 A3: 부호 평균 −0.37 cm, trial 절댓값 평균 3.51 cm).

**계획 시나리오(참고, 검정력 산정용)** — 응답면 부호 평균(A0 −10.11, A1 +8.64, A2 +9.65,
A3 0 cm)과 오늘 잔차 sd 5.57 cm 를 정규로 두면 folded 기대값은 E|A0| 10.27, E|A1| 8.93,
E|A2| 9.84, E|A3| 4.45 cm 이고 **예상 D ≈ +5.8 cm**(A0−A3). 블록 내 상관은 미지이므로
독립쌍 가정의 시나리오일 뿐이다.

**탐색(판정 없음)** — \(E[|b_{A0}|-|b_{A1}|]\) ≈ +1.3 cm, \(E[|b_{A0}|-|b_{A2}|]\) ≈ +0.4 cm
(같은 시나리오). 점추정·CI 만 보고하고 `significant`/`decision` 필드를 만들지 않는다.

**답하지 못하는 것** — A1 vs A2(상태의존성), y* 의 세션 간 표류 자체, 무보정 절대치의
재현성(응답면 −10.1 cm 는 다른 날짜 P 자료의 모형 예측이며 이 세션의 A0 실측이 그 검증이다).

## 2. 팔 정의 — 네 팔이 같은 경로를 지난다

| 팔 | 뜻 | delta (dx, dy, dmass) | 절대 설정 |
|---|---|---|---|
| **A0** | 무보정 | **(0, 0, 0)** — decide 시 zero delta 를 **같은 apply 경로**로 보낸다 | (0, 0, 8.0) |
| A1 | 정책 유래·상태의존 (seed11, clip) | trial 마다 | 상태 의존 |
| A2 | 정책 유래·상수화 | (+0.022964, −0.054261, −0.400786) | (0.022964, −0.054261, 7.599214) |
| A3 | B 기준 설정 (y*) | (0, −0.028326, 0) | (0, −0.028326, 8.0) |

네 팔 모두 baseline (0,0,8.0) 에서 standstill 관측 → `ss_pre_standstill_settle` → decide →
apply → `ss_post_action_settle` → 전진. **A0 만 처치 시점·settle 경로를 다르게 하지 않는다**
(zero delta 도 `_apply_action` 을 지나 set_param 을 1회 전송하고, expected==commanded==0 의
3-way 결속 검사를 똑같이 받는다). checkpoint·clip 경계·계측 source 는 v3 §9 와 동일 pin.

## 3. 설계 — 15 블록 × 4팔 = 60 trial, 한 세션

- 완전 무작위 블록: 블록마다 4팔 순열, 생성 규칙은 v3 도구와 동일
  (`numpy.random.default_rng(seed).permutation(ARMS)` × 15).
- **후보 seed 20260903** → 후보 시퀀스(동결 시 hash 고정):
  `A3,A1,A0,A2,A2,A0,A3,A1,A0,A2,A3,A1,A0,A2,A1,A3,A3,A0,A2,A1,A1,A3,A0,A2,A1,A3,A2,A0,A0,A1,A2,A3,A1,A2,A0,A3,A2,A1,A3,A0,A2,A3,A1,A0,A1,A0,A3,A2,A2,A0,A3,A1,A0,A2,A1,A3,A1,A3,A0,A2`
  블록별: A3 A1 A0 A2 | A2 A0 A3 A1 | A0 A2 A3 A1 | A0 A2 A1 A3 | A3 A0 A2 A1 | A1 A3 A0 A2 | A1 A3 A2 A0 | A0 A1 A2 A3 | A1 A2 A0 A3 | A2 A1 A3 A0 | A2 A3 A1 A0 | A1 A0 A3 A2 | A2 A0 A3 A1 | A0 A2 A1 A3 | A1 A3 A0 A2
  sequence sha256(후보): `029c51adfb3c4ce80762c167b2eaca65a26eaf3bbbace2f5ab1e4ce8a1bb7878`
- 소요: 오늘 v3 실측 trial 간격 중앙값 35.6 s(복귀 포함) → 60 trial ≈ **36~45 분**.
- 블록 수 근거(folded-normal 계획 시나리오, 독립쌍, 양측 α .05, 쌍차 SD ≈ 6.26 cm, paired-t):
  예상 D ≈ 5.8 cm 에서 8블록 power ≈ 0.62, 10 ≈ 0.74, 12 ≈ 0.83, 14 ≈ 0.90, **15블록 ≈ 0.917**.
  사용자가 15블록을 선택했다("15블록할게"). 이 수치는 시나리오 검정력이며 보장값이 아니다. 블록 내 상관이 양이면 실제
  검정력은 이보다 높을 수 있고, 음이면 낮다 — 미지. 탐색 대조의 시나리오 검정력은 15블록에서 A0−A1 ≈ 0.10, A0−A2 ≈ 0.055 (판정 대상 아님).
- 검열·재시도·블록 중단·종결 규칙은 v3 §7 그대로(cell 당 검열 2회 → 블록 중단, fall/활성 abort
  = incomplete 종결, 재개는 이벤트 재생 정본).

## 4. 종점과 분석 계획 (사전 고정)

- trial 결과: 정상 4 m 전진 구간의 `d_lat_bias`(부호 있는 평균, m). 분석 변수 \(y = |d\_lat\_bias|\) (cm).
  `fwd_truncated`·`fwd_metrics_source` 는 v3 와 같은 규칙.
- **주 분석(확증)** — 블록별 쌍차 \(D_b = |b_{A0,b}| - |b_{A3,b}|\) 의 **paired-block t**:
  \(\bar D\), SE = sd(\(D_b\))/√n, df = n−1, 양측 α .05, `decision ∈ {reject_null, fail_to_reject}`,
  95% CI. A0 또는 A3 가 빠진 블록(중단)은 쌍에서 제외(완전 쌍 < 6 이면 보고하지 않는다).
  A1/A2 의 잔차를 SE 에 섞지 않는다.
- **민감도(항상 함께)**: ① 4팔 모형 `|bias| ~ arm + block` 의 A0−A3 추정(이차 모형) ② 블록 내
  A0/A3 라벨 교환(sign-flip) **정확 순열검정**(2^n 부호 조합) ③ truncated 제외 ④ 완전 쌍만.
  ⑤ 부호 있는 bias 로 같은 paired-t — **방향 확인용**이며 개선으로 해석하지 않는다.
- **탐색 대조**: \(E[|b_{A0}|-|b_{A1}|]\), \(E[|b_{A0}|-|b_{A2}|]\) — 블록 쌍차 평균과 95% CI 만.
  판정 필드 없음. 확증 대조가 하나이므로 다중비교 보정은 공식 문턱이 아니다(정보용으로도 쓰지 않는다).
- 검정력은 §3 의 계획 시나리오 값을 그대로 인용하고 folded outcome·미지 상관의 한계를 명시한다.
- 응답면 예상값은 **참고**로만 병기한다(다른 날짜 P 자료의 모형 예측).

## 5. 실행 규칙 (v3 §7 계승 + A0)

marker-only(LiDAR 미요구·미기동·미수정), 단일 이벤트 권위(`expc_events.jsonl`), stats
identity 3열, checkpoint sha pin·시작 게이트, fresh results_dir, `--check` 무기록·무ROS,
검열 사유 exact allowlist, 블록 중단·종결 규칙 — 모두 동일. 추가: A0 의 zero delta 는 검열
사유가 아니며(`apply_ok=True`, commanded (0,0,0)), 채택 outcome 3종을 그대로 쓴다.

## 6. 구현 계약 (동결 전 필수)

1. **프로토콜 분리 — 별도 불변 계약 모듈**(`exploratory_a0.py`, `protocol_id="expc_a0_v1"`).
   런처 pin(`ss_expc_protocol`)·이벤트 header·manifest·재생기·analyzer 가 **하나의 정확한
   protocol_id 를 선택**하고 모호성(두 시퀀스 중 아무것이나)은 거부한다. `is_frozen_schedule` 은
   프로토콜별로 하나의 시퀀스만 참으로 본다.
2. **v3 보존 게이트(구현 전 필수·독립 검증)**: 공유 런타임 모듈(`stationary_fsm.py`,
   `sac_calibrator.py`, `exploratory_c.py`)을 고치면 오늘 v3 manifest 의 `code` hash 재검
   (`verify_manifest(rehash=True)`)이 실패한다. 구현 전에 오늘 세션이 실행된 **정확한 소스·도구
   상태를 Git commit(또는 hash 로 묶인 불변 소스 번들)으로 고정**하고, `expc_manifest.py verify`
   가 그 보존본을 가리켜 v3 재검증을 통과함을 테스트로 남긴다. 현재 v3 구현은 HEAD `35dd141`
   에 없다(미커밋).
3. `_condition_action("A0") = (0,0,0)`, `_condition_uses_policy("A0") = False`,
   `_schedule_block_size = 4` (프로토콜별).
4. 시퀀스 생성 도구·hash 동결, 런처 PARAMS(v3 pin + protocol pin), manifest 에 팔·시퀀스·protocol_id,
   analyzer: paired-block t primary·4팔 모형 민감도·sign-flip 순열·탐색 2·`decision` 은 primary 만.
5. **운용 수정 2건을 구현 게이트에 포함**(과학 설계 불변): eval 성공 attempt 폐쇄(거짓 경보 제거),
   마지막 cell 후 `session_end` 자동 기록(추가 [f] 불필요). 각각 failing-before 회귀.
6. 회귀: A0 zero delta 의 apply 경로·3-way 결속 / 4팔 순열·hash / protocol 모호성 거부 / v3 회귀
   전부 유지 + v3 보존본 재검증.

## 7. 동결값 요약 (후보 — 동결 시 확정)

| 항목 | 값 |
|---|---|
| 팔 | A0 (0,0,0) · A1 clip(actor) · A2/A3 v3 §9 동일 |
| 블록·팔·trial | 15 × 4 = 60 |
| seed / 시퀀스 sha256(후보) | 20260903 / `029c51adfb3c4ce80762c167b2eaca65a26eaf3bbbace2f5ab1e4ce8a1bb7878` |
| checkpoint / sha | v3 §9 동일 (`3766bb7c…d823`) |
| clip 경계 | dx ±0.04, dy ±0.06, dmass ±2.0 |
| 주 대조 | paired-block t on \(D_b=|b_{A0}|-|b_{A3}|\), α .05 양측, 계획 시나리오 예상 +5.8 cm (power 15블록 ≈0.917) |
| 탐색 | \(E[|b_{A0}|-|b_{A1}|]\), \(E[|b_{A0}|-|b_{A2}|]\) (시나리오 +1.3 / +0.4), 판정 없음 |

## 8. 미결 · 승인 대기

- 동결 완료(v1) → **v3 보존 게이트** → 구현 → Codex 검증 →
  sync/build(사용자 승인) → 물리 실행(사용자 승인).
