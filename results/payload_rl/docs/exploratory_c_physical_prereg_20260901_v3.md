# 사전등록 v3 — 탐색적 C 물리시험 (seed11 단일, 3팔 무작위 블록)

**작성 2026-09-01 · 실행 전 동결 문서 · 상태: 문서/설계 최종 PASS (동결)**

> Codex `20260901_121300` 이 **최종 독립 검증 PASS** 로 판정했다. 이 PASS 는 **문서·설계**에
> 대한 것이며 구현 readiness 나 물리 실행 승인이 아니다. 남은 게이트: 사용자 승인 →
> §8 구현 → 구현 교차검증 → 설치 적용 승인 → 물리 실행 승인.
>
> **이 문서는 여기서 동결된다.** 계약을 바꾸려면 버전을 올린 새 문서를 만든다.

문서 계보: v1(F1~F6 폐기) → v2(D1~D4 폐기) → **v3**. 앞의 둘은 인용하지 말 것.
날짜 스탬프를 유지한다(살아있는 기준 문서가 아니라 실행 전 동결 스냅샷이다).

**수치의 출처는 하나다** — 모든 응답면 계수·`y*`·잔차 sd 는 pinned sidecar
`results/payload_rl/analysis/sitea_4.0m_r120_20260828_v4_p_bias_recovery/p_bias_recovered.json`
(`sensitivity.recovered_all_frames`) 의 exact 값을 쓴다. v2 는 별도 재적합값을 섞어 소수
네자리에서 어긋났다.

---

## 0. v2 에서 고친 것

| # | v2 의 결함 | v3 의 처리 |
|---|---|---|
| D1 | §3.1 의 "`dx=0` 이 명백한 최적, 이득 0" | **철회.** 응답면은 `signed bias`, 보상은 `d_lat_rms` 다. 같은 점추정으로 계산해도 결론이 반대다. §3.1 을 **미확정 가설**로 낮췄다 |
| D2 | 절대 target 을 `_condition_offsets` 에 넣어 팔마다 처치 시점이 달라짐 | 세 팔 모두 baseline `(0,0,8)` 에서 standstill → **같은 decide/apply 경로**로 delta 적용. 절대 target 은 post-action 검증용으로만(§2, §8) |
| D3 | 기존 mismatch guard 가 A1 clip 을 검열 → v1 결함 재발 | **검사를 둘로 분리** — `raw↔expected_applied` 는 허용된 policy clip(기록), `expected_applied↔commanded` 만 계약 위반(fail-closed)(§4, §8) |
| D4 | fixed arm 에서 3-way 결속이 성립하지 않음 | D2 수정으로 해소. 원장은 raw requested / expected-applied / commanded / 절대 target 을 구분하고 buffer·step action 은 **실제 applied delta** 와 일치(§8) |
| minor | 계수 출처가 둘 | pinned sidecar 값으로 통일(위 머리말, §9) |
| minor | 블록 중단의 의미가 모호 | 남은 cell 을 건너뛰고 **다음 블록으로 진행**, 불완전 블록 분석 규칙 명시(§6, §7) |

## 1. 이 시험이 답하는 것과 답하지 못하는 것

사용자 발화(2026-08-28):

> C를 1D 2차 회귀로 하지 말고 정책 결과를 받아드려서 물리 실험해볼게. 실제 해보고 정책이
> 주는 값이 일정한지와 그게 진짜 문제인지 정량적인 분석이 필요해.

| 질문 | 방법 | 이 시험의 역할 |
|---|---|---|
| Q1 정책 출력이 일정한가 | **로봇 불필요** — checkpoint 결정적 출력으로 확정 | §3 에서 축별로 답했다 |
| Q2 정책 유래 설정이 B 기준 설정보다 나쁜가 | 물리 대조 `(A1,A2)` 대 `A3` | **주 대조.** 예상차 +9.15 cm, 10 block 검정력 **≈0.994** |
| Q3 상태의존성을 상수화하는 것이 손해인가 | 물리 대조 `A1` 대 `A2` | **검출력 없음.** 예상차 −1.01 cm → 80% 에 **약 380 block**(exact **382**) 필요 |

**Q3 을 이 시험으로 주장하지 않는다.** 점추정과 신뢰구간만 보고하고 유의성 판정을 하지 않는다.

A1 을 남기는 이유 셋: ① 정책을 실제로 돌려 보는 것이 사용자 요구다 ② **실제 물리 세션의 상태
분포**에서 정책이 무엇을 내는지는 계산으로 대체할 수 없다(§3 은 P 블록 상태로 계산한 값이다)
③ 예상 밖 거동이면 조기에 드러난다.

이 시험은 **사전등록 C 승격 결과가 아니다.** selector 에서 세 seed 모두 S local-support
부적격이었고(11/24 · 0/24 · 1/24, winner `None`) 원본 H 는 계속 봉인이다. K 를 P 상태로 정하는
것은 **탐색적 시험으로 한정**해 허용되며 confirmatory 승격 근거가 되지 않는다.

## 2. 팔 정의 — 세 팔이 같은 경로를 지난다

**공통 절차 (팔에 무관)**

1. `_begin_next_trial()`: 절대 offset 을 **baseline `(0, 0, 8 kg)`** 으로 reset
   (`ss_reset_offset_each_trial: true`)
2. `ss_pre_standstill_settle_sec` 대기 → **baseline 상태에서 standstill 관측 생성**
3. `_do_decide()`: 팔별 delta 를 **같은 apply 경로**로 적용
4. `ss_post_action_settle_sec` 대기 → 전진

**팔은 3단계의 delta 만 다르다.**

| 팔 | 3단계에서 적용하는 delta `(dx, dy, dmass)` | 검증용 절대 target |
|---|---|---|
| **A1** | `clip(actor(state))` — 실행 중 결정 | `(0,0,8) + applied delta` |
| **A2** | 고정 `(+0.022964, −0.054261, −0.400786)` | `(+0.022964, −0.054261, 7.599214)` |
| **A3** | 고정 `(0, −0.028326, 0)` | `(0.000000, −0.028326, 8.000000)` |

**v2 설계를 왜 버렸는가 (D2)** — 현재 FSM 은 `_condition_offsets(cond)` 의 절대 target 을
**standstill 이전**에 적용한다(`stationary_fsm.py:578`, `1096`, `1159`; settle 은 `1128`).
v2 대로 A2/A3 를 절대 target 으로 구현하면 그 둘만 **처치된 상태에서 standstill 을 관측**하고
decide 에서 zero action 을 적용하게 된다. A1 은 baseline 에서 관측하고 delta 를 적용한다.
관측 상태·처치 시점·settle 경로·원장/buffer action 의미가 팔마다 달라져 **공정한 3팔 비교가
아니다.** R120 수집도 baseline standstill 뒤 delta 를 적용했다. 따라서 `_condition_offsets` 에
target 을 넣는 대신 **`_condition_action(cond) → delta`** 를 새로 두고, 절대 target 은
post-action 예상값 검증에만 쓴다(§8-2).

> **`dmass` 는 실제 하중이 아니다.** `sac_calibrator.py:1312` 이
> `_set_param_async("PAYLOAD_MASS", mass)` 로 보내는 **선언 파라미터**이고 관측 벡터에도
> 들어간다(`:1184`). 실제 저울값은 별도 토픽 `/payload_rl/true_mass_kg` 로 stats 에만 기록되며
> 관측·제어에 쓰이지 않는다. **물리 적재물은 세 팔 모두 동일하게 고정한다.**

## 3. Q1 의 답 — 축마다 다르다 (로봇 없이 확정)

seed11 checkpoint 에 **P 블록(0–71) 상태 72개**를 먹인 결정적 출력:

| 축 | median | sd | range | box(±) | 판정 |
|---|---|---|---|---|---|
| `dx` | +0.022964 | **0.022333** | **0.075326** | 0.04 | **상수가 아니다.** sd 가 box 반폭의 56% |
| `dy` | −0.054261 | **0.007873** | 0.023945 | 0.06 | 좁다. 음의 끝 근처에 모여 있다 |
| `dmass` | −0.400786 | **0.360380** | **1.922083** | 2.0 | **상수가 아니다.** sd 가 box 반폭의 18% |

**"정책 출력이 거의 상수" 는 `dy` 에 대해서만 참이다.** `dy` 변동 폭(±7.9 mm)이 `y*` 로부터의
이탈(2.6 cm)의 1/3 이라는 것이 Q2 를 검출 가능하게 만든다. `dx`·`dmass` 는 상태에 따라 크게
움직이므로 **A1 대 A2 는 3축의 상태의존성을 한꺼번에 상수화하는 대조**다.

`K = median(clip(pi(P))) = (+0.022964, −0.054261, −0.400786)` 로 동결한다
(clip 전후 median 이 동일하다 — §4).

**상태 집합을 P 로 정한 이유** — selector 진단은 S 24개 상태 기준이었다(`dy` sd 7.271 mm,
median −0.054419). 그 값을 설계 상수로 쓰면 이미 기록된 S-유래 노출(E1)을 **선택 규칙으로
승격**시킨다. P 는 응답까지 공개된 블록이라 그 문제가 없다. median 차이는 **0.16 mm** 다.

### 3.1 `dx` 분산은 진단 대상이다 — 효용/낭비 판정은 **미확정** (v2 §3.1 철회)

v2 는 "`dx=0` 이 명백한 최적인데 정책이 이득 없이 보상을 버린다" 고 썼다. **철회한다.**
세 가지가 틀렸다.

1. **응답과 보상 입력이 다르다.** 재적합한 `cx` 는 **signed `d_lat_bias`** 의 계수다. 보상이
   쓰는 것은 **`d_lat_rms`** 다(`mdp.compute_reward` 의 `d_lateral` 인자, `session_contract`
   `REWARD_INPUT = "d_lat_rms"`). 평균 부호편차에 `x` 효과가 유의하지 않다는 사실이
   RMS·진동·최댓값에 대한 효과 0 을 뜻하지 않는다.
2. **`t=−1.19` 는 `cx=0` 을 확정하지 않는다.** 95% CI ≈ `[−0.809, +0.198] m/m` 로 넓다.
   "유의하지 않음" 을 "이득 0" 으로 바꾸는 것은 추론 오류다.
3. **같은 점추정을 그대로 대입하면 결론이 반대다.** A2 의 `y`·`mass` 를 고정하고 정본 sidecar
   계수로 계산하면(보상에 `|bias|` 를 대입한 부정확한 계산이지만):

   | `x` | 예상 signed bias | 예상 즉시보상 |
   |---:|---:|---:|
   | 0 | +0.103534 m | −0.377593 |
   | +0.022964 | +0.096529 m | **−0.369454** |
   | +0.040 | +0.091332 m | **−0.364304** |

   `+0.023` 은 `|dx|` 페널티를 내고도 보상이 **+0.008139** 좋아진다. `cx<0` 이라 `+dx` 가
   양의 bias 를 줄이고, 그 이득이 `β|dx|` 비용보다 크기 때문이다.

**확정된 것은 이것뿐이다** — 보상은 `|dx|` 비용을 직접 부과하지만(`α=14.0`, `β=0.5`,
`mdp.py:141-145`), **현재 자료로 `dx` 의 RMS 이득을 식별하지 못한다.** seed11 의 `dx` 분산
(sd 22.3 mm)은 진단 대상이며 효용/낭비 판정은 **미확정**이다.

사용자의 "`dx` 는 좌우 보상에 의미 없다" 도 물리적으로 검증된 제약이 아니라 **가설**이다.
페이로드 COM 의 전후 위치가 보행 자세를 통해 lateral RMS 에 간접 영향을 줄 수 있다.

이 절은 시험의 전제도 결과도 아니다. **미해결 항목**으로만 남긴다(§11-4).

## 4. 정책 출력 한계와 clip

학습 스케일은 config box 가 아니라 **P 실현 범위 ± span×5%** 로 정해진다
(`train.py:_action_bounds_from_data(margin=0.05)`). 세 축 모두 ckpt 의 `bias±scale` 과 일치한다:

| 축 | P 실현 범위 | +5% 마진 = 정책 출력 한계 | 이 시험의 clip 경계 |
|---|---|---|---|
| `dx` | [−0.039668, +0.039731] | [−0.043638, **+0.043701**] | **±0.04** |
| `dy` | [−0.054943, +0.059427] | [−0.060662, **+0.065146**] | **±0.06** |
| `dmass` | [−1.926629, +1.849408] | [−2.115431, **+2.038210**] | **±2.0** |

무작위 추출이 box 를 거의 채운 상태에서 5% 마진을 더하므로 tanh 포화 한계가 box 를 넘는다.
**정책의 이상 거동이 아니라 두 기준(학습 스케일 vs config box)이 다른 것**이다.

**clip 경계는 런처가 pin 하는 값이다.** R120 런처는 `ss_delta_x_range:=0.04`,
`ss_delta_y_range:=0.06`, `ss_delta_mass_range:=2.0` 을 pin 했다(config 기본
`ss_delta_xy_range: 0.08` 이 아니다). 이 시험도 **같은 값을 pin** 한다 — 자료를 만든 과정과
행동 계약을 동일하게 두기 위해서다.

**예상 clip 발생** (P 72 상태 기준; 실제 세션 상태에서는 달라질 수 있다):
`dx` **11/72 (15%)**, 최대 초과 **1.397 mm**; `dy` 0/72; `dmass` 0/72(이론적으로는 ±2.0 에서
잘릴 수 있다). `K` 는 clip 전후가 동일하다.

**clip 은 검열 사유가 아니다 (D3).** 현재 `_do_decide()` 는 `_apply_action(raw)` 로 clip 한 뒤
`check_commanded_action(raw, post_clip_commanded)` 를 호출하고, 차이가 있으면
`apply_action_failed` 로 검열한다(`stationary_fsm.py:1317-1326`, 메시지가 명시적으로
"R120 에서 clip 은 계약 위반"). 이 시험은 계약이 다르므로 **검사를 둘로 분리**한다:

1. apply **전에** `expected_applied = clip(raw)` 를 계산한다.
2. `raw ↔ expected_applied` 차이 → **허용된 policy clip**. 축 mask·폭을 기록하고 검열하지 않는다.
3. `expected_applied ↔ post-clip commanded` 차이 → **적용 계약 위반**, fail-closed 검열.

> **`commanded` 는 물리 readback 이 아니다.** `_last_commanded` 는 노드 자신의 `_offset_*`
> 파라미터 상태에서 계산한 **post-clip 명령 델타**이고, 소스 주석이 명시한다 —
> "⚠ 물리 실행의 독립 관측(readback)이 아니다"(`stationary_fsm.py:1311`).
> `/set_param` 응답은 성공 여부만 확인한다. 진짜 controller readback 을 계약에 넣으려면
> 조회 경로·허용오차·실패 의미론·테스트를 따로 명시해야 하고, 이 시험은 그것을 하지 않는다.

A2/A3 는 고정 delta 가 box 안이므로 `expected_applied == fixed delta` 여야 한다.

## 5. 설계 — 10 블록 × 3팔 = 30 trial, 한 세션

**왜 블록인가** — `y*` 는 세션 안에서 표류한다: 83분에 1.8 cm (t=3.06). 표본을 늘려도 고쳐지지
않으며 **블록 비교로만 우회된다**. 팔별로 몰아서 실행하면 표류가 팔 효과로 위장된다.

**소요 실측** — v4 는 가동 85분에 122 trial(42초/trial). 30 trial ≈ **21분** + 준비.
블록 하나가 ~2분이라 블록 안 표류는 무시할 수 있다.

**무작위화 (동결)** — `numpy.random.default_rng(20260901)` 으로 블록마다 `["A1","A2","A3"]` 를
치환한다. 실행 중 사람이 순서를 정하지 않는다.

| 블록 | 순서 | 블록 | 순서 |
|---|---|---|---|
| 1 | A3 A2 A1 | 6 | A3 A2 A1 |
| 2 | A1 A2 A3 | 7 | A3 A2 A1 |
| 3 | A3 A2 A1 | 8 | A1 A2 A3 |
| 4 | A2 A3 A1 | 9 | A3 A1 A2 |
| 5 | A3 A2 A1 | 10 | A2 A1 A3 |

평탄 시퀀스(trial 1..30):
`A3 A2 A1 A1 A2 A3 A3 A2 A1 A2 A3 A1 A3 A2 A1 A3 A2 A1 A3 A2 A1 A1 A2 A3 A3 A1 A2 A2 A1 A3`
sha256 = `cb7f8b1019ef7733e8ca6b7a9177dc7aa5de849e812bf5b912b68555cc0d05ff` (팔별 정확히 10회)

**학습 없음** — `updates_per_step := 0`. checkpoint 는 읽기 전용이며 세션 전후 sha256 이 같아야
한다(§8-4).

## 6. 종점과 분석 계획 (사전 고정)

**주 종점** — `signed d_lat_bias`(B 의 estimand 와 같은 지표). 2026-09-01 설치본부터 live abort
에서도 남는다(`fwd_metrics_source`·`fwd_truncated` 동반).

**부 종점** — `d_lat_rms`(동결된 보상 입력), `d_lat_max_abs`, `drift_cm_per_m`, `d_lat_end`,
`span_m`, `n_used`, A1 의 raw·expected_applied·post-clip commanded 행동과 clip mask·폭.

**모형** — `bias ~ arm + block` (블록 고정효과). `block` 이 세션 내 표류를 흡수한다.

**사전 지정 대조 두 개** (per-trial 잔차 sd **4.994 cm**, 정본 sidecar):

| 대조 | 가중 | 예상차 | 80% 검정력 소요 | 10 block 검정력 | 판정 |
|---|---|---|---|---|---|
| **주** `(A1,A2)` 대 `A3` | `(0.5, 0.5, −1)` | **+9.145631 cm** | **5 block** | **≈0.994** | 양측 α .05 |
| **부** `A1` 대 `A2` | `(1, −1, 0)` | **−1.014487 cm** | **382 block** (exact) | 없음 | 점추정·CI 만 |

검정력은 **noncentral-t exact** 로 계산한다(normal 근사가 아니다). 이 설계는 complete-block
고정효과 모형이므로 잔차 자유도가 `2n−2`(관측 `3n` − 절편 1 − 팔 2 − 블록 `n−1`)이고, 대조
분산 계수는 주 `1.5/n`, 부 `2/n` 이다. `sigma = 4.9935735 cm`:

| 완전 블록 수 | 주 대조 검정력 |
|---:|---:|
| 4 | 0.7041 |
| **5** | **0.8327** |
| 6 | 0.9089 |
| **10 (설계)** | **0.9939** |

부 대조는 `n=380` 에서 0.798658, `381` 에서 0.799692, **`382` 에서 0.800723** 이므로
**exact 최소는 382 block/arm** 이다(양측 tail 합산; lower tail 은 1e-6 수준). Codex 가 처음
얻은 381 은 effect 를 `1.015 cm` 로 반올림한 결과였고, 정본 `delta=1.0144866675431796 cm` 로
다시 계산해 **382 로 정정·합의**했다(`20260901_121300`). 본문 다른 곳의 "약 380 block" 은
설계 해석상 그대로 두되 정확한 값은 **382** 다.

응답면 예측 signed bias(정본 계수, clip 적용): **A1 +8.638 / A2 +9.653 / A3 −0.000 cm**
(A1 은 P 72 상태 예측의 평균).

**주 대조의 정확한 표현** — A1·A2 와 A3 는 `dy` 뿐 아니라 `dx`·`PAYLOAD_MASS` 도 다르다.
따라서 이 대조는 **"정책 유래 3D 설정 대 B 3D 기준 설정" 의 총효과**다. "`dy` 가 최적점에서
벗어났는지를 단독으로 검증한다" 고 쓰면 안 된다. 응답면으로 계산한 `dx`·mass 기여 차이는
0.57 cm 이지만 그 계수들(`cx` t=−1.19, `cm` t=−0.60)이 유의하지 않으므로 **확립된 사실이 아니라
추정치**다.

**`y*` 의 정확한 표현** — `b_minimizer` 는 `|q(y)|` 를 열거로 최소화하며 v4 적합에서
`kind=root` 였다. `y*` 는 2차식의 꼭짓점이 아니라 **관측 범위 안의 zero-bias root**다.

**불완전 블록** — 블록 중단(§7)이 생기면 그 블록은 팔이 빠진 채 남는다. 처리는:
① 주 분석은 **불완전 블록 포함**(`arm + block` 이 불균형을 처리한다) ② 민감도로 **완전 블록만**
쓴 판을 함께 낸다 ③ **완전 블록이 6개 미만이면 주 대조를 보고하지 않고** 사용자 판정에
올린다. 근거: exact 계산에서 80% 에 필요한 것이 **5 block** 이므로 6 은 한 블록 여유이고,
그 지점의 검정력이 **0.909** 다.

**식별 가능성 guard (fail-closed)** — `arm + block` 이 불균형을 처리할 수 있다는 것이 임의의
결측 패턴에서 두 대조가 항상 식별된다는 뜻은 아니다. 분석 도구는 적합 **전에** ① design
matrix full rank ② 세 팔 각각 관측 ≥1 ③ 두 사전 대조의 estimability 와 유한 SE 를 확인하고,
하나라도 실패하면 그 대조를 보고하지 않고 사용자 판정에 올린다. 완전 블록 6개 문턱은 이와
**별도로** 유지한다.

**민감도** — `fwd_truncated=1` 행 포함/제외 두 판을 함께 낸다. 절단행 제외는 안전 실패를
관측에서 지우는 낙관 방향이므로 **주 분석은 포함**이다.

**다중비교** — 대조는 위 둘뿐이고 사전에 고정됐다. 사후 대조는 탐색적 관찰로만 보고한다.

**결론 문구의 한계** — 주 대조가 유의하면 "이 세션·이 장소에서 seed11 정책 유래 설정이 B 기준
설정보다 횡편차를 더 만든다" 까지다. "정책 학습이 실패했다" 나 "C 조건이 열등하다" 는 주장은
하지 않는다 — 팔 하나, 세션 하나, 장소 하나다.

## 7. 실행 규칙 (fail-closed)

**행동 계약** — 런처가 `ss_delta_x_range:=0.04`, `ss_delta_y_range:=0.06`,
`ss_delta_mass_range:=2.0` 을 pin 한다. apply 전 `expected_applied` 를 계산하고 §4 의 두 검사를
적용한다. 절대 target 이 `offset_x/y ∈ ±0.50 m`, `payload_mass ∈ (0,15) kg` 안인지도 확인한다
(세 팔 모두 여유가 크다). **행동을 이유로 trial 을 검열하지 않는다** — clip 이 그 역할을 한다.

**안전 정지** — 기존 런타임 계약 그대로: `max_d_lateral_m = 0.5`,
`ss_dlat_limit_consec_frames = 3`. d_lateral 한계 조기종료는 **폐기가 아니라 조건 실패로
집계**한다.

**예상 안전 여유** — A1·A2 예상 bias 는 **+8.6 ~ +9.7 cm** 로 한계 50 cm 에서 멀다. 관측된
cliff 7건은 전부 `+dy` 쪽(bias −25~−31 cm, max_abs 57~60 cm)이었고 이 팔들은 `−dy` 이므로
실패가 실제로 일어난 방향의 **반대쪽**이다.

**검열 사유** — 기존 FSM 의미론(`low_frames_forward`, `marker_lost_skip`, `apply_action_failed`,
`user_discard`, `sensor_stall`). **재시도·중단 규칙**: 같은 cell 을 **한 번만** 재시도한다.
두 번 연속 검열되면 **그 블록의 남은 cell 을 실행하지 않고 다음 블록으로 진행**한다
(세션을 멈추지 않는다). 중단된 블록은 원장에 `block_aborted` 로 남기고 §6 의 불완전 블록
규칙으로 분석한다. 현재 코드는 검열 시 같은 cell 을 성공할 때까지 재시행하므로 **이 규칙은
구현이 필요하다**(§8-3).

**중단·재개** — `check_r120_resume.py` 는 120-cell 전용이라 그대로 쓸 수 없다. 동일 규율
(최초 preflight 의 `runtime_module_sha256`·config hash·schedule hash 전부 일치)을 30-cell
전용 guard 로 구현한다(§8-3).

## 8. 최소 구현 계약 (동결 전 필수)

1. **전용 런처** — exact checkpoint 경로+sha256, 30-cell schedule+sha256, fresh 결과 경로 pin,
   `ss_delta_*_range` pin, `updates_per_step:=0`. `--check` 와 실제 실행이 같은 파서·같은 인자
   배열을 쓴다.
2. **조건 라벨 A1/A2/A3 와 `_condition_action`** — 세 팔 모두 baseline `(0,0,8)` 에서
   standstill 을 관측하고, `_condition_action(cond)` 가 3단계 delta 를 준다.
   A1 만 policy 를 호출한다(`_condition_uses_policy`). `_condition_offsets` 에 팔별 target 을
   넣지 않는다. 절대 target 은 post-action 예상값 검증에만 쓴다. `_schedule_block_size = 3`.
3. **회계** — §7 의 재시도/블록 중단 규칙, `block_aborted` 원장 기록, schedule provenance,
   30-cell 전용 resume guard.
4. **읽기 전용 검증** — `updates_per_step=0` 실효 확인, checkpoint 세션 전후 sha256 동일,
   **원장에 raw requested / expected_applied / post-clip commanded / 절대 target 을 각각
   기록**하고 buffer·step action 은 **실제 applied delta** 와 일치시킨다(3-way 결속).
   `commanded` 는 node-local 값이며 물리 독립 readback 이 아님을 산출물에 명시한다.
5. **분석·테스트** — 사전 지정 모형(`arm + block`)과 truncated·완전블록 민감도를 산출하는 도구.
   회귀 테스트에 최소한 다음 적대 케이스를 넣는다:
   - A1 의 clip 이 **검열되지 않고** clip mask·폭으로 기록되는가 (D3 회귀)
   - `expected_applied ↔ commanded` 불일치는 **fail-closed** 되는가
   - 세 팔의 standstill 관측이 **baseline 에서** 생성되는가 (D2 회귀)
   - A2/A3 의 buffer·step action 이 **zero 가 아니라 fixed delta** 인가 (D4 회귀)
   - 두 번 연속 검열 시 블록이 중단되고 다음 블록으로 넘어가는가
   - 불완전 블록에서 design matrix rank·팔별 관측·대조 estimability guard 가 fail-closed 되는가

## 9. 동결값 요약

| 항목 | 값 |
|---|---|
| checkpoint | `results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints/seed11_20260828_174215.pt` |
| checkpoint sha256 | `3766bb7cd6f5196036f8b59f063031d1343a7f8fd1d6d11904c8fbfe5f30d823` |
| training manifest sha256 | `e6a0d011cba70397a283961f6d2f71166c4fc4c48039e1e5f3c11d07f0c381e0` |
| `action_scale` / `action_bias` | `[0.04366931, 0.06290363, 2.0768204]` / `[3.1737611e-05, 2.2420604e-03, −3.8610697e-02]` |
| A1 delta | `clip(actor(state))`, 경계 아래 |
| A2 delta / 절대 target | `(+0.022964, −0.054261, −0.400786)` / `(+0.022964, −0.054261, 7.599214)` |
| A3 delta / 절대 target | `(0, −0.028326, 0)` / `(0.000000, −0.028326, 8.000000)` |
| clip 경계 (런처 pin) | `dx ±0.04`, `dy ±0.06`, `dmass ±2.0` |
| 무작위화 seed / 시퀀스 sha256 | `20260901` / `cb7f8b1019ef7733e8ca6b7a9177dc7aa5de849e812bf5b912b68555cc0d05ff` |
| **응답면 계수** (정본 sidecar, exact) | `c0=−0.101127607`, `cy=−3.376026599`, `cyy=+6.851314331`, `cx=−0.305053455`, `cm=−0.003250823`, `ct=−0.002711996` |
| `y*` | `−0.028326 m` (zero-bias root) |
| per-trial 잔차 sd | `0.04994 m` = `4.994 cm` |
| 참조 계약 | `results/payload_rl/docs/b_recovery_contract.md` §7 |

## 10. 결과 경로 (승격 경로와 분리)

```
results/payload_rl/exploratory_c_20260901/                          # 저장소: 요약·분석
chamdog_ws/results/payload_rl_stationary/exploratory_c_20260901/    # 실기: 원자료
```

사전등록 C 승격 산출물(`model_select/.../selection/`)과 절대 섞지 않는다. 원본 H 는 봉인 유지.

## 11. 미결 · 승인 대기

1. **물리 실행 권한이 이 문서로 부여되지 않는다.** Codex 재검증 → 사용자 승인 → §8 구현 →
   구현 검증 → 실행.
2. 실행 전 별도 확인(런처 `--check` 밖): marker/ZED rate·freshness, 바구니·배터리 체결,
   출발선, E-stop 접근성. **물리 적재물은 세 팔 모두 고정**이다.
3. Q3(상태의존성의 값)은 이 예산으로 답하지 못한다(80% 에 exact **382 block**). 별도 설계가 필요하고,
   그 전에 "그 질문에 그만한 예산을 쓸 가치가 있는가" 를 먼저 결정해야 한다.
4. **`dx` 효용/낭비 판정은 미확정이다**(§3.1). 답하려면 `d_lat_rms` 를 응답으로 하는 적합이
   필요하고, 그것도 관측 `dx` 범위 안에서만 말할 수 있다. 이 시험의 범위 밖이다.

## 변경 이력

| 날짜 | 내용 |
|---|---|
| 2026-09-01 (v3 동결) | Codex `20260901_121300` 최종 독립 검증 PASS. 부 대조 exact 최소를 **382 block** 으로 확정(Codex 의 381 은 effect 반올림 오류였고 Claude 계산이 맞았다). 상태를 동결로 전환 |
| 2026-09-01 (v3, C1~C3 반영) | Codex `20260901_041700` 의 substantive PASS 후 정정 — 검정력을 noncentral-t exact 로 재계산(주 대조 80% 에 **5 block**, 10 block **0.9939**; 부 대조 약 380), 불완전 블록에 rank·estimability guard 추가, `commanded` 를 **post-clip node-local** 로 정정(물리 readback 아님) |
| 2026-09-01 (v3) | D1~D4 + minor 2건 반영: §3.1 을 미확정으로 철회, 세 팔의 baseline·처치 시점 통일(`_condition_action`), clip 을 검열에서 분리, 원장 4종 기록·buffer=applied delta, 계수 출처를 정본 sidecar 로 통일, 불완전 블록 규칙 명시 |
| 2026-09-01 (v2) | F1~F6 반영. Codex `20260901_040300` 에서 D1~D4 로 **폐기** |
| 2026-09-01 (v1) | 초안. Codex `20260901_022500` 에서 F1~F6 으로 **폐기** |
