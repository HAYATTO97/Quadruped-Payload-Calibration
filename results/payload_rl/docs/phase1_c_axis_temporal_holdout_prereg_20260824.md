# C축 temporal-holdout 재실행 사전등록 — 2026-08-24

이 문서는 **실행 전에** 고정한다. 2026-08-24 첫 C축 실행
(`phase1_next_prereg_20260824.md`, 산출물 `c_axis_hidden_v1`, verdict
`SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED`)을 **대체하지 않는다.** 그 실행의 계약·산출물·판정은
그대로 유효하며, 여기서 고치는 것은 **채점 자료의 독립성 하나**다.

## 1. 왜 다시 하는가

첫 실행은 학습을 `--val-split random --split-seed 20260821` 로 하고 채점을
`--states temporal-val`(뒤쪽 20행)로 했다. 그 permutation 에서 뒤쪽 20행 중 학습에서 실제로
빠진 것은 **5개(25%)뿐이고 15개(75%)를 critic 이 학습에서 봤다**(Claude 14:15 보고,
Codex 14:25 독립 재현). 따라서 첫 실행의 temporal-val 열은 **hold-out 이 아니다.**

첫 실행의 판정은 이 결함에 영향받지 않는다 — `best_all = 128` 이라 사전등록 gate 의
`best != 128` 에서 이미 탈락하므로 temporal-val tie-breaker 는 쓰이지 않았다. 그러나
temporal-val 열을 **무엇을 확정하는 근거로 쓰려면** 진짜 hold-out 이어야 한다.

## 2. 무엇만 바꾸는가 (그 외 전부 동일)

**바꾸는 것 1개**: 학습 분할을 `--val-split temporal` 로 한다 → 뒤쪽 20% 가 학습에서
완전히 빠지고, 채점의 `--states temporal-val` 과 **같은 20행**이 된다
(양쪽 모두 `max(1, int(n*0.20))` = 20행, 버퍼 순서 = 시간 순서).

**동일하게 유지**: 동결 2026-08-21 O100 buffer(sha `d10332e9…`)만 사용, hidden `16/32/128` ×
init seed `11/12/13`, 15,000 update 고정, normalized entropy, batch 16, γ=0,
`--val-ratio 0.20`, `BOX_HALF=0.04`, validation-MSE early stop 과 `_best.pt` 선택 사용 금지,
final checkpoint 만 채점, 주 지표 3-seed 중앙 `median |det_dy - y*|`.

`--split-seed` 는 temporal 분할에서 쓰이지 않는다(permutation 이 없다). 기록용으로만 남긴다.

## 3. 판정 규칙 (첫 실행과 동일 + 비교 규칙 1개 추가)

- **작은 hidden 의 이득**은 최선 hidden 이 128 보다 주 지표를 `>=0.005 m` 개선하고 3 seed 중
  2개 이상에서 같은 방향이며 temporal-val 에서도 최선 hidden 이 같을 때만 확정한다.
  아니면 미확정으로 둔다. (`summarize_hidden_ablation.py` 의 고정 상수와 동일)
- **추가**: 이 실행의 temporal-val 열은 진짜 hold-out 이므로, 첫 실행의 temporal-val 수치와
  **직접 비교하지 않는다** — 학습 표본이 다르다(80행 vs 사실상 95행). 비교 대상은
  같은 실행 안의 `all` 열과 hidden 간 순위뿐이다.
- 진단 checkpoint 는 공식 C 나 물리 평가 정책으로 **자동 승격하지 않는다.**

## 4. 사전 예측 (결과를 보기 전에 적는다)

- 학습 표본이 100 → 80 행으로 줄므로 **주 지표는 전반적으로 나빠지거나 같을 것**이다.
- h16/h32 의 경계 붕괴(`support_inside_frac` 0, 경계에 상수)는 **표본 수 문제가 아니라
  귀납 편향 문제**로 귀속됐으므로(08-21 확정) **그대로 재현될 것**으로 예측한다.
- 따라서 verdict 는 `SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED` 가 유지될 것으로 예측한다.
  이 예측이 틀리면 그 자체가 보고 대상이다.
- `support_inside_frac` 은 `all` 열에서만 해석한다. temporal-val 열의 support 는 20표본
  min/max 상자(폭 dx 93%·dy 86%·dmass 74%)에 대한 3차원 동시조건이라 무의미하다
  (Claude 14:15 §2(a), h128 이 all 1.00 → temporal-val 0.00 으로 붕괴하는 원인이 dx 단독).

## 5. 산출물

- 새 디렉토리 `results/payload_rl/phase1_20260824/c_axis_hidden_v2_temporal/`.
  **`c_axis_hidden_v1` 은 건드리지 않는다.**
- checkpoint 는 sha256 이 요약 JSON 에 기록되므로 커밋에서 제외한다.

## 6. 범위 밖

sync/build, ROS·로봇 실행, fresh O100 물리 수집, V54, 보상 형태·탐색 상자 변경.
