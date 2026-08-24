# Phase 1 다음 단계 사전등록 — 2026-08-24

## 범위와 권한 경계

이 문서는 2026-08-21 O100의 hardware-free 후속 진단과, 그 이후 fresh O100을 시작하기 전에
고정할 계약이다. 코드·저장 artifact 검증까지만 허용하며 sync/build, ROS 기동, 로봇 이동,
V54 실행은 별도 사용자 승인 전까지 금지한다. 기존 O100, 과거 no-basket/basket-on 자료,
새 `y±0.06` 자료는 서로 덮어쓰거나 resume·merge하지 않는다.

## 확정된 다음 O100 계약

- Site-A 4 m, Marker 공식 계측, 상부 바구니 장착, LiDAR 연구 범위 제외.
- `x±0.04 m`, `y±0.06 m`, mass `±2.0 kg`; literal `0.6 m` 및 half-range `>0.15 m` 기동 거부.
- fresh `results_dir`, `resume=false`, 정확히 100 valid transition.
- transition 1–32 random, 33–100 online stochastic SAC (`warmup_steps=32`).
- terminal `d_lateral_limit`/fall은 실패를 숨기지 않고 원 reward, `done=True`, transition으로 보존.
- reward clipping은 사용하지 않는다. 안전 실패 신호와 원자료를 변형하지 않는다.

## 분석 모형 사전등록

`y±0.06`은 기존 `±0.04`보다 넓고, 독립적인 2026-08-10 넓은 범위 자료에서 y의 2차항이
유의했다(`+10.40`, t=`+2.81`). 따라서 다음 fresh O100의 주 응답모형은 자료를 보기 전에
`signed_bias ~ 1 + y + y² + x + (mass-8) + centered_trial`로 고정한다. B 후보는 x=0,
mass=8, 세션 중앙시각에서의 예측 `|signed_bias|` 최소점으로 정의한다. 선형 y 모형과 전/후반
분할은 민감도 분석으로만 보고하며, 주 모형을 결과를 본 뒤 바꾸지 않는다.

## C축 hidden ablation 계약

- 동결 2026-08-21 O100 buffer만 사용하고 물리 자료를 추가하지 않는다.
- hidden `16/32/128` × init seed `11/12/13`, split seed `20260821`, normalized entropy,
  15,000 update 고정. validation-MSE early stop과 `_best.pt` 선택은 사용하지 않는다.
- 각 run의 최종 checkpoint를 `all`과 마지막 20% `temporal-val` 상태에서 채점한다.
- 주 지표는 3-seed 중앙 `median |det_dy-y*|`; 보조 지표는 예측 `|bias|`, support, 포화율이다.
- **작은 hidden의 이득**은 최선 hidden이 128보다 주 지표를 `>=0.005 m` 개선하고 3 seed 중 2개 이상에서
  같은 방향이며 temporal-val에서도 최선 hidden이 같을 때만 확정한다. 아니면 미확정으로 둔다.
- 진단 checkpoint는 공식 C나 물리 평가 정책으로 자동 승격하지 않는다.

## 다음 단계 게이트

1. C축 산출물 9개와 요약 JSON/Markdown이 모두 저장되고 hash/provenance가 남아야 한다.
2. 설치본 `--check` FAIL은 정상 상태다. sync/build 승인 전에는 해소하지 않는다.
3. C축 결과와 무관하게 fresh O100 실기 전에는 현재 물리 구성, Marker rate/freshness,
   바구니·배터리 체결, 출발선, E-stop 접근성을 다시 확인한다.
