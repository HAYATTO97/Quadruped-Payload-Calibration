# payload_rl — SAC 기반 V60 페이로드 자동 보정

4족 보행 로봇(Ghost Robotics Vision 60)에 짐을 실으면 직진할 때 옆으로 밀리는 횡편차(lateral drift)가
생깁니다. 이걸 강화학습(SAC)으로 자동 보정하는 ROS2 패키지입니다. 로봇이 정지한 상태에서
마커(AprilTag)를 보고 페이로드 오프셋(x, y)과 질량 파라미터를 추정해 보정합니다.

> 실험 환경, 시스템 아키텍처, 무게중심 보정 배경(`PC_PEXTB_X/Y`)은
> [`docs/experiment_background.md`](docs/experiment_background.md)에 정리해 두었습니다.

> **현재 실험 단계 (2026-08-26):** 아래 초기 3-way 결과 이후 발견된 수집 편향, 세션 내
> 표류, 온라인 SAC의 고정 페이로드 한계와 모델 선택 누출을 반영해 R120 재수집 프로토콜을
> 사전등록했습니다. 아직 R120 실물 수집·학습·최종 검증 결과는 없습니다. 전체 과정과 재수집
> 근거는 [`docs/experiment_evolution_and_r120_rationale.md`](docs/experiment_evolution_and_r120_rationale.md)에
> 정리했습니다.

## 핵심 결과

정지보정 정책을 실기에서 3-way로 비교 검증했습니다 (각 세션 10 trial 실행 · success 8건 집계, 평균 |횡편차| @2.5m):

| 조건 | 설정 (offset_x, offset_y, mass) | 평균 \|횡편차\| | A 대비 |
|------|------|-----------|--------|
| **A** 무보정 | (0, 0, 8.0) | 8.30 ± 1.83 cm | — |
| **B** GP θ̂ | (0, −0.03, 9.0) | 4.64 ± 1.53 cm | **−44%** |
| **C** SAC actor | clean82 deterministic | 3.76 ± 2.80 cm | **−55%** |

- 무보정 대비 보정 효과는 통계적으로 유의하다: **A vs B** t = 4.35 (p = 0.0007), **A vs C** t = 3.84
  (p = 0.0023). Welch t-test, 조건당 n = 8. 표본이 작아 정규성에 기대기 어려우므로 정확 순열검정도
  같이 돌렸고 결론은 같다(p = 0.0011 / 0.0037). 3쌍 Bonferroni 보정(α = 0.0167) 후에도 유의하다.
- **B와 C 사이에는 유의차가 관측되지 않았다**: t = 0.77, p = 0.46, 평균차 +0.87 cm
  (95% CI −1.61 ~ +3.36 cm). 다만 이건 "두 방법이 동급"이라는 증명이 아니라 **n = 8로는 차이를
  검출할 검정력이 없다**는 뜻이다. CI가 ±3 cm 수준으로 넓어서 실용적으로 의미 있는 차이도
  이 표본 안에 들어간다.
- 우열 판단은 아직 불안정하다. C의 표준편차가 큰 것(±2.80)은 trial 1의 10.21 cm 한 점 때문이고,
  이 점을 빼면 C는 2.84 ± 1.10 cm 로 B와의 차이가 유의해진다(p = 0.02). 사후 제외라 공식 수치로
  쓸 수는 없지만, B/C 비교 결론이 단일 trial에 좌우되는 상태라는 건 분명하다.
- 측정상 한계: **각 세션의 첫 trial은 다른 설정에서 측정됐다.** 세션 시작 시 조건의 보정값이 로봇에
  전송되지 않는 결함이 있어(trial 시작 apply가 `cur != init` 가드에 막혀 스킵됨), 첫 trial은 직전
  세션의 설정을 그대로 유지한 상태로 정지 측정을 받았다. 정지 자세(roll)가 직전 세션의 정착값 쪽에
  남아 있는 것으로 확인된다(B +0.26° / C −0.87° vs 각자의 정착값 −0.60° / +0.30°). 영향 방향은
  일정하지 않아 C에서는 최악(10.21 cm), A·B에서는 최고 기록이었다. 위 표는 이 trial을 **포함한**
  값이다 — 사후 제외 대신 한계로 명시한다. 재측정은 이 결함을 고친 뒤 수행한다.
- 설계상 한계: 세 조건을 블록으로(A 전량 → B 전량 → C 전량) 돌렸기 때문에 조건 효과와 시간 효과가
  분리되지 않는다. 실제로 C 세션은 trial 순서에 대한 하강 추세가 유의하다(r = −0.76, 순열 p = 0.006,
  −0.87 cm/trial; A·B는 추세 없음). 후속 평가는 조건 순서를 무작위·교차 배치해야 한다.
- 드리프트율의 부호를 분석해 최적 오프셋 **y\* ≈ −0.019 m** 를 정밀하게 잡아냈다.

위 검정 수치는 `python3 tools/stats_eval3way.py` 로 소스 CSV에서 재현된다. B/C 우열을 통계로
가리려면 관측된 차이(Cohen d ≈ 0.39) 기준 조건당 약 105 trial 이 필요하다(현 8 trial 의 검정력 ≈ 0.11).
반대로 C의 10.21 cm 이상치가 재현되지 않는 성격이라면 d ≈ 1.33 이 되어 조건당 10 trial 규모로도
판별된다. 그래서 추가 시행의 1차 목표는 표본 확대가 아니라 그 이상치의 원인 규명이다.

![3-way eval 그래프 (A/B/C — 횡편차·궤적·드리프트율·y*)](docs/eval3way_20260612.png)

## 디렉토리 구성

```
payload_rl_project/
├── payload_rl/      ROS2 패키지 (ament_python) — 노드·학습·분석 코드 전체
│   ├── payload_rl/  노드/스크립트 (sac_calibrator, stationary_fsm, train, gp_estimate ...)
│   ├── launch/      launch 파일
│   ├── config/      SAC/정지보정 하이퍼파라미터 YAML
│   └── GUIDE.md     전체 파이프라인·노드 데이터 흐름 상세 가이드
├── scripts/         실기 실행 스크립트 (s2_zed/sac/eval/monitor)
├── docs/            배경 문서·평가 그래프
│   ├── offline_sac_background.md   offline SAC(γ=0 bandit) 배경
│   └── eval3way_20260612.png       3-way 평가 그래프
└── results/         핵심 실험 결과
    ├── eval_3way_20260612/   3-way 검증 stats/log/meta
    ├── buffers/              replay buffer + marker_lost 정제 buffer (.npz)
    └── offline_ckpts/        A/B 비교용 offline 학습 checkpoint (dirty99 / clean82)
```

파이프라인(Random Explore → Online SAC → Offline Fine-tune → Deploy)과 노드 간 데이터
흐름은 [`payload_rl/GUIDE.md`](payload_rl/GUIDE.md)에 자세히 적어 두었습니다.

현재 고정 페이로드 연구는 수집과 학습을 분리한
`R120 uniform-random collection → same-buffer offline B/C selection → independent RCB` 구조를
사용합니다. 이 구조는 [R120 재수집 근거와 방법](docs/experiment_evolution_and_r120_rationale.md)을
참고하세요.

## 빌드 & 실행

ROS2 워크스페이스의 `src/` 아래에 `payload_rl/` 패키지를 두고 빌드합니다.

```bash
# 워크스페이스 src 에 패키지 배치 후
colcon build --symlink-install
source install/setup.bash

# 정지보정 실행 (예시 — scripts/s2_*.sh 참고)
ros2 launch payload_rl sac_stationary.launch.py
```

## 환경

- ROS2 (rclpy, ament_python) / Jetson AGX Orin (aarch64)
- ZED 2i 스테레오 카메라 + AprilTag 마커
- PyTorch (SAC), scikit-learn (GP 추정)

---

*이 저장소는 연구 과제 결과물을 공유하려고 정리한 것입니다. 상세 작업 이력(`worklog/`)은*
*로컬에만 두고 업로드에서는 빼 두었습니다(`.gitignore`).*
