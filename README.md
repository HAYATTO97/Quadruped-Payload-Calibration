# payload_rl — SAC 기반 V60 페이로드 자동 보정

4족 보행 로봇(Ghost Robotics Vision 60)에 짐을 실으면 직진할 때 옆으로 밀리는 횡편차(lateral drift)가
생깁니다. 이걸 강화학습(SAC)으로 자동 보정하는 ROS2 패키지입니다. 로봇이 정지한 상태에서
마커(AprilTag)를 보고 페이로드 오프셋(x, y)과 질량 파라미터를 추정해 보정합니다.

> 실험 환경, 시스템 아키텍처, 무게중심 보정 배경(`PC_PEXTB_X/Y`)은
> [`docs/experiment_background.md`](docs/experiment_background.md)에 정리해 두었습니다.

## 핵심 결과

정지보정 정책을 실기에서 3-way로 비교 검증했습니다 (각 세션 10 trial 실행 · success 8건 집계, 평균 |횡편차| @2.5m):

| 조건 | 설정 (offset_x, offset_y, mass) | 평균 \|횡편차\| | A 대비 |
|------|------|-----------|--------|
| **A** 무보정 | (0, 0, 8.0) | 8.30 ± 1.83 cm | — |
| **B** GP θ̂ | (0, −0.03, 9.0) | 4.64 ± 1.53 cm | **−44%** |
| **C** SAC actor | clean82 deterministic | 3.76 ± 2.80 cm | **−55%** |

- 보정 효과는 통계적으로 유의했고(t ≈ 4), B와 C는 사실상 동급이다(둘 다 노이즈 바닥인 ~4cm까지 내려감).
- 드리프트율의 부호를 분석해 최적 오프셋 **y\* ≈ −0.019 m** 를 정밀하게 잡아냈다.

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
