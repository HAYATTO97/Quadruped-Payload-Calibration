# 실험 배경 & 환경 설정 — V60 페이로드 보정

> 이 문서는 본 프로젝트(`payload_rl`, SAC 기반 RL 보정 = "자동보정 2")가 놓인 **상위 실험 맥락**을
> 정리한 참조 자료입니다. 같은 로봇, 같은 페이로드, 같은 마커 환경에서 먼저 진행한 선행 실험
> 패키지 `calibration_test`(무보정 / 수동보정 / heuristic 자동보정)에서 배경과 환경 설정 부분을
> 가져왔습니다. 원본 저장소가 비공개라 내용을 여기 직접 옮겨 둡니다.

Ghost Robotics Vision 60 보행 로봇에 8kg 페이로드(Kinova arm + Jetson Orin + 주변 장치)를 싣고,
**무게중심 오프셋(`PC_PEXTB_X/Y`)** 을 보정해 직진성을 개선하는 실험이다.
ROS 2 Humble 기반으로, 실제 로봇 실험과 오프라인 분석을 함께 했다.

## 실험 환경

![실험 환경 — V60 + 페이로드](images/07.experiment_overview.png)

## 시스템 아키텍처 (노드 · 토픽 · 데이터 흐름)

![시스템 아키텍처 (노드·토픽·데이터 흐름)](images/01.calibration_architecture.png)

<details><summary>Mermaid 소스</summary>

```mermaid
flowchart LR
    subgraph Sensors["센서"]
        IMU[/"/mcu/state/imu<br/>IMU"/]
        ZED[/"/zed/zed_node/...<br/>ZED 2i"/]
        GNSS[/"/gx5/gnss1,2/fix<br/>GX5 듀얼안테나"/]
        BODYODOM[/"/odom<br/>V60 body (실내 주용도)"/]
        NAVODOM[/"/gx5/nav/odom<br/>GX5 nav (실외·RTK용)"/]
    end

    subgraph Control["제어 노드"]
        AUTO["payload_auto_calibrator<br/><i>heuristic 보정</i>"]
        TEST["test1 / test2<br/><i>실험 시퀀서</i>"]
    end

    subgraph V60["V60 시스템"]
        MCU["MCU /set_param<br/>(PC_PEXTB_X/Y)"]
        TWIST[/"/mcu/command/manual_twist"/]
    end

    subgraph Diag["모니터"]
        GMON["gnss_monitor<br/><i>터미널 대시보드</i>"]
        LIVE["apriltag_live_check<br/><i>검출 확인</i>"]
    end

    subgraph Output["출력"]
        BAG[("rosbag<br/>.db3")]
        CSV[("이벤트 CSV<br/>iter CSV<br/>summary CSV")]
    end

    IMU --> AUTO
    IMU --> TEST
    IMU --> GMON
    GNSS --> GMON
    BODYODOM --> TEST
    NAVODOM --> TEST
    NAVODOM --> GMON
    ZED --> LIVE
    ZED -.rosbag 저장.-> BAG

    TEST -- "start/stop<br/>서비스" --> AUTO
    AUTO -->|"set_param:<br/>PC_PEXTB_X/Y"| MCU
    TEST --> TWIST
    TWIST --> V60

    TEST -.기록.-> CSV
    AUTO -.기록.-> CSV
```

</details>

---

## 1. 배경 — 왜 필요한가

### 무게 보정 필요성
- 적재물이 무거워지면 부하가 커져 모터 손상 위험, 배터리 소모, 동작 불안정성이 모두 늘어난다
- 적재물 무게가 매번 달라져 완전 자동화가 쉽지 않다

### 무게중심 보정 필요성
- 적재물을 어디에 놓느냐(**위치**)에 따라 직진성이 크게 달라진다
- 참외 온실처럼 **통로가 좁은 환경**에서 정밀하게 움직이려면 바디 밸런스가 잘 맞아야 한다
- 근본 질문은 이거다: **"서 있을 때 IMU 값이 0이면 이동할 때도 직진성이 괜찮은가?"**
  - 답은 "그렇지 않다"다. 하중의 크기와 위치마다 최적점이 달라서 IMU만으로는 기준이 모호하다.
  - 그래서 정적 IMU ≈ 0을 최소 조건으로만 보고, 주행 중 성능은 따로 정량 평가해야 한다.

### 페이로드 보정 후보
| 방식 | 장점 | 단점 |
|---|---|---|
| 수동 입력 | 단순 | 작업자 의존, 누적 오차, 효율성↓ |
| 참외 1개 평균 무게 입력 | 자동화 가능 | 적재 개수 감지 필요, 오차 |
| 비파괴 분석 기반 추정 | 정밀 | 별도 센서/알고리즘, 복잡 |
| **RL 기반 주행 중 보정** | **이동 중 보정, 환경 무관 신뢰도, 알고리즘 단순** | 학습 비용, 초기 튜닝 |

결론:
- **페이로드 무게 보정**: 1/2/3 방식은 시간이 지나며 오차가 쌓이고, 별도 보정 알고리즘이 필요하며, 이동 중에는 보정할 수 없다. 이런 현실적 한계 때문에 **heuristic 자동보정 단계는 건너뛰고 바로 RL(자동보정2)** 로 갔다.
- **무게중심 보정**: heuristic 자동보정(자동보정1)과 RL(자동보정2)을 둘 다 검증했다. **이 저장소(`payload_rl`)가 자동보정2(RL)** 에 해당한다.

---

## 2. 실험 설계

### 공통 조건
- **페이로드 무게**: 8kg 고정 (위에 얹은 전장품이 대략 8~9kg인데, 보정 실험에서 ±1kg는 큰 의미가 없어 8kg로 근사)
- **실험 반복**: 방식마다 5회씩
- **보정 거리**: `+2.1 m` 이동 — 초기 거리 3.3~3.6m 범위에서 AprilTag가 FOV 안에 들어와 있는 최대치다 (여러 번 확인)
- **측정 방식**: AprilTag 마커 좌표계 기준 횡편차 (실측으로 교차검증)
- **마커 신뢰도 평가**: 무보정/수동보정 구간에서 **마커 추정값과 실측(레이저+줄자)** 을 비교해 pose 신뢰도를 확보

### 실험 카테고리
1. **무보정** — 아무 설정 안 한 기본 offset 값
2. **수동보정** — 2 가지 sub-모드 (직감 조정 / UI 의 IMU roll·pitch 값 최소화)
3. **자동보정 1** — heuristic 알고리즘 (`payload_auto_calibrator`)
4. **자동보정 2** — RL 기반 (**본 저장소 `payload_rl`**)
5. **무보정 + Nav2** — 실 자율주행 문맥에서 직진성 영향 (추후)

### 페이로드 배치
- **앞부분**: Kinova arm, 그리퍼, ZED 2i 카메라, 거치대
- **중앙 앞쪽 오른편**: Jetson AGX Orin
- **뒷부분**: 배터리 → Orin/arm/그리퍼/허브 전원 분배기

| 측면 | 위 |
|---|---|
| ![페이로드 측면](images/06.robot_sideview.png) | ![페이로드 위](images/05.robot_topview.png) |

---

## 3. 하드웨어 & 센서

| 구성 | 상세 |
|---|---|
| 로봇 | Ghost Robotics Vision 60 |
| 연산 장치 | Jetson AGX Orin (aarch64), Ubuntu 22.04, ROS 2 Humble |
| 카메라 | ZED 2i (좌측 stereo 사용), HD1080 @ 30fps |
| IMU | `/mcu/state/imu` (로봇 내장) |
| GNSS (실외용) | MicroStrain GX5 듀얼 안테나 (75cm baseline) |

> 참고: `payload_rl` 정지보정에서는 ZED를 마커 검출 전용으로만 쓰고 depth/VIO는 꺼 둔다
> (`payload_rl/config/zed_override.yaml`). 위 표의 depth 설정은 선행 실험 기준이다.

### AprilTag
- Family: `tag36h11`
- 크기: **0.50 m** (한 변)
- 위치: 로봇 시작점에서 **3.3~3.6 m** 전방. 실험을 시작할 때마다 초기 거리를 기록한다.
  - **주의**: 야외 테스트 후 실내로 돌아오면 마커를 **다시 붙이기** 때문에 자동보정 구간의 마커 위치·각도가 달라진다. **상대 drift 측정에는 영향이 없지만 초기 거리는 run마다 바뀐다**.

![AprilTag 검출 — ZED 카메라 시점](images/14.marker_detection.png)

### 페이로드 보정 파라미터 — `PC_PEXTB_X/Y` 의미

V60 로봇은 **자기 몸통 중심**에서 실제 짐(페이로드)의 무게중심이 얼마나 떨어져 있는지를 두 숫자(`PC_PEXTB_X`, `PC_PEXTB_Y`)로 관리한다. 단위는 **미터**다.

- `PC_PEXTB_X` (`+` 앞 / `-` 뒤): 짐 무게중심의 전후 치우침
  - 예를 들어 `+0.30`이면 짐이 30 cm 앞쪽에 있다는 뜻
  - 이 값이 틀리면 **pitch(앞뒤 기울어짐)** 가 0에서 벗어난다
- `PC_PEXTB_Y` (`+` 좌 / `-` 우): 좌우 쏠림
  - 예를 들어 `-0.05`면 짐이 5 cm 오른쪽
  - 이 값이 틀리면 **roll(좌우 기울어짐)** 이 0에서 벗어난다

**왜 중요한가**: 자세 안정화 제어기가 이 값을 보고 발바닥 압력 분배를 정한다. 실제와 안 맞으면 한쪽 다리에 하중이 쏠리고, pitch/roll이 편향되며, 결국 직진성이 나빠진다.

> `payload_rl` 의 action `(offset_x, offset_y, mass)` 는 각각 `PC_PEXTB_X`, `PC_PEXTB_Y`,
> `PAYLOAD_MASS` 에 대응합니다. 즉 RL이 위 무게중심 파라미터를 직접 보정하는 셈입니다.

### 변경 방법
Ghost SDK 의 `/set_param` 서비스:
```bash
ros2 service call /set_param ghost_manager_interfaces/srv/SetParam \
  "{param:{name: 'PC_PEXTB_X', val: [0.20]}}"
```
`PAYLOAD_MASS` 도 같은 방식 (기본 8 kg).

---

*출처: `calibration_test` 패키지 README(선행 실험, 비공개 저장소)에서 배경·환경 설정 부분을 발췌해 정리.*
