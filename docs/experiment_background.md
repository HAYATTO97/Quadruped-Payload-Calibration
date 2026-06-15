# 실험 배경 & 환경 설정 — V60 페이로드 보정

> 이 문서는 본 프로젝트(`payload_rl`, SAC 기반 RL 보정 = "자동보정 2")의 **상위 실험 맥락**을
> 정리한 참조 자료입니다. 동일 로봇·동일 페이로드·동일 마커 환경에서 진행된 선행 실험
> 패키지 `calibration_test`(무보정 / 수동보정 / heuristic 자동보정)의 배경·환경 설정 부분을
> 가져온 것입니다. 원본 저장소는 비공개라 내용을 직접 동봉합니다.

Ghost Robotics Vision 60 보행 로봇에 8kg 페이로드(Kinova arm + Jetson Orin + 주변 장치)를 싣고,
**무게중심 오프셋(`PC_PEXTB_X/Y`)** 을 보정해 직진성을 개선하는 실험 맥락입니다.
ROS 2 Humble 기반, 실제 로봇 실험 + 오프라인 분석.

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
- 적재물에 따른 부하 증가 → 모터 손상 위험, 배터리 소모 증가, 동작 불안정성 증가
- 완전 자동화 어려움 (적재물 무게가 매번 달라짐)

### 무게중심 보정 필요성
- 적재물의 **위치** 에 따라 직진성이 크게 달라짐
- 참외 온실처럼 **통로가 좁은 환경** 에서 정밀하게 이동하려면 바디 밸런스가 잘 맞아야 유리
- 근본 질문: **"서 있을 때 IMU 값이 0 이면 이동 시 직진성도 OK 인가?"**
  - 답: 단순히 그렇지 않음. 하중 크기·위치마다 최적점이 달라 IMU 만으로는 기준이 모호
  - → 정적 IMU ≈ 0 을 최소 조건으로 잡고, 추가로 주행 중 성능을 정량 평가해야 함

### 페이로드 보정 후보
| 방식 | 장점 | 단점 |
|---|---|---|
| 수동 입력 | 단순 | 작업자 의존, 누적 오차, 효율성↓ |
| 참외 1개 평균 무게 입력 | 자동화 가능 | 적재 개수 감지 필요, 오차 |
| 비파괴 분석 기반 추정 | 정밀 | 별도 센서/알고리즘, 복잡 |
| **RL 기반 주행 중 보정** | **이동 중 보정, 환경 무관 신뢰도, 알고리즘 단순** | 학습 비용, 초기 튜닝 |

결론:
- **페이로드 무게 보정**: 1/2/3 방식은 시간 경과에 따라 누적 오차 + 별도 보정 알고리즘 필요 + 이동 중 보정 불가 → 현실적 한계로 **heuristic 자동보정 단계를 건너뛰고 바로 RL (자동보정2)** 로 진행
- **무게중심 보정**: heuristic 자동보정(자동보정1) 과 RL (자동보정2) 양쪽 모두 검증. **본 저장소(`payload_rl`)가 자동보정2(RL)** 에 해당

---

## 2. 실험 설계

### 공통 조건
- **페이로드 무게**: 8kg 고정 (위에 얹은 전장품 대략 8~9kg, 보정 실험에서 ±1kg 는 중요하지 않아 8kg 로 근사)
- **실험 반복**: 각 방식별 5회
- **보정 거리**: `+2.1 m` 이동 — 초기 거리 3.3~3.6m 범위에서 AprilTag 가 FOV 안에 머무르는 최대치 (반복 확인)
- **측정 방식**: AprilTag 마커 좌표계 기준 횡편차 (실측 교차검증됨)
- **마커 신뢰도 평가**: 무보정/수동보정 구간에서 **마커 추정값 vs 실측 (레이저+줄자)** 비교로 pose 신뢰도 확보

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

> 참고: 본 `payload_rl` 정지보정에서는 ZED 를 마커 검출 전용으로 쓰며 depth/VIO 를 끈다
> (`payload_rl/config/zed_override.yaml`). 위 표의 depth 설정은 선행 실험 기준.

### AprilTag
- Family: `tag36h11`
- 크기: **0.50 m** (한 변)
- 위치: 로봇 시작점에서 **3.3~3.6 m** 전방. 매 실험 시작 시 초기 거리 기록
  - **주의**: 야외 테스트 후 실내 복귀 시 마커를 **재부착**해 자동보정 구간의 마커 위치·각도가 다름. **상대 drift 측정에는 영향 없으나 초기 거리는 매 run 달라짐**.

![AprilTag 검출 — ZED 카메라 시점](images/14.marker_detection.png)

### 페이로드 보정 파라미터 — `PC_PEXTB_X/Y` 의미

V60 로봇은 **자기 몸통 중심** 에서 실제 짐(페이로드)의 무게중심이 얼마나 떨어져 있는지를 두 숫자(`PC_PEXTB_X`, `PC_PEXTB_Y`) 로 관리. 단위는 **미터**.

- `PC_PEXTB_X` (`+` 앞 / `-` 뒤): 짐 무게중심의 전후 치우침
  - 예: `+0.30` → 짐이 30 cm 앞쪽
  - 틀리면 **pitch (앞뒤 기울어짐)** 가 0 에서 벗어남
- `PC_PEXTB_Y` (`+` 좌 / `-` 우): 좌우 쏠림
  - 예: `-0.05` → 짐이 5 cm 오른쪽
  - 틀리면 **roll (좌우 기울어짐)** 이 0 에서 벗어남

**왜 중요한가**: 자세 안정화 제어기가 이 값을 토대로 발바닥 압력 분배를 결정. 실제와 안 맞으면 한쪽 다리 하중 편중 → pitch/roll 편향 → 직진성 악화.

> 본 `payload_rl` 의 action `(offset_x, offset_y, mass)` 가 각각 `PC_PEXTB_X`, `PC_PEXTB_Y`,
> `PAYLOAD_MASS` 에 대응합니다 — 즉 RL 이 위 무게중심 파라미터를 직접 보정합니다.

### 변경 방법
Ghost SDK 의 `/set_param` 서비스:
```bash
ros2 service call /set_param ghost_manager_interfaces/srv/SetParam \
  "{param:{name: 'PC_PEXTB_X', val: [0.20]}}"
```
`PAYLOAD_MASS` 도 같은 방식 (기본 8 kg).

---

*출처: `calibration_test` 패키지 README (선행 실험, 비공개 저장소)의 배경·환경 설정 부분 발췌·정리.*
