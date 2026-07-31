# Unitree L2 LiDAR 연동 (payload_rl_project)

연결한 라이다는 **Unitree L2 (이더넷/UDP 모델)** 이다. L1(USB 시리얼)용 `~/unilidar_sdk`
드라이버로는 동작하지 않으며, L2 전용 `~/unilidar_sdk2` 드라이버를 써야 한다
(초기화가 시리얼 `initialize` 가 아닌 `initializeUDP`).

## 네트워크
| 항목 | 값 |
|---|---|
| LiDAR IP | `192.168.1.62` (L2 공장 기본값) |
| host IP (이 PC, eno1) | `192.168.1.2` |
| LiDAR port / local port | `6101` / `6201` |

이 PC 의 eno1 은 기존 `192.168.168.200/24` 에 더해 `192.168.1.2/24` 를 보조 IP 로
가져야 라이다와 통신된다. **영구 등록**(재부팅 유지):
```bash
sudo nmcli connection modify ghost +ipv4.addresses 192.168.1.2/24
sudo nmcli connection up ghost
# 확인: nmcli -f ipv4.addresses connection show ghost  -> 두 주소 모두 표시돼야 함
```

## 실행
```bash
cd ~/payload_rl_project
bash scripts/lidar_up.sh          # 드라이버만 (headless)
bash scripts/lidar_up.sh --rviz   # rviz2 시각화 포함
```
- 도메인 123 / CycloneDDS 로 실행되어 payload_rl 노드와 토픽을 공유한다.
- 파라미터는 `config/unilidar_l2.yaml` 에서 수정.

## 토픽 확인
```bash
export ROS_DOMAIN_ID=123 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/.cyclonedds.xml
ros2 topic hz /unilidar/cloud         # 정상 시 수~십 Hz
ros2 topic echo --once --field width /unilidar/cloud
```

## payload_rl 에서 구독
토픽은 도메인 123 에 전역 공개되므로, payload_rl 노드(rclpy)에서 별도 네트워크 설정
없이 바로 구독 가능:
```python
from sensor_msgs.msg import PointCloud2
self.create_subscription(PointCloud2, "/unilidar/cloud", self.cb, 10)
```

## 트러블슈팅
- `ros2 topic hz` 가 0/타임아웃: 대부분 라이다 미도달. `ping 192.168.1.62` 먼저 확인.
  - ping 실패 → 라이다 전원/랜선/허브 물리 연결 점검 (드라이버 문제 아님).
  - ping 성공인데 0Hz → `initialize_type:=2` 및 IP/포트 재확인.
- `192.168.1.2` 가 eno1 에 없으면 위 nmcli 명령으로 추가.

## 실측 제원 (2026-07-30, 책상 배치)

| 항목 | 값 |
|---|---|
| `/unilidar/cloud` 발행률 | 8.1~8.4 Hz |
| 메시지당 점 | 평균 4708 |
| 총 점 밀도 | ~38,500 pts/s |
| 최대 거리 | 8.1 m |
| `/unilidar/imu` | 250 Hz, orientation·accel 모두 제공 |
| **수직 FOV** | **장착면 기준 0°~+90° (위쪽 반구만). 아래는 못 본다** |
| 평면 잔차 RMS | ~1.0 cm @ 3.5 m |

수직 FOV 가 위쪽 반구뿐이라는 점이 마운트 설계에 직접 영향을 준다 — 로봇에 똑바로 얹으면
벽은 로봇 높이 위쪽으로 보여 문제없지만 **바닥은 절대 안 보인다.**

## 벽 기준 자세 추정

```bash
bash scripts/lidar_up.sh                                   # 1) 드라이버
python3 tools/lidar_wall_pose.py --csv out.csv             # 2) 자세 추정
bash scripts/foxglove_up.sh                                # 3) GUI (선택)
python3 tools/lidar_density.py --sec 10                    # 점 밀도만 볼 때
```

`lidar_wall_pose.py` 는 직교하는 벽 2면을 찾아 **기준 시점 대비** (x, y, yaw) 를 낸다.
주요 옵션: `--window`(누적 창), `--front-az`(전방 벽 방위각 지정), `--min-dist`(벽 최소 거리),
`--max-jump`(창 사이 허용 거리 변화). 기준 재설정은 `ros2 service call
/lidar_wall/set_reference std_srvs/srv/Trigger`.

### Foxglove
`bash scripts/foxglove_up.sh` → 원격에서 `ws://<이 PC IP>:8765` 접속.
3D 패널 Display frame 을 **`room`** 으로 두면 벽이 고정되고 로봇/라이다가 움직인다.
볼 토픽: `/unilidar/cloud`(전체 점), `/lidar_wall/points_front`·`points_side`(채택된 인라이어),
`/lidar_wall/viz`(법선·로봇·수치), `/lidar_wall/path`(궤적).
