"""
SAC Calibrator — 정지 보정 bandit (horizon=1) 학습 launch

구조:
  - 1 session = N trials (default 20)
  - 각 trial: standstill (4s obs+기준선) → action → 전진 (4m 출발→마커 1.5m 정지, 2.5m, 캡 3m) → d_lat RMS → reward
  - Trial 사이 복귀는 수동 (사용자가 로봇을 초기 위치로)
  - /payload_rl/start_episode 서비스 (stationary 모드에선 세션/다음 trial 트리거 역할) 로 시작

권장 사용 순서:
  1. ZED 실행 (depth off) — 기존 sac_marker 와 동일 zed_override.yaml 재사용
  2. 학습 시작:
       ros2 launch payload_rl sac_stationary.launch.py
  3. 세션 시작 (터미널 [f] 또는 서비스):
       ros2 service call /payload_rl/start_episode std_srvs/srv/Trigger
  4. 각 trial 종료 후 로봇 수동 복귀 → [f]/Enter/서비스 재호출 → 다음 trial

Usage:
  ros2 launch payload_rl sac_stationary.launch.py
  ros2 launch payload_rl sac_stationary.launch.py resume:=true
  ros2 launch payload_rl sac_stationary.launch.py n_trials:=30
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    pkg_share = get_package_share_directory("payload_rl")
    default_config = os.path.join(pkg_share, "config", "sac_stationary_config.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("resume", default_value="false"),
        DeclareLaunchArgument("eval_mode", default_value="false"),
        DeclareLaunchArgument("n_trials", default_value="20"),
        DeclareLaunchArgument("forward_distance_m", default_value="3.0"),  # 2026-06-09: 5.0→3.0 (4m 출발 1.5m 도착 = 2.5m, 백업 캡). 정상 정지는 ss_min_marker_dist_m=1.5 주도
        DeclareLaunchArgument("config_file", default_value=default_config),

        Node(
            package="payload_rl",
            executable="sac_calibrator",
            name="sac_calibrator",
            parameters=[
                LaunchConfiguration("config_file"),
                {
                    "mode": "stationary",
                    "resume": LaunchConfiguration("resume"),
                    "eval_mode": LaunchConfiguration("eval_mode"),
                    "ss_n_trials": LaunchConfiguration("n_trials"),
                    "ss_forward_distance_m": LaunchConfiguration("forward_distance_m"),
                    "lateral_source": "marker",
                    "enable_marker": True,
                    "auto_continue": False,
                },
            ],
            output="screen",
            emulate_tty=True,
        ),
    ])
