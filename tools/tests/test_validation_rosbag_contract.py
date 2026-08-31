#!/usr/bin/env python3
"""Official validation launchers must preserve replayable Foxglove topics."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def main():
    src=(ROOT/"payload_rl/payload_rl/sac_calibrator.py").read_text()
    fsm=(ROOT/"payload_rl/payload_rl/stationary_fsm.py").read_text()
    required=["/payload_rl/trajectory","/payload_rl/episode_trajectory",
              "/payload_rl/episode_reference_line","/payload_rl/d_lateral_vector",
              "/lidar_room/state","/tf","/tf_static"]
    assert all(topic in src for topic in required)
    assert "def _rosbag_alive" in src
    assert "self.node._rosbag_alive()" in fsm
    assert "SS_ROSBAG_BLOCK" in fsm
    assert "self.node._publish_reference_line_viz()" in fsm
    assert "stderr=subprocess.STDOUT" in src and "stderr=subprocess.PIPE" not in src
    install = "previous_handlers, shutdown_signal = install_graceful_shutdown_handlers(stop)"
    construct = "node = SACCalibratorNode()"
    assert install in src and construct in src
    assert src.index(install) < src.index(construct)
    assert "if node is not None:\n                node.shutdown()" in src
    assert "restore_signal_handlers(previous_handlers)" in src
    for name in ("s2_lidar_stop_test.sh","s2_eval_lidar_rcb.sh"):
        launch=(ROOT/"scripts"/name).read_text()
        assert "enable_rosbag:=true" in launch
        assert "results_dir" in launch
    replay=(ROOT/"scripts/replay_validation_foxglove.sh").read_text()
    assert "ROS_DOMAIN_ID" in replay and "ros2 bag play" in replay
    assert "use_sim_time:=true" in replay
    assert 'for BAG in "$@"' in replay
    tomorrow=(ROOT/"scripts/tomorrow_lidar_longrange.sh").read_text()
    assert "scripts/s2_zed.sh" in tomorrow and "/zed/zed_node/rgb/image_rect_color" in tomorrow
    assert "timeout 5 ros2 topic hz" in tomorrow
    print("PASS: validation rosbag/Foxglove contract")

if __name__=="__main__": main()
