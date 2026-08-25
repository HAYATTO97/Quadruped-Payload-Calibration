#!/usr/bin/env python3
"""LiDAR safety state must update while the stationary FSM is sleeping."""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "payload_rl/payload_rl/sac_calibrator.py"


def main():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "create_subscription":
            continue
        if len(node.args) < 3:
            continue
        topic = node.args[1]
        callback = node.args[2]
        if not isinstance(topic, ast.Constant) or topic.value != "/lidar_room/state":
            continue
        if not isinstance(callback, ast.Attribute) or callback.attr != "_cb_lidar_state":
            continue
        group = next((kw.value for kw in node.keywords
                      if kw.arg == "callback_group"), None)
        matches.append(group)

    assert len(matches) == 1, f"expected one LiDAR state subscription, got {len(matches)}"
    group = matches[0]
    assert isinstance(group, ast.Attribute) and group.attr == "_sensor_cb_group", (
        "/lidar_room/state must use _sensor_cb_group so standstill/settle sleeps "
        "cannot make the safety sample stale"
    )
    print("PASS: LiDAR state subscription uses the reentrant sensor callback group")


if __name__ == "__main__":
    main()
