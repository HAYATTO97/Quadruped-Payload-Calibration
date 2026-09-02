#!/usr/bin/env python3
"""Pure FSM contract checks; no ROS graph and no robot motion."""
import json
import tempfile
from pathlib import Path

import numpy as np

from payload_rl.stationary_fsm import StationarySession


class Log:
    def error(self, *_): pass


class Node:
    def __init__(self, artifact):
        self.params = {
            "ss_eval_schedule": "A,P,O,C", "ss_eval_condition": "", "ss_expc_protocol": "",
            "ss_eval_offsets_a": [0., 0., 8.], "ss_eval_offsets_b": [0., -.02, 8.],
            "ss_melon_model_path": str(artifact), "ss_melon_baseline_kg": 9.0,
            "init_offset_x": 0., "init_offset_y": 0., "payload_mass": 8.,
        }
        self._true_mass_kg = 10.312
    def _p(self, name): return self.params[name]
    def get_logger(self): return Log()


def main():
    artifact = {
        "pooled": {"uses_true_mass": False, "offsets": [0., -.02, 8.]},
        "contextual": {"uses_true_mass": True, "offset_x": 0.,
                       "declared_mass_kg": 8., "mass_lookup": [
                           {"added_mass_kg": 0., "offset_y": -.01},
                           {"added_mass_kg": 2., "offset_y": -.03}]},
        "manifest": {"registry_sha256": "x", "buffer_sha256": "y"}}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "models.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        session = StationarySession(Node(path))
        assert session._condition_offsets("P") == (0., -.02, 8.)
        oy = session._condition_offsets("O")[1]
        assert -.03 < oy < -.02
        assert session._condition_offsets("A") == (0., 0., 8.)
        assert session._condition_uses_policy("C")
        assert not session._condition_uses_policy("P")
        assert session._schedule_block_size() == 4
        session.node._true_mass_kg = float("nan")
        try:
            session._condition_offsets("O")
            raise AssertionError("O accepted missing true mass")
        except ValueError:
            pass
    print("PASS: melon A/P/O/C dispatch contract")


if __name__ == "__main__":
    main()
