#!/usr/bin/env python3
"""Melon registry prevents training/held-out leakage and count drift."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_protocol import load_registry, training_levels, validation_schedule  # noqa: E402


def main():
    path = os.path.join(ROOT, "experiments", "melon_202608", "melons.json")
    reg = load_registry(path)
    assert abs(sum(reg.masses_g.values()) - 2471.1) < 1e-9
    levels = training_levels(reg)
    assert len(levels) == 8 and sum(x.trials for x in levels) == 120
    assert [round(x.added_g, 1) for x in levels] == [
        0, 273.4, 539.7, 824.5, 1136.6, 1471.2, 1794.1, 2137.4]
    assert all("8" not in level.melon_ids for level in levels)
    want = {"interp_1": 677.9, "interp_2": 1312.0,
            "interp_3": 1931.4, "extra_1": 2471.1}
    assert {k: round(reg.mass(ids), 1) for k, ids in reg.held_out.items()} == want
    schedule = validation_schedule(reg, seed=20260814)
    assert len(schedule) == 160
    for load in want:
        subset = [x for x in schedule if x.load_id == load]
        assert len(subset) == 40
        assert {c: sum(x.condition == c for x in subset) for c in "APOC"} == {
            c: 10 for c in "APOC"}
        assert {x.pass_idx for x in subset} == {1, 2}
    assert round(abs(reg.mass(reg.same_mass["pair_a"])
                     - reg.mass(reg.same_mass["pair_b"])), 1) == 0.3
    print("PASS: melon protocol")


if __name__ == "__main__":
    main()
