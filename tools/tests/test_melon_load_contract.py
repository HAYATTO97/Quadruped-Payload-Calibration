#!/usr/bin/env python3
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_load_contract import (load_validation_rows, resolve_entry,
                                            validate_current_load)


def main():
    path = os.path.join(ROOT, "experiments/melon_202608/generated/validation_schedule.csv")
    rows = load_validation_rows(path)
    assert len(rows) == 160
    # One physical load is held for five A/P/O/C blocks = 20 trials per pass.
    assert len({r.load_id for r in rows[:20]}) == 1
    assert rows[0].load_segment == rows[19].load_segment
    assert rows[20].load_segment != rows[19].load_segment

    first = rows[0]
    by_ids = resolve_entry("4+6+7+8", rows)
    by_mass = resolve_entry("10.312", rows)
    assert resolve_entry("8+7+6+4", rows).melon_ids == first.melon_ids
    assert by_ids.melon_ids == first.melon_ids
    assert by_mass.melon_ids == first.melon_ids
    ok, _ = validate_current_load(first, by_ids.melon_ids, by_ids.true_mass_kg)
    assert ok
    ok, _ = validate_current_load(first, by_ids.melon_ids,
                                  float(np.float32(by_ids.true_mass_kg)))
    assert ok, "Float32 ROS mass must remain within contract tolerance"
    ok, reason = validate_current_load(first, ("5", "7"), 9.6779)
    assert not ok and "IDs" in reason
    try:
        resolve_entry("99", rows)
        raise AssertionError("unknown load accepted")
    except ValueError:
        pass
    print("PASS: melon load boundary contract")


if __name__ == "__main__":
    main()
