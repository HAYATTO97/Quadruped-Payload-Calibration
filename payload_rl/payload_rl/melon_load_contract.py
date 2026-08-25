"""Pure validation schedule/load-boundary contract used by FSM and operator UI."""
from dataclasses import dataclass
import csv
from typing import Iterable, Tuple


@dataclass(frozen=True)
class ValidationLoad:
    sequence: int
    pass_idx: int
    load_id: str
    load_segment: int
    condition: str
    melon_ids: Tuple[str, ...]
    added_g: float
    true_mass_kg: float


def _ids(value: str) -> Tuple[str, ...]:
    ids = [x.strip() for x in value.replace(",", "+").split("+") if x.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate melon ID")
    return tuple(sorted(ids, key=int))


def load_validation_rows(path: str) -> list[ValidationLoad]:
    with open(path, newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    rows, segment, previous = [], 0, None
    for row in raw:
        key = (int(row["pass"]), row["load_id"])
        if key != previous:
            segment += 1
            previous = key
        rows.append(ValidationLoad(
            int(row["sequence"]), key[0], key[1], segment,
            row["condition"].strip().upper(), _ids(row["melon_ids"]),
            float(row["added_g"]), float(row["true_mass_kg"])))
    if [r.sequence for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("validation sequence must be contiguous")
    return rows


def resolve_entry(value: str, rows: Iterable[ValidationLoad],
                  mass_tolerance_kg: float = 0.001) -> ValidationLoad:
    rows = list(rows)
    if "+" in value or "," in value:
        ids = _ids(value)
        matches = [r for r in rows if r.melon_ids == ids]
    else:
        try:
            mass = float(value)
        except ValueError as exc:
            raise ValueError("enter melon IDs (e.g. 4+6+7+8) or total kg") from exc
        matches = [r for r in rows if abs(r.true_mass_kg - mass) <= mass_tolerance_kg]
    unique = {(r.load_id, r.melon_ids, r.true_mass_kg): r for r in matches}
    if len(unique) != 1:
        raise ValueError(f"load input is not a unique scheduled load: {value}")
    return next(iter(unique.values()))


def validate_current_load(expected: ValidationLoad, actual_ids,
                          actual_true_mass_kg: float,
                          mass_tolerance_kg: float = 0.001) -> tuple[bool, str]:
    actual_ids = tuple(sorted((str(x) for x in actual_ids), key=int))
    if actual_ids != expected.melon_ids:
        return False, f"melon IDs mismatch: expected {'+'.join(expected.melon_ids)} got {'+'.join(actual_ids)}"
    if abs(float(actual_true_mass_kg) - expected.true_mass_kg) > mass_tolerance_kg:
        return False, (f"true mass mismatch: expected {expected.true_mass_kg:.4f}kg "
                       f"got {float(actual_true_mass_kg):.4f}kg")
    return True, "load acknowledged"
