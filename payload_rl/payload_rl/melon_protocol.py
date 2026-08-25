"""Validated melon registry and deterministic training/evaluation schedules."""

from dataclasses import dataclass
import json
import random
from typing import Dict, Mapping, Tuple


@dataclass(frozen=True)
class MelonRegistry:
    baseline_kg: float
    masses_g: Mapping[str, float]
    training_ids: Tuple[str, ...]
    trials_per_level: int
    held_out: Mapping[str, Tuple[str, ...]]
    same_mass: Mapping[str, Tuple[str, ...]]

    def mass(self, ids) -> float:
        return round(sum(self.masses_g[str(i)] for i in ids), 10)


@dataclass(frozen=True)
class LoadLevel:
    level: int
    melon_ids: Tuple[str, ...]
    added_g: float
    logged_true_mass_kg: float
    trials: int


@dataclass(frozen=True)
class TrialSpec:
    sequence: int
    pass_idx: int
    load_id: str
    block: int
    position: int
    condition: str
    melon_ids: Tuple[str, ...]
    added_g: float
    logged_true_mass_kg: float


def load_registry(path: str) -> MelonRegistry:
    with open(path, encoding="utf-8") as stream:
        raw = json.load(stream)
    masses = {str(k): float(v) for k, v in raw["melons_g"].items()}
    if set(masses) != {str(i) for i in range(1, 9)} or any(v <= 0 for v in masses.values()):
        raise ValueError("registry must contain positive masses for IDs 1-8")
    training = tuple(map(str, raw["training_ids"]))
    held = {k: tuple(map(str, v)) for k, v in raw["held_out"].items()}
    same = {k: tuple(map(str, v)) for k, v in raw["same_mass"].items()}
    if "8" in training:
        raise ValueError("melon 8 is validation-only")
    return MelonRegistry(
        baseline_kg=float(raw["logging_baseline_kg"]), masses_g=masses,
        training_ids=training,
        trials_per_level=int(raw["trials_per_training_level"]),
        held_out=held, same_mass=same)


def training_levels(registry: MelonRegistry):
    result = [LoadLevel(0, (), 0.0, registry.baseline_kg,
                        registry.trials_per_level)]
    for index in range(1, len(registry.training_ids) + 1):
        ids = registry.training_ids[:index]
        added = registry.mass(ids)
        result.append(LoadLevel(
            index, ids, added, registry.baseline_kg + added / 1000.0,
            registry.trials_per_level))
    return result


def validation_schedule(registry: MelonRegistry, seed: int):
    rng = random.Random(seed)
    result = []
    sequence = 0
    load_ids = list(registry.held_out)
    for pass_idx in (1, 2):
        pass_loads = load_ids.copy()
        rng.shuffle(pass_loads)
        for load_id in pass_loads:
            ids = registry.held_out[load_id]
            added = registry.mass(ids)
            for local_block in range(1, 6):
                conditions = list("APOC")
                rng.shuffle(conditions)
                global_block = (pass_idx - 1) * 5 + local_block
                for position, condition in enumerate(conditions, 1):
                    sequence += 1
                    result.append(TrialSpec(
                        sequence, pass_idx, load_id, global_block, position,
                        condition, ids, added,
                        registry.baseline_kg + added / 1000.0))
    return result
