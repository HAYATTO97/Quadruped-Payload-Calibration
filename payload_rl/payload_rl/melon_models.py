"""Offline pooled/contextual GP fitting for the melon experiment.

The robot never loads sklearn objects.  Fitting produces a small, auditable JSON
lookup table: P is one mass-invariant correction and O interpolates corrections
by true added mass.  Only O may call the mass-dependent branch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ids(value) -> set[int]:
    if isinstance(value, (list, tuple)):
        return {int(x) for x in value}
    return {int(x) for x in str(value).split(",") if str(x).strip()}


def _best_y(gp, x_builder, bounds=(-0.08, 0.04)) -> float:
    grid = np.linspace(bounds[0], bounds[1], 481)
    pred, sd = gp.predict(x_builder(grid), return_std=True)
    # Primary objective is zero expected lateral error; uncertainty is a small,
    # predeclared guard against selecting an unsupported edge point.
    score = np.abs(pred) + 0.05 * sd
    return float(grid[int(np.argmin(score))])


def fit_models(rows: Iterable[Mapping], buffer_path: str | Path,
               registry_sha256: str, seed: int = 42,
               action_bounds=(-0.08, 0.04)) -> dict:
    """Fit pooled P and privileged contextual O corrections from training rows."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    rows = list(rows)
    if not rows:
        raise ValueError("no fit rows")
    fit_ids = sorted(set().union(*(_ids(r["melon_ids"]) for r in rows)))
    if 8 in fit_ids:
        raise ValueError("melon #8 is held out and cannot appear in fit rows")
    oy = np.asarray([float(r["offset_y"]) for r in rows])
    mass = np.asarray([float(r["added_mass_kg"]) for r in rows])
    dlat = np.asarray([float(r["d_lat"]) for r in rows])
    if not np.all(np.isfinite(np.c_[oy, mass, dlat])):
        raise ValueError("non-finite fit data")

    kernel1 = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=0.02, nu=1.5) + WhiteKernel(1e-5)
    pooled = GaussianProcessRegressor(kernel=kernel1, normalize_y=True,
                                      random_state=seed, n_restarts_optimizer=1)
    pooled.fit(oy[:, None], dlat)
    pooled_y = _best_y(pooled, lambda g: g[:, None], action_bounds)

    kernel2 = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=[0.02, 0.5], nu=1.5) + WhiteKernel(1e-5)
    contextual = GaussianProcessRegressor(kernel=kernel2, normalize_y=True,
                                          random_state=seed, n_restarts_optimizer=1)
    contextual.fit(np.c_[oy, mass], dlat)
    mass_grid = np.unique(np.r_[np.linspace(mass.min(), mass.max(), 33), mass])
    oracle = []
    for m in mass_grid:
        best = _best_y(contextual,
                       lambda g, m=m: np.c_[g, np.full(len(g), m)], action_bounds)
        oracle.append({"added_mass_kg": round(float(m), 6), "offset_y": best})

    buffer_path = Path(buffer_path)
    return {
        "schema_version": 1,
        "pooled": {"uses_true_mass": False, "offsets": [0.0, pooled_y, 8.0]},
        "contextual": {"uses_true_mass": True, "mass_lookup": oracle,
                       "offset_x": 0.0, "declared_mass_kg": 8.0},
        "action_bounds": {"offset_y": list(map(float, action_bounds))},
        "manifest": {"seed": int(seed), "buffer_path": str(buffer_path.resolve()),
                     "buffer_sha256": _sha256(buffer_path),
                     "registry_sha256": str(registry_sha256),
                     "fit_melon_ids": fit_ids, "n_rows": len(rows)},
    }


def correction_for(artifact: Mapping, condition: str,
                   added_mass_kg: float | None = None) -> list[float]:
    cond = condition.upper()
    if cond == "A":
        return [0.0, 0.0, 8.0]
    if cond == "P":
        return list(map(float, artifact["pooled"]["offsets"]))
    if cond != "O":
        raise ValueError(f"condition {condition!r} has no fixed correction")
    if added_mass_kg is None or not np.isfinite(added_mass_kg):
        raise ValueError("O condition requires finite logging/oracle mass")
    table = artifact["contextual"]["mass_lookup"]
    xs = np.asarray([float(r["added_mass_kg"]) for r in table])
    ys = np.asarray([float(r["offset_y"]) for r in table])
    y = float(np.interp(float(added_mass_kg), xs, ys))
    return [float(artifact["contextual"]["offset_x"]), y,
            float(artifact["contextual"]["declared_mass_kg"])]


def load_artifact(path: str | Path, expected_registry_sha256: str | None = None,
                  expected_buffer: str | Path | None = None) -> dict:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = artifact["manifest"]
    if expected_registry_sha256 is not None and manifest["registry_sha256"] != expected_registry_sha256:
        raise ValueError("registry hash mismatch")
    if expected_buffer is not None and manifest["buffer_sha256"] != _sha256(Path(expected_buffer)):
        raise ValueError("buffer hash mismatch")
    return artifact
