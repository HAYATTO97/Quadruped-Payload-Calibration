#!/usr/bin/env python3
import json
import tempfile
from pathlib import Path

import numpy as np

from payload_rl.melon_models import fit_models, load_artifact, correction_for


def synthetic_rows():
    rows = []
    # Optimal lateral correction shifts with added load.
    for mass in (0.0, 0.27, 0.54, 0.82, 1.13, 1.46, 1.80, 2.14):
        optimum = -0.010 - 0.012 * mass
        for oy in np.linspace(-0.05, 0.01, 9):
            rows.append({"melon_ids": "1,2", "added_mass_kg": mass,
                         "offset_y": float(oy), "d_lat": float(oy - optimum)})
    return rows


def main():
    with tempfile.TemporaryDirectory() as td:
        buf = Path(td) / "buffer.npz"
        np.savez(buf, states=np.zeros((72, 35), np.float32))
        artifact = fit_models(synthetic_rows(), buffer_path=buf,
                              registry_sha256="registry-hash", seed=42)
        assert artifact["pooled"]["uses_true_mass"] is False
        assert artifact["contextual"]["uses_true_mass"] is True
        p0 = correction_for(artifact, "P", 0.0)
        p2 = correction_for(artifact, "P", 2.0)
        assert p0 == p2, "pooled correction must be mass invariant"
        o0 = correction_for(artifact, "O", 0.0)
        o2 = correction_for(artifact, "O", 2.0)
        assert abs(o0[1] - o2[1]) > 0.005
        assert artifact["manifest"]["seed"] == 42
        assert len(artifact["manifest"]["buffer_sha256"]) == 64
        assert artifact["manifest"]["fit_melon_ids"] == [1, 2]

        path = Path(td) / "artifact.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        loaded = load_artifact(path, expected_registry_sha256="registry-hash",
                               expected_buffer=buf)
        assert correction_for(loaded, "A", 1.0) == [0.0, 0.0, 8.0]
        try:
            load_artifact(path, expected_registry_sha256="wrong")
            raise AssertionError("registry mismatch accepted")
        except ValueError:
            pass
    print("PASS: melon model artifact contract")


if __name__ == "__main__":
    main()
