#!/usr/bin/env python3
"""Checkpoint manifest contract: identity, architecture and data are bound."""

import json
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from checkpoint_manifest import build_manifest, write_manifest  # noqa: E402


def fixture(td):
    buffer_path = os.path.join(td, "buffer.npz")
    np.savez(buffer_path, states=np.zeros((3, 35), np.float32),
             actions=np.zeros((3, 3), np.float32),
             rewards=np.zeros(3, np.float32))
    checkpoint_path = os.path.join(td, "policy_best.pt")
    torch.save({
        "arch": {"state_dim": 35, "action_dim": 3, "hidden": 64},
        "action_scale": np.array([0.08, 0.08, 2.0], np.float32),
        "action_bias": np.array([0.0, 0.0, 0.0], np.float32),
        "total_updates": 1234,
    }, checkpoint_path)
    return buffer_path, checkpoint_path


def main():
    with tempfile.TemporaryDirectory() as td:
        buf, ckpt = fixture(td)
        got = build_manifest(buf, ckpt, seed=42, hidden=64, steps=20000)
        assert got["training"]["seed"] == 42
        assert got["training"]["hidden"] == 64
        assert got["training"]["step_limit"] == 20000
        assert got["training"]["checkpoint_updates"] == 1234
        assert got["buffer"]["sample_count"] == 3
        assert len(got["buffer"]["sha256"]) == 64
        assert len(got["checkpoint"]["sha256"]) == 64
        assert got["checkpoint"]["action_scale"] == [0.08, 0.08, 2.0]
        out = write_manifest(buf, ckpt, seed=42, hidden=64, steps=20000)
        assert out == ckpt + ".manifest.json"
        assert json.load(open(out))["checkpoint"]["path"] == os.path.realpath(ckpt)

        try:
            build_manifest(buf, ckpt, seed=42, hidden=128, steps=20000)
            raise AssertionError("hidden mismatch accepted")
        except ValueError as e:
            assert "hidden" in str(e)
        try:
            build_manifest(buf, ckpt + ".missing", seed=42, hidden=64, steps=20000)
            raise AssertionError("missing checkpoint accepted")
        except FileNotFoundError:
            pass
    print("PASS: checkpoint manifest contract")


if __name__ == "__main__":
    main()
