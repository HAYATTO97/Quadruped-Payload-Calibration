#!/usr/bin/env python3
"""Bind a trained checkpoint to its buffer, architecture and training seed."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any

import numpy as np
import torch


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _list(value: Any) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return [round(float(x), 8) for x in np.asarray(value).reshape(-1)]


def build_manifest(buffer_path: str, checkpoint_path: str, *, seed: int,
                   hidden: int, steps: int, early_stop_step: int | None = None
                   ) -> dict:
    buffer_path = os.path.realpath(os.path.expanduser(buffer_path))
    checkpoint_path = os.path.realpath(os.path.expanduser(checkpoint_path))
    if not os.path.isfile(buffer_path):
        raise FileNotFoundError(buffer_path)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    with np.load(buffer_path) as data:
        if "states" not in data:
            raise ValueError("buffer has no states")
        sample_count = int(len(data["states"]))
        state_dim = int(data["states"].shape[1])
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    arch = dict(ckpt.get("arch") or {})
    checkpoint_hidden = arch.get("hidden", arch.get("hidden_dim"))
    if checkpoint_hidden is None or int(checkpoint_hidden) != int(hidden):
        raise ValueError(
            f"hidden mismatch: requested={hidden}, checkpoint={checkpoint_hidden}")
    checkpoint_state_dim = arch.get("state_dim")
    if checkpoint_state_dim is not None and int(checkpoint_state_dim) != state_dim:
        raise ValueError(
            f"state_dim mismatch: buffer={state_dim}, checkpoint={checkpoint_state_dim}")
    scale = ckpt.get("action_scale", arch.get("action_scale"))
    bias = ckpt.get("action_bias", arch.get("action_bias"))
    if scale is None or bias is None:
        raise ValueError("checkpoint has no action scale/bias")
    updates = ckpt.get("update_count", ckpt.get("total_updates"))
    # ── 전처리 흔적 ──
    # 상태 정규화·마스킹은 가중치에 접혀 들어가 ckpt 겉모습으로는 구별되지 않는다.
    # 기록하지 않으면 나중에 이 ckpt 를 "평범한 35D SAC" 로 오해한다.
    preprocessing = None
    if ckpt.get("obs_norm_folded"):
        norm = ckpt.get("obs_norm") or {}
        dead = norm.get("dead_dims") or []
        preprocessing = {
            "obs_norm_folded": True,
            "obs_dead_eps": norm.get("dead_eps"),
            "obs_dead_dim_count": len(dead),
            "obs_dead_dims": dead,
            "state_blind": len(dead) == (checkpoint_state_dim or -1),
        }

    return {
        "schema": "payload_rl.checkpoint_manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **({"preprocessing": preprocessing} if preprocessing else {}),
        "training": {
            "seed": int(seed), "hidden": int(hidden),
            "step_limit": int(steps),
            "early_stop_step": (None if early_stop_step is None
                                else int(early_stop_step)),
            "checkpoint_updates": None if updates is None else int(updates),
        },
        "buffer": {
            "path": buffer_path, "sha256": sha256_file(buffer_path),
            "sample_count": sample_count, "state_dim": state_dim,
        },
        "checkpoint": {
            "path": checkpoint_path, "sha256": sha256_file(checkpoint_path),
            "arch": arch, "action_scale": _list(scale),
            "action_bias": _list(bias),
        },
    }


def write_manifest(buffer_path: str, checkpoint_path: str, *, seed: int,
                   hidden: int, steps: int, early_stop_step: int | None = None,
                   output: str = "") -> str:
    manifest = build_manifest(
        buffer_path, checkpoint_path, seed=seed, hidden=hidden, steps=steps,
        early_stop_step=early_stop_step)
    output = output or os.path.realpath(os.path.expanduser(checkpoint_path)) + ".manifest.json"
    with open(output, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--early-stop-step", type=int)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    print(write_manifest(
        args.buffer, args.checkpoint, seed=args.seed, hidden=args.hidden,
        steps=args.steps, early_stop_step=args.early_stop_step,
        output=args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
