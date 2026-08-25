#!/usr/bin/env python3
"""Summarize diagnostic offline-SAC retrains tied to one frozen O100 buffer.

The retrains are diagnostics only.  This tool never promotes a checkpoint to the
official online policy and never calls ROS or robot-control commands.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_val_baseline(rewards: np.ndarray, seed: int,
                       val_ratio: float) -> float:
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(rewards))
    n_val = max(1, int(len(rewards) * val_ratio))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return float(np.mean((rewards[val_idx] - rewards[train_idx].mean()) ** 2))


def actor_forward(checkpoint: dict[str, Any], states: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    state = checkpoint["actor"]
    hidden = torch.from_numpy(states.astype(np.float32))
    for index in (0, 2):
        hidden = torch.relu(torch.nn.functional.linear(
            hidden, state[f"net.{index}.weight"], state[f"net.{index}.bias"]))
    mean = torch.nn.functional.linear(
        hidden, state["mean_head.weight"], state["mean_head.bias"])
    normalized = torch.tanh(mean)
    scale = checkpoint["action_scale"].reshape(1, -1)
    bias = checkpoint["action_bias"].reshape(1, -1)
    return ((scale * normalized + bias).detach().cpu().numpy(),
            normalized.detach().cpu().numpy())


def load_training_log(path: Path) -> tuple[list[dict[str, float]], dict[str, float]]:
    with path.open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError(f"empty training log: {path}")
    best = min(rows, key=lambda row: 0.5 * (
        row["val_q1_mse"] + row["val_q2_mse"]))
    return rows, best


def inspect_run(manifest_path: Path, buffer_path: Path,
                states: np.ndarray, actions: np.ndarray,
                rewards: np.ndarray, log_dir: Path,
                val_ratio: float) -> tuple[dict[str, Any], list[dict[str, float]]]:
    manifest = json.loads(manifest_path.read_text())
    expected_buffer = manifest["buffer"]
    if Path(expected_buffer["path"]).resolve() != buffer_path.resolve():
        raise ValueError(f"buffer path mismatch in {manifest_path}")
    actual_buffer_hash = sha256_file(buffer_path)
    if expected_buffer["sha256"] != actual_buffer_hash:
        raise ValueError(f"buffer hash mismatch in {manifest_path}")

    checkpoint_path = Path(manifest["checkpoint"]["path"]).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if manifest["checkpoint"]["sha256"] != sha256_file(checkpoint_path):
        raise ValueError(f"checkpoint hash mismatch: {checkpoint_path}")

    stem = checkpoint_path.name.removesuffix("_best.pt")
    log_path = log_dir / f"{stem}.csv"
    rows, best = load_training_log(log_path)
    seed = int(manifest["training"]["seed"])
    baseline = train_val_baseline(rewards, seed, val_ratio)
    best_mse = 0.5 * (best["val_q1_mse"] + best["val_q2_mse"])
    r2 = 1.0 - best_mse / baseline if baseline > 0 else float("nan")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    predicted, normalized = actor_forward(checkpoint, states)
    low, high = actions.min(axis=0), actions.max(axis=0)
    inside = np.all((predicted >= low) & (predicted <= high), axis=1)
    record = {
        "seed": seed,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "manifest": str(manifest_path.resolve()),
        "log": str(log_path.resolve()),
        "checkpoint_updates": int(checkpoint.get("update_count", -1)),
        "best_log_step": int(best["step"]),
        "best_val_mse": float(best_mse),
        "constant_baseline_mse": float(baseline),
        "val_r2": float(r2),
        "critic_gate": "PASS" if best_mse < baseline else "FAIL",
        "det_action_mean": predicted.mean(axis=0).tolist(),
        "det_action_sd": predicted.std(axis=0).tolist(),
        "det_action_min": predicted.min(axis=0).tolist(),
        "det_action_max": predicted.max(axis=0).tolist(),
        "behavior_support_inside_frac": float(inside.mean()),
        "saturation_frac": (np.abs(normalized) > 0.99).mean(axis=0).tolist(),
    }
    return record, rows


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# O100 offline SAC diagnostic retrain",
        "",
        f"- frozen buffer: `{report['buffer']}`",
        f"- buffer SHA256: `{report['buffer_sha256']}`",
        f"- samples: {report['samples']}",
        "- scope: diagnostic only; the official C remains the frozen online ep_0100 checkpoint",
        "",
        "| seed | best step | val MSE | constant MSE | val R2 | critic gate | inside support | det dy mean | det dy sd |",
        "|---:|---:|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for run in report["runs"]:
        lines.append(
            "| {seed} | {best_log_step} | {best_val_mse:.5f} | "
            "{constant_baseline_mse:.5f} | {val_r2:+.3f} | {critic_gate} | "
            "{behavior_support_inside_frac:.3f} | {dy:+.5f} | {dysd:.5f} |".format(
                **run, dy=run["det_action_mean"][1],
                dysd=run["det_action_sd"][1]))
    agg = report["aggregate"]
    lines += [
        "",
        f"- critic gate PASS: {agg['pass_count']}/{agg['run_count']}",
        f"- seed-average deterministic action: {agg['det_action_mean_across_seeds']}",
        f"- between-seed SD of action means: {agg['det_action_mean_between_seed_sd']}",
        "- validation is random-split offline validation, not independent physical validation.",
        "- no diagnostic checkpoint is automatically selected or promoted.",
    ]
    return "\n".join(lines) + "\n"


def save_plot(log_rows: dict[int, list[dict[str, float]]],
              runs: list[dict[str, Any]], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4.5))
    by_seed = {run["seed"]: run for run in runs}
    for seed, rows in sorted(log_rows.items()):
        steps = [row["step"] for row in rows]
        mse = [0.5 * (row["val_q1_mse"] + row["val_q2_mse"])
               for row in rows]
        axis.plot(steps, mse, label=f"seed {seed} val")
        axis.axhline(by_seed[seed]["constant_baseline_mse"], linestyle="--",
                     linewidth=0.8, alpha=0.6)
    axis.set(title="O100 diagnostic offline SAC hold-out critic MSE",
             xlabel="update", ylabel="MSE")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer", required=True)
    parser.add_argument("--manifest-dir", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--expected-samples", type=int, default=100)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-plot", default="")
    args = parser.parse_args()

    buffer_path = Path(args.buffer).expanduser().resolve()
    with np.load(buffer_path) as data:
        states = data["states"].copy()
        actions = data["actions"].copy()
        rewards = data["rewards"].copy()
    if len(states) != args.expected_samples:
        raise SystemExit(
            f"expected {args.expected_samples} samples, got {len(states)}")
    if not all(np.isfinite(array).all() for array in (states, actions, rewards)):
        raise SystemExit("non-finite value in frozen buffer")

    manifest_paths = sorted(Path(args.manifest_dir).glob("*.manifest.json"))
    if not manifest_paths:
        raise SystemExit(f"no manifests: {args.manifest_dir}")
    runs, log_rows = [], {}
    for path in manifest_paths:
        run, rows = inspect_run(
            path, buffer_path, states, actions, rewards,
            Path(args.log_dir), args.val_ratio)
        if run["seed"] in log_rows:
            raise SystemExit(f"duplicate seed: {run['seed']}")
        runs.append(run)
        log_rows[run["seed"]] = rows
    runs.sort(key=lambda run: run["seed"])

    means = np.asarray([run["det_action_mean"] for run in runs])
    report = {
        "schema": "payload_rl.o100_offline_diagnostic.v1",
        "buffer": str(buffer_path),
        "buffer_sha256": sha256_file(buffer_path),
        "samples": int(len(states)),
        "val_ratio": args.val_ratio,
        "runs": runs,
        "aggregate": {
            "run_count": len(runs),
            "pass_count": sum(run["critic_gate"] == "PASS" for run in runs),
            "det_action_mean_across_seeds": means.mean(axis=0).tolist(),
            "det_action_mean_between_seed_sd": means.std(axis=0).tolist(),
        },
        "interpretation": (
            "diagnostic random-split validation only; never replaces the frozen "
            "online ep_0100 policy and is not physical validation"),
    }
    out_json, out_md = Path(args.out_json), Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    out_md.write_text(render_markdown(report))
    if args.out_plot:
        plot_path = Path(args.out_plot)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        save_plot(log_rows, runs, plot_path)
    print(render_markdown(report))
    print(f"[json] {out_json}\n[md] {out_md}")
    if args.out_plot:
        print(f"[plot] {args.out_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
