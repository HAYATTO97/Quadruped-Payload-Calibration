#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v2 replay buffer.

v1 (`payload_rl.replay_buffer.ReplayBuffer`) 은 그대로 두고 별도 schema 로 저장한다.
v1 npz 를 읽을 수 있어야 하므로 `load_v1_arrays()` 로 호환 경로를 제공한다.

한 번만 수집한 자료로 두 목적을 모두 학습하기 위해(worklog 2026-08-20 14:28/14:53)
zero next_state 가 아니라 **실제 next_state** 와 `sequence_done` 을 저장한다:
  - 주 분석: done=sequence_done, gamma>0 인 sequence MDP
  - 기준선 : 모든 transition 을 effective done=true, gamma=0 인 horizon-1 bandit
true mass 와 참외 ID 는 metadata 로만 남기고 정책 상태에는 넣지 않는다.
"""

from dataclasses import dataclass, field, asdict
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

SCHEMA = "payload_rl.melon_replay_buffer.v2"
V1_KEYS = ("states", "actions", "rewards", "next_states", "dones", "d_laterals")


class BufferSchemaError(ValueError):
    pass


@dataclass
class MelonTransition:
    """완성된 transition 하나. pending 단계에서는 next_* 가 아직 없다."""
    raw_state: np.ndarray                  # (35,)
    selected_policy_state: np.ndarray      # (F,)
    policy_action_delta_y: float
    physical_delta_3d: Tuple[float, float, float]
    reward: float
    actual_next_raw_state: np.ndarray      # (35,)
    actual_next_policy_state: np.ndarray   # (F,)
    sequence_done: bool
    sequence_id: int
    step_idx: int
    trial_uid: int
    pre_y: float
    post_y: float
    behavior_target_y: float
    success: bool
    reason: str
    schedule_sha256: str
    d_lateral: float = 0.0
    raw_reward: float = float("nan")       # clipping 전 원본 (없으면 reward 와 동일)
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if self.raw_reward != self.raw_reward:      # NaN → 미지정
            self.raw_reward = float(self.reward)
        if np.asarray(self.raw_state).shape != (35,):
            raise BufferSchemaError("raw_state 는 35D 여야 한다")
        if np.asarray(self.actual_next_raw_state).shape != (35,):
            raise BufferSchemaError("actual_next_raw_state 는 35D 여야 한다")
        if len(self.physical_delta_3d) != 3:
            raise BufferSchemaError("physical_delta_3d 는 3개 값이어야 한다")
        if self.physical_delta_3d[0] != 0.0 or self.physical_delta_3d[2] != 0.0:
            raise BufferSchemaError(
                f"참외 모드는 x/mass delta 가 항상 0 이어야 한다: {self.physical_delta_3d}")


class MelonReplayBufferV2:
    """append-only 저장. 학습은 grouped split 이라 순환 덮어쓰기를 쓰지 않는다."""

    def __init__(self, policy_state_dim: int, schedule_sha256: str = ""):
        self.policy_state_dim = int(policy_state_dim)
        self.schedule_sha256 = schedule_sha256
        self._rows: List[MelonTransition] = []

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def rows(self) -> Tuple[MelonTransition, ...]:
        return tuple(self._rows)

    def push(self, transition: MelonTransition) -> None:
        if np.asarray(transition.selected_policy_state).shape != (self.policy_state_dim,):
            raise BufferSchemaError(
                f"policy state 차원이 {np.asarray(transition.selected_policy_state).shape} "
                f"— ({self.policy_state_dim},) 이어야 한다")
        if self.schedule_sha256 and transition.schedule_sha256 != self.schedule_sha256:
            raise BufferSchemaError(
                f"schedule hash 불일치: buffer {self.schedule_sha256[:12]} vs "
                f"transition {transition.schedule_sha256[:12]}")
        self._rows.append(transition)

    # ── 배열 뷰 ──────────────────────────────────────────────────────────
    def arrays(self) -> Dict[str, np.ndarray]:
        n = len(self._rows)
        if n == 0:
            raise BufferSchemaError("빈 buffer 는 저장하지 않는다")
        out = {
            "raw_state": np.stack([r.raw_state for r in self._rows]).astype(np.float32),
            "selected_policy_state": np.stack(
                [r.selected_policy_state for r in self._rows]).astype(np.float32),
            "policy_action_delta_y": np.array(
                [r.policy_action_delta_y for r in self._rows], dtype=np.float32)[:, None],
            "physical_delta_3d": np.array(
                [r.physical_delta_3d for r in self._rows], dtype=np.float32),
            "reward": np.array([r.reward for r in self._rows], dtype=np.float32),
            "raw_reward": np.array([r.raw_reward for r in self._rows], dtype=np.float32),
            "actual_next_raw_state": np.stack(
                [r.actual_next_raw_state for r in self._rows]).astype(np.float32),
            "actual_next_policy_state": np.stack(
                [r.actual_next_policy_state for r in self._rows]).astype(np.float32),
            "sequence_done": np.array([r.sequence_done for r in self._rows], dtype=np.bool_),
            "sequence_id": np.array([r.sequence_id for r in self._rows], dtype=np.int64),
            "step_idx": np.array([r.step_idx for r in self._rows], dtype=np.int64),
            "trial_uid": np.array([r.trial_uid for r in self._rows], dtype=np.int64),
            "pre_y": np.array([r.pre_y for r in self._rows], dtype=np.float32),
            "post_y": np.array([r.post_y for r in self._rows], dtype=np.float32),
            "behavior_target_y": np.array(
                [r.behavior_target_y for r in self._rows], dtype=np.float32),
            "success": np.array([r.success for r in self._rows], dtype=np.bool_),
            "d_lateral": np.array([r.d_lateral for r in self._rows], dtype=np.float32),
        }
        return out

    def save(self, path: str, *, extra_manifest: Dict[str, object] | None = None) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        arrays = self.arrays()
        meta = {
            "schema": SCHEMA,
            "policy_state_dim": self.policy_state_dim,
            "schedule_sha256": self.schedule_sha256,
            "n_transitions": len(self._rows),
            "reason": [r.reason for r in self._rows],
            "metadata": [r.metadata for r in self._rows],
        }
        if extra_manifest:
            meta.update(extra_manifest)
        np.savez_compressed(path, meta_json=np.array(
            json.dumps(meta, ensure_ascii=False, sort_keys=True)), **arrays)
        return path

    @classmethod
    def load(cls, path: str) -> Tuple["MelonReplayBufferV2", Dict[str, object]]:
        data = np.load(path, allow_pickle=False)
        if "meta_json" not in data:
            raise BufferSchemaError(
                f"{path} 에 meta_json 이 없다 — v2 buffer 가 아니다. "
                "v1 npz 는 load_v1_arrays() 로 읽는다")
        meta = json.loads(str(data["meta_json"]))
        if meta.get("schema") != SCHEMA:
            raise BufferSchemaError(f"schema 가 {meta.get('schema')} — {SCHEMA} 이어야 한다")
        buffer = cls(int(meta["policy_state_dim"]), str(meta.get("schedule_sha256", "")))
        reasons = meta.get("reason") or [""] * int(meta["n_transitions"])
        metadatas = meta.get("metadata") or [{}] * int(meta["n_transitions"])
        for i in range(int(meta["n_transitions"])):
            buffer.push(MelonTransition(
                raw_state=data["raw_state"][i],
                selected_policy_state=data["selected_policy_state"][i],
                policy_action_delta_y=float(data["policy_action_delta_y"][i, 0]),
                physical_delta_3d=tuple(float(v) for v in data["physical_delta_3d"][i]),
                reward=float(data["reward"][i]),
                raw_reward=float(data["raw_reward"][i]),
                actual_next_raw_state=data["actual_next_raw_state"][i],
                actual_next_policy_state=data["actual_next_policy_state"][i],
                sequence_done=bool(data["sequence_done"][i]),
                sequence_id=int(data["sequence_id"][i]),
                step_idx=int(data["step_idx"][i]),
                trial_uid=int(data["trial_uid"][i]),
                pre_y=float(data["pre_y"][i]),
                post_y=float(data["post_y"][i]),
                behavior_target_y=float(data["behavior_target_y"][i]),
                success=bool(data["success"][i]),
                reason=str(reasons[i]),
                schedule_sha256=buffer.schedule_sha256,
                d_lateral=float(data["d_lateral"][i]),
                metadata=dict(metadatas[i]) if isinstance(metadatas[i], dict) else {}))
        return buffer, meta


class DurableTransitionLog:
    """완성된 transition 을 **append-only + fsync** 로 즉시 남긴다.

    메모리 buffer 만 들고 있다가 마지막에 save() 하면, 그 전에 프로세스가 죽으면 이미
    완성된 valid transition 을 통째로 잃는다. pending journal 은 "완성 전" 만 지켜주므로
    "완성 후 ~ 파일 저장 전" 구간을 이 로그가 메운다.

    복구는 `replay()` 로 읽어 buffer 를 다시 만든다.
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def append(self, transition: "MelonTransition") -> None:
        payload = {
            "raw_state": [float(v) for v in transition.raw_state],
            "selected_policy_state": [float(v) for v in transition.selected_policy_state],
            "policy_action_delta_y": float(transition.policy_action_delta_y),
            "physical_delta_3d": [float(v) for v in transition.physical_delta_3d],
            "reward": float(transition.reward),
            "raw_reward": float(transition.raw_reward),
            "actual_next_raw_state": [float(v) for v in transition.actual_next_raw_state],
            "actual_next_policy_state": [
                float(v) for v in transition.actual_next_policy_state],
            "sequence_done": bool(transition.sequence_done),
            "sequence_id": int(transition.sequence_id),
            "step_idx": int(transition.step_idx),
            "trial_uid": int(transition.trial_uid),
            "pre_y": float(transition.pre_y), "post_y": float(transition.post_y),
            "behavior_target_y": float(transition.behavior_target_y),
            "success": bool(transition.success), "reason": transition.reason,
            "schedule_sha256": transition.schedule_sha256,
            "d_lateral": float(transition.d_lateral),
            "metadata": transition.metadata,
        }
        with open(self.path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def replay(self, policy_state_dim: int, schedule_sha256: str = ""
               ) -> "MelonReplayBufferV2":
        buffer = MelonReplayBufferV2(policy_state_dim, schedule_sha256)
        if not os.path.exists(self.path):
            return buffer
        seen = set()
        with open(self.path, encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                key = (row["sequence_id"], row["step_idx"], row["trial_uid"])
                if key in seen:          # 중복 append 방어 (재개 시 겹칠 수 있다)
                    continue
                seen.add(key)
                buffer.push(MelonTransition(
                    raw_state=np.asarray(row["raw_state"], dtype=np.float32),
                    selected_policy_state=np.asarray(
                        row["selected_policy_state"], dtype=np.float32),
                    policy_action_delta_y=row["policy_action_delta_y"],
                    physical_delta_3d=tuple(row["physical_delta_3d"]),
                    reward=row["reward"], raw_reward=row["raw_reward"],
                    actual_next_raw_state=np.asarray(
                        row["actual_next_raw_state"], dtype=np.float32),
                    actual_next_policy_state=np.asarray(
                        row["actual_next_policy_state"], dtype=np.float32),
                    sequence_done=row["sequence_done"],
                    sequence_id=row["sequence_id"], step_idx=row["step_idx"],
                    trial_uid=row["trial_uid"], pre_y=row["pre_y"],
                    post_y=row["post_y"], behavior_target_y=row["behavior_target_y"],
                    success=row["success"], reason=row["reason"],
                    schedule_sha256=row["schedule_sha256"],
                    d_lateral=row["d_lateral"], metadata=row.get("metadata") or {}))
        return buffer


def load_v1_arrays(path: str) -> Dict[str, np.ndarray]:
    """기존 v1 buffer npz 호환 reader. Site-A 자료를 읽을 때 쓴다."""
    data = np.load(path, allow_pickle=False)
    missing = [k for k in ("states", "actions", "rewards", "next_states", "dones")
               if k not in data]
    if missing:
        raise BufferSchemaError(f"v1 buffer 에 {missing} 가 없다: {path}")
    return {k: data[k] for k in V1_KEYS if k in data}


def grouped_split(sequence_ids: Sequence[int], *, n_folds: int = 4,
                  seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """**sequence 단위** grouped split. 같은 sequence 가 양쪽에 들어가면 예외다.

    transition 단위 random split 을 쓰면 같은 sequence 의 다른 step 이 train/val 에
    나뉘어 적재량 일반화 주장이 무너진다 (worklog 2026-08-20 13:39).
    """
    ids = np.asarray(list(sequence_ids), dtype=np.int64)
    unique = np.unique(ids)
    if len(unique) < n_folds:
        raise BufferSchemaError(f"sequence 수 {len(unique)} < fold 수 {n_folds}")
    rng = np.random.RandomState(seed)
    shuffled = unique[rng.permutation(len(unique))]
    folds = np.array_split(shuffled, n_folds)
    out = []
    for fold in folds:
        val_mask = np.isin(ids, fold)
        train_rows = np.where(~val_mask)[0]
        val_rows = np.where(val_mask)[0]
        overlap = set(ids[train_rows]) & set(ids[val_rows])
        if overlap:
            raise BufferSchemaError(f"grouped split leakage: sequence {sorted(overlap)}")
        out.append((train_rows, val_rows))
    return out
