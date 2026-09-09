#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v3 registry — 새 참외 16개(M01~M16)의 3회 측정과 결정론적 무게 층화 분할(DEV 8 / TEST1 4 / TEST2 4).

계약: `results/payload_rl/docs/melon_sequence_v3_implementation_contract_20260904.md` §2 +
amendment `melon_sequence_v3_amendment_20260908.md` §2 (사용자 확정 2026-09-08 15:08: 그룹화 A).

- 과거 8개 registry(`melon_protocol.py`, ID 1..8)는 **재사용하지 않는다**. 이 모듈은 별도 schema 다.
- 저울 식별자·단위(g)·분해능·영점 확인 시각을 기록한다.
- 개체마다 triplicate(3회) 측정을 **round** 단위로 보존한다. 한 round 의 범위(max−min)가
  `2 × resolution_g` 를 넘으면 그 round 는 채택하지 않고 다음 round 를 본다. 이전 측정은 지우지 않는다.
  채택 round 인덱스와 중앙값을 남긴다. 채택 가능한 round 가 없으면 fail-closed.
- 유한·양수·ID 유일성·16개 완전성을 검증한다.
- 분할(amendment §2, A 안): 채택 중앙값 오름차순(동률 ID 순) → 연속 4개씩 4층 → 층별 고정 seed 순열로
  DEV 2 · TEST1 1 · TEST2 1. 16 ID 정확히 1회·8/4/4·층별 2/1/1 을 검사(fail-closed). 사람이 질량을 보고 고르지 않는다.
  층화는 개별 질량 분포 차이를 줄이는 장치이며 군 간 총질량·경로 동일을 보장하지 않는다(실측 요약을 manifest 에 보고).

이 모듈은 질량값을 **만들지 않는다**. 실측 파일이 없으면 어떤 기본값도 제공하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import random
import statistics
from typing import Dict, List, Mapping, Sequence, Tuple

SCHEMA = "payload_rl.melon_registry.v3"
SPLIT_SCHEMA = "payload_rl.melon_split.v3"
SPLIT_ALGORITHM = "four_strata_by_mass_2dev_1test1_1test2_v1"
SPLIT_SEED_DEFAULT = 20260903            # 사용자 확정(09-03): 분할 seed (amendment 에서도 유지)
MELON_IDS: Tuple[str, ...] = tuple(f"M{i:02d}" for i in range(1, 17))
N_MELONS = 16
N_STRATA = 4
STRATUM_SIZE = 4
N_DEV_PER_STRATUM, N_TEST1_PER_STRATUM, N_TEST2_PER_STRATUM = 2, 1, 1
DEV_COUNT, TEST1_COUNT, TEST2_COUNT = 8, 4, 4
ROLE_NONE = "none"
TRIPLICATE = 3
MASS_UNIT = "g"


class RegistryError(ValueError):
    """registry/분할 계약 위반. 수집·schedule 생성을 시작하지 않는다."""


def canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_positive(value, what: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"{what}: 숫자가 아니다 ({value!r})") from exc
    if not math.isfinite(v) or v <= 0:
        raise RegistryError(f"{what}: 유한한 양수여야 한다 ({value!r})")
    return v


@dataclass(frozen=True)
class ScaleMeta:
    scale_id: str
    unit: str
    resolution_g: float
    zero_check_time: str

    def __post_init__(self):
        if not self.scale_id:
            raise RegistryError("scale.scale_id 가 비어 있다")
        if self.unit != MASS_UNIT:
            raise RegistryError(f"scale.unit 은 '{MASS_UNIT}' 이어야 한다 ({self.unit!r})")
        _finite_positive(self.resolution_g, "scale.resolution_g")
        if not self.zero_check_time:
            raise RegistryError("scale.zero_check_time(영점 확인 시각) 이 비어 있다")


@dataclass(frozen=True)
class MelonRecord:
    melon_id: str
    rounds: Tuple[Tuple[float, ...], ...]     # 모든 triplicate 원값 (삭제 금지)
    adopted_round: int                        # 0-based 채택 round
    mass_g: float                             # 채택 round 의 중앙값

    def as_dict(self) -> Dict[str, object]:
        return {"melon_id": self.melon_id, "rounds": [list(r) for r in self.rounds],
                "adopted_round": self.adopted_round, "mass_g": self.mass_g}


def adopt_round(rounds: Sequence[Sequence[float]], resolution_g: float,
                melon_id: str) -> Tuple[int, float]:
    """채택 round = 범위가 2×분해능 이하인 **첫** round. 없으면 fail-closed."""
    if not rounds:
        raise RegistryError(f"{melon_id}: 측정 round 가 없다")
    limit = 2.0 * float(resolution_g)
    for idx, rnd in enumerate(rounds):
        vals = [_finite_positive(v, f"{melon_id} round {idx}") for v in rnd]
        if len(vals) != TRIPLICATE:
            raise RegistryError(f"{melon_id} round {idx}: {TRIPLICATE}회 측정이어야 한다 ({len(vals)}회)")
        if max(vals) - min(vals) <= limit + 1e-12:
            return idx, float(statistics.median(vals))
    raise RegistryError(
        f"{melon_id}: 어느 round 도 범위 ≤ 2×resolution({limit:.3g} g) 을 만족하지 않는다 — "
        "새 triplicate 를 추가해야 한다 (기존 측정 삭제 금지)")


@dataclass(frozen=True)
class RegistryV3:
    scale: ScaleMeta
    melons: Mapping[str, MelonRecord]
    source_path: str
    source_sha256: str
    note: str = ""

    def mass_g(self, ids: Sequence[str]) -> float:
        return round(sum(self.melons[str(i)].mass_g for i in ids), 6)

    def as_dict(self) -> Dict[str, object]:
        return {"schema": SCHEMA, "scale": self.scale.__dict__,
                "melons": {k: v.as_dict() for k, v in self.melons.items()},
                "source_path": self.source_path, "source_sha256": self.source_sha256,
                "note": self.note}


def parse_registry_v3(raw: Mapping[str, object], *, source_path: str = "",
                      source_sha256: str = "") -> RegistryV3:
    if raw.get("schema") != SCHEMA:
        raise RegistryError(f"registry schema 가 {raw.get('schema')!r} — {SCHEMA} 이어야 한다")
    scale_raw = raw.get("scale") or {}
    scale = ScaleMeta(scale_id=str(scale_raw.get("scale_id", "")),
                      unit=str(scale_raw.get("unit", "")),
                      resolution_g=scale_raw.get("resolution_g"),
                      zero_check_time=str(scale_raw.get("zero_check_time", "")))
    melons_raw = raw.get("melons")
    if not isinstance(melons_raw, dict):
        raise RegistryError("melons 는 {ID: {rounds: [[a,b,c], ...]}} 사전이어야 한다")
    ids = tuple(melons_raw.keys())
    if len(set(ids)) != len(ids):
        raise RegistryError("참외 ID 가 중복됐다")
    missing = sorted(set(MELON_IDS) - set(ids))
    extra = sorted(set(ids) - set(MELON_IDS))
    if missing or extra:
        raise RegistryError(f"참외 ID 가 M01~M16 정확히 16개여야 한다 — 누락 {missing}, 초과 {extra}")
    melons: Dict[str, MelonRecord] = {}
    for mid in MELON_IDS:
        entry = melons_raw[mid] or {}
        rounds_raw = entry.get("rounds")
        if not isinstance(rounds_raw, list) or not rounds_raw:
            raise RegistryError(f"{mid}: rounds 가 비어 있다")
        rounds = tuple(tuple(float(_finite_positive(v, f"{mid}")) for v in rnd) for rnd in rounds_raw)
        adopted, median = adopt_round(rounds, scale.resolution_g, mid)
        melons[mid] = MelonRecord(melon_id=mid, rounds=rounds, adopted_round=adopted, mass_g=median)
    return RegistryV3(scale=scale, melons=melons, source_path=source_path,
                      source_sha256=source_sha256, note=str(raw.get("note", "")))


def load_registry_v3(path: str) -> RegistryV3:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return parse_registry_v3(raw, source_path=path, source_sha256=sha256_file(path))


# ── 분할 (amendment §2, A 안) ──────────────────────────────────────────────────
@dataclass(frozen=True)
class SplitV3:
    dev_ids: Tuple[str, ...]          # DEV 8 (학습)
    test1_ids: Tuple[str, ...]        # TEST1 4 (MIXED·UNSEEN 공유)
    test2_ids: Tuple[str, ...]        # TEST2 4 (UNSEEN 전용)
    strata: Tuple[Tuple[str, ...], ...]   # 질량 오름차순 4층 × 4개
    seed: int
    algorithm: str
    registry_sha256: str
    mass_summary: Dict[str, object] = field(default_factory=dict)

    @property
    def unseen_ids(self) -> Tuple[str, ...]:
        """UNSEEN 군 개체 = TEST1 + TEST2 (정렬)."""
        return tuple(sorted(self.test1_ids + self.test2_ids))

    @property
    def mixed_ids(self) -> Tuple[str, ...]:
        """MIXED 군 개체 = DEV + TEST1 (정렬)."""
        return tuple(sorted(self.dev_ids + self.test1_ids))

    def role_of(self, melon_id: str) -> str:
        if melon_id in self.dev_ids:
            return "DEV"
        if melon_id in self.test1_ids:
            return "TEST1"
        if melon_id in self.test2_ids:
            return "TEST2"
        return ROLE_NONE

    def manifest(self) -> Dict[str, object]:
        body = {"schema": SPLIT_SCHEMA, "algorithm": self.algorithm, "seed": self.seed,
                "registry_sha256": self.registry_sha256,
                "strata": [list(st) for st in self.strata],
                "dev_ids": list(self.dev_ids), "test1_ids": list(self.test1_ids), "test2_ids": list(self.test2_ids),
                "mass_summary": self.mass_summary,
                "note": "층화는 개별 질량 분포 차이를 줄인다; 군 간 총질량·누적 경로 동일을 보장하지 않는다"}
        body["split_sha256"] = canonical_sha256({k: v for k, v in body.items()})
        return body


def _check_split(dev, test1, test2, strata) -> None:
    ids = list(dev) + list(test1) + list(test2)
    if len(ids) != N_MELONS or set(ids) != set(MELON_IDS):
        raise RegistryError("분할이 16 ID 를 정확히 1회씩 덮지 않는다 (fail-closed)")
    if (len(dev), len(test1), len(test2)) != (DEV_COUNT, TEST1_COUNT, TEST2_COUNT):
        raise RegistryError(f"역할 수가 {DEV_COUNT}/{TEST1_COUNT}/{TEST2_COUNT} 가 아니다")
    for st in strata:
        if (len(set(st) & set(dev)), len(set(st) & set(test1)), len(set(st) & set(test2))) != \
                (N_DEV_PER_STRATUM, N_TEST1_PER_STRATUM, N_TEST2_PER_STRATUM):
            raise RegistryError(f"층 {st} 의 배정이 {N_DEV_PER_STRATUM}/{N_TEST1_PER_STRATUM}/{N_TEST2_PER_STRATUM} 가 아니다")


def split_stratified(reg: RegistryV3, seed: int = SPLIT_SEED_DEFAULT) -> SplitV3:
    """질량 오름차순(동률 ID 순) → 연속 4개씩 4층 → 층별 seed 순열로 DEV 2 · TEST1 1 · TEST2 1. 사람 선택 없음."""
    if len(reg.melons) != N_MELONS:
        raise RegistryError(f"registry 참외 수 {len(reg.melons)} != {N_MELONS}")
    ordered = sorted(reg.melons.values(), key=lambda m: (m.mass_g, m.melon_id))
    strata = tuple(tuple(m.melon_id for m in ordered[k * STRATUM_SIZE:(k + 1) * STRATUM_SIZE]) for k in range(N_STRATA))
    rng = random.Random(int(seed))
    dev: List[str] = []
    test1: List[str] = []
    test2: List[str] = []
    for st in strata:
        perm = list(st)
        rng.shuffle(perm)
        dev.extend(perm[:N_DEV_PER_STRATUM])
        test1.extend(perm[N_DEV_PER_STRATUM:N_DEV_PER_STRATUM + N_TEST1_PER_STRATUM])
        test2.extend(perm[N_DEV_PER_STRATUM + N_TEST1_PER_STRATUM:])
    dev_t, t1_t, t2_t = tuple(sorted(dev)), tuple(sorted(test1)), tuple(sorted(test2))
    _check_split(dev_t, t1_t, t2_t, strata)

    def summ(ids):
        vals = [reg.melons[i].mass_g for i in ids]
        return {"n": len(vals), "min_g": min(vals), "max_g": max(vals),
                "sum_g": round(sum(vals), 6), "median_g": statistics.median(vals)}
    reg_sha = reg.source_sha256 or canonical_sha256(reg.as_dict())
    bounds = [[reg.melons[st[0]].mass_g, reg.melons[st[-1]].mass_g] for st in strata]
    return SplitV3(dev_ids=dev_t, test1_ids=t1_t, test2_ids=t2_t, strata=strata,
                   seed=int(seed), algorithm=SPLIT_ALGORITHM, registry_sha256=reg_sha,
                   mass_summary={"dev": summ(dev_t), "test1": summ(t1_t), "test2": summ(t2_t),
                                 "unseen": summ(t1_t + t2_t), "mixed": summ(dev_t + t1_t), "all": summ(MELON_IDS),
                                 "dev_total_added_g": summ(dev_t)["sum_g"], "strata_bounds_g": bounds})


def verify_split_manifest(manifest: Mapping[str, object], reg: RegistryV3) -> SplitV3:
    """저장된 split manifest 가 registry·알고리즘·seed 로 재생산되는지 확인한다(stale/변조 방지)."""
    if manifest.get("schema") != SPLIT_SCHEMA:
        raise RegistryError(f"split schema 가 {manifest.get('schema')!r}")
    if manifest.get("algorithm") != SPLIT_ALGORITHM:
        raise RegistryError(f"split algorithm 이 {manifest.get('algorithm')!r} — {SPLIT_ALGORITHM} 이어야 한다 "
                            "(구 10/6 분할 manifest 는 amendment 2026-09-08 이후 사용하지 않는다)")
    reg_sha = reg.source_sha256 or canonical_sha256(reg.as_dict())
    if manifest.get("registry_sha256") != reg_sha:
        raise RegistryError("split manifest 의 registry_sha256 이 현재 registry 와 다르다 (stale)")
    body = {k: v for k, v in manifest.items() if k != "split_sha256"}
    if canonical_sha256(body) != manifest.get("split_sha256"):
        raise RegistryError("split manifest 본문의 hash 가 split_sha256 과 다르다 — 변조/부분 수정")
    fresh = split_stratified(reg, int(manifest.get("seed", -1)))
    fm = fresh.manifest()
    if fm["split_sha256"] != manifest.get("split_sha256") or \
            any(list(getattr(fresh, k)) != list(manifest.get(k, [])) for k in ("dev_ids", "test1_ids", "test2_ids")):
        raise RegistryError("split 이 registry·seed·알고리즘으로 재생산되지 않는다 — stale 또는 변조")
    return fresh


def registry_template() -> Dict[str, object]:
    """사람이 채울 빈 템플릿. 질량은 비어 있고, 채우지 않으면 load 가 거부한다."""
    return {"schema": SCHEMA,
            "scale": {"scale_id": "", "unit": MASS_UNIT, "resolution_g": None, "zero_check_time": ""},
            "melons": {mid: {"rounds": []} for mid in MELON_IDS},
            "note": "각 개체 3회 측정 원값을 rounds 에 [[a,b,c]] 로. 범위 > 2×resolution 이면 round 추가"}
