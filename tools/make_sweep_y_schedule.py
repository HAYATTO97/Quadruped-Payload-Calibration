#!/usr/bin/env python3
"""offset_y sweep 스케줄 생성 — 조건 B 용 GP 자료를 사전 고정 설계로 모은다.

왜 필요한가 (worklog 2026-08-20 참조): 08-10 수집은 첫 32 step 만 무작위였고 이후 온라인
정책이 탐색을 좁혔다. 마지막 1/3 에서 offset_y sd 가 0.044→0.029 로 줄고 양수 쪽이 잘려
설계가 y<-0.04 쪽으로 쏠렸다(45개 vs 최적점 근방 20개). 2차항이 유의해(t=+2.81) 적합이
과대표집 구간에 끌렸다. 이 스케줄은 **정책 개입 없이** 수준을 균등 배치하고, 블록마다
순서를 섞어 시간·배터리 교란이 수준과 공선이 되지 않게 한다.

x 와 declared mass 는 조건 A 와 동일하게 고정한다 (y 축 단독 비교).

  python3 tools/make_sweep_y_schedule.py --levels 10 --blocks 10
"""

import argparse
import hashlib
import json
import os
import random
import sys


def build(levels, blocks, seed):
    """블록마다 수준 순서를 섞는다. 각 수준이 각 블록에 정확히 1회 등장한다."""
    rng = random.Random(seed)
    schedule = []
    for _ in range(blocks):
        order = list(range(len(levels)))
        rng.shuffle(order)
        schedule.extend(f"Y{i}" for i in order)
    return schedule


def verify(schedule, levels, blocks):
    n = len(levels)
    if len(schedule) != n * blocks:
        raise ValueError(f"칸 수가 {len(schedule)} — {n * blocks} 이어야 한다")
    for b in range(blocks):
        block = schedule[b * n:(b + 1) * n]
        if sorted(block) != sorted(f"Y{i}" for i in range(n)):
            raise ValueError(f"블록 {b + 1} 에 수준이 정확히 한 번씩 오지 않는다: {block}")
    counts = {f"Y{i}": schedule.count(f"Y{i}") for i in range(n)}
    if set(counts.values()) != {blocks}:
        raise ValueError(f"수준별 등장 횟수가 균등하지 않다: {counts}")
    # 같은 수준이 연속으로 두 번 나오면 정착·이력 효과가 섞인다 — 경고만 한다
    runs = sum(1 for a, b in zip(schedule, schedule[1:]) if a == b)
    return {"slots": len(schedule), "per_level": blocks,
            "adjacent_repeats": runs}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, default=10)
    ap.add_argument("--y-min", type=float, default=-0.06)
    ap.add_argument("--y-max", type=float, default=0.03)
    ap.add_argument("--levels-list", default="",
                    help="쉼표로 수준을 직접 지정 (예: -0.06,-0.05,...). "
                         "주면 --levels/--y-min/--y-max 를 무시한다")
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20260820)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--allow-risky", action="store_true",
                    help="폐기 위험 수준을 허용한다 (기본은 거부)")
    args = ap.parse_args()

    if args.levels_list.strip():
        levels = [round(float(v), 4) for v in args.levels_list.split(",") if v.strip()]
        if len(levels) != len(set(levels)):
            sys.exit("--levels-list 에 중복 값이 있다")
        if len(levels) < 2:
            sys.exit("--levels-list 는 2개 이상")
    else:
        if args.levels < 2:
            sys.exit("--levels 는 2 이상")
        step = (args.y_max - args.y_min) / (args.levels - 1)
        levels = [round(args.y_min + i * step, 4) for i in range(args.levels)]
    # 안전 게이트: 예상 |d_lateral| 이 한계에 근접하는 수준은 거부한다.
    # 08-10 실측에서 y>=+0.05 는 전부 폐기됐다 (d_lat_mean 0.54~0.62, 한계 0.5).
    # 계수는 08-20 실측 회귀 (bias = -3.338*y - 0.0703), 잔차 sd 0.028.
    risky = [y for y in levels if abs(-3.338 * y - 0.0703) > 0.22]
    if risky and not args.allow_risky:
        sys.exit(f"예상 |bias| 가 0.22 m 를 넘는 수준이 있다: {risky}\n"
                 "  08-10 에서 y>=+0.05 는 전부 폐기됐다 (한계 max_d_lateral_m=0.5).\n"
                 "  범위를 좁히거나 --allow-risky 로 명시적으로 허용할 것")
    schedule = build(levels, args.blocks, args.seed)
    stats = verify(schedule, levels, args.blocks)

    payload = {
        "schema": "payload_rl.sweep_y_schedule.v1",
        "levels": levels, "blocks": args.blocks, "seed": args.seed,
        "predicted_abs_bias": {str(y): round(abs(-3.338 * y - 0.0703), 4)
                               for y in levels},
        "risk_model": "bias = -3.338*y - 0.0703 (08-20 실측 n=53), resid sd 0.028",
        "schedule": schedule, **stats,
    }
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    payload["schedule_sha256"] = digest

    print("ss_eval_sweep_y:=" + json.dumps(levels))
    print("ss_eval_schedule:=" + ",".join(schedule))
    print(json.dumps({k: payload[k] for k in
                      ("levels", "blocks", "slots", "per_level",
                       "adjacent_repeats", "schedule_sha256")},
                     ensure_ascii=False, indent=2))
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        path = os.path.join(args.out_dir, f"sweep_y_{args.levels}x{args.blocks}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
