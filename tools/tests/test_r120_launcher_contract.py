#!/usr/bin/env python3
"""R120 수집 launcher 의 계약을 hardware-free 로 검증한다.

계약 (2026-08-24 사용자 결정)
  120 trial **전량 무작위**(정책 행동 0회) + **수집 중 online update 0회** + 오프라인 학습.
  x±0.04 / y±0.06 / mass±2.0, 현행 RMS 보상, fresh path, resume=false.

왜 warmup 만으로 부족한가
  `_do_sac_updates()` 는 `updates_per_step` 회 돌고
  `len(buffer) < max(batch_size, learning_starts)` 일 때만 조기 반환한다 —
  **`warmup_steps` 와 완전히 독립**이다. warmup=120 은 *행동*만 무작위로 만들고 학습은 돈다.
  그래서 두 레버(`updates_per_step=0`, `learning_starts>ss_n_trials`)를 함께 걸고
  `--check` 가 **양쪽을** 검증해야 한다.

검사 항목:
  1. 스크립트가 R120 값을 갖는다 (warmup>=trials, updates_per_step=0, learning_starts>trials)
  2. 두 레버를 노드에 실제로 전달한다
  3. `--check` 가 정책 0회·학습 0회를 **출력**한다
  4. 계약을 깨는 값이면 `--check` 가 **실패**한다 (fail-closed, 4경우)
  5. 폐기된 O100 launcher 가 그 사실과 대체 스크립트를 알린다
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
R120 = os.path.join(PROJ, "scripts", "s2_collect_sitea_r120.sh")
O100 = os.path.join(PROJ, "scripts", "s2_collect_sitea_online100.sh")

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def var(src: str, name: str):
    m = re.search(rf"^{name}=([0-9.]+)", src, re.M)
    return float(m.group(1)) if m else None


def run_check(path: str, session: str, env_over: dict | None = None):
    env = dict(os.environ)
    if env_over:
        env.update(env_over)
    return subprocess.run(["bash", path, "--check", session],
                          capture_output=True, text=True, env=env)


def main() -> int:
    src = open(R120).read()

    print("1) 스크립트가 R120 값을 갖는다")
    w, n = var(src, "WARMUP"), var(src, "N_TRIALS")
    ups, ls = var(src, "UPDATES_PER_STEP"), var(src, "LEARNING_STARTS")
    check(n == 120, "N_TRIALS = 120", f"{n}")
    check(w is not None and n is not None and w >= n,
          "WARMUP >= N_TRIALS → 정책 행동 0회", f"{w} >= {n}")
    check(ups == 0, "UPDATES_PER_STEP = 0", f"{ups}")
    check(ls is not None and n is not None and ls > n,
          "LEARNING_STARTS > N_TRIALS", f"{ls} > {n}")
    check(var(src, "X_HALF") == 0.04 and var(src, "Y_HALF") == 0.06,
          "x±0.04 / y±0.06 유지")

    print("\n2) 두 레버를 노드에 실제로 전달한다")
    check("-p updates_per_step:=" in src, "updates_per_step 전달")
    check("-p learning_starts:=" in src, "learning_starts 전달")
    check("-p warmup_steps:=" in src, "warmup_steps 전달")

    print("\n3) --check 가 정책 0회·학습 0회를 출력한다")
    with tempfile.TemporaryDirectory() as td:
        r = run_check(R120, os.path.join(td, "r120_probe"))
        out = r.stdout + r.stderr
        check("정책 행동 0회" in out, "'정책 행동 0회' 표시")
        check("online update = 0회" in out or "학습 0회" in out, "'학습 0회' 표시")
        check("offline_after_collection" in out, "학습 단계 표시")
        check("노드가 그 네 게이트로 실제 분기함을 소스에서 확인" in out,
              "노드 소스 게이트 확인 단계 통과")
        # 설치본 미반영이면 여기서 FAIL 하는 것이 정상이다
        check("ss_delta_y_range" in out or r.returncode == 0,
              "설치본 미반영은 의도된 FAIL 로 보고된다", f"rc={r.returncode}")

    print("\n4) 계약을 깨면 --check 가 실패한다 (fail-closed)")
    cases = [
        ("WARMUP=119", "warmup < trials"),
        ("UPDATES_PER_STEP=1", "updates_per_step != 0"),
        ("LEARNING_STARTS=100", "learning_starts <= trials"),
        ("Y_HALF=0.6", "단위 착오 y=0.6"),
    ]
    with tempfile.TemporaryDirectory() as td:
        for repl, label in cases:
            k, v = repl.split("=")
            bad = re.sub(rf"^{k}=[0-9.]+", f"{k}={v}", src, count=1, flags=re.M)
            bp = os.path.join(td, f"bad_{k}.sh")
            open(bp, "w").write(bad)
            rb = run_check(bp, os.path.join(td, f"s_{k}"))
            out = rb.stdout + rb.stderr
            # 설치본 FAIL 보다 **먼저** 계약 FAIL 이 나야 한다
            early = "설치본에" not in out
            check(rb.returncode != 0 and early,
                  f"{label} → 계약 단계에서 FAIL", f"rc={rb.returncode}")

    print("\n5) 폐기된 O100 launcher 가 대체 스크립트를 알린다")
    o = open(O100).read()
    check("폐기" in o, "O100 에 폐기 표시")
    check("s2_collect_sitea_r120.sh" in o, "대체 스크립트 경로 명시")
    with tempfile.TemporaryDirectory() as td:
        ro = run_check(O100, os.path.join(td, "o100_probe"))
        check("s2_collect_sitea_r120.sh" in (ro.stdout + ro.stderr),
              "--check 출력에도 대체 경로가 보인다")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_r120_launcher_contract")
    sys.exit(main())
