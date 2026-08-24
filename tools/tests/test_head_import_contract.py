#!/usr/bin/env python3
"""**커밋된 트리(HEAD)만으로 패키지가 성립하는지** 정적으로 검증한다.

왜 필요한가 (2026-08-24):
  `b23a493` 이 혼합 파일 `sac_calibrator.py` 를 **경로 단위**로 stage 해서, 아직 커밋되지
  않은 모듈에 의존하는 코드를 커밋해 버렸다. 결과:
    - `from payload_rl.lidar_wall_guard import ...` → 그 파일이 HEAD 에 없다 (ModuleNotFoundError)
    - `make_stationary_mdp(delta_x_range=...)` → HEAD 의 서명은 그 인자를 안 받는다 (TypeError)
  둘 다 fresh checkout 에서만 드러나고 dirty worktree 에서는 **보이지 않는다.**
  ROS 없이도 잡을 수 있는 검사이므로 회귀로 고정한다.

검사 항목:
  1. HEAD 의 `payload_rl` 모듈들이 import 하는 `payload_rl.*` 가 전부 HEAD 에 존재한다
  2. HEAD 의 `make_stationary_mdp(...)` 호출 키워드가 HEAD 의 서명에 전부 있다
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def git(*a: str) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout


def head_files() -> set[str]:
    return set(git("ls-tree", "-r", "--name-only", "HEAD").split())


def head_read(path: str) -> str:
    return git("show", f"HEAD:{path}")


def main() -> int:
    files = head_files()
    mods = sorted(f for f in files
                  if f.startswith("payload_rl/payload_rl/") and f.endswith(".py"))
    present = {f.split("/")[-1][:-3] for f in mods}
    check(bool(mods), "HEAD 에 payload_rl 모듈이 있다", f"{len(mods)}개")

    print("\n1) payload_rl.* import 가 HEAD 안에서 해결되는가")
    missing: list[str] = []
    for f in mods:
        src = head_read(f)
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            check(False, f"{f} 파싱", str(e)); continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module and \
                    node.module.startswith("payload_rl."):
                names.append(node.module.split(".", 1)[1].split(".")[0])
            elif isinstance(node, ast.Import):
                for al in node.names:
                    if al.name.startswith("payload_rl."):
                        names.append(al.name.split(".", 1)[1].split(".")[0])
            for n in names:
                if n not in present:
                    missing.append(f"{f}:{node.lineno} → payload_rl.{n}")
    check(not missing, "미해결 payload_rl import 없음",
          "; ".join(missing[:4]) + (f" (총 {len(missing)})" if len(missing) > 4 else ""))

    print("\n2) make_stationary_mdp 호출 키워드가 HEAD 서명에 있는가")
    mdp_path = "payload_rl/payload_rl/mdp.py"
    if mdp_path not in files:
        check(False, "HEAD 에 mdp.py 가 있다")
    else:
        sig_src = head_read(mdp_path)
        m = re.search(r"def make_stationary_mdp\((.*?)\)\s*->", sig_src, re.S)
        check(m is not None, "make_stationary_mdp 서명을 찾았다")
        params = set(re.findall(r"(\w+)\s*[:=]", m.group(1))) if m else set()
        bad: list[str] = []
        for f in mods:
            src = head_read(f)
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and \
                        getattr(node.func, "attr", getattr(node.func, "id", None)) \
                        == "make_stationary_mdp":
                    for kw in node.keywords:
                        if kw.arg and kw.arg not in params:
                            bad.append(f"{f}:{node.lineno} → {kw.arg}")
        check(not bad, "서명에 없는 키워드 인자 없음", "; ".join(bad[:4]))

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_head_import_contract")
    sys.exit(main())
