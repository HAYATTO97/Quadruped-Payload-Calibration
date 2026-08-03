#!/usr/bin/env python3
"""lidar_room_node 의 기록 파일 정책 검증 — 실제 노드를 띄워서 확인한다.

**정책** (2026-08-03 확정): 노드는 켜면 항상 CSV 를 쓴다. 07-31 에 "안 켠 실수" 로
채택 기준 판정 데이터(유효율 100%·y sd 0.230cm·yaw sd 0.195°)를 통째로 잃었고,
그 측정은 지금 worklog 의 숫자로만 존재한다. 대신 **이름이 내용을 말하게** 한다:

  --tag 있음  →  lidar_room_<ts>_<tag>.csv     (운영자가 실험이라고 선언)
  --tag 없음  →  lidar_room_<ts>_idle.csv
                 → 실제 trial 행이 처음 나오면 `_idle` 을 떼고 이름을 바꾼다

여기서 확인하는 것:
  1. 시작 시 이름 (_idle / _tag) 과 사이드카 생성
  2. `_is_trial` 판정 — 빈칸·trial 0/0 은 유휴, trial N/M·ep N 은 실험
  3. 이름 변경이 실제로 일어나고, **열린 fd 가 바뀐 이름을 계속 쓴다**
  4. 이름 변경은 딱 한 번 (다시 유휴로 돌아가도 되돌리지 않는다)
  5. --tag 로 연 파일은 이름을 안 바꾼다
  6. 사이드카 JSON 이 유효하고 기동 인자를 담는다
  7. 강제 종료로 close() 를 못 불러도 이름은 남는다 (rename 이 이미 디스크에 반영)
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import rclpy                                                      # noqa: E402
from lidar_room_node import LidarRoomNode, parse_args             # noqa: E402

fails = []


def check(name, cond, extra=None):
    print(f"   {'OK  ' if cond else 'FAIL'} {name}"
          + (f"   [{extra}]" if extra is not None else ""))
    if not cond:
        fails.append(name)


def make_node(td, extra=()):
    a = parse_args(["--fit", "0,90", "--exclude", "none",
                    "--log-dir", td, *extra])
    return LidarRoomNode(a)


def base(p):
    return os.path.basename(p)


def main():
    rclpy.init()
    try:
        with tempfile.TemporaryDirectory() as td:
            print("\n1) 시작 이름 + 사이드카")
            n = make_node(td)
            check("CSV 가 _idle 로 열림", base(n._csv_path).endswith("_idle.csv"),
                  base(n._csv_path))
            check("사이드카가 같은 이름", base(n._meta_path).endswith("_idle.json"),
                  base(n._meta_path))
            check("두 파일 다 존재", os.path.exists(n._csv_path)
                  and os.path.exists(n._meta_path))
            check("헤더에 fsm 컬럼", "fsm_state,fsm_label"
                  in open(n._csv_path).readline())

            print("\n2) _is_trial 판정")
            cases = [("", False), ("trial 0/0", False), ("trial 0/54", False),
                     ("trial 1/54", True), ("trial 7/54", True), ("ep 12", True)]
            for lb, want in cases:
                n._fsm_label = lb
                check(f"{lb!r} → {want}", n._is_trial() is want)

            print("\n3) 이름 변경 + fd 연속성")
            n._fsm_label = ""
            n._csv.write("유휴행\n")
            old = n._csv_path
            n._fsm_label = "trial 3/54"
            n._maybe_promote()
            check("_idle 이 빠짐", not base(n._csv_path).endswith("_idle.csv"),
                  base(n._csv_path))
            check("옛 이름은 사라짐", not os.path.exists(old))
            check("사이드카도 같이 바뀜", os.path.exists(n._meta_path)
                  and not base(n._meta_path).endswith("_idle.json"))
            n._csv.write("실험행\n")
            n._csv.flush()
            body = open(n._csv_path).read()
            check("이름 변경 전 행이 새 파일에 있음", "유휴행" in body)
            check("이름 변경 후 행도 같은 파일에 붙음", "실험행" in body)

            print("\n4) 이름 변경은 1회")
            after = n._csv_path
            n._fsm_label = "trial 0/0"          # 세션이 끝나 유휴로 돌아감
            n._maybe_promote()
            check("유휴로 돌아가도 되돌리지 않음", n._csv_path == after)
            n._fsm_label = "trial 9/54"
            n._maybe_promote()
            check("두 번째 trial 에도 그대로", n._csv_path == after)
            n.close()
            n.destroy_node()

            print("\n5) --tag 세션")
            t = make_node(td, ["--tag", "3way"])
            check("이름에 tag", base(t._csv_path).endswith("_3way.csv"),
                  base(t._csv_path))
            check("idle 아님", t._idle is False)
            t._fsm_label = "trial 1/54"
            t._maybe_promote()
            check("tag 파일은 이름이 안 바뀜",
                  base(t._csv_path).endswith("_3way.csv"), base(t._csv_path))
            t.close()
            t.destroy_node()

            print("\n6) 사이드카 내용")
            m = json.load(open(n._meta_path))
            check("JSON 파싱됨", isinstance(m, dict))
            check("기동 인자 포함", m["args"]["fit"] == "0,90"
                  and m["args"]["exclude"] == "none", m["args"].get("fit"))
            check("csv 이름이 바뀐 이름", m["csv"] == base(n._csv_path), m["csv"])
            check("승격 기록", m.get("promoted_by") == "trial 3/54",
                  m.get("promoted_by"))
            check("종료 시각 기록", "t_end" in m)
            check("기준은 아직 None (점군을 안 줬으므로)",
                  m["reference"] is None)

            print("\n7) 강제 종료 모사 (close 없이)")
            k = make_node(td)
            k._fsm_label = "trial 2/54"
            k._maybe_promote()
            p = k._csv_path
            del k                                # close() 를 안 부른다
            check("이름은 디스크에 남아 있음", os.path.exists(p)
                  and not base(p).endswith("_idle.csv"), base(p))

            print("\n8) 유휴로 끝난 파일은 _idle 로 남는다")
            i = make_node(td)
            pi = i._csv_path
            i.close()
            i.destroy_node()
            check("_idle 유지", base(pi).endswith("_idle.csv"), base(pi))
            check("사이드카에 idle=True",
                  json.load(open(i._meta_path)).get("idle") is True)
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass

    print("\n" + "=" * 60)
    if fails:
        print(f"실패 {len(fails)}건: {fails}")
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
