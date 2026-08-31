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

2026-08-25 Codex 반려(20260824_194602) 후속 — 이 테스트가 달라진 점
  결함 2 가 이 파일에 있었다. 변형 launcher 를 `/tmp/.../bad_*.sh` 에 쓰면 스크립트의
  `PROJECT="$(dirname $0)/.."` 가 `/tmp` 가 되어, 기대한 계약 FAIL 이 아니라
  `grep: /tmp/payload_rl/...: No such file` → `SS_DELTA_XY_MAX 를 못 읽었다` 로 죽는다.
  `returncode != 0` 만 보던 옛 검사는 그 **엉뚱한 실패도 PASS** 처리했다. 그래서
    ① 변형 파일을 **프로젝트 안**(`PROJ/<tmpdir>/bad.sh` → PROJECT 가 PROJ 로 해석) 에 두고
    ② case 별 **정확한 실패 메시지**를 assert 하고
    ③ 선행 gate 통과와 "source-not-found 가 아님" 을 함께 assert 한다.
  결함 1(추가 `-p` 로 보호 파라미터 override)과 결함 4(폐기 O100 기본 실행)도 여기서 막는다.

검사 항목:
  1. 스크립트가 R120 값을 갖는다 (warmup>=trials, updates_per_step=0, learning_starts>trials)
  2. 두 레버를 노드에 전달하고, 실행 명령에 무검증 `"$@"` 가 없다
  3. `--check` 가 정책 0회·학습 0회를 **출력**한다
  4. 계약을 깨는 값이면 `--check` 가 **정확한 메시지로** 실패한다 (fail-closed, 4경우)
  5. 추가 CLI 인자로 보호 파라미터를 override 할 수 없다 (6경우) / 화이트리스트만 통과
  6. 폐기된 O100 은 실행 경로 자체가 없다 (opt-in 도 불가)
  7. installed config 에서 보상 6계수·계측 8건을 검증한다 (T7·T8, fail-closed)
  8. provenance JSON (T9): launcher·installed config·실행 모듈 hash, 계약 객체,
     기동 전 기록, 세션명 slug 계약
  9. R120 계약 모듈은 저장소 소스와 실행본이 byte-identical 이어야 한다
"""
from __future__ import annotations

import os
import re
import json
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
R120 = os.path.join(PROJ, "scripts", "s2_collect_sitea_r120.sh")
O100 = os.path.join(PROJ, "scripts", "s2_collect_sitea_online100.sh")

# 세션명은 launcher 의 slug 계약을 만족해야 한다 (2026-08-25 T9 결함 1 수정).
# 경로를 세션명으로 넘기면 이제 정당하게 거부된다. 테스트는 --check/--provenance-only 만
# 쓰므로 결과 디렉토리를 만들지 않는다.
SESS = "zz_test_"

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def var(src: str, name: str):
    m = re.search(rf"^{name}=([0-9.]+)", src, re.M)
    return float(m.group(1)) if m else None


# launcher 는 2026-08-25 부터 SEED 를 필수로 요구한다 (T12). 테스트는 고정 seed 를 쓴다.
TEST_SEED = "20260826"


def run_check(path: str, session: str, extra: list[str] | None = None,
              pre: list[str] | None = None, seed: str | None = TEST_SEED):
    cmd = ["bash", path] + (pre or []) + ["--check", session] + (extra or [])
    env = dict(os.environ)
    if seed is None:
        env.pop("SEED", None)
    else:
        env["SEED"] = seed
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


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

    print("\n2) 두 레버를 전달하고 무검증 passthrough 가 없다")
    check("-p updates_per_step:=" in src, "updates_per_step 전달")
    check("-p learning_starts:=" in src, "learning_starts 전달")
    check("-p warmup_steps:=" in src, "warmup_steps 전달")
    execline = src[src.index("exec ros2"):]
    check('"$@"' not in execline,
          "실행 명령에 무검증 \"$@\" 없음 (결함 1)", execline.split("\n")[-2][:60])
    check("EXTRA" in execline, "검증된 EXTRA 배열만 전달")
    check("PROTECTED_KEYS" in src and "ALLOWED_EXTRA_KEYS" in src,
          "보호/화이트리스트 목록 존재")
    check("RUNTIME_CONTRACT_MODULES=" in src and "collection_integrity.py" in src
          and "process_lifecycle.py" in src,
          "R120 ledger·종료 handler 포함 실행 계약 모듈 목록 존재")
    check('cmp -s "$src" "$runtime"' in src,
          "--check/실 수집 공통 source-runtime byte parity 게이트")

    print("\n3) --check 가 정책 0회·학습 0회를 출력한다")
    with tempfile.TemporaryDirectory() as td:
        r = run_check(R120, SESS + "probe")
        out = r.stdout + r.stderr
        check("정책 행동 0회" in out, "'정책 행동 0회' 표시")
        check("online update = 0회" in out or "학습 0회" in out, "'학습 0회' 표시")
        check("offline_after_collection" in out, "학습 단계 표시")
        check("저장소 소스 게이트 5건 통과" in out, "저장소 소스 게이트 통과")
        check("추가 인자 = 없음" in out, "추가 인자 없음을 명시")
        # 빌드 미반영이면 여기서 FAIL 하는 것이 정상이다. 단 **빌드 게이트로** 실패해야 한다.
        build_gate = ("실행 모듈" in out) or ("설치본" in out)
        check(r.returncode == 0 or build_gate,
              "빌드 미반영은 실행-모듈/설치본 게이트로 보고된다", f"rc={r.returncode}")

    print("\n4) 계약을 깨면 --check 가 정확한 메시지로 실패한다 (fail-closed)")
    # 변형 파일을 **프로젝트 안** 임시 디렉토리에 둔다 → dirname/.. == PROJ 로 해석돼
    # 노드 소스를 정상적으로 찾는다. /tmp 에 두면 source-not-found 로 오탐한다.
    cases = [
        ("WARMUP=119", "warmup(119) < ss_n_trials(120)", True),
        ("UPDATES_PER_STEP=1", "updates_per_step=1 — R120 은 수집 중 학습 0회다", True),
        ("LEARNING_STARTS=100", "learning_starts(100) <= ss_n_trials(120)", True),
        ("Y_HALF=0.6", "Δy=0.6 가 (0,0.15] 밖이다", False),
    ]
    with tempfile.TemporaryDirectory(dir=PROJ) as td:
        for repl, expect, needs_range_ok in cases:
            k, v = repl.split("=")
            bad = re.sub(rf"^{k}=[0-9.]+", f"{k}={v}", src, count=1, flags=re.M)
            bp = os.path.join(td, f"bad_{k}.sh")
            open(bp, "w").write(bad)
            rb = run_check(bp, SESS + f"bad_{k}")
            out = rb.stdout + rb.stderr
            check(rb.returncode != 0, f"{repl} → rc != 0", f"rc={rb.returncode}")
            check(expect in out, f"{repl} → 기대 메시지", expect)
            # 엉뚱한 이유로 죽으면 테스트 실패다 (옛 오탐의 정체)
            wrong = [t for t in ("No such file", "SS_DELTA_XY_MAX 를 못 읽었다",
                                 "코드가 없다") if t in out]
            check(not wrong, f"{repl} → source-not-found 오탐 아님", ",".join(wrong))
            # 계약 단계에서 죽어야 한다. 빌드 게이트까지 가면 안 된다.
            late = [t for t in ("설치본", "실행 모듈") if t in out]
            check(not late, f"{repl} → 빌드 게이트 이전에 FAIL", ",".join(late))
            if needs_range_ok:
                check("[ok] 계약 검증" in out, f"{repl} → 선행 range gate 는 통과했다")

    print("\n5) 추가 CLI 인자로 계약을 못 바꾼다 (결함 1)")
    over = [
        (["-p", "updates_per_step:=1"], "보호 파라미터 override 금지: 'updates_per_step'"),
        (["-p", "warmup_steps:=32"], "보호 파라미터 override 금지: 'warmup_steps'"),
        (["-p", "ss_delta_y_range:=0.6"], "보호 파라미터 override 금지: 'ss_delta_y_range'"),
        (["-p", "ss_n_trials:=100"], "보호 파라미터 override 금지: 'ss_n_trials'"),
        (["--params-file", "/tmp/x.yaml"], "허용되지 않은 추가 인자: '--params-file'"),
        (["-p", "unknown_key:=1"], "화이트리스트에 없는 파라미터: 'unknown_key'"),
        (["-p", "updates_per_step=1"], "파라미터 형식이 아니다"),
    ]
    with tempfile.TemporaryDirectory() as td:
        for extra, expect in over:
            ro = run_check(R120, SESS + "ov", extra=extra)
            out = ro.stdout + ro.stderr
            label = " ".join(extra)
            check(ro.returncode != 0, f"{label} → 거부", f"rc={ro.returncode}")
            check(expect in out, f"{label} → 기대 메시지", expect)
            check("[ok]" not in out, f"{label} → 게이트 진입 전 거부")
        # 화이트리스트 키는 통과하고 --check 에 그대로 보인다
        rw = run_check(R120, SESS + "wl", extra=["-p", "rich_display:=true"])
        outw = rw.stdout + rw.stderr
        check("추가 인자(표시 전용" in outw, "화이트리스트 키는 배너에 표시")
        check("[ok] R120 계약" in outw, "화이트리스트 키는 계약 게이트를 막지 않는다")

    print("\n6) 폐기된 O100 은 실행 경로가 없다 (결함 4, 2026-08-25 재검토 반영)")
    # Codex 20260825_132608: opt-in 뒤에도 코드가 easy-install stub 을 grep 하므로 "이력 재현"
    # 경로는 영구 red 였고, 테스트가 `[ok]` 부분 문자열만 보고 그것을 PASS 처리했다.
    # 게다가 이 launcher 는 08-21 세션을 돌린 스크립트가 아니다(0b61a09, 08-24 신규).
    # 그래서 실행 경로를 제거했고, 여기서는 **opt-in 자체가 불가능함**을 assert 한다.
    o = open(O100).read()
    check("폐기" in o, "O100 에 폐기 표시")
    check("s2_collect_sitea_r120.sh" in o, "대체 스크립트 경로 명시")
    check("exec " not in o and "ros2 run" not in o and "PARAMS=(" not in o,
          "실행 경로(exec/ros2 run/PARAMS)가 파일에 없다")
    check("git show" in o, "그때의 본문을 꺼낼 git 명령 명시")
    with tempfile.TemporaryDirectory() as td:
        variants = [
            ([], "인자 없음"),
            (["--check", SESS + "o100d"], "--check"),
            (["--allow-deprecated-o100", "--check", SESS + "o100o"],
             "옛 opt-in 플래그"),
        ]
        for argv, label in variants:
            r = subprocess.run(["bash", O100] + argv, capture_output=True, text=True)
            out = r.stdout + r.stderr
            check(r.returncode != 0, f"O100 {label} → rc != 0", f"rc={r.returncode}")
            check("[ok]" not in out, f"O100 {label} → 게이트를 하나도 지나지 않는다")
            check("실행할 수 없다" in out, f"O100 {label} → 실행 불가 명시")
            check("s2_collect_sitea_r120.sh" in out, f"O100 {label} → R120 안내")
        # 옛 stub grep 실패로 죽는 것이 아니라, 실행 경로 부재로 죽어야 한다
        r = subprocess.run(["bash", O100, "--check", "zz"], capture_output=True, text=True)
        outz = r.stdout + r.stderr
        check("ss_delta_y_range" not in outz and "설치본" not in outz,
              "설치본 stub grep 경로를 더 이상 타지 않는다")

    print("\n7) installed config 계약 검증 T7·T8 (사전등록 §7)")
    check("d_lateral_terminal_reward=-10.0" in src,
          "보상 계약에 d_lateral_terminal_reward 포함 (초안 누락분)")
    rc_line = re.search(r"REWARD_CONTRACT=\"(.*?)\"", src, re.S)
    mc_line = re.search(r"MEASURE_CONTRACT=\"(.*?)\"", src, re.S)
    rc_keys = re.findall(r"(\w+)=", rc_line.group(1)) if rc_line else []
    mc_keys = re.findall(r"(\w+)=", mc_line.group(1)) if mc_line else []
    check(len(rc_keys) == 6, "보상 계약 6건", ",".join(rc_keys))
    check({"ss_reset_offset_each_trial", "randomize_init_offset"} <= set(mc_keys),
          "계측 계약에 reset_offset·randomize_init 포함", ",".join(mc_keys))
    check('cfg_val() {' in src and '"$CFG"' in src,
          "installed config 에서 읽는다 (소스 config 아님)")
    with tempfile.TemporaryDirectory() as td:
        r = run_check(R120, SESS + "t78")
        out = r.stdout + r.stderr
        check("installed config 보상 계약" in out, "보상 계약 게이트 통과 표시")
        check("installed config 계측 계약" in out, "계측 계약 게이트 통과 표시")

    print("\n7b) 계약 기대값을 바꾸면 FAIL 한다 (fail-closed)")
    with tempfile.TemporaryDirectory(dir=PROJ) as td:
        # 보상 계약 기대값 변조
        rc_text = rc_line.group(1)
        bad = src.replace(rc_text, rc_text.replace("reward_alpha=14.0", "reward_alpha=99.0", 1), 1)
        check(bad != src, "REWARD_CONTRACT 블록을 실제로 변조했다")
        bp = os.path.join(td, "bad_reward.sh")
        open(bp, "w").write(bad)
        rb = run_check(bp, SESS + "srw")
        out = rb.stdout + rb.stderr
        check(rb.returncode != 0, "보상 기대값 변조 → rc != 0", f"rc={rb.returncode}")
        check("보상 계약 불일치: reward_alpha" in out, "보상 기대값 변조 → 기대 메시지")
        check("실행 모듈" not in out, "보상 게이트가 실행 모듈 게이트보다 먼저다")
        # 계측 계약 기대값 변조 — 주석이 아니라 MEASURE_CONTRACT 블록 안을 고친다
        mc_text = mc_line.group(1)
        bad2 = src.replace(mc_text,
                           mc_text.replace("ss_reset_offset_each_trial=true",
                                           "ss_reset_offset_each_trial=false", 1), 1)
        check(bad2 != src, "MEASURE_CONTRACT 블록을 실제로 변조했다")
        bp2 = os.path.join(td, "bad_measure.sh")
        open(bp2, "w").write(bad2)
        rb2 = run_check(bp2, SESS + "sms")
        out2 = rb2.stdout + rb2.stderr
        check(rb2.returncode != 0, "계측 기대값 변조 → rc != 0", f"rc={rb2.returncode}")
        check("계측 계약 불일치: ss_reset_offset_each_trial" in out2,
              "계측 기대값 변조 → 기대 메시지")

    print("\n7c) 세션명 slug 계약 (T9 결함 1)")
    slug_cases = [
        ('bad"session', "허용되지 않은 문자"),
        ("../escape", "영숫자로 시작해야"),
        ("a/b", "허용되지 않은 문자"),
        (".hidden", "영숫자로 시작해야"),
        ("with space", "허용되지 않은 문자"),
        ("a..b", "'..' 를 쓸 수 없다"),
        ("x" * 81, "80자를 넘는다"),
    ]
    for bad_sess, expect in slug_cases:
        env_s = dict(os.environ); env_s["SEED"] = TEST_SEED
        rs = subprocess.run(["bash", R120, "--provenance-only", bad_sess],
                            capture_output=True, text=True, env=env_s)
        outs = rs.stdout + rs.stderr
        label = bad_sess if len(bad_sess) < 20 else f"{len(bad_sess)}자"
        check(rs.returncode != 0, f"세션 '{label}' 거부", f"rc={rs.returncode}")
        check(expect in outs, f"세션 '{label}' 기대 메시지", expect)
        check("[ok]" not in outs, f"세션 '{label}' 는 게이트 진입 전 거부")
    env_ok = dict(os.environ); env_ok["SEED"] = TEST_SEED
    ok_sess = subprocess.run(["bash", R120, "--provenance-only", "sitea_4.0m_r120_20260825_v1"],
                             capture_output=True, text=True, env=env_ok)
    check(ok_sess.returncode == 0, "정상 slug 는 통과", f"rc={ok_sess.returncode}")

    print("\n8) provenance T9")
    import hashlib
    import json
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ); env["SEED"] = TEST_SEED
        rp = subprocess.run(["bash", R120, "--provenance-only", SESS + "prov"],
                            capture_output=True, text=True, env=env)
        outp = rp.stdout
        check(rp.returncode == 0, "--provenance-only rc == 0", f"rc={rp.returncode}")
        body = outp[outp.index("{"):] if "{" in outp else ""
        try:
            d = json.loads(body)
        except Exception as e:
            d = None
            check(False, "provenance 가 유효한 JSON", str(e)[:60])
        if d is not None:
            check(True, "provenance 가 유효한 JSON")
            need = {"session", "utc", "launcher_sha256", "installed_config",
                    "runtime_pkg", "runtime_module_sha256", "contract"}
            check(need <= set(d), "필수 키 전부", ",".join(sorted(need - set(d))) or "ok")
            want_sha = hashlib.sha256(open(R120, "rb").read()).hexdigest()
            check(d.get("launcher_sha256") == want_sha, "launcher sha256 일치")
            ic = d.get("installed_config", {})
            check({"path", "realpath", "sha256"} <= set(ic), "installed config provenance 3필드")
            check("sac_calibrator.py" in d.get("runtime_module_sha256", {}),
                  "실행 모듈 파일별 sha256")
            check("collection_integrity.py" in d.get("runtime_module_sha256", {}),
                  "ledger 실행 모듈 sha256")
            # 설치 전 source-only 상태에서는 runtime에 파일이 아직 없을 수 있다.
            if os.path.exists(os.path.join(d.get("runtime_pkg", ""),
                                           "process_lifecycle.py")):
                check("process_lifecycle.py" in d.get("runtime_module_sha256", {}),
                      "종료 handler 실행 모듈 sha256")
            c = d.get("contract", {})
            check(c.get("n_trials") == 120 and c.get("updates_per_step") == 0
                  and c.get("behavior") == "commanded_uniform_random",
                  "계약 필드 = 120 / update 0 / commanded_uniform_random")
            # T9 결함 2 — preflight 가 스스로 계약을 서술해야 한다
            for field, decl in (("reward_contract", rc_line.group(1)),
                                ("measurement_contract", mc_line.group(1))):
                got = d.get(field)
                check(isinstance(got, dict), f"{field} 객체 존재")
                if isinstance(got, dict):
                    # 선언에는 줄바꿈 이음(\\) 토큰이 섞인다 — k=v 형태만 취한다
                    want = dict(kv.split("=", 1) for kv in decl.split() if "=" in kv)
                    check(set(got) == set(want), f"{field} 키 집합 일치",
                          f"{len(got)}/{len(want)}")
                    bad_vals = []
                    for k, v in want.items():
                        g = got.get(k)
                        if v in ("true", "false"):
                            ok = (g is (v == "true"))
                        else:
                            try:
                                ok = abs(float(g) - float(v)) < 1e-9
                            except Exception:
                                ok = False
                        if not ok:
                            bad_vals.append(f"{k}={g}!={v}")
                    check(not bad_vals, f"{field} 값 전부 기대치와 일치",
                          ",".join(bad_vals))
        # 읽기 전용이어야 한다
        check(not os.path.exists(os.path.join(td, SESS + "prov")),
              "--provenance-only 는 파일을 쓰지 않는다")
    check('[ -e "$PREFLIGHT" ] && fail' in src, "실 수집은 기존 preflight 를 덮어쓰지 않는다")
    check(src.index('prov_json > "$PREFLIGHT"') < src.index("exec ros2"),
          "provenance 를 노드 기동 **전에** 기록한다")

    print("\n9) ss_action_seed 계약 T12 (2026-08-25 사용자 결정 seed=20260826 / 표 180)")
    check("SEED 를 명시하세요" in src, "SEED 미지정 안내 문구")
    check("SCHEDULE_LEN=180" in src, "표 길이 180 (= 최대 시도 횟수, 사용자 결정)")
    check("-p ss_action_seed:=" in src and "-p ss_action_schedule_len:=" in src,
          "노드에 seed·표 길이를 전달")
    check("ss_action_seed" in re.search(r'PROTECTED_KEYS="(.*?)"', src, re.S).group(1),
          "ss_action_seed 는 보호 파라미터 (CLI override 금지)")
    with tempfile.TemporaryDirectory() as td:
        r0 = run_check(R120, SESS + "noseed", seed=None)
        out0 = r0.stdout + r0.stderr
        check(r0.returncode != 0, "SEED 없으면 기동 거부", f"rc={r0.returncode}")
        check("SEED" in out0 and "[ok]" not in out0, "게이트 진입 전 거부")
        for bad_seed, label in (("abc", "비정수"), ("-1", "음수"), ("4294967296", "2^32")):
            rb = run_check(R120, SESS + "bs", seed=bad_seed)
            outb = rb.stdout + rb.stderr
            check(rb.returncode != 0, f"SEED={bad_seed} ({label}) 거부", f"rc={rb.returncode}")
        rok = run_check(R120, SESS + "seedok")
        outok = rok.stdout + rok.stderr
        check(f"ss_action_seed = {TEST_SEED}" in outok, "배너에 seed 표시")
        rov = run_check(R120, SESS + "sov", extra=["-p", "ss_action_seed:=1"])
        outov = rov.stdout + rov.stderr
        check(rov.returncode != 0 and "보호 파라미터" in outov,
              "seed 를 CLI 로 덮어쓸 수 없다")
        env_p = dict(os.environ); env_p["SEED"] = TEST_SEED
        rp2 = subprocess.run(["bash", R120, "--provenance-only", SESS + "sprov"],
                             capture_output=True, text=True, env=env_p)
        body = rp2.stdout[rp2.stdout.index("{"):] if "{" in rp2.stdout else "{}"
        try:
            dd = json.loads(body)
        except Exception:
            dd = {}
        c = dd.get("contract", {})
        check(c.get("action_seed") == int(TEST_SEED), "provenance 에 seed 기록",
              str(c.get("action_seed")))
        check(c.get("action_schedule_len") == 180, "provenance 에 표 길이 기록",
              str(c.get("action_schedule_len")))

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_r120_launcher_contract")
    sys.exit(main())
