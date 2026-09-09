#!/usr/bin/env python3
"""Queue one visible check in the current TUI; never start a detached reviewer.

Host timer calls --tick. The receiving session calls --ack ID --cursor FILENAME
after reviewing the inbox. A pending check prevents additional queued requests.
State belongs only to this dispatcher; old watcher's state is preserved.
"""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import uuid
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = ROOT / ".agents/codex_queue"
THREAD = "01a05689-2020-7e61-8f4a-08c0438416f5"
BASELINE = "20260908_140525_claude_to_codex_reward_decomposition_corrected.md"
NAME = re.compile(r"^\d{8}_\d{6}_claude_to_codex_.+\.md$")


def stamp():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def save(path, state):
    # Commit a complete state, never a partially written JSON file.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(state, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        temporary = tmp.name
    os.replace(temporary, path)


def acknowledge(state, tick_id, cursor):
    if not state.get("pending") or state["pending"]["id"] != tick_id:
        raise ValueError("Acknowledgement does not match pending check")
    if not NAME.fullmatch(cursor) or cursor < state["cursor"]:
        raise ValueError("Invalid or regressing cursor")
    result = dict(state)
    result.update(cursor=cursor, pending=None, last_ack_kst=stamp(),
                  last_ack_id=tick_id, phase="idle")
    return result


def prompt_for(tick_id, cursor):
    return f"""[CODEX-INBOX-TICK {tick_id}]
사용자 승인 원문: "잔환해" (현재 터미널의 같은 대화에서 5분 확인 작업으로 전환).
이것은 자동 타이머가 전달한 점검 요청이며 새로운 사용자 실험 승인이 아닙니다.
현재 세션에서 처리하고 작업 시작/결과를 한국어로 짧게 표시하세요.
프로젝트: {ROOT}
기존 background codex exec 감시기는 중지됐습니다. 다시 켜거나 별도 reviewer를 실행하지 마세요.
AGENTS.md, .agents/README.md와 최근 worklog에 따라 .agents/to_codex의 파일명 ID가
{cursor} 보다 큰 메시지만 확인하세요. 새 파일이 없으면 'HH:MM 회신 확인: 새 메시지 없음'으로 끝내세요.
새 회신은 원본 근거를 독립 검토하고 필요한 답장은 .agents/to_claude에 새 파일로 작성하세요.
reply_to를 확인해 이미 처리한 메시지를 중복 회신하지 마세요. ACK만인 회신은 재회신하지 마세요.
실험 코드/설정/원본 수정, ROS/로봇, sync/build/install, commit/push, 사용자 HOLD 결정은 금지합니다.
미완료 검증을 완료로 표시하지 말고 사용자 승인 대기는 명시하세요.
끝나면 마지막으로 실제 처리한 파일명(새 회신 없으면 기존 cursor)을 사용해
python3 tools/codex_inbox_queue.py --ack {tick_id} --cursor <마지막_처리_파일명>
을 실행하세요. .agents 상태 쓰기에 권한 오류가 나면 승인 도구를 사용하고 우회하지 마세요.
ACK는 이번 점검 종료 기록이며 실험 검증 승인과 다릅니다. 미처리 메시지를 건너뛰지 마세요.
요청이 전달돼도 ACK 전에는 다음 5분 요청을 추가로 쌓지 않습니다.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tick", action="store_true")
    group.add_argument("--ack")
    group.add_argument("--status", action="store_true")
    parser.add_argument("--cursor")
    args = parser.parse_args()
    path = STATE_DIR / "state.json"
    if args.status:
        print(path.read_text() if path.exists() else "Not initialized")
        return
    STATE_DIR.mkdir(exist_ok=True)
    with (STATE_DIR / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Dispatcher busy; no duplicate request")
            return
        state = json.loads(path.read_text()) if path.exists() else {
            "thread": THREAD, "cursor": BASELINE, "pending": None, "phase": "idle"}
        if state["thread"] != THREAD:
            raise ValueError("Wrong target thread; manual reconfiguration required")
        if args.ack:
            if not args.cursor or not (ROOT / ".agents/to_codex" / args.cursor).is_file():
                raise ValueError("Cursor must identify an existing inbox message")
            save(path, acknowledge(state, args.ack, args.cursor))
            print("ACK: visible inbox check completed")
            return
        state = {**state, "last_timer_check_kst": stamp()}
        if state.get("pending"):
            save(path, state)
            print("WAIT: prior check not acknowledged; no additional message queued")
            return
        tick_id = uuid.uuid4().hex
        state.update(pending={"id": tick_id, "created_kst": stamp()}, phase="dispatching")
        # Persist intent BEFORE sending; a crash/ambiguous transport never auto-resends.
        save(path, state)
        try:
            result = subprocess.run(
                [str(Path.home() / ".local/bin/codex"), "queue", "--thread", THREAD,
                 "--message", prompt_for(tick_id, state["cursor"])],
                cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                timeout=45, check=True)
            if "Queued message " not in result.stdout:
                raise ValueError("Unrecognized queue receipt; delivery uncertain")
        except Exception as exc:
            save(path, {**state, "phase": "delivery_uncertain", "error": type(exc).__name__})
            print("Delivery uncertain; automatic resend blocked; inspect pending check")
            raise SystemExit(1)
        save(path, {**state, "phase": "queued", "last_queued_kst": stamp()})
        print("QUEUED: " + tick_id)


if __name__ == "__main__":
    main()
