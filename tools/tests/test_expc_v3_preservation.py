#!/usr/bin/env python3
"""v3 보존 게이트 — 탐색 C v3 세션의 manifest 가 **보존 커밋의 archive** 로 재검증된다.

A0 구현이 공유 런타임 모듈을 바꿔도 이 테스트가 통과해야 한다(사전등록 A0 v2 §6-2).
"""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
COMMIT = "a6e7912"
V3_MANIFEST = os.path.join(PROJ, "results", "payload_rl", "exploratory_c_20260902",
                           "expc_sitea_20260902_v1_contract_manifest.json")
V3_SHA = "f3c37c16fe91eafefcd6c053594fa89ae11ab5e2e045412588b7ed32c69ab75b"
CKPT_REL = ("results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/"
            "checkpoints/seed11_20260828_174215.pt")

pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(PROJ, CKPT_REL)) or not os.path.isfile(V3_MANIFEST),
    reason="checkpoint 또는 v3 manifest 사본이 이 체크아웃에 없다")


def test_v3_manifest_reverifies_against_preserved_commit():
    has = subprocess.run(["git", "-C", PROJ, "cat-file", "-e", COMMIT + "^{commit}"],
                         capture_output=True)
    if has.returncode != 0:
        pytest.skip(f"보존 커밋 {COMMIT} 이 이 저장소에 없다")
    with tempfile.TemporaryDirectory() as td:
        arc = subprocess.run(["git", "-C", PROJ, "archive", COMMIT], capture_output=True)
        assert arc.returncode == 0, arc.stderr.decode()
        subprocess.run(["tar", "-x", "-C", td], input=arc.stdout, check=True)
        os.makedirs(os.path.dirname(os.path.join(td, CKPT_REL)), exist_ok=True)
        shutil.copy2(os.path.join(PROJ, CKPT_REL), os.path.join(td, CKPT_REL))
        tool = os.path.join(td, "tools", "expc_manifest.py")
        assert os.path.isfile(tool), "보존 커밋에 manifest 도구가 없다"
        r = subprocess.run([sys.executable, tool, "verify", "--manifest", V3_MANIFEST,
                            "--project", td, "--expect-sha", V3_SHA],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == V3_SHA
