#!/usr/bin/env python3
"""Strict read-only verifier for an official seed-42 checkpoint artifact."""
import argparse, hashlib, json, os


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--buffer", default="",
                    help="주면 manifest가 이 정확한 buffer를 가리키는지도 검사")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", type=int, required=True)
    a = ap.parse_args()
    m = json.load(open(a.manifest, encoding="utf-8"))
    assert m.get("schema") == "payload_rl.checkpoint_manifest.v1"
    assert m["training"]["seed"] == a.seed
    assert m["training"]["hidden"] == a.hidden
    assert os.path.realpath(m["checkpoint"]["path"]) == os.path.realpath(a.checkpoint)
    assert m["checkpoint"]["sha256"] == sha(a.checkpoint)
    buffer_path = os.path.realpath(m["buffer"]["path"])
    if a.buffer:
        assert buffer_path == os.path.realpath(a.buffer)
    assert m["buffer"]["sha256"] == sha(buffer_path)
    assert len(m["checkpoint"].get("action_scale", [])) == 3
    assert len(m["checkpoint"].get("action_bias", [])) == 3
    print(f"PASS seed={a.seed} hidden={a.hidden} "
          f"checkpoint_sha256={m['checkpoint']['sha256']} "
          f"buffer_sha256={m['buffer']['sha256']}")


if __name__ == "__main__": main()
