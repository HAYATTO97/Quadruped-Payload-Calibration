#!/usr/bin/env python3
"""Fit and serialize pooled P / privileged contextual O melon corrections."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "payload_rl"))

from payload_rl.melon_models import fit_models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True,
                    help="audited CSV: melon_ids, added_mass_kg, offset_y, d_lat")
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.rows, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    registry_bytes = Path(args.registry).read_bytes()
    artifact = fit_models(rows, args.buffer, hashlib.sha256(registry_bytes).hexdigest(), args.seed)
    artifact["manifest"].update({
        "rows_path": str(Path(args.rows).resolve()),
        "rows_sha256": hashlib.sha256(Path(args.rows).read_bytes()).hexdigest(),
        "registry_path": str(Path(args.registry).resolve()),
    })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}: pooled_y={artifact['pooled']['offsets'][1]:+.4f}, n={len(rows)}")


if __name__ == "__main__":
    main()
