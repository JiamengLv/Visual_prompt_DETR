#!/usr/bin/env python3
"""用 DINOv2 给 photutils / DETR 检出源建 visual prompt 检索索引。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.detr.infer import DetrDetector
from new_detr.geo import load_fields
from new_detr.paths import load_config, resolve_path
from new_detr.prompt.index import build_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--from-detr", action="store_true", help="index DETR boxes instead of photutils labels")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fields = load_fields(cfg)
    detector = None
    if args.from_detr:
        ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
        if not ckpt.exists():
            raise SystemExit(f"missing {ckpt}")
        detector = DetrDetector(cfg, ckpt)
    stats = build_index(cfg, fields, detector=detector)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
