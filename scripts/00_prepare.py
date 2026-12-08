#!/usr/bin/env python3
"""一键：photutils 标注 + DINOv2 索引（不训练 DETR）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.geo import load_fields
from new_detr.labeling import export_labels
from new_detr.paths import load_config
from new_detr.prompt.index import build_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="默认 configs/default.yaml；Euclid 用 configs/euclid.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    fields = load_fields(cfg)
    print("== photutils labels ==", flush=True)
    label_stats = export_labels(cfg, fields)
    print(json.dumps(label_stats, indent=2, ensure_ascii=False))
    print("== DINOv2 index ==", flush=True)
    index_stats = build_index(cfg, fields)
    print(json.dumps(index_stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
