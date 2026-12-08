#!/usr/bin/env python3
"""用 photutils 做源检测，导出 COCO 标签供 DETR 训练。"""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    fields = load_fields(cfg)
    if not fields:
        raise SystemExit("no fields found in catalog")
    stats = export_labels(cfg, fields)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
