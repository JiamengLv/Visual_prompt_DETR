#!/usr/bin/env python3
"""用 photutils COCO 切图微调 facebook/detr-resnet-50。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.detr.train import train_detr
from new_detr.geo import load_fields
from new_detr.paths import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--resume",
        default=None,
        help="从已有 checkpoint 继续微调，如 outputs/detr_euclid/best.pt",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["detr"]["epochs"] = args.epochs
    if args.resume:
        cfg["detr"]["resume_checkpoint"] = args.resume
    fields = load_fields(cfg)
    stats = train_detr(cfg, fields)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
