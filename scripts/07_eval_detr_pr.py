#!/usr/bin/env python3
"""在训练集 / 验证集上评估 DETR，绘制 PR 曲线。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.detr.eval import eval_detr_pr
from new_detr.geo import load_fields
from new_detr.paths import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None, help="覆盖 config 中的 detr.checkpoint")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.checkpoint:
        cfg["detr"]["checkpoint"] = args.checkpoint
    fields = load_fields(cfg)
    summary = eval_detr_pr(cfg, fields)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
