#!/usr/bin/env python3
"""冻住 DINOv2，只训 InfoNCE 投影头；可选重建检索索引。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.geo import load_fields
from new_detr.paths import load_config
from new_detr.prompt.contrastive import train_projection_head
from new_detr.prompt.index import build_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-reindex", action="store_true", help="只训练，不重建索引")
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg.setdefault("dinov2", {}).setdefault("finetune", {})
    cfg["dinov2"]["finetune"]["enabled"] = True
    if args.epochs is not None:
        cfg["dinov2"]["finetune"]["epochs"] = args.epochs

    print("== train projection head ==", flush=True)
    stats = train_projection_head(cfg)
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if not args.no_reindex:
        print("== rebuild DINOv2 index with projector ==", flush=True)
        fields = load_fields(cfg)
        # 清旧 crop，避免混入未投影时期的文件
        crop_dir = ROOT / "data" / "crops"
        if crop_dir.exists():
            for p in crop_dir.glob("*.jpg"):
                p.unlink()
        index_stats = build_index(cfg, fields)
        print(json.dumps(index_stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
