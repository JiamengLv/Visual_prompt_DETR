#!/usr/bin/env python3
"""在配置指定的天区上跑 DETR 源检测。无权重时会提示先训练。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.detr.infer import DetrDetector
from new_detr.geo import load_fields
from new_detr.paths import load_config, resolve_path
from new_detr.vis import save_overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--field", default=None, help="field id, default all")
    parser.add_argument("--score", type=float, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint {ckpt}; run scripts/02_train_detr.py first")
    detector = DetrDetector(cfg, ckpt)
    fields = load_fields(cfg)
    if args.field:
        fields = [f for f in fields if f["id"] == args.field]
    out_dir = ROOT / "outputs" / "detr_infer"
    all_dets = []
    for field in fields:
        image = Image.open(field["path"]).convert("RGB")
        dets = detector.detect(
            image,
            ra0=field.get("ra"),
            dec0=field.get("dec"),
            pixscale=float(field.get("pixscale", cfg["data"]["pixscale_arcsec"])),
            score_thr=args.score,
        )
        save_overlay(image, dets, out_dir / f"{field['id']}_detr.jpg")
        rec = {"id": field["id"], "file": field["file"], "n": len(dets), "detections": dets}
        (out_dir / f"{field['id']}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        all_dets.append({"id": field["id"], "n": len(dets)})
        print(field["id"], len(dets), flush=True)
    print(json.dumps(all_dets, indent=2))


if __name__ == "__main__":
    main()
