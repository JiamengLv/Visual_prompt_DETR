#!/usr/bin/env python3
"""给定 visual prompt 框，在全部天区里用 DINOv2 找相似源。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.geo import load_fields
from new_detr.paths import load_config
from new_detr.prompt.index import search_prompt
from new_detr.vis import save_overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--field", required=True, help="prompt 所在 field id")
    parser.add_argument("--box", nargs=4, type=float, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--topk", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.topk:
        cfg["dinov2"]["topk"] = args.topk
    fields = {f["id"]: f for f in load_fields(cfg)}
    if args.field not in fields:
        raise SystemExit(f"unknown field {args.field}")
    image = Image.open(fields[args.field]["path"]).convert("RGB")
    hits = search_prompt(cfg, image, args.box, prompt_field_id=args.field)
    out = ROOT / "outputs" / "prompt"
    out.mkdir(parents=True, exist_ok=True)
    (out / "hits.json").write_text(json.dumps(hits, indent=2), encoding="utf-8")
    grouped: dict[str, list] = {}
    for hit in hits:
        grouped.setdefault(hit["field_id"], []).append(hit)
    for fid, recs in grouped.items():
        img = Image.open(fields[fid]["path"]).convert("RGB")
        vis = [{"bbox": r["bbox"], "score": r["similarity"], "label": f"{r['similarity']:.2f}"} for r in recs]
        prompt = args.box if fid == args.field else None
        save_overlay(img, vis, out / f"{fid}_hits.jpg", prompt_box=prompt)
    print(json.dumps({"n": len(hits), "hits": hits}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
