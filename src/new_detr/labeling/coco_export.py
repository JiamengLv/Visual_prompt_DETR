from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from ..geo import ensure_dir
from .photutils_detect import categories, category_id, detect_image
from .tiles import iter_tiles, shift_box_to_tile


def xyxy_to_xywh(box: list[float]) -> list[float]:
    x0, y0, x1, y1 = box
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def build_coco(
    cfg: dict[str, Any],
    fields: list[dict[str, Any]],
    field_dets: dict[str, list[dict[str, Any]]],
    tiled: bool = False,
) -> dict[str, Any]:
    cats = categories(cfg)
    images = []
    annotations = []
    image_id = 1
    ann_id = 1
    tile_cfg = cfg["labeling"]["tile"]
    for field in fields:
        dets = field_dets.get(field["id"], [])
        path = Path(field["path"])
        image = Image.open(path).convert("RGB")
        width, height = image.size
        if tiled and tile_cfg.get("enabled"):
            for tile in iter_tiles(width, height, int(tile_cfg["size"]), int(tile_cfg["stride"])):
                kept = []
                for det in dets:
                    box = shift_box_to_tile(det["bbox"], tile, float(tile_cfg["min_keep_frac"]))
                    if box is None:
                        continue
                    kept.append((det, box))
                if not kept:
                    continue
                images.append(
                    {
                        "id": image_id,
                        "file_name": path.name,
                        "width": tile["w"],
                        "height": tile["h"],
                        "field_id": field["id"],
                        "tile": [tile["x0"], tile["y0"], tile["x1"], tile["y1"]],
                    }
                )
                for det, box in kept:
                    xywh = xyxy_to_xywh(box)
                    annotations.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": category_id(det["label"], cats),
                            "bbox": xywh,
                            "area": xywh[2] * xywh[3],
                            "iscrowd": 0,
                            "cx": det["cx"] - tile["x0"],
                            "cy": det["cy"] - tile["y0"],
                        }
                    )
                    ann_id += 1
                image_id += 1
        else:
            images.append(
                {
                    "id": image_id,
                    "file_name": path.name,
                    "width": width,
                    "height": height,
                    "field_id": field["id"],
                }
            )
            for det in dets:
                xywh = xyxy_to_xywh(det["bbox"])
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": category_id(det["label"], cats),
                        "bbox": xywh,
                        "area": xywh[2] * xywh[3],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            image_id += 1
    return {"images": images, "annotations": annotations, "categories": cats}


def export_labels(cfg: dict[str, Any], fields: list[dict[str, Any]]) -> dict[str, Any]:
    from ..vis import save_overlay

    root = cfg["_root"]
    lab_cfg = cfg.get("labeling") or {}
    label_dir = ensure_dir(root / "data" / "labels")
    overlay_dir = ensure_dir(root / "outputs" / "labels")
    field_dets: dict[str, list[dict[str, Any]]] = {}
    summary = []
    for field in fields:
        image = Image.open(field["path"]).convert("RGB")
        dets = detect_image(
            image,
            cfg,
            ra0=field.get("ra"),
            dec0=field.get("dec"),
            pixscale=float(field.get("pixscale", cfg["data"]["pixscale_arcsec"])),
        )
        field_dets[field["id"]] = dets
        rec = {
            "id": field["id"],
            "file": field["file"],
            "n": len(dets),
            "ra": field.get("ra"),
            "dec": field.get("dec"),
            "detections": dets,
        }
        (label_dir / f"{field['id']}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        if lab_cfg.get("save_overlays", True):
            save_overlay(image, dets, overlay_dir / f"{field['id']}_labels.jpg")
        summary.append({"id": field["id"], "n": len(dets), "file": field["file"]})
        if len(summary) % 50 == 0:
            print(f"  labeled {len(summary)}/{len(fields)}  last_n={len(dets)}", flush=True)

    coco_full = build_coco(cfg, fields, field_dets, tiled=False)
    coco_tiles = build_coco(cfg, fields, field_dets, tiled=True)
    coco_dir = ensure_dir(root / "data" / "coco")
    (coco_dir / "instances_full.json").write_text(json.dumps(coco_full), encoding="utf-8")
    (coco_dir / "instances_tiles.json").write_text(json.dumps(coco_tiles), encoding="utf-8")
    (label_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "n_fields": len(fields),
        "n_sources": sum(s["n"] for s in summary),
        "n_full_images": len(coco_full["images"]),
        "n_tiles": len(coco_tiles["images"]),
        "n_tile_boxes": len(coco_tiles["annotations"]),
        "summary": summary,
        "label_dir": str(label_dir),
        "coco_dir": str(coco_dir),
        "overlay_dir": str(overlay_dir),
    }


def rebuild_coco_from_labels(cfg: dict[str, Any], fields: list[dict[str, Any]]) -> dict[str, Any]:
    """从已有 data/labels/*.json 重建 COCO（不重跑 photutils）。"""
    root = cfg["_root"]
    label_dir = ensure_dir(root / "data" / "labels")
    field_dets: dict[str, list[dict[str, Any]]] = {}
    summary = []
    for field in fields:
        path = label_dir / f"{field['id']}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            dets = rec.get("detections") or []
        else:
            dets = []
        field_dets[field["id"]] = dets
        summary.append({"id": field["id"], "n": len(dets), "file": field["file"]})

    coco_full = build_coco(cfg, fields, field_dets, tiled=False)
    coco_tiles = build_coco(cfg, fields, field_dets, tiled=True)
    coco_dir = ensure_dir(root / "data" / "coco")
    (coco_dir / "instances_full.json").write_text(json.dumps(coco_full), encoding="utf-8")
    (coco_dir / "instances_tiles.json").write_text(json.dumps(coco_tiles), encoding="utf-8")
    (label_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "n_fields": len(fields),
        "n_sources": sum(s["n"] for s in summary),
        "n_full_images": len(coco_full["images"]),
        "n_tiles": len(coco_tiles["images"]),
        "n_tile_boxes": len(coco_tiles["annotations"]),
        "summary": summary,
        "label_dir": str(label_dir),
        "coco_dir": str(coco_dir),
    }


def load_field_labels(cfg: dict[str, Any], field_id: str) -> dict[str, Any]:
    path = cfg["_root"] / "data" / "labels" / f"{field_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
