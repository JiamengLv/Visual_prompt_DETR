from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..geo import box_iou, ensure_dir
from ..labeling.coco_export import load_field_labels
from ..paths import resolve_path
from .dinov2 import DinoEmbedder, crop_stamp


def detections_for_field(cfg: dict[str, Any], field: dict[str, Any], detector=None) -> list[dict[str, Any]]:
    if detector is not None:
        image = Image.open(field["path"]).convert("RGB")
        return detector.detect(
            image,
            ra0=field.get("ra"),
            dec0=field.get("dec"),
            pixscale=float(field.get("pixscale", cfg["data"]["pixscale_arcsec"])),
        )
    rec = load_field_labels(cfg, field["id"])
    return rec.get("detections") or []


def build_index(cfg: dict[str, Any], fields: list[dict[str, Any]], detector=None) -> dict[str, Any]:
    embedder = DinoEmbedder(cfg)
    crop_dir = ensure_dir(cfg["_root"] / "data" / "crops")
    embs = []
    meta = []
    for fi, field in enumerate(fields, 1):
        image = Image.open(field["path"]).convert("RGB")
        dets = detections_for_field(cfg, field, detector=detector)
        if not dets:
            continue
        boxes = [d["bbox"] for d in dets]
        feats = embedder.embed_boxes(image, boxes)
        for i, (det, feat) in enumerate(zip(dets, feats)):
            stamp = crop_stamp(image, det["bbox"], embedder.pad_frac, embedder.min_crop)
            name = f"{field['id']}_{i:04d}_{int(det['bbox'][0])}_{int(det['bbox'][1])}.jpg"
            stamp.save(crop_dir / name, quality=92)
            embs.append(feat)
            meta.append(
                {
                    "idx": len(meta),
                    "field_id": field["id"],
                    "file": field["file"],
                    "note": field.get("note", ""),
                    "bbox": [float(v) for v in det["bbox"]],
                    "score": float(det.get("score") or 1.0),
                    "label": det.get("label") or "source",
                    "ra": det.get("ra"),
                    "dec": det.get("dec"),
                    "cx": det.get("cx"),
                    "cy": det.get("cy"),
                    "area": det.get("area"),
                    "snr": det.get("snr"),
                    "crop": name,
                    "origin": det.get("origin") or "photutils",
                }
            )
        if fi % 25 == 0 or fi == len(fields):
            print(f"  index {fi}/{len(fields)}  sources={len(meta)}", flush=True)
    if not embs:
        raise RuntimeError("no sources to index; run 01_make_labels.py first")
    arr = np.stack(embs, axis=0)
    index_path = resolve_path(cfg, cfg["dinov2"]["index_path"])
    meta_path = resolve_path(cfg, cfg["dinov2"]["meta_path"])
    ensure_dir(index_path.parent)
    np.savez_compressed(index_path, embeddings=arr)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "n": len(meta),
        "dim": int(arr.shape[1]),
        "index_path": str(index_path),
        "meta_path": str(meta_path),
        "crop_dir": str(crop_dir),
        "projector": getattr(embedder, "projector_path", None),
    }


def load_index(cfg: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    index_path = resolve_path(cfg, cfg["dinov2"]["index_path"])
    meta_path = resolve_path(cfg, cfg["dinov2"]["meta_path"])
    arr = np.load(index_path)["embeddings"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return arr, meta


def search_by_query(
    cfg: dict[str, Any],
    query: np.ndarray,
    embeddings: np.ndarray | None = None,
    meta: list[dict[str, Any]] | None = None,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    if embeddings is None or meta is None:
        embeddings, meta = load_index(cfg)
    sims = embeddings @ query
    order = np.argsort(-sims)
    raw_topk = cfg["dinov2"].get("topk", 0)
    topk = int(raw_topk) if raw_topk is not None else 0
    thr = float(cfg["dinov2"]["sim_threshold"] if threshold is None else threshold)
    hits = []
    for i in order:
        sim = float(sims[int(i)])
        if sim < thr:
            break
        rec = dict(meta[int(i)])
        rec["similarity"] = sim
        hits.append(rec)
        if topk > 0 and len(hits) >= topk:
            break
    return hits


def search_upload(
    cfg: dict[str, Any],
    prompt_image: Image.Image,
    prompt_box: list[float] | None = None,
    whole_image: bool = False,
    embeddings: np.ndarray | None = None,
    meta: list[dict[str, Any]] | None = None,
    embedder: DinoEmbedder | None = None,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """用用户上传的图片做 visual prompt，在全库索引中检索。"""
    if embedder is None:
        embedder = DinoEmbedder(cfg)
    image = prompt_image.convert("RGB")
    if whole_image or not prompt_box:
        query = embedder.embed_stamp(image)
    else:
        query = embedder.embed_box(image, [float(v) for v in prompt_box])
    return search_by_query(cfg, query, embeddings=embeddings, meta=meta, threshold=threshold)


def search_prompt(
    cfg: dict[str, Any],
    prompt_image: Image.Image,
    prompt_box: list[float],
    embeddings: np.ndarray | None = None,
    meta: list[dict[str, Any]] | None = None,
    embedder: DinoEmbedder | None = None,
    prompt_field_id: str | None = None,
) -> list[dict[str, Any]]:
    if embeddings is None or meta is None:
        embeddings, meta = load_index(cfg)
    if embedder is None:
        embedder = DinoEmbedder(cfg)
    q = embedder.embed_box(prompt_image, prompt_box)
    hits = search_by_query(cfg, q, embeddings=embeddings, meta=meta)
    if not prompt_field_id:
        return hits
    filtered = []
    for rec in hits:
        if rec.get("field_id") == prompt_field_id and box_iou(rec["bbox"], prompt_box) >= 0.5:
            continue
        filtered.append(rec)
    return filtered
