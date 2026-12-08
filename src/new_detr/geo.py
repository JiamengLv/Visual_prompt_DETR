from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_fields(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from .paths import resolve_path
    import json

    catalog_path = resolve_path(cfg, cfg["data"]["catalog"])
    image_dir = resolve_path(cfg, cfg["data"]["image_dir"])
    data = json.loads(catalog_path.read_text(encoding="utf-8"))
    fields = []
    for item in data.get("fields", []):
        # 缺省 ok=True；仅显式 False 才跳过（兼容下载 manifest）
        if item.get("ok") is False:
            continue
        path = image_dir / item["file"]
        if not path.exists():
            continue
        fields.append(
            {
                **item,
                "path": str(path),
                "pixscale": float(
                    item.get("pixscale_arcsec")
                    or data.get("pixscale_arcsec", cfg["data"]["pixscale_arcsec"])
                ),
            }
        )
    return fields


def pix_to_radec(
    x: float,
    y: float,
    width: int,
    height: int,
    ra0: float | None,
    dec0: float | None,
    pixscale: float,
) -> tuple[float | None, float | None]:
    if ra0 is None or dec0 is None:
        return None, None
    ra0, dec0 = float(ra0), float(dec0)
    dx = x - width / 2.0
    dy = height / 2.0 - y
    ddec = dy * pixscale / 3600.0
    dra = -(dx * pixscale / 3600.0) / np.cos(np.deg2rad(dec0))
    return float(ra0 + dra), float(dec0 + ddec)


def clip_box(box: list[float], width: int, height: int) -> list[float]:
    x0, y0, x1, y1 = box
    x0 = float(np.clip(x0, 0, width - 1))
    y0 = float(np.clip(y0, 0, height - 1))
    x1 = float(np.clip(x1, 0, width))
    y1 = float(np.clip(y1, 0, height))
    if x1 <= x0:
        x1 = min(width, x0 + 1)
    if y1 <= y0:
        y1 = min(height, y0 + 1)
    return [x0, y0, x1, y1]


def box_iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def nms(boxes: list[list[float]], scores: list[float], iou_thr: float) -> list[int]:
    order = np.argsort(-np.asarray(scores))
    keep: list[int] = []
    for idx in order:
        i = int(idx)
        if all(box_iou(boxes[i], boxes[j]) < iou_thr for j in keep):
            keep.append(i)
    return keep


def field_by_id(fields: list[dict[str, Any]], field_id: str) -> dict[str, Any]:
    for item in fields:
        if item["id"] == field_id:
            return item
    raise KeyError(field_id)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
