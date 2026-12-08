from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import SourceCatalog, deblend_sources, detect_sources

from ..geo import box_iou, clip_box, pix_to_radec


def to_gray(image: Image.Image) -> np.ndarray:
    """DESI cutout JPG：取 max(R,G,B)，彩色星系比纯亮度更不容易漏。"""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return np.maximum(np.maximum(arr[..., 0], arr[..., 1]), arr[..., 2])


def classify_source(area: float, eccentricity: float, cfg: dict[str, Any]) -> str:
    if cfg.get("class_mode") != "star_galaxy":
        return "source"
    if area <= cfg.get("star_max_area", 40) and eccentricity <= cfg.get("star_max_eccentricity", 0.55):
        return "star"
    return "galaxy"


def _as_float(val, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        out = float(getattr(val, "value", val))
    except Exception:
        return default
    if out != out:
        return default
    return out


def _make_box(src, pad: int, min_box: int, max_box: int, width: int, height: int) -> list[float] | None:
    """以分割包围盒 + pad 为主，保留大源外晕；过小则扩边，过大则相对质心截断。"""
    bb = src.bbox
    if bb is None:
        return None
    x0, y0, x1, y1 = float(bb.ixmin), float(bb.iymin), float(bb.ixmax), float(bb.iymax)
    cx = _as_float(src.xcentroid, (x0 + x1) / 2.0)
    cy = _as_float(src.ycentroid, (y0 + y1) / 2.0)

    # 先按真实分割范围扩边，避免再以质心重切丢掉边缘外晕
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)

    if bw < min_box:
        x0 = cx - min_box / 2.0
        x1 = cx + min_box / 2.0
        bw = float(min_box)
    if bh < min_box:
        y0 = cy - min_box / 2.0
        y1 = cy + min_box / 2.0
        bh = float(min_box)

    if bw > max_box:
        x0 = cx - max_box / 2.0
        x1 = cx + max_box / 2.0
    if bh > max_box:
        y0 = cy - max_box / 2.0
        y1 = cy + max_box / 2.0

    box = clip_box([x0, y0, x1, y1], width, height)
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return box


def _merge_by_centroid(
    dets: list[dict[str, Any]],
    rel_dist: float = 1.0,
    iou_thr: float = 0.25,
) -> list[dict[str, Any]]:
    """同一物理源的碎块：质心过近或框重叠时只留 SNR 最高者。"""
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: dets[i]["snr"], reverse=True)
    kept: list[dict[str, Any]] = []
    for i in order:
        d = dets[i]
        cx, cy = d["cx"], d["cy"]
        bw = max(1.0, d["bbox"][2] - d["bbox"][0])
        bh = max(1.0, d["bbox"][3] - d["bbox"][1])
        rad = 0.5 * max(bw, bh)
        replaced = False
        dup = False
        for ki, k in enumerate(kept):
            kbw = max(1.0, k["bbox"][2] - k["bbox"][0])
            kbh = max(1.0, k["bbox"][3] - k["bbox"][1])
            krad = 0.5 * max(kbw, kbh)
            dist = ((cx - k["cx"]) ** 2 + (cy - k["cy"]) ** 2) ** 0.5
            close = dist < rel_dist * max(rad, krad)
            overlap = box_iou(d["bbox"], k["bbox"]) >= iou_thr
            if not (close or overlap):
                continue
            # 当前框明显更大时替换已保留的小碎块
            if (bw * bh) > 1.4 * (kbw * kbh) and d["snr"] >= 0.8 * k["snr"]:
                kept[ki] = d
                replaced = True
            dup = True
            break
        if not dup and not replaced:
            kept.append(d)
    kept.sort(key=lambda d: -d["snr"])
    return kept


def detect_image(
    image: Image.Image,
    cfg: dict[str, Any],
    ra0: float | None = None,
    dec0: float | None = None,
    pixscale: float = 0.13,
) -> list[dict[str, Any]]:
    lab = cfg["labeling"]
    gray = to_gray(image)
    height, width = gray.shape

    bkg_kwargs = dict(
        box_size=(int(lab["box_size"]), int(lab["box_size"])),
        filter_size=(int(lab["filter_size"]), int(lab["filter_size"])),
        bkg_estimator=MedianBackground(),
        exclude_percentile=float(lab.get("exclude_percentile", 10.0)),
    )
    try:
        bkg = Background2D(gray, **bkg_kwargs)
    except ValueError:
        # 小图 / 大片空白时放宽 exclude，并缩小 box
        side = max(16, min(int(lab["box_size"]), min(height, width) // 8))
        bkg = Background2D(
            gray,
            (side, side),
            filter_size=(int(lab["filter_size"]), int(lab["filter_size"])),
            bkg_estimator=MedianBackground(),
            exclude_percentile=50.0,
        )
    data = gray - bkg.background
    rms = bkg.background_rms
    # 亮星/大星系附近 Background2D 局部 RMS 会被抬高数倍，导致阈值过高、外晕被裁掉。
    # 用 median(RMS) * factor 封顶，既保留空间变化，又保住大目标完整分割。
    med_rms = float(np.median(rms))
    rms_cap = med_rms * float(lab.get("rms_cap_factor", 2.0))
    rms_eff = np.minimum(rms, rms_cap)
    threshold = float(lab["nsigma"]) * rms_eff

    segm = detect_sources(data, threshold, npixels=int(lab["npixels"]))
    if segm is None or segm.nlabels == 0:
        return []

    if lab.get("deblend", True):
        try:
            segm = deblend_sources(
                data,
                segm,
                npixels=int(lab["npixels"]),
                nlevels=int(lab.get("deblend_nlevels", 32)),
                contrast=float(lab.get("deblend_contrast", 0.2)),
                progress_bar=False,
            )
        except Exception:
            pass

    cat = SourceCatalog(data, segm)
    min_area = float(lab.get("min_area", 30))
    min_peak = float(lab.get("min_peak", 40))
    min_snr = float(lab.get("min_snr", 8.0))
    max_eccentricity = float(lab.get("max_eccentricity", 0.97))
    # 大面积源（亮星衍射尖刺等）偏心率天然很高，勿误杀
    large_area_ecc = float(lab.get("large_area_for_ecc", 200))

    detections: list[dict[str, Any]] = []
    for src in cat:
        area = _as_float(src.area)
        if area < min_area:
            continue
        peak = _as_float(src.max_value)
        if peak < min_peak:
            continue

        cx = _as_float(src.xcentroid, default=float("nan"))
        cy = _as_float(src.ycentroid, default=float("nan"))
        if cx != cx or cy != cy:
            continue
        ix = int(np.clip(round(cx), 0, width - 1))
        iy = int(np.clip(round(cy), 0, height - 1))
        local_rms = float(rms_eff[iy, ix])
        snr = peak / max(local_rms, 1e-3)
        if snr < min_snr:
            continue

        ecc = _as_float(getattr(src, "eccentricity", 0.0))
        if area < large_area_ecc and ecc > max_eccentricity:
            continue

        box = _make_box(
            src,
            pad=int(lab["box_pad"]),
            min_box=int(lab["min_box"]),
            max_box=int(lab["max_box"]),
            width=width,
            height=height,
        )
        if box is None:
            continue

        label = classify_source(area, ecc, lab)
        ra, dec = pix_to_radec(cx, cy, width, height, ra0, dec0, pixscale)
        detections.append(
            {
                "bbox": box,
                "cx": cx,
                "cy": cy,
                "area": area,
                "eccentricity": ecc,
                "peak": peak,
                "snr": snr,
                "score": float(min(1.0, snr / 20.0)),
                "label": label,
                "category": label,
                "origin": "segmentation",
                "ra": ra,
                "dec": dec,
            }
        )

    return _merge_by_centroid(
        detections,
        rel_dist=float(lab.get("merge_dist", 1.0)),
        iou_thr=float(lab.get("merge_iou", 0.25)),
    )


def categories(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if cfg["labeling"].get("class_mode") == "star_galaxy":
        return [{"id": 1, "name": "star"}, {"id": 2, "name": "galaxy"}]
    return [{"id": 1, "name": "source"}]


def category_id(name: str, cats: list[dict[str, Any]]) -> int:
    for c in cats:
        if c["name"] == name:
            return c["id"]
    return cats[0]["id"]
