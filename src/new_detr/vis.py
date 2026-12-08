from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _font():
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def draw_boxes(
    image: Image.Image,
    detections: list[dict],
    prompt_box: list[float] | None = None,
    color=(255, 140, 40),
    prompt_color=(0, 220, 255),
) -> Image.Image:
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    font = _font()
    if prompt_box is not None:
        px0, py0, px1, py1 = [int(round(v)) for v in prompt_box]
        draw.rectangle([px0, py0, px1, py1], outline=prompt_color, width=3)
        draw.text((px0 + 3, max(py0 - 12, 0)), "prompt", fill=prompt_color, font=font)
    for det in detections:
        x0, y0, x1, y1 = [int(round(v)) for v in det["bbox"]]
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)
        label = det.get("label") or det.get("category") or "source"
        score = det.get("score")
        text = f"{label}" if score is None else f"{label} {float(score):.2f}"
        draw.text((x0 + 2, max(y0 - 11, 0)), text, fill=color, font=font)
    return vis


def save_overlay(image: Image.Image, detections: list[dict], path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draw_boxes(image, detections, **kwargs).save(path, quality=92)
    return path
