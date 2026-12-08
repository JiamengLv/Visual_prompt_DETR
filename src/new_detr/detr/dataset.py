from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset


class DetrCocoDataset(Dataset):
    """Reads COCO json produced by photutils; crops tiles when an image has a tile field."""

    def __init__(self, image_dir: str | Path, ann_file: str | Path, processor, field_ids: list[str] | None = None):
        self.image_dir = Path(image_dir)
        self.processor = processor
        coco = json.loads(Path(ann_file).read_text(encoding="utf-8"))
        self.categories = {c["id"]: c["name"] for c in coco["categories"]}
        anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in coco["annotations"]:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)
        self.samples = []
        for im in coco["images"]:
            if field_ids is not None and im.get("field_id") not in field_ids:
                continue
            anns = anns_by_image.get(im["id"], [])
            if not anns:
                continue
            self.samples.append({**im, "annotations": anns})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        image = Image.open(self.image_dir / rec["file_name"]).convert("RGB")
        if rec.get("tile"):
            x0, y0, x1, y1 = rec["tile"]
            image = image.crop((x0, y0, x1, y1))
        annotations = []
        for ann in rec["annotations"]:
            annotations.append(
                {
                    "bbox": [float(v) for v in ann["bbox"]],
                    "category_id": int(ann["category_id"]) - 1,
                    "area": float(ann.get("area") or ann["bbox"][2] * ann["bbox"][3]),
                    "iscrowd": 0,
                }
            )
        target = {"image_id": rec["id"], "annotations": annotations}
        encoding = self.processor(images=image, annotations=target, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze(0)
        labels = encoding["labels"][0]
        return pixel_values, labels


def collate_fn(batch, processor):
    pixel_values = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    encoding = processor.pad(pixel_values, return_tensors="pt")
    return encoding["pixel_values"], encoding.get("pixel_mask"), labels
