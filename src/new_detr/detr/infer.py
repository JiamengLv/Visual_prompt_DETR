from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor

from ..geo import nms, pix_to_radec
from ..labeling.photutils_detect import categories
from ..labeling.tiles import iter_tiles
from ..paths import resolve_path


class DetrDetector:
    def __init__(self, cfg: dict[str, Any], checkpoint: str | Path | None = None):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = DetrImageProcessor.from_pretrained(cfg["detr"]["model_name"])
        ckpt_path = Path(checkpoint or resolve_path(cfg, cfg["detr"]["checkpoint"]))
        cats = categories(cfg)
        id2label = {i: c["name"] for i, c in enumerate(cats)}
        label2id = {v: k for k, v in id2label.items()}
        self.model = DetrForObjectDetection.from_pretrained(
            cfg["detr"]["model_name"],
            num_labels=len(cats),
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
            low_cpu_mem_usage=False,
        )
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location="cpu")
            self.model.load_state_dict(state["model"], strict=False)
            if state.get("id2label"):
                self.model.config.id2label = {int(k): v for k, v in state["id2label"].items()}
            self.checkpoint = str(ckpt_path)
        else:
            self.checkpoint = None
        self.model.to(self.device).eval()

    def _predict_image(self, image: Image.Image, score_thr: float) -> list[dict[str, Any]]:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        w, h = image.size
        results = self.processor.post_process_object_detection(
            outputs, threshold=score_thr, target_sizes=torch.tensor([(h, w)], device=self.device)
        )[0]
        dets = []
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            name = id2label.get(int(label), "source")
            dets.append(
                {
                    "bbox": [x0, y0, x1, y1],
                    "score": float(score),
                    "label": name,
                    "category": name,
                    "origin": "detr",
                }
            )
        return dets

    def detect(
        self,
        image: Image.Image,
        ra0: float | None = None,
        dec0: float | None = None,
        pixscale: float = 0.13,
        score_thr: float | None = None,
        nms_iou: float | None = None,
        tiled: bool = True,
    ) -> list[dict[str, Any]]:
        dcfg = self.cfg["detr"]
        score_thr = float(dcfg["score_threshold"] if score_thr is None else score_thr)
        nms_iou = float(dcfg["nms_iou"] if nms_iou is None else nms_iou)
        width, height = image.size
        raw: list[dict[str, Any]] = []
        if tiled:
            tcfg = self.cfg["labeling"]["tile"]
            for tile in iter_tiles(width, height, int(tcfg["size"]), int(tcfg["stride"])):
                crop = image.crop((tile["x0"], tile["y0"], tile["x1"], tile["y1"]))
                for det in self._predict_image(crop, score_thr):
                    box = det["bbox"]
                    det["bbox"] = [
                        box[0] + tile["x0"],
                        box[1] + tile["y0"],
                        box[2] + tile["x0"],
                        box[3] + tile["y0"],
                    ]
                    raw.append(det)
        else:
            raw = self._predict_image(image, score_thr)
        if not raw:
            return []
        keep = nms([d["bbox"] for d in raw], [d["score"] for d in raw], nms_iou)
        out = []
        for i in keep:
            det = raw[i]
            x0, y0, x1, y1 = det["bbox"]
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            det["cx"], det["cy"] = cx, cy
            ra, dec = pix_to_radec(cx, cy, width, height, ra0, dec0, pixscale)
            det["ra"], det["dec"] = ra, dec
            out.append(det)
        out.sort(key=lambda d: -d["score"])
        return out
