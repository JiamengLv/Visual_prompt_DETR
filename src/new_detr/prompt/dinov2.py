from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from ..paths import resolve_path
from .projector import ProjectionHead


def crop_stamp(image: Image.Image, box: list[float], pad_frac: float = 0.25, min_side: int = 16) -> Image.Image:
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad = max(2.0, pad_frac * max(bw, bh))
    w, h = image.size
    cx0 = max(0, int(x0 - pad))
    cy0 = max(0, int(y0 - pad))
    cx1 = min(w, int(x1 + pad))
    cy1 = min(h, int(y1 + pad))
    stamp = image.crop((cx0, cy0, cx1, cy1)).convert("RGB")
    side = max(stamp.width, stamp.height, min_side)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(stamp, ((side - stamp.width) // 2, (side - stamp.height) // 2))
    return canvas


class DinoEmbedder:
    def __init__(self, cfg: dict[str, Any], projector_path: str | Path | None = None):
        name = cfg["dinov2"]["model_name"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.crop_size = int(cfg["dinov2"]["crop_size"])
        self.pad_frac = float(cfg["dinov2"]["crop_pad_frac"])
        self.min_crop = int(cfg["dinov2"]["min_crop"])
        self.projector: ProjectionHead | None = None
        self.projector_path: str | None = None
        self.feat_dim = int(self.model.config.hidden_size)

        fcfg = cfg["dinov2"].get("finetune") or {}
        use_proj = bool(fcfg.get("enabled", True))
        path = projector_path
        if path is None and use_proj:
            cand = resolve_path(cfg, fcfg.get("checkpoint", "outputs/dinov2_proj/projector.pt"))
            if cand.exists():
                path = cand
        if path is not None and Path(path).exists():
            self._load_projector(Path(path))

    def _load_projector(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu")
        self.projector = ProjectionHead(
            in_dim=int(state.get("in_dim", self.feat_dim)),
            hidden_dim=int(state.get("hidden_dim", 512)),
            out_dim=int(state.get("out_dim", 128)),
        )
        self.projector.load_state_dict(state["projector"])
        self.projector.to(self.device).eval()
        self.feat_dim = int(state.get("out_dim", 128))
        self.projector_path = str(path)

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.feat_dim), dtype=np.float32)
        resized = [
            im.convert("RGB").resize((self.crop_size, self.crop_size), Image.Resampling.BICUBIC) for im in images
        ]
        inputs = self.processor(images=resized, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs)
        feats = out.last_hidden_state[:, 0]
        if self.projector is not None:
            feats = self.projector(feats)
        else:
            feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.detach().cpu().numpy().astype(np.float32)

    def embed_boxes(self, image: Image.Image, boxes: list[list[float]], batch_size: int = 64) -> np.ndarray:
        stamps = [crop_stamp(image, box, self.pad_frac, self.min_crop) for box in boxes]
        if not stamps:
            return np.zeros((0, self.feat_dim), dtype=np.float32)
        parts = []
        for i in range(0, len(stamps), batch_size):
            parts.append(self.embed_images(stamps[i : i + batch_size]))
        return np.concatenate(parts, axis=0)

    def embed_stamp(self, image: Image.Image) -> np.ndarray:
        """Embed an already-cropped stamp (no extra crop/pad)."""
        return self.embed_images([image.convert("RGB")])[0]

    def embed_box(self, image: Image.Image, box: list[float]) -> np.ndarray:
        return self.embed_boxes(image, [box])[0]
