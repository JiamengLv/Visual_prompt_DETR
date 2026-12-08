from __future__ import annotations

import json
import random
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from ..geo import ensure_dir, load_fields
from ..paths import resolve_path
from .dinov2 import crop_stamp
from .projector import ProjectionHead


def _aug_stamp(stamp: Image.Image, out_size: int) -> Image.Image:
    """同一源的正样本视图：翻转 / 旋转 / 噪声（不做颜色抖动与随机裁剪）。"""
    img = stamp.convert("RGB")
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
    if random.random() < 0.5:
        img = ImageOps.flip(img)
    k = random.choice([0, 1, 2, 3])
    if k:
        img = img.rotate(90 * k, expand=True)

    # 高斯噪声（模拟读出/天空噪声），正样本也加
    if random.random() < 0.85:
        arr = np.asarray(img, dtype=np.float32)
        sigma = random.uniform(2.0, 18.0)  # 约 1–7% of 255
        noise = np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    side = max(img.width, img.height, 16)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    ox = (side - img.width) // 2
    oy = (side - img.height) // 2
    canvas.paste(img, (ox, oy))
    return canvas.resize((out_size, out_size), Image.Resampling.BICUBIC)


class SourceStampDataset(Dataset):
    """从 photutils 标签切源；每次返回两个增强视图。"""

    def __init__(self, cfg: dict[str, Any], fields: list[dict[str, Any]] | None = None):
        self.cfg = cfg
        self.crop_size = int(cfg["dinov2"]["crop_size"])
        self.pad_frac = float(cfg["dinov2"]["crop_pad_frac"])
        self.min_crop = int(cfg["dinov2"]["min_crop"])
        self.samples: list[dict[str, Any]] = []
        fields = fields if fields is not None else load_fields(cfg)
        label_dir = cfg["_root"] / "data" / "labels"
        fcfg = (cfg.get("dinov2") or {}).get("finetune") or {}
        max_samples = fcfg.get("max_samples")
        seed = int(fcfg.get("sample_seed", 42))

        for field in fields:
            path = label_dir / f"{field['id']}.json"
            if not path.exists():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            image = Image.open(field["path"]).convert("RGB")
            for det in rec.get("detections") or []:
                stamp = crop_stamp(image, det["bbox"], self.pad_frac, self.min_crop)
                self.samples.append(
                    {
                        "stamp": stamp,
                        "field_id": field["id"],
                        "bbox": det["bbox"],
                        "snr": float(det.get("snr") or 0),
                    }
                )
        if not self.samples:
            raise RuntimeError("no photutils sources for contrastive training; run 01_make_labels.py")

        if max_samples is not None and len(self.samples) > int(max_samples):
            # 优先高 SNR，再随机打散，避免全场挤在一起
            ranked = sorted(self.samples, key=lambda s: -s["snr"])
            keep = int(max_samples)
            top = ranked[: max(keep // 2, 1)]
            rest = ranked[len(top) :]
            rng = random.Random(seed)
            rng.shuffle(rest)
            self.samples = top + rest[: keep - len(top)]
            rng.shuffle(self.samples)
            print(f"[proj] subsampled {len(self.samples)}/{len(ranked)} sources (max_samples={keep})", flush=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        stamp = self.samples[idx]["stamp"]
        return _aug_stamp(stamp, self.crop_size), _aug_stamp(stamp, self.crop_size)


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """SimCLR InfoNCE：batch 内其它样本为负。"""
    z1 = torch.nn.functional.normalize(z1, dim=-1)
    z2 = torch.nn.functional.normalize(z2, dim=-1)
    b = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.T) / temperature
    mask = torch.eye(2 * b, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)
    pos = torch.cat(
        [torch.arange(b, 2 * b, device=z.device), torch.arange(0, b, device=z.device)],
        dim=0,
    )
    return torch.nn.functional.cross_entropy(sim, pos)


def train_projection_head(cfg: dict[str, Any]) -> dict[str, Any]:
    dcfg = cfg["dinov2"]
    fcfg = dcfg.get("finetune") or {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SourceStampDataset(cfg)
    batch_size = min(int(fcfg.get("batch_size", 32)), max(4, len(dataset)))

    def collate(batch):
        return [b[0] for b in batch], [b[1] for b in batch]

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=len(dataset) >= batch_size,
        collate_fn=collate,
    )

    processor = AutoImageProcessor.from_pretrained(dcfg["model_name"])
    backbone = AutoModel.from_pretrained(dcfg["model_name"]).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False

    in_dim = int(backbone.config.hidden_size)
    hidden = int(fcfg.get("hidden_dim", 512))
    out_dim = int(fcfg.get("out_dim", 128))
    projector = ProjectionHead(in_dim, hidden, out_dim).to(device)
    optimizer = torch.optim.AdamW(
        projector.parameters(),
        lr=float(fcfg.get("lr", 1e-3)),
        weight_decay=float(fcfg.get("weight_decay", 1e-4)),
    )
    epochs = int(fcfg.get("epochs", 80))
    temperature = float(fcfg.get("temperature", 0.1))

    def encode_views(images: list[Image.Image]) -> torch.Tensor:
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = backbone(**inputs).last_hidden_state[:, 0]
        return projector(feats)

    history = []
    projector.train()
    for epoch in range(1, epochs + 1):
        running, n = 0.0, 0
        for views1, views2 in tqdm(loader, desc=f"proj {epoch}/{epochs}", leave=False):
            z1 = encode_views(views1)
            z2 = encode_views(views2)
            loss = info_nce(z1, z2, temperature=temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            n += 1
        mean_loss = running / max(1, n)
        history.append({"epoch": epoch, "loss": mean_loss})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print({"epoch": epoch, "loss": mean_loss, "n_sources": len(dataset)}, flush=True)

    out_dir = ensure_dir(resolve_path(cfg, fcfg.get("output_dir", "outputs/dinov2_proj")))
    ckpt = {
        "projector": projector.state_dict(),
        "in_dim": in_dim,
        "hidden_dim": hidden,
        "out_dim": out_dim,
        "model_name": dcfg["model_name"],
        "epochs": epochs,
        "temperature": temperature,
    }
    ckpt_path = out_dir / "projector.pt"
    torch.save(ckpt, ckpt_path)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "n_sources": len(dataset),
        "epochs": epochs,
        "final_loss": history[-1]["loss"] if history else None,
        "checkpoint": str(ckpt_path),
        "out_dim": out_dim,
    }
