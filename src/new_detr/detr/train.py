from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import DetrForObjectDetection, DetrImageProcessor

from ..geo import ensure_dir
from ..labeling.photutils_detect import categories
from ..paths import resolve_path
from .dataset import DetrCocoDataset, collate_fn


def build_model(cfg: dict[str, Any], device: torch.device):
    cats = categories(cfg)
    id2label = {i: c["name"] for i, c in enumerate(cats)}
    label2id = {v: k for k, v in id2label.items()}
    processor = DetrImageProcessor.from_pretrained(cfg["detr"]["model_name"])
    model = DetrForObjectDetection.from_pretrained(
        cfg["detr"]["model_name"],
        num_labels=len(cats),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
        low_cpu_mem_usage=False,
    )
    model.config.num_queries = int(cfg["detr"]["num_queries"])
    return processor, model.to(device)


def _split_fields(fields: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[list[str], list[str]]:
    """优先用 detr.val_fields；否则按 detr.val_ratio（默认 0.2）随机 8:2 划分。"""
    import numpy as np

    all_ids = [f["id"] for f in fields]
    explicit = list(cfg["detr"].get("val_fields") or [])
    if explicit:
        val_ids = set(explicit)
        val = [i for i in all_ids if i in val_ids]
        train = [i for i in all_ids if i not in val_ids]
    else:
        ratio = float(cfg["detr"].get("val_ratio", 0.2))
        seed = int(cfg["detr"].get("split_seed", 42))
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(all_ids))
        n_val = max(1, int(round(len(all_ids) * ratio))) if len(all_ids) > 1 else 1
        n_val = min(n_val, len(all_ids) - 1) if len(all_ids) > 1 else len(all_ids)
        val_idx = set(int(i) for i in order[:n_val])
        val = [all_ids[i] for i in range(len(all_ids)) if i in val_idx]
        train = [all_ids[i] for i in range(len(all_ids)) if i not in val_idx]
    if not train:
        train = val
    return train, val


def train_detr(cfg: dict[str, Any], fields: list[dict[str, Any]]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = build_model(cfg, device)
    dcfg = cfg["detr"]
    resume = dcfg.get("resume_checkpoint")
    if resume:
        resume_path = resolve_path(cfg, resume)
        if resume_path.exists():
            state = torch.load(resume_path, map_location="cpu")
            missing, unexpected = model.load_state_dict(state["model"], strict=False)
            print(
                f"[resume] {resume_path}  missing={len(missing)} unexpected={len(unexpected)}",
                flush=True,
            )
        else:
            print(f"[resume] skip, not found: {resume_path}", flush=True)

    image_dir = resolve_path(cfg, cfg["data"]["image_dir"])
    ann_file = cfg["_root"] / "data" / "coco" / "instances_tiles.json"
    if not ann_file.exists():
        raise FileNotFoundError(f"missing {ann_file}; run scripts/01_make_labels.py first")
    train_ids, val_ids = _split_fields(fields, cfg)
    train_ds = DetrCocoDataset(image_dir, ann_file, processor, train_ids)
    val_ds = DetrCocoDataset(image_dir, ann_file, processor, val_ids)
    if len(train_ds) == 0:
        raise RuntimeError("empty DETR training set")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(dcfg["batch_size"]),
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor),
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(dcfg["batch_size"]),
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor),
        num_workers=0,
    ) if len(val_ds) else None

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": float(dcfg["lr_backbone"]),
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=float(dcfg["lr"]), weight_decay=float(dcfg["weight_decay"]))
    out_dir = ensure_dir(resolve_path(cfg, dcfg["output_dir"]))
    best_loss = float("inf")
    history = []

    model.train()
    for epoch in range(1, int(dcfg["epochs"]) + 1):
        running = 0.0
        n_batch = 0
        for pixel_values, pixel_mask, labels in tqdm(train_loader, desc=f"epoch {epoch}"):
            pixel_values = pixel_values.to(device)
            pixel_mask = None if pixel_mask is None else pixel_mask.to(device)
            labels = [{k: v.to(device) for k, v in t.items()} for t in labels]
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(dcfg["max_grad_norm"]))
            optimizer.step()
            running += float(loss.item())
            n_batch += 1
        train_loss = running / max(1, n_batch)

        val_loss = None
        if val_loader is not None:
            model.eval()
            vsum, vn = 0.0, 0
            with torch.no_grad():
                for pixel_values, pixel_mask, labels in val_loader:
                    pixel_values = pixel_values.to(device)
                    pixel_mask = None if pixel_mask is None else pixel_mask.to(device)
                    labels = [{k: v.to(device) for k, v in t.items()} for t in labels]
                    outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
                    vsum += float(outputs.loss.item())
                    vn += 1
            val_loss = vsum / max(1, vn)
            model.train()

        rec = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss}
        history.append(rec)
        score = val_loss if val_loss is not None else train_loss
        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch,
            "id2label": model.config.id2label,
            "label2id": model.config.label2id,
            "num_labels": model.config.num_labels,
            "model_name": dcfg["model_name"],
        }
        torch.save(ckpt, out_dir / "last.pt")
        if score < best_loss:
            best_loss = score
            torch.save(ckpt, out_dir / "best.pt")
        print(rec, flush=True)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "best_loss": best_loss,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "train_fields": train_ids,
        "val_fields": val_ids,
        "checkpoint": str(out_dir / "best.pt"),
    }
