from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from ..geo import box_iou, ensure_dir, nms
from ..paths import resolve_path
from .dataset import DetrCocoDataset
from .train import _split_fields, build_model


def default_iou_thresholds() -> list[float]:
    return [round(v, 2) for v in np.arange(0.5, 1.0, 0.05)]


def xywh_to_xyxy(box: list[float]) -> list[float]:
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def _predict_sample(
    model,
    processor,
    image: Image.Image,
    device: torch.device,
    score_thr: float,
) -> list[dict[str, Any]]:
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    w, h = image.size
    results = processor.post_process_object_detection(
        outputs, threshold=score_thr, target_sizes=torch.tensor([(h, w)], device=device)
    )[0]
    dets = []
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        x0, y0, x1, y1 = [float(v) for v in box.tolist()]
        dets.append({"bbox": [x0, y0, x1, y1], "score": float(score), "label": int(label)})
    return dets


def _match_predictions(
    preds: list[dict[str, Any]],
    gts: list[list[float]],
    iou_thr: float,
) -> list[tuple[float, bool]]:
    preds = sorted(preds, key=lambda d: -d["score"])
    matched_gt = [False] * len(gts)
    out: list[tuple[float, bool]] = []
    for pred in preds:
        best_iou, best_j = 0.0, -1
        for j, gt in enumerate(gts):
            if matched_gt[j]:
                continue
            iou = box_iou(pred["bbox"], gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        is_tp = best_j >= 0 and best_iou >= iou_thr
        if is_tp:
            matched_gt[best_j] = True
        out.append((pred["score"], is_tp))
    return out


def compute_pr(
    scored_matches: list[tuple[float, bool]],
    n_gt: int,
) -> dict[str, Any]:
    if n_gt == 0:
        return {
            "precision": np.array([1.0]),
            "recall": np.array([0.0]),
            "ap": 0.0,
            "n_gt": 0,
            "n_pred": len(scored_matches),
        }
    scored = sorted(scored_matches, key=lambda x: -x[0])
    tp = np.array([1 if m else 0 for _, m in scored], dtype=np.float64)
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    recall_pts = np.linspace(0, 1, 101)
    prec_interp = np.zeros_like(recall_pts)
    for i, r in enumerate(recall_pts):
        mask = recall >= r
        prec_interp[i] = np.max(precision[mask]) if mask.any() else 0.0
    ap = float(np.mean(prec_interp))

    return {
        "precision": precision,
        "recall": recall,
        "ap": ap,
        "n_gt": n_gt,
        "n_pred": len(scored_matches),
    }


def collect_split_predictions(
    cfg: dict[str, Any],
    model,
    processor,
    field_ids: list[str],
    *,
    score_thr: float = 0.01,
    nms_iou: float | None = None,
) -> dict[str, Any]:
    """Run inference once; return per-image preds/gts for multi-IoU PR."""
    device = next(model.parameters()).device
    nms_iou = float(nms_iou if nms_iou is not None else cfg["detr"]["nms_iou"])
    image_dir = resolve_path(cfg, cfg["data"]["image_dir"])
    ann_file = cfg["_root"] / "data" / "coco" / "instances_tiles.json"
    ds = DetrCocoDataset(image_dir, ann_file, processor, field_ids)

    per_image: list[dict[str, Any]] = []
    n_gt = 0
    model.eval()
    for rec in tqdm(ds.samples, desc="infer", leave=False):
        image = Image.open(image_dir / rec["file_name"]).convert("RGB")
        if rec.get("tile"):
            x0, y0, x1, y1 = rec["tile"]
            image = image.crop((x0, y0, x1, y1))
        gts = [xywh_to_xyxy(ann["bbox"]) for ann in rec["annotations"]]
        n_gt += len(gts)

        preds = _predict_sample(model, processor, image, device, score_thr)
        if preds:
            keep = nms([d["bbox"] for d in preds], [d["score"] for d in preds], nms_iou)
            preds = [preds[i] for i in keep]
        per_image.append({"preds": preds, "gts": gts})

    return {
        "per_image": per_image,
        "n_gt": n_gt,
        "n_images": len(ds.samples),
        "n_fields": len(field_ids),
    }


def evaluate_split_multi_iou(
    collected: dict[str, Any],
    iou_thresholds: list[float],
) -> dict[str, Any]:
    scored_by_iou: dict[float, list[tuple[float, bool]]] = {t: [] for t in iou_thresholds}
    for item in collected["per_image"]:
        preds, gts = item["preds"], item["gts"]
        for iou_thr in iou_thresholds:
            scored_by_iou[iou_thr].extend(_match_predictions(preds, gts, iou_thr))

    n_gt = collected["n_gt"]
    by_iou: dict[str, dict[str, Any]] = {}
    aps = []
    for iou_thr in iou_thresholds:
        pr = compute_pr(scored_by_iou[iou_thr], n_gt)
        key = f"{iou_thr:.2f}"
        by_iou[key] = {
            "iou": iou_thr,
            "ap": pr["ap"],
            "precision": pr["precision"].tolist(),
            "recall": pr["recall"].tolist(),
            "n_pred": pr["n_pred"],
        }
        aps.append(pr["ap"])

    return {
        "by_iou": by_iou,
        "map": float(np.mean(aps)) if aps else 0.0,
        "n_gt": n_gt,
        "n_images": collected["n_images"],
        "n_fields": collected["n_fields"],
    }


def plot_pr_curves_multi_iou(
    split_results: dict[str, dict[str, Any]],
    out_path: Path,
    title: str = "DETR Precision-Recall",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.viridis
    iou_keys = sorted(split_results["by_iou"].keys(), key=float)

    for i, key in enumerate(iou_keys):
        pr = split_results["by_iou"][key]
        color = cmap(i / max(1, len(iou_keys) - 1))
        ax.plot(
            pr["recall"],
            pr["precision"],
            color=color,
            linewidth=1.6,
            label=f"IoU={pr['iou']:.2f}  AP={pr['ap']:.3f}",
        )

    mAP = split_results["map"]
    n_gt = split_results["n_gt"]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title}\nmAP={mAP:.3f}  (GT={n_gt})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves_compare_splits(
    all_results: dict[str, dict[str, Any]],
    out_path: Path,
    iou_thr: float = 0.5,
) -> None:
    """Train vs val at a single IoU (default 0.5)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = {"train": "#2563eb", "val": "#dc2626", "test": "#dc2626"}
    key = f"{iou_thr:.2f}"
    for name, res in all_results.items():
        pr = res["by_iou"][key]
        ax.plot(
            pr["recall"],
            pr["precision"],
            color=colors.get(name, None),
            linewidth=2,
            label=f"{name}  AP={pr['ap']:.3f}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"DETR PR @ IoU={iou_thr:.2f}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_detr_pr(cfg: dict[str, Any], fields: list[dict[str, Any]]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = build_model(cfg, device)
    ckpt_path = resolve_path(cfg, cfg["detr"]["checkpoint"])
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)
    model.eval()

    train_ids, val_ids = _split_fields(fields, cfg)
    score_thr = float(cfg["detr"].get("eval_score_min", 0.01))
    iou_thresholds = cfg["detr"].get("eval_iou_thresholds")
    if iou_thresholds is None:
        iou_thresholds = default_iou_thresholds()
    else:
        iou_thresholds = [float(v) for v in iou_thresholds]

    all_results: dict[str, dict[str, Any]] = {}
    for name, ids in [("train", train_ids), ("val", val_ids)]:
        if not ids:
            continue
        collected = collect_split_predictions(cfg, model, processor, ids, score_thr=score_thr)
        all_results[name] = evaluate_split_multi_iou(collected, iou_thresholds)

    out_dir = ensure_dir(resolve_path(cfg, cfg["detr"]["output_dir"]))
    for name, res in all_results.items():
        plot_pr_curves_multi_iou(res, out_dir / f"pr_{name}.png", title=f"DETR PR — {name}")
    plot_pr_curves_compare_splits(all_results, out_dir / "pr_curves.png", iou_thr=0.5)

    summary = {
        "checkpoint": str(ckpt_path),
        "iou_thresholds": iou_thresholds,
        "score_min": score_thr,
        "train_fields": train_ids,
        "val_fields": val_ids,
        "splits": {
            name: {
                "map": res["map"],
                "n_gt": res["n_gt"],
                "n_images": res["n_images"],
                "n_fields": res["n_fields"],
                "ap_by_iou": {k: v["ap"] for k, v in res["by_iou"].items()},
            }
            for name, res in all_results.items()
        },
        "plots": {
            "train_multi_iou": str(out_dir / "pr_train.png"),
            "val_multi_iou": str(out_dir / "pr_val.png"),
            "compare_iou50": str(out_dir / "pr_curves.png"),
        },
    }
    (out_dir / "pr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
