#!/usr/bin/env python3
"""DESI 画框 visual prompt：photutils/DETR 提案 + DINOv2 跨天区检索。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
import json
import threading
import traceback
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_detr.geo import load_fields, pix_to_radec
from new_detr.labeling.coco_export import load_field_labels, rebuild_coco_from_labels
from new_detr.labeling.photutils_detect import detect_image
from new_detr.paths import load_config, resolve_path
from new_detr.prompt.dinov2 import DinoEmbedder
from new_detr.prompt.index import build_index, load_index, search_prompt, search_upload

cfg = None
FIELDS: list = []
CROP_DIR = ROOT / "data" / "crops"
STATE = {
    "field_id": None,
    "embedder": None,
    "embeddings": None,
    "meta": None,
    "detector": None,
}
FINETUNE = {
    "running": False,
    "log": [],
    "result": None,
    "error": None,
    "started_at": None,
    "finished_at": None,
}
INDEX_REBUILD = {
    "running": False,
    "log": [],
    "result": None,
    "error": None,
    "started_at": None,
    "finished_at": None,
    "from_detr": False,
}

app = Flask(__name__)


def _background_busy() -> bool:
    return FINETUNE["running"] or INDEX_REBUILD["running"]


def _clear_crop_dir() -> int:
    n = 0
    if CROP_DIR.exists():
        for p in CROP_DIR.glob("*.jpg"):
            p.unlink()
            n += 1
    return n


def _reload_index_state() -> None:
    STATE["embedder"] = None
    STATE["embeddings"] = None
    STATE["meta"] = None


def _rebuild_search_index(from_detr: bool, log_fn=None) -> dict:
    """重建 DINOv2 检索索引；from_detr=True 时用当前 DETR 检测框。"""
    def log(msg: str):
        if log_fn:
            log_fn(msg)
        print(f"[reindex] {msg}", flush=True)

    cleared = _clear_crop_dir()
    log(f"cleared {cleared} old crops")

    detector = None
    if from_detr:
        from new_detr.detr.infer import DetrDetector

        ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
        if not ckpt.exists():
            raise FileNotFoundError(f"找不到 DETR checkpoint: {ckpt}")
        log(f"DETR detect all fields → {ckpt}")
        detector = DetrDetector(cfg, ckpt)
        STATE["detector"] = detector
    else:
        log("index from saved labels (data/labels/*.json)")

    stats = build_index(cfg, FIELDS, detector=detector)
    _reload_index_state()
    log(f"done n={stats['n']} dim={stats['dim']}")
    return stats


def init_app(config_path: str | None = None) -> None:
    global cfg, FIELDS
    cfg = load_config(config_path)
    FIELDS = load_fields(cfg)
    STATE["field_id"] = FIELDS[0]["id"] if FIELDS else None
    STATE["embedder"] = None
    STATE["embeddings"] = None
    STATE["meta"] = None
    STATE["detector"] = None
    print(f"[app] config={cfg.get('_cfg_path')}  fields={len(FIELDS)}", flush=True)


def _page(name: str) -> str:
    return (ROOT / "app" / name).read_text(encoding="utf-8")


def current_field(file_name: str | None = None) -> dict:
    if file_name:
        for item in FIELDS:
            if item["file"] == file_name or item["id"] == file_name:
                return item
    for item in FIELDS:
        if item["id"] == STATE["field_id"]:
            return item
    return FIELDS[0]


def get_embedder():
    if STATE["embedder"] is None:
        STATE["embedder"] = DinoEmbedder(cfg)
    return STATE["embedder"]


def get_index():
    index_path = resolve_path(cfg, cfg["dinov2"]["index_path"])
    if STATE["embeddings"] is None:
        if not index_path.exists():
            build_index(cfg, FIELDS)
        STATE["embeddings"], STATE["meta"] = load_index(cfg)
    return STATE["embeddings"], STATE["meta"]


def _format_search_response(hits: list, meta: list) -> dict:
    for hit in hits:
        hit["crop_url"] = "/api/crop/" + hit["crop"]
    grouped: dict[str, list] = {}
    for hit in hits:
        grouped.setdefault(hit["file"], []).append(hit)
    fields_out = []
    for item in FIELDS:
        recs = grouped.get(item["file"], [])
        if not recs:
            continue
        fields_out.append({"id": item["id"], "file": item["file"], "count": len(recs), "hits": recs})
    fields_out.sort(key=lambda x: -x["count"])
    return {"hits": hits, "fields": fields_out, "index_size": len(meta)}


@app.get("/")
def home_page():
    return _page("home.html")


@app.get("/search")
def search_page():
    return _page("search.html")


@app.get("/annotate")
def annotate_page():
    return _page("annotate.html")


@app.get("/upload")
def upload_page():
    return _page("upload.html")


@app.get("/api/status")
def api_status():
    detr = resolve_path(cfg, cfg["detr"]["checkpoint"])
    index = resolve_path(cfg, cfg["dinov2"]["index_path"])

    def rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT.resolve()))
        except Exception:
            return str(p)

    return jsonify(
        {
            "n_fields": len(FIELDS),
            "config": str(cfg.get("_cfg_path") or ""),
            "detr_exists": detr.exists(),
            "detr_checkpoint": rel(detr),
            "score_threshold": float(cfg["detr"].get("score_threshold", 0.5)),
            "nms_iou": float(cfg["detr"].get("nms_iou", 0.5)),
            "num_queries": int(cfg["detr"].get("num_queries", 100)),
            "index_exists": index.exists(),
            "index_path": rel(index),
            "finetune_running": FINETUNE["running"],
            "finetune_started_at": FINETUNE["started_at"],
            "finetune_finished_at": FINETUNE["finished_at"],
            "finetune_error": FINETUNE["error"],
            "reindex_running": INDEX_REBUILD["running"],
            "reindex_started_at": INDEX_REBUILD["started_at"],
            "reindex_finished_at": INDEX_REBUILD["finished_at"],
            "reindex_error": INDEX_REBUILD["error"],
            "reindex_from_detr": INDEX_REBUILD["from_detr"],
        }
    )


def _normalize_detections(dets: list, field: dict) -> list[dict]:
    out = []
    w = int(field.get("width") or 512)
    h = int(field.get("height") or 512)
    pix = float(field.get("pixscale") or cfg["data"]["pixscale_arcsec"])
    for d in dets or []:
        box = [float(v) for v in d["bbox"]]
        x0, y0, x1, y1 = box
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        x0 = max(0.0, min(x0, w - 1))
        y0 = max(0.0, min(y0, h - 1))
        x1 = max(x0 + 1.0, min(x1, float(w)))
        y1 = max(y0 + 1.0, min(y1, float(h)))
        cx = float(d.get("cx") if d.get("cx") is not None else (x0 + x1) / 2.0)
        cy = float(d.get("cy") if d.get("cy") is not None else (y0 + y1) / 2.0)
        ra, dec = pix_to_radec(cx, cy, w, h, field.get("ra"), field.get("dec"), pix)
        out.append(
            {
                "bbox": [x0, y0, x1, y1],
                "cx": cx,
                "cy": cy,
                "area": float(d.get("area") if d.get("area") is not None else (x1 - x0) * (y1 - y0)),
                "eccentricity": float(d.get("eccentricity") or 0.0),
                "peak": float(d.get("peak") or 100.0),
                "snr": float(d.get("snr") or 20.0),
                "score": float(d.get("score") if d.get("score") is not None else 1.0),
                "label": d.get("label") or "source",
                "category": d.get("category") or d.get("label") or "source",
                "origin": d.get("origin") or "manual",
                "ra": ra if ra is not None else d.get("ra"),
                "dec": dec if dec is not None else d.get("dec"),
            }
        )
    return out


@app.post("/api/annotate/save")
def api_annotate_save():
    payload = request.get_json(force=True) or {}
    field = current_field(payload.get("file"))
    dets = _normalize_detections(payload.get("detections") or [], field)
    label_dir = ROOT / "data" / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "id": field["id"],
        "file": field["file"],
        "n": len(dets),
        "ra": field.get("ra"),
        "dec": field.get("dec"),
        "detections": dets,
        "edited_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = label_dir / f"{field['id']}.json"
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    reindex_started = False
    if payload.get("auto_reindex") and not _background_busy():
        from_detr = bool(payload.get("reindex_from_detr", False))
        t = threading.Thread(target=_reindex_worker, args=(from_detr,), daemon=True)
        t.start()
        reindex_started = True

    return jsonify(
        {
            "ok": True,
            "n": len(dets),
            "path": str(path),
            "id": field["id"],
            "reindex_started": reindex_started,
        }
    )


@app.post("/api/annotate/rebuild_coco")
def api_annotate_rebuild_coco():
    try:
        stats = rebuild_coco_from_labels(cfg, FIELDS)
        return jsonify({"ok": True, **{k: v for k, v in stats.items() if k != "summary"}})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


def _reindex_worker(from_detr: bool):
    INDEX_REBUILD["running"] = True
    INDEX_REBUILD["error"] = None
    INDEX_REBUILD["result"] = None
    INDEX_REBUILD["log"] = []
    INDEX_REBUILD["from_detr"] = from_detr
    INDEX_REBUILD["started_at"] = datetime.now().isoformat(timespec="seconds")
    INDEX_REBUILD["finished_at"] = None

    def log(msg: str):
        INDEX_REBUILD["log"].append(str(msg))
        print(f"[reindex] {msg}", flush=True)

    try:
        src = "DETR" if from_detr else "labels"
        log(f"rebuild index from {src}…")
        stats = _rebuild_search_index(from_detr, log_fn=log)
        INDEX_REBUILD["result"] = {
            "n": stats.get("n"),
            "dim": stats.get("dim"),
            "index_path": stats.get("index_path"),
            "from_detr": from_detr,
        }
    except Exception as exc:
        INDEX_REBUILD["error"] = f"{exc}\n{traceback.format_exc()}"
        log(f"error: {exc}")
    finally:
        INDEX_REBUILD["running"] = False
        INDEX_REBUILD["finished_at"] = datetime.now().isoformat(timespec="seconds")


def _finetune_worker(epochs: int, resume: bool, reindex_after: bool, reindex_from_detr: bool):
    FINETUNE["running"] = True
    FINETUNE["error"] = None
    FINETUNE["result"] = None
    FINETUNE["log"] = []
    FINETUNE["started_at"] = datetime.now().isoformat(timespec="seconds")
    FINETUNE["finished_at"] = None

    def log(msg: str):
        FINETUNE["log"].append(str(msg))
        print(f"[finetune] {msg}", flush=True)

    try:
        log("rebuild COCO from labels…")
        stats = rebuild_coco_from_labels(cfg, FIELDS)
        log(f"coco tiles={stats['n_tiles']} boxes={stats['n_tile_boxes']}")

        from new_detr.detr.train import train_detr

        local_cfg = json.loads(json.dumps({k: v for k, v in cfg.items() if not str(k).startswith("_")}))
        local_cfg["_root"] = cfg["_root"]
        local_cfg["_cfg_path"] = cfg.get("_cfg_path")
        local_cfg["detr"]["epochs"] = int(epochs)
        if resume:
            ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
            local_cfg["detr"]["resume_checkpoint"] = str(ckpt)
            log(f"resume from {ckpt}")
        else:
            local_cfg["detr"].pop("resume_checkpoint", None)
            log("train from pretrained DETR (no resume)")

        log(f"start train epochs={epochs}")
        result = train_detr(local_cfg, FIELDS)
        FINETUNE["result"] = {
            "best_loss": result.get("best_loss"),
            "n_train": result.get("n_train"),
            "n_val": result.get("n_val"),
            "checkpoint": result.get("checkpoint"),
        }
        STATE["detector"] = None  # 下次推理加载新权重
        log(f"done best_loss={result.get('best_loss')}")

        if reindex_after:
            src = "DETR" if reindex_from_detr else "labels"
            log(f"auto rebuild index from {src}…")
            idx_stats = _rebuild_search_index(reindex_from_detr, log_fn=log)
            FINETUNE["result"]["reindex"] = {
                "n": idx_stats.get("n"),
                "dim": idx_stats.get("dim"),
                "from_detr": reindex_from_detr,
            }
    except Exception as exc:
        FINETUNE["error"] = f"{exc}\n{traceback.format_exc()}"
        log(f"error: {exc}")
    finally:
        FINETUNE["running"] = False
        FINETUNE["finished_at"] = datetime.now().isoformat(timespec="seconds")


@app.post("/api/annotate/rebuild_index")
def api_annotate_rebuild_index():
    if _background_busy():
        return jsonify({"error": "已有后台任务在跑（微调或重建索引）"}), 409
    payload = request.get_json(force=True) or {}
    from_detr = bool(payload.get("from_detr", True))
    if from_detr:
        ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
        if not ckpt.exists():
            return jsonify({"error": f"找不到 checkpoint: {ckpt}"}), 400
    t = threading.Thread(target=_reindex_worker, args=(from_detr,), daemon=True)
    t.start()
    return jsonify({"ok": True, "from_detr": from_detr})


@app.get("/api/annotate/reindex_status")
def api_annotate_reindex_status():
    return jsonify(
        {
            "running": INDEX_REBUILD["running"],
            "log": INDEX_REBUILD["log"][-40:],
            "result": INDEX_REBUILD["result"],
            "error": INDEX_REBUILD["error"],
            "started_at": INDEX_REBUILD["started_at"],
            "finished_at": INDEX_REBUILD["finished_at"],
            "from_detr": INDEX_REBUILD["from_detr"],
        }
    )


@app.post("/api/annotate/finetune")
def api_annotate_finetune():
    if _background_busy():
        return jsonify({"error": "已有后台任务在跑"}), 409
    payload = request.get_json(force=True) or {}
    epochs = int(payload.get("epochs") or 10)
    resume = bool(payload.get("resume", True))
    reindex_after = bool(payload.get("reindex_after", True))
    reindex_from_detr = bool(payload.get("reindex_from_detr", True))
    if resume:
        ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
        if not ckpt.exists():
            return jsonify({"error": f"找不到 checkpoint: {ckpt}"}), 400
    if reindex_after and reindex_from_detr and not resolve_path(cfg, cfg["detr"]["checkpoint"]).exists():
        return jsonify({"error": "微调后需 DETR 建索引，但找不到 checkpoint"}), 400
    t = threading.Thread(
        target=_finetune_worker,
        args=(epochs, resume, reindex_after, reindex_from_detr),
        daemon=True,
    )
    t.start()
    return jsonify(
        {
            "ok": True,
            "epochs": epochs,
            "resume": resume,
            "reindex_after": reindex_after,
            "reindex_from_detr": reindex_from_detr,
        }
    )


@app.get("/api/annotate/finetune_status")
def api_annotate_finetune_status():
    return jsonify(
        {
            "running": FINETUNE["running"],
            "log": FINETUNE["log"][-40:],
            "result": FINETUNE["result"],
            "error": FINETUNE["error"],
            "started_at": FINETUNE["started_at"],
            "finished_at": FINETUNE["finished_at"],
        }
    )


@app.get("/api/fields")
def api_fields():
    field = current_field()
    return jsonify({"fields": FIELDS, "current_id": field["id"], "current_file": field["file"]})


@app.post("/api/select")
def api_select():
    payload = request.get_json(force=True) or {}
    field = current_field(payload.get("file") or payload.get("id"))
    STATE["field_id"] = field["id"]
    return jsonify({"ok": True, "id": field["id"], "file": field["file"]})


@app.get("/api/image")
def api_image():
    field = current_field(request.args.get("file"))
    path = Path(field["path"])
    return send_from_directory(path.parent, path.name)


@app.get("/api/preview")
def api_preview():
    field = current_field(request.args.get("file"))
    path = Path(field["path"])
    return send_from_directory(path.parent, path.name)


@app.get("/api/crop/<name>")
def api_crop(name: str):
    """直接返回原始裁剪图，不做拉伸/重裁。"""
    path = CROP_DIR / Path(name).name
    if not path.exists():
        return ("not found", 404)
    return send_from_directory(path.parent, path.name)


@app.get("/api/labels")
def api_labels():
    field = current_field(request.args.get("file"))
    label_path = ROOT / "data" / "labels" / f"{field['id']}.json"
    if label_path.exists():
        rec = load_field_labels(cfg, field["id"])
        return jsonify({"detections": rec.get("detections") or []})
    image = Image.open(field["path"]).convert("RGB")
    dets = detect_image(
        image, cfg, ra0=field.get("ra"), dec0=field.get("dec"),
        pixscale=float(field.get("pixscale", cfg["data"]["pixscale_arcsec"])),
    )
    return jsonify({"detections": dets})


@app.post("/api/detr")
def api_detr():
    payload = request.get_json(force=True) or {}
    field = current_field(payload.get("file"))
    ckpt = resolve_path(cfg, cfg["detr"]["checkpoint"])
    if not ckpt.exists():
        return jsonify({"error": "还没有 DETR 权重，请先运行 scripts/02_train_detr.py"}), 400
    if STATE["detector"] is None:
        from new_detr.detr.infer import DetrDetector
        STATE["detector"] = DetrDetector(cfg, ckpt)
    image = Image.open(field["path"]).convert("RGB")
    score_thr = payload.get("score_threshold")
    nms_iou = payload.get("nms_iou")
    try:
        score_thr = float(score_thr) if score_thr is not None else None
        nms_iou = float(nms_iou) if nms_iou is not None else None
    except (TypeError, ValueError):
        return jsonify({"error": "score_threshold / nms_iou 必须是数字"}), 400
    if score_thr is not None:
        score_thr = max(0.01, min(0.99, score_thr))
    if nms_iou is not None:
        nms_iou = max(0.05, min(0.95, nms_iou))
    dets = STATE["detector"].detect(
        image, ra0=field.get("ra"), dec0=field.get("dec"),
        pixscale=float(field.get("pixscale", cfg["data"]["pixscale_arcsec"])),
        score_thr=score_thr,
        nms_iou=nms_iou,
    )
    used_score = float(cfg["detr"]["score_threshold"] if score_thr is None else score_thr)
    used_nms = float(cfg["detr"]["nms_iou"] if nms_iou is None else nms_iou)
    return jsonify(
        {
            "detections": dets,
            "n": len(dets),
            "score_threshold": used_score,
            "nms_iou": used_nms,
        }
    )


@app.post("/api/search")
def api_search():
    payload = request.get_json(force=True) or {}
    box = payload.get("box")
    if not box or len(box) != 4:
        return jsonify({"error": "box must be [x0,y0,x1,y1]"}), 400
    if payload.get("threshold") is not None:
        cfg["dinov2"]["sim_threshold"] = float(payload["threshold"])
    field = current_field(payload.get("file"))
    image = Image.open(field["path"]).convert("RGB")
    embeddings, meta = get_index()
    hits = search_prompt(
        cfg, image, [float(v) for v in box],
        embeddings=embeddings, meta=meta, embedder=get_embedder(),
        prompt_field_id=field["id"],
    )
    out = _format_search_response(hits, meta)
    out["prompt_file"] = field["file"]
    return jsonify(out)


@app.post("/api/upload/search")
def api_upload_search():
    if "image" not in request.files:
        return jsonify({"error": "缺少 image 文件"}), 400
    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"error": "请上传图片文件"}), 400
    ext = Path(file.filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        return jsonify({"error": "仅支持 JPG / PNG / WEBP"}), 400
    try:
        image = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "无法解析图片"}), 400

    whole_image = request.form.get("whole_image", "0") in ("1", "true", "True", "yes")
    box = None
    raw_box = request.form.get("box")
    if raw_box:
        try:
            parsed = json.loads(raw_box)
            if not isinstance(parsed, list) or len(parsed) != 4:
                raise ValueError("bad box")
            box = [float(v) for v in parsed]
        except Exception:
            return jsonify({"error": "box 必须是 [x0,y0,x1,y1]"}), 400

    threshold = request.form.get("threshold")
    thr = None
    if threshold not in (None, ""):
        try:
            thr = float(threshold)
        except (TypeError, ValueError):
            return jsonify({"error": "threshold 必须是数字"}), 400

    if not whole_image and not box:
        return jsonify({"error": "请画 prompt 框，或勾选整图作为 prompt"}), 400

    index_path = resolve_path(cfg, cfg["dinov2"]["index_path"])
    if not index_path.exists():
        return jsonify({"error": "DINOv2 索引缺失，请先运行 scripts/04_build_index.py"}), 400

    embeddings, meta = get_index()
    hits = search_upload(
        cfg,
        image,
        prompt_box=box,
        whole_image=whole_image,
        embeddings=embeddings,
        meta=meta,
        embedder=get_embedder(),
        threshold=thr,
    )
    return jsonify(_format_search_response(hits, meta))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="配置文件，如 configs/euclid.yaml")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    init_app(args.config)
    host = args.host or cfg["app"]["host"]
    port = args.port or int(cfg["app"]["port"])
    print(f"Home UI:     http://127.0.0.1:{port}/")
    print(f"Search UI:   http://127.0.0.1:{port}/search")
    print(f"Upload UI:   http://127.0.0.1:{port}/upload")
    print(f"Annotate UI: http://127.0.0.1:{port}/annotate")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
