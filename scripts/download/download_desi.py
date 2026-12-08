#!/usr/bin/env python3
"""下载 DESI / Legacy Survey cutout JPG。

默认读取 desi_euclid_overlap 的 1000 个随机光谱足迹区域，
保存到同目录 cutouts/；支持并行、断点续传、失败重试。

示例:
  # 下载 1000 个随机区域（默认）
  python scripts/download/download_desi.py

  # 指定目录 / 并行数
  python scripts/download/download_desi.py --workers 8 --force

  # 旧的小目录
  python scripts/download/download_desi.py \\
    --json ../data/desi_fields.json --out ../data

  # 单个坐标
  python scripts/download/download_desi.py --ra 150.1166 --dec 2.2058 --id cosmos
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # New_DETR
PROJ = ROOT.parents[1]  # Progect
OVERLAP_DATA = PROJ / "desi_euclid_overlap" / "data"

DEFAULT_JSON = OVERLAP_DATA / "desi_random_regions_1000.json"
DEFAULT_CSV = OVERLAP_DATA / "desi_random_regions_1000.csv"
DEFAULT_OUT = OVERLAP_DATA / "cutouts"

LAYER = "ls-dr11"
PIXSCALE = 0.13
SIZE = 1024


def cutout_url(
    ra: float,
    dec: float,
    layer: str = LAYER,
    pixscale: float = PIXSCALE,
    size: int = SIZE,
) -> str:
    return (
        "https://www.legacysurvey.org/viewer/cutout.jpg"
        f"?ra={ra}&dec={dec}&layer={layer}&pixscale={pixscale}&size={size}"
    )


def default_filename(field_id: str, ra: float, dec: float) -> str:
    return f"desi_{field_id}_ra{ra}_dec{dec}.jpg"


def load_catalog(json_path: Path | None, csv_path: Path | None) -> tuple[list[dict], dict]:
    """返回 (fields, meta)。meta 含 layer / pixscale_arcsec / size_pix。"""
    meta = {"layer": LAYER, "pixscale_arcsec": PIXSCALE, "size_pix": SIZE}

    if json_path and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        meta["layer"] = data.get("layer", LAYER)
        meta["pixscale_arcsec"] = float(data.get("pixscale_arcsec", PIXSCALE))
        meta["size_pix"] = int(data.get("size_pix", SIZE))
        fields = []
        for item in data.get("fields", []):
            ra, dec = float(item["ra"]), float(item["dec"])
            layer = item.get("layer") or meta["layer"]
            pixscale = float(item.get("pixscale_arcsec") or meta["pixscale_arcsec"])
            size = int(item.get("size_pix") or meta["size_pix"])
            fields.append(
                {
                    "id": item["id"],
                    "ra": ra,
                    "dec": dec,
                    "note": item.get("note") or item.get("tracer_file") or "",
                    "file": item.get("file") or default_filename(item["id"], ra, dec),
                    "url": item.get("url") or cutout_url(ra, dec, layer, pixscale, size),
                    "layer": layer,
                    "pixscale_arcsec": pixscale,
                    "size_pix": size,
                }
            )
        return fields, meta

    if csv_path and csv_path.exists():
        fields = []
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ra, dec = float(row["ra"]), float(row["dec"])
                fid = row.get("id") or f"ra{ra}_dec{dec}"
                layer = row.get("layer") or LAYER
                pixscale = float(row.get("pixscale_arcsec") or PIXSCALE)
                size = int(float(row.get("size_pix") or SIZE))
                fields.append(
                    {
                        "id": fid,
                        "ra": ra,
                        "dec": dec,
                        "note": row.get("note") or row.get("tracer_file") or "",
                        "file": row.get("file") or default_filename(fid, ra, dec),
                        "url": row.get("url") or cutout_url(ra, dec, layer, pixscale, size),
                        "layer": layer,
                        "pixscale_arcsec": pixscale,
                        "size_pix": size,
                    }
                )
        return fields, meta

    return [], meta


def download_one(url: str, path: Path, timeout: int = 90, retries: int = 3) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            rsp = requests.get(url, timeout=timeout)
            rsp.raise_for_status()
            if len(rsp.content) < 1000:
                raise RuntimeError(f"response too small ({len(rsp.content)} bytes)")
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(rsp.content)
            with Image.open(tmp) as im:
                w, h = im.size
                im.verify()
            tmp.replace(path)
            return {
                "ok": True,
                "bytes": path.stat().st_size,
                "width": w,
                "height": h,
                "file": path.name,
                "url": url,
            }
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(0.8 * attempt)
    raise RuntimeError(str(last_err))


def save_manifest(fields: list[dict], out_dir: Path, meta: dict, name: str = "download_manifest") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        **meta,
        "n": len(fields),
        "n_ok": sum(1 for x in fields if x.get("ok")),
        "fields": fields,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = [
        "id", "ra", "dec", "file", "ok", "bytes", "width", "height",
        "note", "layer", "pixscale_arcsec", "size_pix", "url", "error",
    ]
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for item in fields:
            writer.writerow({k: item.get(k, "") for k in cols})


def process_item(item: dict, out_dir: Path, force: bool) -> dict:
    path = out_dir / Path(item["file"]).name
    if path.exists() and path.stat().st_size > 1000 and not force:
        try:
            with Image.open(path) as im:
                w, h = im.size
            return {
                **item,
                "ok": True,
                "bytes": path.stat().st_size,
                "width": w,
                "height": h,
                "skipped": True,
                "file": path.name,
            }
        except Exception:
            pass
    try:
        info = download_one(item["url"], path)
        return {**item, **info, "skipped": False}
    except Exception as exc:
        return {
            **item,
            "ok": False,
            "bytes": 0,
            "width": 0,
            "height": 0,
            "skipped": False,
            "error": str(exc),
            "file": path.name,
        }


def main():
    parser = argparse.ArgumentParser(description="Download DESI Legacy Survey cutouts")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"保存目录，默认 {DEFAULT_OUT}")
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON, help=f"区域目录 JSON，默认 {DEFAULT_JSON}")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--force", action="store_true", help="已存在也重新下载")
    parser.add_argument("--workers", type=int, default=6, help="并行下载线程数")
    parser.add_argument("--limit", type=int, default=None, help="只下前 N 个（调试用）")
    parser.add_argument("--id", default=None, help="只下指定 id")
    parser.add_argument("--ra", type=float, default=None)
    parser.add_argument("--dec", type=float, default=None)
    parser.add_argument("--note", default="")
    parser.add_argument("--pixscale", type=float, default=None, help="覆盖像素尺度（arcsec），并重建 url")
    parser.add_argument("--size", type=int, default=None, help="覆盖 cutout 边长（pix），并重建 url")
    args = parser.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ra is not None and args.dec is not None:
        fid = args.id or f"ra{args.ra}_dec{args.dec}"
        pix = float(args.pixscale or PIXSCALE)
        size = int(args.size or SIZE)
        fields = [
            {
                "id": fid,
                "ra": args.ra,
                "dec": args.dec,
                "note": args.note,
                "file": default_filename(fid, args.ra, args.dec),
                "url": cutout_url(args.ra, args.dec, LAYER, pix, size),
                "layer": LAYER,
                "pixscale_arcsec": pix,
                "size_pix": size,
            }
        ]
        meta = {"layer": LAYER, "pixscale_arcsec": pix, "size_pix": size}
    else:
        fields, meta = load_catalog(args.json, args.csv)
        if not fields:
            raise SystemExit(f"未找到目录: {args.json} 或 {args.csv}")
        if args.id:
            fields = [f for f in fields if f["id"] == args.id]
            if not fields:
                raise SystemExit(f"找不到 id={args.id}")
        if args.limit is not None:
            fields = fields[: args.limit]
        if args.pixscale is not None or args.size is not None:
            pix = float(args.pixscale if args.pixscale is not None else meta["pixscale_arcsec"])
            size = int(args.size if args.size is not None else meta["size_pix"])
            meta["pixscale_arcsec"] = pix
            meta["size_pix"] = size
            for item in fields:
                item["pixscale_arcsec"] = pix
                item["size_pix"] = size
                item["url"] = cutout_url(item["ra"], item["dec"], item.get("layer") or LAYER, pix, size)

    print(f"[catalog] {len(fields)} fields")
    print(f"[out]     {out_dir}")
    print(f"[meta]    layer={meta.get('layer')} pixscale={meta.get('pixscale_arcsec')} size={meta.get('size_pix')}")
    print(f"[workers] {args.workers}")

    results: list[dict] = []
    n_ok = n_skip = n_fail = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(process_item, item, out_dir, args.force): item for item in fields}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            if rec.get("skipped"):
                n_skip += 1
                tag = "skip"
            elif rec.get("ok"):
                n_ok += 1
                tag = "ok  "
            else:
                n_fail += 1
                tag = "fail"
            msg = rec.get("error") or f"{rec.get('bytes', 0)} bytes"
            print(f"[{i}/{len(fields)}] {tag}  {rec['id']:16s}  {msg}")

    # 按原目录顺序排回去
    order = {item["id"]: i for i, item in enumerate(fields)}
    results.sort(key=lambda r: order.get(r["id"], 10**9))

    save_manifest(results, out_dir, meta)
    dt = time.time() - t0
    print(
        f"done: ok={n_ok} skip={n_skip} fail={n_fail} / {len(results)}  "
        f"in {dt:.1f}s -> {out_dir}"
    )
    print(f"manifest: {out_dir / 'download_manifest.csv'}")


if __name__ == "__main__":
    main()
