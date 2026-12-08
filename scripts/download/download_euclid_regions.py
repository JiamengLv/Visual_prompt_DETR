#!/usr/bin/env python3
"""批量下载 Euclid Q1 彩色 cutout（hips2fits）。

默认读取 desi_euclid_overlap 的 1000 个随机深场区域，
保存到 data/euclid_cutouts/；支持并行、断点续传、失败重试。

示例:
  # 下载 1000 个随机区域（默认）
  python scripts/download/download_euclid_regions.py

  # 指定并行 / 尺寸
  python scripts/download/download_euclid_regions.py --workers 3 --size 512

  # 调试只下前 5 个
  python scripts/download/download_euclid_regions.py --limit 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # New_DETR
PROJ = ROOT.parents[1]  # Progect
OVERLAP_DATA = PROJ / "desi_euclid_overlap" / "data"

DEFAULT_JSON = OVERLAP_DATA / "euclid_random_regions_1000.json"
DEFAULT_CSV = OVERLAP_DATA / "euclid_random_regions_1000.csv"
DEFAULT_OUT = OVERLAP_DATA / "euclid_cutouts"

# 复用单点下载逻辑
sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_euclid_edfn_color import (  # noqa: E402
    EUCLID_COLOR_HIPS,
    EUCLID_VIS_PIXSCALE_ARCSEC,
    download_color_cutout,
    fov_from_size,
)


def load_catalog(json_path: Path | None, csv_path: Path | None) -> tuple[list[dict], dict]:
    meta = {
        "hips": EUCLID_COLOR_HIPS,
        "pixscale_arcsec": EUCLID_VIS_PIXSCALE_ARCSEC,
        "size_pix": 512,
    }
    if json_path and json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        meta["hips"] = data.get("hips", meta["hips"])
        meta["pixscale_arcsec"] = float(data.get("pixscale_arcsec", meta["pixscale_arcsec"]))
        meta["size_pix"] = int(data.get("size_pix", meta["size_pix"]))
        fields = []
        for item in data.get("fields", []):
            ra, dec = float(item["ra"]), float(item["dec"])
            fid = item["id"]
            fields.append(
                {
                    "id": fid,
                    "ra": ra,
                    "dec": dec,
                    "field": item.get("field", ""),
                    "file": item.get("file") or f"{fid}_ra{ra:.4f}_dec{dec:.4f}.jpg",
                    "pixscale_arcsec": float(item.get("pixscale_arcsec") or meta["pixscale_arcsec"]),
                    "size_pix": int(item.get("size_pix") or meta["size_pix"]),
                    "hips": item.get("hips") or meta["hips"],
                }
            )
        return fields, meta

    if csv_path and csv_path.exists():
        fields = []
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ra, dec = float(row["ra"]), float(row["dec"])
                fid = row.get("id") or f"ra{ra}_dec{dec}"
                fields.append(
                    {
                        "id": fid,
                        "ra": ra,
                        "dec": dec,
                        "field": row.get("field", ""),
                        "file": row.get("file") or f"{fid}_ra{ra:.4f}_dec{dec:.4f}.jpg",
                        "pixscale_arcsec": float(row.get("pixscale_arcsec") or meta["pixscale_arcsec"]),
                        "size_pix": int(float(row.get("size_pix") or meta["size_pix"])),
                        "hips": row.get("hips") or meta["hips"],
                    }
                )
        return fields, meta

    return [], meta


def process_item(
    item: dict,
    out_dir: Path,
    *,
    force: bool,
    timeout: float,
    retries: int,
    fmt: str,
) -> dict:
    path = out_dir / Path(item["file"]).name
    size = int(item["size_pix"])
    pixscale = float(item["pixscale_arcsec"])
    fov_deg = fov_from_size(size, pixscale)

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
                "fov_deg": fov_deg,
                "skipped": True,
                "file": path.name,
            }
        except Exception:
            pass

    try:
        # 压制逐次 print 噪声：临时静默由 download 内 print；批量时仍保留失败信息
        info = download_color_cutout(
            item["ra"],
            item["dec"],
            path,
            hips=item.get("hips") or EUCLID_COLOR_HIPS,
            width=size,
            height=size,
            fov_deg=fov_deg,
            fmt=fmt,
            pixscale_arcsec=pixscale,
            timeout=timeout,
            retries=retries,
        )
        return {
            **item,
            "ok": True,
            "bytes": info["bytes"],
            "width": info["width"],
            "height": info["height"],
            "fov_deg": fov_deg,
            "skipped": False,
            "file": path.name,
        }
    except Exception as exc:
        return {
            **item,
            "ok": False,
            "bytes": 0,
            "width": 0,
            "height": 0,
            "fov_deg": fov_deg,
            "skipped": False,
            "error": str(exc),
            "file": path.name,
        }


def save_manifest(fields: list[dict], out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        **meta,
        "n": len(fields),
        "n_ok": sum(1 for x in fields if x.get("ok")),
        "fields": fields,
    }
    (out_dir / "download_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    cols = [
        "id", "ra", "dec", "field", "file", "ok", "skipped", "bytes",
        "width", "height", "fov_deg", "pixscale_arcsec", "size_pix", "hips", "error",
    ]
    with (out_dir / "download_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for item in fields:
            writer.writerow({k: item.get(k, "") for k in cols})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--json", type=Path, default=DEFAULT_JSON)
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=3, help="并行数（hips2fits 建议 2~4）")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--id", default=None)
    p.add_argument("--size", type=int, default=None, help="覆盖边长像素，默认用目录里的 size_pix")
    p.add_argument("--pixscale", type=float, default=None, help="覆盖像素尺度 arcsec/pix")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--retries", type=int, default=4)
    p.add_argument("--format", default="jpg", choices=["jpg", "png", "fits"])
    args = p.parse_args()

    fields, meta = load_catalog(args.json, args.csv)
    if not fields:
        raise SystemExit(f"未找到目录: {args.json} 或 {args.csv}；请先运行 sample_euclid_regions.py")

    if args.id:
        fields = [f for f in fields if f["id"] == args.id]
        if not fields:
            raise SystemExit(f"找不到 id={args.id}")
    if args.limit is not None:
        fields = fields[: args.limit]

    if args.size is not None or args.pixscale is not None:
        size = int(args.size if args.size is not None else meta["size_pix"])
        pix = float(args.pixscale if args.pixscale is not None else meta["pixscale_arcsec"])
        meta["size_pix"] = size
        meta["pixscale_arcsec"] = pix
        for item in fields:
            item["size_pix"] = size
            item["pixscale_arcsec"] = pix

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fov = fov_from_size(int(meta["size_pix"]), float(meta["pixscale_arcsec"]))
    print(f"[catalog] {len(fields)} fields")
    print(f"[out]     {out_dir}")
    print(
        f"[meta]    hips={meta.get('hips')}  size={meta.get('size_pix')}  "
        f"pixscale={meta.get('pixscale_arcsec')}  fov={fov:.5f} deg"
    )
    print(f"[workers] {args.workers}  timeout={args.timeout}s")

    results: list[dict] = []
    n_ok = n_skip = n_fail = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                process_item,
                item,
                out_dir,
                force=args.force,
                timeout=args.timeout,
                retries=args.retries,
                fmt=args.format,
            ): item
            for item in fields
        }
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
            print(f"[{i}/{len(fields)}] {tag}  {rec['id']:18s}  {msg}")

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
