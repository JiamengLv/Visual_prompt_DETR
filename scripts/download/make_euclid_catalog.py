#!/usr/bin/env python3
"""从 Euclid 随机区域目录 + cutouts 生成训练用 fields JSON（含 ok / 文件校验）。

示例:
  python scripts/download/make_euclid_catalog.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PROJ = ROOT.parents[1]
DEFAULT_REGIONS = PROJ / "desi_euclid_overlap" / "data" / "euclid_random_regions_1000.json"
DEFAULT_IMG = PROJ / "desi_euclid_overlap" / "data" / "euclid_cutouts"
DEFAULT_OUT = PROJ / "desi_euclid_overlap" / "data" / "euclid_fields_1000.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--regions", type=Path, default=DEFAULT_REGIONS)
    p.add_argument("--image-dir", type=Path, default=DEFAULT_IMG)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    data = json.loads(args.regions.read_text(encoding="utf-8"))
    fields = []
    n_miss = 0
    for item in data.get("fields", []):
        path = args.image_dir / Path(item["file"]).name
        if not path.exists() or path.stat().st_size < 1000:
            n_miss += 1
            continue
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:
            n_miss += 1
            continue
        fields.append(
            {
                "id": item["id"],
                "ra": item["ra"],
                "dec": item["dec"],
                "note": item.get("field", ""),
                "file": path.name,
                "pixscale_arcsec": float(item.get("pixscale_arcsec") or data.get("pixscale_arcsec", 0.1)),
                "size_pix": int(item.get("size_pix") or data.get("size_pix") or max(w, h)),
                "width": w,
                "height": h,
                "bytes": path.stat().st_size,
                "ok": True,
            }
        )

    payload = {
        "hips": data.get("hips", "CDS/P/Euclid/Q1/color"),
        "pixscale_arcsec": float(data.get("pixscale_arcsec", 0.1)),
        "size_pix": int(data.get("size_pix", 512)),
        "n": len(fields),
        "n_missing": n_miss,
        "fields": fields,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[wrote] {args.out}  n={len(fields)} missing={n_miss}")


if __name__ == "__main__":
    main()
