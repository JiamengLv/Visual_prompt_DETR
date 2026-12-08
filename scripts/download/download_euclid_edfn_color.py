#!/usr/bin/env python3
"""用 CDS hips2fits 下载 Euclid Q1 彩色图（EDF-N 等）。

HiPS: CDS/P/Euclid/Q1/color
  深场配色 = NISP.H + NISP.Y + VIS（彩色），VIS 作亮度

默认中心：Euclid Deep Field North
  17:58:55.9 +66:01:03.7  ≈  RA 269.7329°  Dec +66.0177°

默认分辨率：Euclid VIS 原生像素尺度 0.1 arcsec/pix
  （由 size 与 pixscale 自动推 fov，保证采样对齐 Euclid）

文档: https://astroquery.readthedocs.io/en/latest/hips2fits/hips2fits.html

示例:
  # EDF-N，512×512 @ 0.1\"/pix（fov≈51.2\"）
  python scripts/download/download_euclid_edfn_color.py

  # 指定视场，自动算像素数（仍用 0.1\"/pix）
  python scripts/download/download_euclid_edfn_color.py --fov-deg 0.1

  # 使用 HiPS 最细像素尺度 ≈0.0503\"/pix
  python scripts/download/download_euclid_edfn_color.py --pixscale 0.0503 --size 512
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle, Latitude, Longitude, SkyCoord
from astropy.io import fits
from astroquery.hips2fits import hips2fits
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT.parents[1] / "desi_euclid_overlap" / "data" / "euclid_cutouts"

EUCLID_COLOR_HIPS = "CDS/P/Euclid/Q1/color"

# Euclid 官方像素尺度
EUCLID_VIS_PIXSCALE_ARCSEC = 0.1          # VIS
EUCLID_NISP_PIXSCALE_ARCSEC = 0.3         # NISP
# CDS color HiPS 最细层（properties: hips_pixel_scale = 1.397E-5 deg）
EUCLID_HIPS_PIXSCALE_ARCSEC = 1.397e-5 * 3600.0  # ≈ 0.0503\"/pix

# Q1 官方中心（Euclid Collaboration Q1 overview）
EUCLID_FIELDS = {
    "EDF-N": {
        "coord": SkyCoord(269.733 * u.deg, 66.018 * u.deg),
        "note": "Euclid Deep Field North",
        "radius_deg": 2.55,
    },
    "EDF-S": {
        "coord": SkyCoord(61.241 * u.deg, -48.423 * u.deg),
        "note": "Euclid Deep Field South",
        "radius_deg": 2.82,
    },
    "EDF-F": {
        "coord": SkyCoord(52.932 * u.deg, -28.088 * u.deg),
        "note": "Euclid Deep Field Fornax",
        "radius_deg": 1.85,
    },
}


def fov_from_size(size_pix: int, pixscale_arcsec: float) -> float:
    """长边视场（度）= N_pix * pixscale / 3600。"""
    return size_pix * pixscale_arcsec / 3600.0


def size_from_fov(fov_deg: float, pixscale_arcsec: float) -> int:
    """按 Euclid 像素尺度，由视场反推边长像素。"""
    return max(1, int(round(fov_deg * 3600.0 / pixscale_arcsec)))


def save_array_image(arr: np.ndarray, path: Path, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt.lower() not in {"jpg", "jpeg", "png"}:
        raise ValueError(f"use fits writer for format={fmt}")
    data = np.asarray(arr)
    if data.dtype != np.uint8:
        if np.nanmax(data) <= 1.0:
            data = (np.clip(data, 0, 1) * 255).astype(np.uint8)
        else:
            data = np.clip(data, 0, 255).astype(np.uint8)
    if data.ndim == 2:
        Image.fromarray(data, mode="L").save(path)
    elif data.ndim == 3 and data.shape[2] >= 3:
        Image.fromarray(data[:, :, :3], mode="RGB").save(path)
    else:
        raise ValueError(f"unexpected image shape {data.shape}")


def download_color_cutout(
    ra_deg: float,
    dec_deg: float,
    out_path: Path,
    *,
    hips: str = EUCLID_COLOR_HIPS,
    width: int = 512,
    height: int | None = None,
    fov_deg: float = 0.05,
    projection: str = "TAN",
    fmt: str = "jpg",
    pixscale_arcsec: float = EUCLID_VIS_PIXSCALE_ARCSEC,
    timeout: float = 300.0,
    retries: int = 4,
) -> dict:
    height = height or width
    print(
        f"[query] hips={hips}\n"
        f"        ra={ra_deg:.6f} dec={dec_deg:.6f}\n"
        f"        size={width}x{height}  fov={fov_deg:.6f} deg "
        f"({fov_deg*60:.3f} arcmin)\n"
        f"        pixscale={pixscale_arcsec:.4f} arcsec/pix  format={fmt}\n"
        f"        timeout={timeout:.0f}s  retries={retries}"
    )

    servers = [
        "https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
        "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits",
    ]
    last_err: Exception | None = None
    result = None
    for attempt in range(1, retries + 1):
        for server in servers:
            try:
                hips2fits.server = server
                hips2fits.timeout = timeout
                print(f"  try#{attempt}  {server}")
                result = hips2fits.query(
                    hips=hips,
                    width=width,
                    height=height,
                    ra=Longitude(ra_deg * u.deg),
                    dec=Latitude(dec_deg * u.deg),
                    fov=Angle(fov_deg * u.deg),
                    projection=projection,
                    get_query_payload=False,
                    format=fmt,
                )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"  fail: {type(exc).__name__}: {exc}")
                time.sleep(min(30.0, 2.0 * attempt))
        if last_err is None:
            break
    if last_err is not None or result is None:
        raise RuntimeError(f"hips2fits failed after retries: {last_err}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt.lower() == "fits":
        if hasattr(result, "writeto"):
            result.writeto(out_path, overwrite=True)
        else:
            fits.PrimaryHDU(np.asarray(result)).writeto(out_path, overwrite=True)
    else:
        save_array_image(np.asarray(result), out_path, fmt)

    info = {
        "ok": True,
        "file": str(out_path),
        "bytes": out_path.stat().st_size,
        "hips": hips,
        "ra": ra_deg,
        "dec": dec_deg,
        "width": width,
        "height": height,
        "fov_deg": fov_deg,
        "fov_arcmin": fov_deg * 60.0,
        "pixscale_arcsec": pixscale_arcsec,
        "projection": projection,
        "format": fmt,
        "timeout": timeout,
    }
    print(f"[wrote] {out_path}  ({info['bytes']/1e6:.2f} MB)")
    return info


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--field", default="EDF-N", choices=sorted(EUCLID_FIELDS), help="Euclid 深场")
    p.add_argument("--ra", type=float, default=None, help="覆盖默认中心 RA [deg]")
    p.add_argument("--dec", type=float, default=None, help="覆盖默认中心 Dec [deg]")
    p.add_argument(
        "--pixscale",
        type=float,
        default=EUCLID_VIS_PIXSCALE_ARCSEC,
        help=(
            f"像素尺度 arcsec/pix（默认 Euclid VIS={EUCLID_VIS_PIXSCALE_ARCSEC}；"
            f"NISP={EUCLID_NISP_PIXSCALE_ARCSEC}；HiPS≈{EUCLID_HIPS_PIXSCALE_ARCSEC:.4f}）"
        ),
    )
    p.add_argument(
        "--size",
        type=int,
        default=512,
        help="输出边长像素（宽=高，默认 512）。与 --pixscale 一起决定 fov；若同时给 --fov-deg 则以 fov 为准并重算 size",
    )
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument(
        "--fov-deg",
        type=float,
        default=None,
        help="视场（度，长边）。若指定，则按 Euclid pixscale 反推像素数（可覆盖 --size）",
    )
    p.add_argument("--projection", default="TAN", help="天球投影，默认 TAN")
    p.add_argument("--format", default="jpg", choices=["jpg", "png", "fits"], help="彩色用 jpg/png")
    p.add_argument("--hips", default=EUCLID_COLOR_HIPS, help="HiPS id")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--out-name", default=None, help="输出文件名，默认按场名自动生成")
    p.add_argument(
        "--max-side",
        type=int,
        default=8192,
        help="安全上限：单边最大像素，防止 fov 过大导致内存爆掉",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="hips2fits HTTP 读超时（秒），大图建议 300~900；默认 300",
    )
    p.add_argument("--retries", type=int, default=4, help="超时/失败重试次数（会轮换主站与镜像）")
    return p.parse_args()


def main():
    args = parse_args()
    info = EUCLID_FIELDS[args.field]
    center = info["coord"]
    ra = float(args.ra) if args.ra is not None else center.ra.deg
    dec = float(args.dec) if args.dec is not None else center.dec.deg
    pixscale = float(args.pixscale)

    if args.fov_deg is not None:
        fov_deg = float(args.fov_deg)
        side = size_from_fov(fov_deg, pixscale)
        width = int(args.width or side)
        height = int(args.height or side)
        # 若用户又指定了 width/height，仍用给定 fov，但打印实际采样
    else:
        width = int(args.width or args.size)
        height = int(args.height or args.size)
        fov_deg = fov_from_size(max(width, height), pixscale)

    if max(width, height) > args.max_side:
        raise SystemExit(
            f"请求尺寸 {width}x{height} 超过 --max-side={args.max_side}；"
            f"请减小 --fov-deg 或 --size（0.1\"/pix 下 1° ≈ 36000 px）"
        )

    fmt = args.format.lower()
    if fmt == "jpeg":
        fmt = "jpg"

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_name:
        out_path = out_dir / args.out_name
    else:
        out_path = out_dir / (
            f"euclid_q1_color_{args.field.lower().replace('-', '')}"
            f"_ra{ra:.4f}_dec{dec:.4f}"
            f"_ps{pixscale:g}_fov{fov_deg:.5f}_s{width}.{fmt}"
        )

    print(f"[field] {args.field}: {info['note']}")
    print(f"        sexagesimal center = {center.to_string('hmsdms')}")
    print(f"[res]   Euclid-matched pixscale = {pixscale} arcsec/pix")
    print(
        f"        => {width}x{height} pix covers "
        f"{fov_deg:.6f} deg = {fov_deg*60:.3f} arcmin = {fov_deg*3600:.1f} arcsec"
    )

    rec = download_color_cutout(
        ra,
        dec,
        out_path,
        hips=args.hips,
        width=width,
        height=height,
        fov_deg=fov_deg,
        projection=args.projection,
        fmt=fmt,
        pixscale_arcsec=pixscale,
        timeout=float(args.timeout),
        retries=int(args.retries),
    )
    meta_path = out_path.with_suffix(out_path.suffix + ".json")
    meta = {
        **rec,
        "field": args.field,
        "note": info["note"],
        "center_hmsdms": center.to_string("hmsdms"),
        "hips_title": "Euclid Q1 color (NISP.H, NISP.Y, VIS)",
        "euclid_vis_pixscale_arcsec": EUCLID_VIS_PIXSCALE_ARCSEC,
        "euclid_nisp_pixscale_arcsec": EUCLID_NISP_PIXSCALE_ARCSEC,
        "euclid_hips_pixscale_arcsec": EUCLID_HIPS_PIXSCALE_ARCSEC,
        "reference": "https://astroquery.readthedocs.io/en/latest/hips2fits/hips2fits.html",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[meta]  {meta_path}")


if __name__ == "__main__":
    main()
