from __future__ import annotations


def iter_tiles(width: int, height: int, size: int, stride: int) -> list[dict[str, int]]:
    tiles = []
    ys = list(range(0, max(1, height - size + 1), stride))
    xs = list(range(0, max(1, width - size + 1), stride))
    if not ys or ys[-1] + size < height:
        ys.append(max(0, height - size))
    if not xs or xs[-1] + size < width:
        xs.append(max(0, width - size))
    seen = set()
    for y0 in ys:
        for x0 in xs:
            x0 = min(x0, max(0, width - size))
            y0 = min(y0, max(0, height - size))
            key = (x0, y0)
            if key in seen:
                continue
            seen.add(key)
            tiles.append({"x0": x0, "y0": y0, "x1": x0 + size, "y1": y0 + size, "w": size, "h": size})
    return tiles


def shift_box_to_tile(box: list[float], tile: dict[str, int], min_keep_frac: float) -> list[float] | None:
    x0, y0, x1, y1 = box
    tx0, ty0, tx1, ty1 = tile["x0"], tile["y0"], tile["x1"], tile["y1"]
    ix0, iy0 = max(x0, tx0), max(y0, ty0)
    ix1, iy1 = min(x1, tx1), min(y1, ty1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    orig = max(1.0, (x1 - x0) * (y1 - y0))
    inter = (ix1 - ix0) * (iy1 - iy0)
    if inter / orig < min_keep_frac:
        return None
    return [ix0 - tx0, iy0 - ty0, ix1 - tx0, iy1 - ty0]
