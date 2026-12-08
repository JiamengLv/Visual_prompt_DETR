from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "default.yaml").exists():
            return parent
    raise FileNotFoundError("cannot locate New_DETR root (missing configs/default.yaml)")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    root = project_root()
    cfg_path = Path(path) if path else root / "configs" / "default.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = root
    cfg["_cfg_path"] = cfg_path
    return cfg


def resolve_path(cfg: dict[str, Any], rel: str | Path) -> Path:
    path = Path(rel)
    if path.is_absolute():
        return path
    return (cfg["_root"] / path).resolve()
