from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

from opencv_demos.paths import resolve_project_path

logger = logging.getLogger(__name__)


def assets_dir(cfg: dict[str, Any]) -> Path:
    assets_cfg = cfg.get("assets") or {}
    return resolve_project_path(assets_cfg.get("dir", "Facial_Images"))


def asset_path(cfg: dict[str, Any], name: str) -> Path:
    return assets_dir(cfg) / name


def _opencv_samples_base(cfg: dict[str, Any]) -> str:
    assets_cfg = cfg.get("assets") or {}
    version = assets_cfg.get("opencv_version", "4.10.0")
    return f"https://raw.githubusercontent.com/opencv/opencv/{version}/samples/data"


def ensure_assets(cfg: dict[str, Any]) -> None:
    assets_cfg = cfg.get("assets") or {}
    files: dict[str, str] = assets_cfg.get("files") or {}
    directory = assets_dir(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    base = _opencv_samples_base(cfg)

    for local_name, remote_name in files.items():
        path = directory / local_name
        if path.exists():
            continue
        url = f"{base}/{remote_name}"
        logger.info("Downloading %s from %s", local_name, url)
        urlretrieve(url, path)
