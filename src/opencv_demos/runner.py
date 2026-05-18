from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from opencv_demos.assets import ensure_assets
from opencv_demos.config import (
    ALL_DEMOS,
    configure_logging,
    load_config,
    selected_demos,
)
from opencv_demos.demos import DEMOS
from opencv_demos.paths import DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)


def run(
    config_path: Path | str | None = None, demos: list[str] | None = None
) -> dict[str, Any]:
    cfg = load_config(config_path)
    configure_logging(cfg)
    ensure_assets(cfg)
    names = selected_demos(cfg, demos)
    unknown = [name for name in names if name not in DEMOS]
    if unknown:
        raise ValueError(f"Unknown demo(s): {unknown}; choose from {list(ALL_DEMOS)}")

    for name in names:
        logger.info("--- %s ---", name)
        DEMOS[name](cfg)

    return {"demos": names, "config": str(config_path or DEFAULT_CONFIG_PATH)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OpenCV object detection demos (config-driven). "
        "Edit config.yaml or pass --demos to override."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--demos",
        nargs="*",
        choices=[*ALL_DEMOS, "all"],
        help="Override demos list from config (e.g. cascade hog)",
    )
    args = parser.parse_args()
    run(args.config, args.demos)


if __name__ == "__main__":
    main()
