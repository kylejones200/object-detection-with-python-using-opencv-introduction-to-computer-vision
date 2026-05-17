from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
LOCAL_CONFIG_PATH = PROJECT_ROOT / "config.local.yaml"


def resolve_project_path(rel: str | Path) -> Path:
    path = Path(rel)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
