"""Paths and shared settings."""
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.environ.get("PLUSHBENCH_ENV_CONFIG", "configs/env.real_setup.toml"))
if not CONFIG_PATH.is_absolute():
    CONFIG_PATH = ROOT / CONFIG_PATH
CONFIG = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SCENES_DIR = ROOT / CONFIG.get("scenes_dir", "configs/scenes")
PROFILE = CONFIG.get("profile", "legacy")


def load_paths(file: Path) -> dict:
    """configs/paths/*.toml. Demonstrations and training runs of the common environment never share folders with the legacy ones."""
    paths = {k: (ROOT / v if v else None) for k, v in tomllib.loads(file.read_text(encoding="utf-8")).items()}
    if PROFILE != "legacy":
        paths |= {k: paths[k] / PROFILE for k in ("data", "runs", "backup") if paths[k]}
    return paths
