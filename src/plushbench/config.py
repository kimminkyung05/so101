"""Paths and shared settings."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((ROOT / "configs" / "env.toml").read_text(encoding="utf-8"))
