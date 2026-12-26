"""What this run was made on. Standard library only."""
import os
import platform
import subprocess
from importlib.metadata import version

from plushbench.config import ROOT

SOURCE = ROOT / "SOURCE.txt"                               # written by scripts/make_zip.py, absent in a Git checkout


def _out(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def nvidia_gpus() -> list[dict]:
    rows = _out("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").splitlines()
    return [{"name": n, "vram_gb": round(int(m) / 1024, 1), "driver": d} for n, m, d in (r.split(", ") for r in rows)]


def runtime_info() -> dict:
    return {"platform": "colab" if "COLAB_RELEASE_TAG" in os.environ else "local", "os": platform.platform(),
            "python": platform.python_version(), "packages": {p: version(p) for p in ("mujoco", "numpy", "opencv-python")},
            "mujoco_gl": os.environ.get("MUJOCO_GL", "default"), "nvidia_gpus": nvidia_gpus(),
            "commit": _out("git", "rev-parse", "HEAD"), "uncommitted_changes": bool(_out("git", "status", "--porcelain")),
            "zip_source": SOURCE.read_text(encoding="utf-8").strip() if SOURCE.exists() else None}
