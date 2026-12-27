"""Launch an existing model checkpoint and probe it in the PDF-layout simulator.

python scripts/run_real_setup_inference.py --checkpoint /path/to/pretrained_model

No training, data collection, real-arm command, or legacy-manifest reuse.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def python_in(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="smolvla", choices=["smolvla", "pi05", "openvla", "openvla_oft"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--execute", type=int, default=25)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_dir():
        parser.error(f"checkpoint folder missing: {checkpoint}")
    model_py, common = python_in(ROOT / "models" / args.model / ".venv"), python_in(ROOT / ".venv")
    if not model_py.exists() or not common.exists():
        parser.error("install the common and selected model environments first")
    out = args.out or ROOT / "results/pdf_real_setup_v1" / f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, "PLUSHBENCH_ENV_CONFIG": str(ROOT / "configs/env.real_setup.toml"),
                   "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1"}
    for name in ("PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)
    if sys.platform.startswith("linux"):
        environment.setdefault("MUJOCO_GL", "egl")
    print("PDF-layout transfer probe. Existing weights are NOT trained for this layout unless you trained them explicitly.", flush=True)
    with open(out / "server.log", "w", encoding="utf-8") as log:
        server = subprocess.Popen([
            str(model_py), "-u", str(ROOT / "models" / args.model / "server.py"),
            "--checkpoint", str(checkpoint), "--device", args.device,
            "--execute", str(args.execute), "--port", "0",
        ], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        client = None
        try:
            deadline, last_message = time.monotonic() + 600, 0.0
            while True:
                content = (out / "server.log").read_text(encoding="utf-8", errors="replace")
                match = re.search(r" ready on 127\.0\.0\.1:(\d+)", content)
                if match:
                    break
                if server.poll() is not None:
                    raise RuntimeError("model server failed:\n" + content[-5000:])
                if time.monotonic() > deadline:
                    raise TimeoutError("model server readiness timeout; see server.log")
                if time.monotonic() - last_message > 10:
                    print("Loading model; log:", out / "server.log", flush=True)
                    last_message = time.monotonic()
                time.sleep(0.5)
            client = subprocess.Popen([
                str(common), "-u", str(ROOT / "scripts/check_real_setup.py"),
                "--policy", f"127.0.0.1:{match.group(1)}", "--out", str(out),
            ], cwd=ROOT, env=environment)
            if client.wait() != 0:
                raise RuntimeError(f"simulation probe failed; see {out}")
        finally:
            for process in (client, server):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    print("Result/video:", out)


if __name__ == "__main__":
    main()
