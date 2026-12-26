"""Command line shared by every models/<model>/server.py. Standard library and numpy only, Python >= 3.10.

python server.py --checkpoint <folder> --port 8900                 serve a fine-tuned checkpoint to the evaluator
python server.py --checkpoint base --once obs.npz --out once.json  load the official weights, run one observation, exit

A model class takes (checkpoint, device, execute) and has name, checkpoint, settings, reset(),
native(images, state, instruction) -> what the network returns in its own action space, and
predict(images, state, instruction) -> (n, 6) absolute joint targets in rad.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from plushbench.checkpoints import info
from plushbench.protocol import serve

BASE = "base"                                               # official weights, not trained for this robot: cannot be served


def versions(*packages: str) -> dict:
    out = {}
    for p in packages:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def gpu_memory() -> dict | None:
    """Peak memory of this process on the first GPU as its own framework counts it; the driver's own share is not in it."""
    if (jax := sys.modules.get("jax")) and jax.devices()[0].platform == "gpu":
        return {"counted_by": "jax", "peak_allocated_mb": round(jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 2**20)}
    if (torch := sys.modules.get("torch")) and torch.cuda.is_initialized():
        return {"counted_by": "torch", "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20), "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20)}
    return None


def weights_kind(checkpoint: str) -> str:
    return "pretrained_base" if checkpoint == BASE else info(checkpoint)["weights"]


def run(model_class, default_execute: int) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="folder written by train.py, or 'base' with --once")
    ap.add_argument("--port", type=int, default=8900)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--execute", type=int, default=default_execute, help="actions executed per prediction at 20 Hz")
    ap.add_argument("--once", help="npz with external, wrist (uint8 HxWx3), state (6,) and instruction")
    ap.add_argument("--out", help="json file for --once")
    a = ap.parse_args()
    if a.checkpoint == BASE and not a.once:
        raise SystemExit("the official base weights know neither this robot nor its action space: fine-tune first, or use --once")
    t0 = time.perf_counter()
    model = model_class(a.checkpoint, a.device, a.execute)
    model.settings = {**model.settings, "weights": weights_kind(a.checkpoint), "trained_steps": 0 if a.checkpoint == BASE else info(a.checkpoint)["steps"], "device": a.device, "executed_actions": a.execute}
    load_s = time.perf_counter() - t0
    print(f"loaded in {load_s:.1f} s", flush=True)
    if not a.once:
        serve(model, a.port)
        return
    with np.load(a.once) as d:
        images, state, instruction = {k: d[k] for k in ("external", "wrist")}, d["state"], str(d["instruction"])
    latency, output = [], None
    for _ in range(10 if a.device == "cuda" else 3):        # the first call may include compilation
        model.reset()
        t0 = time.perf_counter()
        output = np.asarray(model.native(images, state, instruction), float)
        latency.append(round(time.perf_counter() - t0, 4))
    if not np.isfinite(output).all():
        raise SystemExit("the model returned non-finite actions")
    record = {"note": "One observation in the model's own action space. Shows that weights load and run, not that the task works.",
              "settings": model.settings, "load_s": round(load_s, 2), "inference_s": latency, "inference_first_s": latency[0],
              "inference_median_s": round(float(np.median(latency[1:])), 4), "gpu_memory": gpu_memory(), "output_shape": output.shape,
              "output_first_row": np.atleast_2d(output)[0].round(4).tolist()}
    print(json.dumps(record), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
