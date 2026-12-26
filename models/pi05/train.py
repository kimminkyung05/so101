"""Fine-tune pi0.5 (LoRA) with openpi's own scripts/compute_norm_stats.py and scripts/train.py. Runs in the pi0.5 environment.

Run it again to resume. openpi stores step N - 1 for N steps.
"""
import argparse
import dataclasses
import importlib.util
import json
import os
import pprint
import shutil
import sys
import threading
from pathlib import Path


def official(name: str):
    spec = importlib.util.spec_from_file_location(f"openpi_{name}", Path(__file__).resolve().parent / ".repo" / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backup", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="openpi's own `dummy` network with random weights, only to check the code path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    os.environ["HF_LEROBOT_HOME"] = str(a.data.resolve())
    os.environ["JAX_PLATFORMS"] = a.device
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")       # openpi README
    from openpi.training import config as _config
    from plush_config import REPO_ID, train_config

    from plushbench.checkpoints import checkpoints, keep_and_backup, mark, model_dir, restore
    from plushbench.modelside import gpu_memory
    ck, kind = a.run / "checkpoints", "tiny_random" if a.tiny else "finetuned_smoke" if a.smoke else "finetuned"
    restore(ck, a.backup)
    config = train_config(a.run.resolve(), smoke=a.smoke, tiny=a.tiny)
    if checkpoints(ck) and int(checkpoints(ck)[-1].name) >= config.num_train_steps - 1:
        print(f"already trained: {checkpoints(ck)[-1]}")
        return
    if checkpoints(ck):
        config = dataclasses.replace(config, resume=True)
    else:
        shutil.rmtree(a.run, ignore_errors=True)
    if not (config.assets_dirs / REPO_ID / "norm_stats.json").exists():
        _config._CONFIGS_DICT[config.name] = config                      # the official script looks configurations up by name
        official("compute_norm_stats").main(config.name)

    def keep():                                                          # orbax renames a step folder into place when it is complete
        for d in ck.glob("[0-9]*"):
            if d.name.isdigit() and (d / "params").exists() and (d / "assets").exists():
                mark(d, kind)
        keep_and_backup(ck, a.backup, keep=1)

    a.run.mkdir(parents=True, exist_ok=True)
    (a.run / "official_config.txt").write_text(pprint.pformat(config), encoding="utf-8")
    stop = threading.Event()

    def watch():
        while not stop.wait(60):
            keep()

    threading.Thread(target=watch, daemon=True).start()
    try:
        official("train").main(config)
    finally:
        stop.set()
    keep()
    (a.run / "gpu_memory.json").write_text(json.dumps(gpu_memory()), encoding="utf-8")
    print(f"saved {model_dir(checkpoints(ck)[-1])}")


if __name__ == "__main__":
    main()
