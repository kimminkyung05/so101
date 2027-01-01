"""One command for a local GPU and for Colab: environment -> demonstrations -> dataset -> fine-tuning -> evaluation.

python scripts/pipeline.py --model smolvla --paths configs/paths/local.toml [--smoke] [--stage setup|data|train|eval]
python scripts/pipeline.py --model smolvla --paths configs/paths/colab.toml --demo-limit 10      connection check with 10 demonstrations
(add --fit: really train on these 10, then evaluate on their scenes and on val)

Needs only `uv` and any Python >= 3.11. Every model folder provides model.toml, requirements.txt, convert.py, train.py
and server.py with the same arguments; nothing model-specific belongs in this file.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLBACKEND"] = "Agg"                           # Colab sets a notebook-only value that breaks matplotlib in other environments
for _name in ("PYTHONPATH", "PYTHONHOME"):                 # Colab sets PYTHONPATH: no model environment may see packages from outside
    os.environ.pop(_name, None)
os.environ["PYTHONNOUSERSITE"] = "1"
sys.path.insert(0, str(ROOT / "src"))
from plushbench.checkpoints import checkpoints, model_dir       # standard library only
from plushbench.config import load_paths


def run(*cmd) -> None:
    print("+", *cmd, flush=True)
    t0 = time.time()
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)
    print(f"  done in {time.time() - t0:.0f} s", flush=True)


def python(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def packages(env: Path) -> str:
    """Every installed package with its version. Empty when the environment does not exist."""
    return subprocess.run(["uv", "pip", "freeze", "--python", str(python(env))], capture_output=True, text=True, encoding="utf-8", check=True).stdout if python(env).exists() else ""


def setup(env: Path, version: str, requirements: Path, cfg: dict | None = None) -> None:
    folder, cfg = requirements.parent, cfg or {"torch_backend": "auto"}
    source, overrides = cfg.get("source"), requirements.parent / "overrides.txt"
    wanted = requirements.read_text(encoding="utf-8") + (overrides.read_text(encoding="utf-8") if overrides.exists() else "") + (source["commit"] if source else "")
    stamp = env / "requirements.installed"
    if stamp.exists() and stamp.read_text(encoding="utf-8") == wanted:
        return
    others = {e: packages(e) for e in (ROOT / ".venv", *sorted((ROOT / "models").glob("*/.venv"))) if e != env}
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"                 # openpi: its LeRobot commit carries large test files
    if source:
        if not (folder / ".repo").exists():
            run("git", "clone", "--filter=blob:none", source["repo"], folder / ".repo")
        run("git", "-C", folder / ".repo", "checkout", "-q", source["commit"])
    if not python(env).exists():
        run("uv", "venv", "--python", version, env)
    # torch_backend auto: the PyTorch build that matches the NVIDIA driver. Models that pin an old PyTorch use its default (CUDA 12) wheel.
    run("uv", "pip", "install", "--python", python(env), *(["--torch-backend", cfg["torch_backend"]] if "torch_backend" in cfg else []),
        *(["--no-deps"] if source and source.get("no_deps") else []), *(["--override", overrides] if overrides.exists() else []), "-r", requirements,
        *(x for e in (source["editable"] if source else []) for x in ("-e", folder / e)))
    if changed := [str(e) for e, before in others.items() if packages(e) != before]:
        raise SystemExit(f"installing into {env} changed other environments: {changed}")
    (env / "unchanged_environments.txt").write_text("\n".join(e.parent.name if e.parent != ROOT else "common" for e in others), encoding="utf-8")
    stamp.write_text(wanted, encoding="utf-8")


def make_data(a, p, common: Path, model_py: Path, dataset: Path, name: str) -> None:
    archive = p["backup"] / f"{a.model}_{dataset.name}.tar" if p["backup"] and not a.smoke and not a.demo_limit else None
    if dataset.exists():
        return
    dataset.parent.mkdir(parents=True, exist_ok=True)
    if archive and archive.exists():
        print(f"dataset from {archive}")
        with tarfile.open(archive) as t:
            t.extractall(dataset.parent, filter="data")
        return
    demos = p["data"] / "demos" / name                       # shared by all models
    if (demos / "verified").exists() and not (demos / "training.json").exists():         # recorded by the old oracle: keep it aside
        demos.rename(demos.with_name(f"{name}_old_{time.strftime('%Y%m%d_%H%M%S')}"))
    recorded = p["backup"] / f"demos_{name}.tar" if p["backup"] else None      # recorded and replayed on another computer, shared by all models
    if recorded and recorded.exists() and not demos.exists():
        print(f"demonstrations from {recorded}", flush=True)
        demos.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(recorded) as t:
            t.extractall(demos.parent, filter="data")
    if not (demos / "verified").exists():                    # collect.py keeps the finished episodes of an interrupted run
        run(common, "scripts/collect.py", "--workers", a.workers, "--out", demos, *(["--limit", a.demo_limit or 2] if a.smoke or a.demo_limit else []), *(["--reuse", p["data"] / "demos/train"] if a.demo_limit else []))
        run(common, "scripts/replay.py", demos, "--workers", a.workers)
        (demos / "verified").touch()
    tmp = dataset.with_name(dataset.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    run(model_py, ROOT / "models" / a.model / "convert.py", demos, tmp)
    tmp.rename(dataset)
    if archive:
        archive.parent.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".partial")
        with tarfile.open(part, "w") as t:
            t.add(dataset, dataset.name)
        part.replace(archive)


def evaluate(a, p, common: Path, model_py: Path, checkpoint: Path, execute: int, split: str) -> None:
    server = subprocess.Popen([str(model_py), str(ROOT / "models" / a.model / "server.py"), "--checkpoint", str(checkpoint), "--port", "0",
                               "--execute", str(execute), "--device", a.device],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    ready, port = threading.Event(), []
    kind = f"_fit_{a.demo_limit}" if a.fit else f"_connection_{a.demo_limit}" if a.demo_limit else "_smoke" if a.smoke else ""
    out = (a.out / split if a.fit else a.out) if a.out else p["results"] / f"{time.strftime('%Y%m%d_%H%M%S')}_{split}{kind}" / a.model
    out.mkdir(parents=True, exist_ok=True)

    def pump():                                              # keep the model's log beside its results
        with open(out / "server.log", "w", encoding="utf-8") as log:
            for line in server.stdout:
                log.write(line)
                log.flush()
                if " ready on " in line:                     # the server picks a free port: a fixed one could reach another model's server
                    port.append(int(line.rsplit(":", 1)[1]))
                    ready.set()

    threading.Thread(target=pump, daemon=True).start()
    try:
        while not ready.wait(1):
            if server.poll() is not None:
                raise SystemExit(f"model server stopped, see {out / 'server.log'}")
        run(common, "scripts/evaluate.py", "--policy", f"127.0.0.1:{port[0]}", "--split", split, "--video", "all", "--out", out,
            *(["--check-seconds", 3, "--note", "Connection check, not a model result."] if a.smoke else []),
            *(["--limit", a.demo_limit, "--note", "Scenes of the training demonstrations: not generalization."] if split == "train" else []))
        used = {(r["policy"], r["checkpoint"]) for r in json.loads((out / "results.json").read_text(encoding="utf-8"))["results"]}
        if used != {(a.model, str(checkpoint))}:
            raise SystemExit(f"evaluated the wrong server: {used}")
    finally:
        server.terminate()
        server.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(d.parent.name for d in (ROOT / "models").glob("*/model.toml")))
    ap.add_argument("--paths", type=Path, default=ROOT / "configs/paths/local.toml")
    ap.add_argument("--stage", choices=["setup", "data", "train", "eval"], help="default: all four")
    ap.add_argument("--smoke", action="store_true", help="tiny run that checks the connection, not the quality")
    ap.add_argument("--demo-limit", type=int, help="use only the first N demonstrations, in their own folders. Without --fit a connection check: includes --smoke, so no real training and no full evaluation")
    ap.add_argument("--fit", action="store_true", help="with --demo-limit: train with [fit] of model.toml instead of the smoke test, then evaluate fully on the scenes of these demonstrations and on val")
    ap.add_argument("--run", help="run name (default: smoke or default)")
    ap.add_argument("--split", default="val", choices=["val", "test"], help="use test once, after all settings are fixed")
    ap.add_argument("--checkpoint", type=Path, help="evaluate this checkpoint instead of the newest one of the run")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu is only useful with --smoke")
    ap.add_argument("--tiny", action="store_true", help="random small network instead of the real weights: code path only (with --smoke)")
    ap.add_argument("--out", type=Path, help="evaluation output folder (default: <results>/<time>_<split>/<model>). Give the same folder again to continue an interrupted evaluation")
    ap.add_argument("--demo-view", choices=["task", "subtask"], default="task", help="convert whole episodes, or single pick-and-place segments with their own instruction")
    ap.add_argument("--workers", type=int, default=2, help="simulator processes")
    a = ap.parse_args()
    if a.demo_limit is not None:
        if a.demo_limit < 1 or a.run or a.split == "test":
            ap.error("--demo-limit needs at least 1, has its own run name, and never uses the test split")
        if a.fit and a.smoke:
            ap.error("--fit and --smoke exclude each other")
        a.smoke = not a.fit
    elif a.fit:
        ap.error("--fit needs --demo-limit")

    p = load_paths(a.paths)
    folder = ROOT / "models" / a.model
    cfg = tomllib.loads((folder / "model.toml").read_text(encoding="utf-8"))
    if a.fit and "fit" not in cfg:
        raise SystemExit(f"{a.model} has no [fit] settings in model.toml")
    common, model_py = python(ROOT / ".venv"), python(folder / ".venv")
    os.environ["PLUSHBENCH_WEIGHTS"] = str(p["weights"])
    if a.tiny and not a.smoke:
        raise SystemExit("--tiny needs --smoke")
    connection = f"connection_{a.demo_limit}" if a.demo_limit else None
    demos = connection or ("smoke" if a.smoke else "train")
    name = a.run or (f"fit_{a.demo_limit}" if a.fit else connection) or ("tiny" if a.tiny else "smoke" if a.smoke else "default")
    run_dir, dataset = p["runs"] / a.model / name, p["data"] / a.model / (demos + ("_subtask" if a.demo_view == "subtask" else ""))
    os.environ["PLUSHBENCH_DEMO_VIEW"] = a.demo_view           # read by plushbench.demos in the model's convert.py
    stages = [a.stage] if a.stage else ["setup", "data", "train", "eval"]
    if "setup" in stages:
        setup(ROOT / ".venv", "3.12", ROOT / "requirements.txt")
        setup(folder / ".venv", cfg["python"], folder / "requirements.txt", cfg)
    if "data" in stages:
        make_data(a, p, common, model_py, dataset, demos)
    if {"train", "eval"} & set(stages) and a.device == "cuda" and not shutil.which("nvidia-smi"):
        raise SystemExit("No NVIDIA GPU here, so no training or model evaluation. The simulator still works: run scripts/check.py, "
                         "or scripts/evaluate.py --policy hold (dummy policy, not a VLA result).")
    if "train" in stages:
        run(model_py, folder / "train.py", "--data", dataset, "--run", run_dir, "--device", a.device, *(["--smoke"] if a.smoke else []), *(["--fit"] if a.fit else []), *(["--tiny"] if a.tiny else []),
            *(["--backup", p["backup"] / "runs" / a.model / name] if p["backup"] and (a.fit or not a.demo_limit) else []))      # a connection check trains again in a new session
    if "eval" in stages:
        found = checkpoints(run_dir / "checkpoints")
        if not a.checkpoint and not found:
            raise SystemExit(f"no complete checkpoint in {run_dir}; run --stage train first")
        for split in ("train", "val") if a.fit else (a.split,):
            evaluate(a, p, common, model_py, a.checkpoint or model_dir(found[-1]), cfg["server"]["execute"], split)
    if a.demo_limit and not a.fit:
        print(f"CONNECTION CHECK finished: {', '.join(stages)} with {a.demo_limit} demonstrations. Not a performance result: 2 training steps, 3 simulated seconds, no success rate.")


if __name__ == "__main__":
    main()
