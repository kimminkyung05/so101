"""Fine-tune SmolVLA with the official lerobot-train. Runs in the SmolVLA environment, on Linux or Windows.

Run it again with the same arguments to resume. With --backup, the newest complete checkpoints are copied there
and brought back when the run directory is empty (a new Colab session).
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from plushbench.checkpoints import checkpoints, keep_and_backup, mark, restore


def mark_and_backup(ck: Path, backup: Path | None, kind: str, steps: int) -> None:
    last = ck / "last"                                    # LeRobot moves this link only after a checkpoint is fully saved
    if last.exists():
        mark(last.resolve(), kind)
    keep_and_backup(ck, backup, every=10_000, last=steps, resume_only=("training_state",))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backup", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fit", action="store_true", help="[fit] settings: a few demonstrations")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    cfg = tomllib.loads((Path(__file__).parent / "model.toml").read_text(encoding="utf-8"))
    t = {**cfg["train"], **(cfg["smoke"] if a.smoke else cfg["fit"] if a.fit else {})}
    ck = a.run / "checkpoints"
    restore(ck, a.backup)
    done = checkpoints(ck)
    if done and int(done[-1].name) >= t["steps"]:
        print(f"already trained: {done[-1]}")
        sys.exit()
    if done:
        args = [f"--config_path={done[-1] / 'pretrained_model' / 'train_config.json'}", "--resume=true", f"--output_dir={a.run}",
                f"--dataset.root={a.data}", f"--steps={t['steps']}"]
        print(f"resuming from {done[-1]}", flush=True)
    else:
        shutil.rmtree(a.run, ignore_errors=True)          # a run without any complete checkpoint: LeRobot refuses the folder
        w = cfg["weights"]
        rename = {"observation.images.external": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}
        # download first: on Windows LeRobot 0.7.1 turns the repository name into "lerobot\\smolvla_base" and fails
        weights = snapshot_download(w["repo"], revision=w["revision"])
        args = [f"--policy.path={weights}", "--policy.push_to_hub=false",
                f"--policy.device={a.device}", f"--policy.scheduler_decay_steps={t['steps']}", f"--policy.scheduler_warmup_steps={t['warmup']}",
                "--dataset.repo_id=local/plushbench", f"--dataset.root={a.data}", f"--rename_map={json.dumps(rename)}",
                f"--batch_size={t['batch_size']}", f"--steps={t['steps']}", f"--save_freq={t['save_every']}",
                f"--log_freq={min(100, t['steps'])}", f"--num_workers={t['num_workers']}", f"--seed={t['seed']}",
                f"--output_dir={a.run}", "--job_name=smolvla_plush", "--trackio.enable=false"]
    proc = subprocess.Popen([sys.executable, "-m", "lerobot.scripts.lerobot_train", *args])
    try:
        while proc.poll() is None:
            time.sleep(10)
            mark_and_backup(ck, a.backup, "finetuned_smoke" if a.smoke else "finetuned", t["steps"])
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
    mark_and_backup(ck, a.backup, "finetuned_smoke" if a.smoke else "finetuned", t["steps"])
    sys.exit(proc.returncode)
