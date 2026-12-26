"""Does training really continue after the process was killed and the disk was lost? For models with plushbench.resume.

python scripts/check_resume.py --model openvla --data data/openvla/smoke --work runs/resume_check/openvla --out resume.json --device cpu --tiny

1. trains without interruption
2. trains again and kills the process (no clean-up) as soon as the first checkpoint is complete in the backup folder
3. deletes the whole run folder, as when a Colab session ends, and starts the same command again: it must continue from the backup
4. compares run 1 and run 3: trained tensors, optimizer, schedule, step

Both runs train on the same stored batch, because the official data loader shuffles without a seed: the position in the data is NOT restored.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from pipeline import python
from plushbench.checkpoints import checkpoints

COMPARE = """
import sys, json, torch
a, b = (torch.load(f, map_location='cpu', weights_only=False) for f in sys.argv[1:3])
opt = lambda s: [v for k in sorted(s['optimizer']['state']) for n, v in sorted(s['optimizer']['state'][k].items())]
gap = lambda x, y: max(float((p.double() - q.double()).abs().max()) for p, q in zip(x, y, strict=True))
print(json.dumps({'updates': [a['updates'], b['updates']], 'trained_tensors': len(a['trained']), 'trained_values': sum(p.numel() for p in a['trained']),
    'largest_difference_trained': gap(a['trained'], b['trained']), 'largest_difference_optimizer': gap(opt(a), opt(b)),
    'learning_rate': [s['optimizer']['param_groups'][0]['lr'] for s in (a, b)], 'schedulers_equal': a['scheduler'] == b['scheduler'],
    'schedule_step': (a['scheduler'] or {}).get('last_epoch')}))
"""


def kill(p) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    p.kill()
    p.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["openvla", "openvla_oft"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True, help="scratch folder, emptied first")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    folder = ROOT / "models" / a.model
    py, t = python(folder / ".venv"), tomllib.loads((folder / "model.toml").read_text(encoding="utf-8"))["resume_check"]
    shutil.rmtree(a.work, ignore_errors=True)
    a.work.mkdir(parents=True)

    def command(run, *more):
        return [str(x) for x in (py, folder / "train.py", "--data", a.data, "--run", a.work / run, "--device", a.device, "--resume-check", a.work / "batch.pt",
                                 *(["--tiny"] if a.tiny else []), *more)]

    def train(cmd, log, until=None) -> str:
        with open(a.work / log, "w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
            while p.poll() is None and not (until and until()):
                time.sleep(0.05)
            running = p.poll() is None
            if running:
                kill(p)
        text = (a.work / log).read_text(encoding="utf-8", errors="replace")
        print(f"--- {log}: exit code {'killed' if running else p.returncode}\n{text[-3000:]}", flush=True)
        if until and not running:
            raise SystemExit("the process ended before it could be killed")
        if not until and p.returncode:
            raise SystemExit(f"{log} failed")
        return text

    train(command("whole"), "1_whole.log")
    backup = a.work / "backup"
    resumed = command("resumed", "--backup", backup)
    killed = train(resumed, "2_killed.log", until=lambda: checkpoints(backup))
    left = [p.name for p in checkpoints(backup)]
    shutil.rmtree(a.work / "resumed")
    again = train(resumed, "3_resumed.log")

    saved = re.findall(r"training state saved: updates (\d+), sha256 (\w+)", killed)
    restored = re.findall(r"training state restored: updates (\d+), sha256 (\w+)", again)
    ends = [checkpoints(a.work / run / "checkpoints")[-1] / "training_state.pt" for run in ("whole", "resumed")]
    diff = json.loads(subprocess.run([str(py), "-c", COMPARE, *map(str, ends)], capture_output=True, text=True, check=True).stdout)
    exact = diff["largest_difference_trained"] == diff["largest_difference_optimizer"] == 0
    checks = {"killed_before_the_end": int(left[-1]) < t["steps"], "restored_state_equals_saved_state": len(restored) == 1 and restored[0] in saved,
              "resumed_run_reached_the_last_step": diff["updates"] == [t["steps"]] * 2, "same_schedule": diff["schedulers_equal"] and len(set(diff["learning_rate"])) == 1,
              "identical_to_the_uninterrupted_run": exact}
    # a GPU may round differently from run to run, so there the last check is reported and not required
    ok = all(v for k, v in checks.items() if a.device == "cpu" or k != "identical_to_the_uninterrupted_run")
    record = {"passed": ok, "checks": checks, "saved": saved, "restored": restored, **diff, "state_file_mb": round(ends[1].stat().st_size / 2**20, 1), "settings": t,
              "weights": "tiny_random" if a.tiny else "official",
              "not_restored": "position in the training data: the official loader shuffles without a seed, a resumed run continues in a new random order"}
    a.out.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))
    sys.exit(not ok)
