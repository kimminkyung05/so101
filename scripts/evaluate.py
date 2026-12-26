"""Run a policy on a scene list. Demonstrations are the same thing: --policy oracle --split train --video success --out data/demos/train"""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.config import CONFIG, ROOT
from plushbench.evaluate import evaluate
from plushbench.protocol import RemotePolicy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True, help="oracle, hold, or host:port of a model server")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only the first N episodes")
    ap.add_argument("--check-seconds", type=float, help="connection check: one episode cut after this many simulated seconds, no success rate")
    ap.add_argument("--video", choices=["all", "success"])
    ap.add_argument("--note", default="", help="stored with the results")
    a = ap.parse_args()
    name = a.policy
    if ":" in name:                                        # one model, one client: episodes run one after another
        a.workers = 1
        policy = RemotePolicy(a.policy)
        name = re.sub(r"[^\w.-]", "_", policy.name)
        policy.close()
    out = a.out or ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_{a.split}" / name
    if a.check_seconds:
        CONFIG["time_limit"], a.limit, a.workers = a.check_seconds, 1, 1        # one process: the changed limit is seen by the episode
    evaluate(a.policy, a.split, out, a.workers, a.video, a.limit, a.note, check=bool(a.check_seconds))
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(out)
