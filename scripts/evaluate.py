"""Run a policy on a scene list. Demonstrations are recorded by scripts/collect.py.

An interrupted evaluation of a model server goes on with the same --out: episodes finished by the same checkpoint are kept."""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.config import CONFIG, ROOT
from plushbench.evaluate import ORACLES, evaluate
from plushbench.protocol import RemotePolicy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True, help="oracle, oracle_v2, oracle_v2_no_lookahead, hold, or host:port of a model server")
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "fresh"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only the first N episodes")
    ap.add_argument("--check-seconds", type=float, help="connection check: one episode cut after this many simulated seconds, no success rate")
    ap.add_argument("--video", choices=["all", "success"])
    ap.add_argument("--note", default="", help="stored with the results")
    ap.add_argument("--final", action="store_true", help="allow an oracle on the test split: once, after all settings are fixed")
    a = ap.parse_args()
    if a.split == "test" and a.policy in ORACLES and not a.final:
        raise SystemExit("test is the untouched final list: no oracle may be tuned on it. Use train, or --final for the one reference run.")
    name = a.policy
    if ":" in name:                                        # one model, one client: episodes run one after another
        a.workers = 1
        policy = RemotePolicy(a.policy)
        name = re.sub(r"[^\w.-]", "_", policy.name)
        policy.close()
    out = a.out or ROOT / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_{a.split}" / name
    if a.check_seconds:
        CONFIG["time_limit"], a.limit, a.workers = a.check_seconds, 1, 1        # one process: the changed limit is seen by the episode
    evaluate(a.policy, a.split, out, a.workers, a.video, a.limit, a.note, check=bool(a.check_seconds),
             reuse=(out,) if ":" in a.policy and not a.check_seconds else ())
    print((out / "summary.md").read_text(encoding="utf-8"))
    print(out)
