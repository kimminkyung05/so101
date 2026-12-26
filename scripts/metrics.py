"""Recompute metrics from raw logs: judge every episode again from its npz, compare with results.json, write metrics.json.

python scripts/metrics.py <run folder> [<run folder> ...]
Several folders are compared only if they used the same episode list, budget and judging settings.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.metrics import SCHEMA_VERSION, compute, rejudge, summarize


def load(folder: Path) -> dict:
    rec = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if rec.get("schema_version") != SCHEMA_VERSION:
        raise SystemExit(f"{folder}: log schema {rec.get('schema_version')}, need {SCHEMA_VERSION}. Evaluate again.")
    if not rec["complete"]:
        raise SystemExit(f"{folder}: incomplete run ({rec['error']}), no success rate can be reported.")
    for r in rec["results"]:
        with np.load(folder / f"{r['scene_id']}_{r['target']}.npz") as log:
            again = rejudge(log, r["target"], rec["config"])
        differs = [k for k in again if again[k] != r[k]]
        if differs:
            raise SystemExit(f"{folder}: {r['scene_id']} {r['target']}: raw log and results.json disagree on {differs}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+")
    a = ap.parse_args()
    records = [load(f) for f in a.folders]
    for key in ("episode_list_sha256", "config", "occlusion_bounds"):
        if any(r[key] != records[0][key] for r in records):
            raise SystemExit(f"these runs are not comparable: {key} differs")
    for folder, rec in zip(a.folders, records):
        (folder / "metrics.json").write_text(json.dumps(compute(rec), indent=1), encoding="utf-8")
        print(f"# {rec['results'][0]['policy']}: {folder}\n\n{rec['note']}\n\n{summarize(rec)}\n")
