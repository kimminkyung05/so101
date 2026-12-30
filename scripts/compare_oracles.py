"""Per-scene table of oracle runs on the same episodes, first run = baseline. Privileged controllers, never a VLA result.

python scripts/compare_oracles.py results/<id>/oracle results/<id>/oracle_v2 [...] --out table.md
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.metrics import scene_type


def cell(r: dict) -> str:
    if "segments" in r:
        steps = " → ".join({"clear": "치움 ", "push": "밀기 "}.get(s["kind"], "회수 ") + s["object"] + ("" if s["outcome"] == "success" else f" ({s['outcome'].split(':')[0]})") for s in r["segments"] if s["object"])
    else:
        steps = ""
    result = "성공" if r["success"] else f"**실패** {r.get('give_up_reason') or r['termination']}"
    return f"{result} {r['sim_time']:.1f}초" + (f": {steps}" if steps else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    recs = [json.loads((r / "results.json").read_text(encoding="utf-8")) for r in a.runs]
    if len({r["episode_list_sha256"] for r in recs}) != 1 or not all(r["complete"] for r in recs):
        raise SystemExit("the runs are incomplete or used different episode lists")
    names = [r["results"][0]["policy"] for r in recs]
    lines = ["| 에피소드 | 가림 | " + " | ".join(names) + " |", "|---" * (len(recs) + 2) + "|"]
    for rs in zip(*(r["results"] for r in recs)):
        lines.append(f"| {rs[0]['scene_id']} {rs[0]['target']} | {rs[0]['occlusion']} | " + " | ".join(cell(r) for r in rs) + " |")
    head = [f"- {n}: {sum(x['success'] for x in r['results'])}/{len(r['results'])}" + "".join(
        f", {ko} {sum(x['success'] for x in r['results'] if scene_type(x) == k)}/{sum(scene_type(x) == k for x in r['results'])}" for k, ko in (("single", "싱글"), ("cluster", "클러스터"))) for n, r in zip(names, recs)]
    a.out.write_text("\n".join([*head, "", *lines]) + "\n", encoding="utf-8")
    print("\n".join(head))
