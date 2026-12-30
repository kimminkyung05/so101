"""Record oracle demonstrations on train scenes, then list what may be imitated. The lists' rules: docs/demonstrations.md.

python scripts/collect.py --out data/demos/pilot --per-group 2                                   pilot: up to 2 episodes per level x occlusion
python scripts/collect.py --out data/demos/pilot_failures --failed-in <results folder> --policy oracle_v2_no_lookahead    only episodes in which that run had a failed segment
python scripts/collect.py --out data/demos/pilot --lists-only                                    rebuild the lists of a recording

Run it again after an interruption: finished episodes are checked and kept, only the missing ones are recorded.
Every rollout is kept with video, also the failed ones. training.json and recovery.json hold no ground truth; results.json does (analysis only).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.config import CONFIG
from plushbench.demos import select
from plushbench.evaluate import evaluate, load_manifest

NEAR_WALL = 0.035                                          # m from the target centre to the nearest tray wall. Our own choice


def conditions(r: dict) -> dict:
    """What the distribution report counts by."""
    first, tray = r["segments"][0], CONFIG["tray"]
    pos = first["before"]["object_pos"][r["target"]] if "before" in first else None
    wall = min(tray["half"][k] - abs(pos[k] - tray["center"][k]) for k in (0, 1)) if pos else None
    d = first["decision"]
    access = "doll on top" if d.get("resting_on_target") else "direct grasp" if d.get("direct_plan_found") else "no direct grasp found"
    clears = sum(s["kind"] == "clear" for s in r["segments"])
    return {"level (dolls)": f"{r['level']} ({CONFIG['levels'][str(r['level'])]})", "occlusion": r["occlusion"], "target kind": r["target"].split("_")[1], "target colour": r["target"].split("_")[0],
            "target position": "unknown" if wall is None else "near a wall" if wall < NEAR_WALL else "inner", "access at start": access, "dolls moved first": str(clears)}


def report(results: list[dict], lists: dict) -> str:
    adopted = {i["episode"] for i in lists["training"] if i["view"] == "task"}
    why = {i["episode"]: i["reasons"] for i in lists["excluded"] if i["view"] == "task"}
    groups = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k, v in conditions(r).items():
            groups[k][v].append(r)
    lines = ["Oracle with privileged information. This describes the demonstrations, not a VLA.", "",
             "| condition | value | attempts | successes | whole tasks adopted | excluded, with reasons |", "|---|---|---|---|---|---|"]
    for k, values in [("all", {"": results}), *groups.items()]:
        for v, rs in sorted(values.items()):
            names = [f"{r['scene_id']}_{r['target']}" for r in rs]
            reasons = Counter(x for n in names for x in why.get(n, []))
            out = f"{sum(n in why for n in names)}" + (": " + ", ".join(f"{a} {b}" for a, b in reasons.items()) if reasons else "")
            lines.append(f"| {k} | {v} | {len(rs)} | {sum(r['success'] for r in rs)} | {sum(n in adopted for n in names)} | {out} |")
    lines += ["", "| subtask | recorded | adopted | failure | recovery | excluded |", "|---|---|---|---|---|---|"]
    for kind in ("clear", "push", "retrieve"):
        n = {role: sum(i["view"] == "subtask" and i["kind"] == kind and i.get("role", name) == role for name in lists for i in lists[name]) for role in ("training", "failure", "recovery", "excluded")}
        lines.append(f"| {kind} | {sum(n.values())} | {n['training']} | {n['failure']} | {n['recovery']} | {n['excluded']} |")
    outcomes = Counter(f"{s['kind']}: {s['outcome'].split(':')[0]}" for r in results for s in r["segments"])
    return "\n".join([*lines, "", "Segment outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(outcomes.items()))])


def pick(per_group: int) -> list[dict]:
    """The first N train episodes of every level x occlusion group, so hard groups are not outnumbered by easy ones."""
    groups = defaultdict(list)
    for e in load_manifest("train")["episodes"]:
        groups[e["scene_id"].split("_")[0], e["occlusion"]].append(e)
    return [e for g in sorted(groups) for e in groups[g][:per_group]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--policy", default="oracle_v2", choices=["oracle_v2", "oracle_v2_no_lookahead"])
    ap.add_argument("--per-group", type=int, help="default: all train episodes")
    ap.add_argument("--failed-in", type=Path, help="a finished train run of the same policy: record its episodes with a failed segment")
    ap.add_argument("--limit", type=int, help="only the first N episodes")
    ap.add_argument("--reuse", type=Path, nargs="*", default=[], help="also take finished episodes from these recordings; they are copied, never changed")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lists-only", action="store_true")
    a = ap.parse_args()
    if not a.lists_only:
        chosen = pick(a.per_group) if a.per_group else None
        if a.failed_in:
            had = {(r["scene_id"], r["target"]) for r in json.loads((a.failed_in / "results.json").read_text(encoding="utf-8"))["results"] if any(s["outcome"] != "success" for s in r["segments"])}
            chosen = [e for e in load_manifest("train")["episodes"] if (e["scene_id"], e["target"]) in had]
            if not chosen:
                raise SystemExit(f"no failed segment in {a.failed_in}")
        evaluate(a.policy, "train", a.out, a.workers, "all", a.limit, "Demonstration recording.", episodes=chosen, reuse=(a.out, *a.reuse))
    rec = json.loads((a.out / "results.json").read_text(encoding="utf-8"))
    if rec["split"] != "train":
        raise SystemExit(f"{a.out} was recorded on {rec['split']}: only train scenes may be imitated")
    lists = select(rec["results"])
    for name, items in lists.items():
        (a.out / f"{name}.json").write_text(json.dumps({"split": "train", "source": rec["results"][0]["policy"], "items": items}, indent=1), encoding="utf-8")
    text = report(rec["results"], lists)
    (a.out / "distribution.md").write_text(text + "\n", encoding="utf-8")
    print(text)
