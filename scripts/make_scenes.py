"""Generate {train,val,test}.json in the scenes_dir of the environment: settled object poses + (scene, target) episodes. Seeds never overlap.

Scenes that are already stored stay as they are: only missing ones are generated and measured.

Every episode also gets the target's ground-truth visibility per camera and an occlusion level (docs/metrics.md).
--annotate keeps the stored poses and only measures these two again.
--fresh only writes fresh.json: scenes for a single unbiased comparison of oracle versions. The other lists stay untouched.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.config import CONFIG, PROFILE, SCENES_DIR
from plushbench.env import CAMERAS
from plushbench.metrics import OCCLUSION, occlusion_level
from plushbench.scene import build_env, generate_scene, set_objects

SPLITS = {"train": (0, {1: 60, 2: 20, 3: 20, 4: 20, 5: 20}),              # first seed, scenes per level (up to 3 episodes each, 1 with a single doll)
          "val": (10_000, {1: 10, 2: 3, 3: 3, 4: 3, 5: 3}),
          "test": (20_000, {1: 50, 2: 10, 3: 10, 4: 10, 5: 10})}
MAX_TARGETS = 3                                                           # same scene, different instruction
OUT = SCENES_DIR


FRESH = {"fresh": (30_000, dict.fromkeys((1, 2, 3, 4), 3))}


def generate(pool, splits: dict = SPLITS) -> dict:
    out = {}
    for split, (seed0, n) in splits.items():
        jobs = [(int(lv), seed0 + 1000 * int(lv) + i) for lv in CONFIG["levels"] for i in range(n.get(int(lv), 0))]
        file = OUT / f"{split}.json"
        old = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {"scenes": {}, "episodes": []}
        new = [j for j in jobs if f"L{j[0]}_s{j[1]}" not in old["scenes"]]
        stored = old["scenes"] | {s["scene_id"]: s for s in pool.map(generate_scene, *zip(*new))} if new else old["scenes"]
        scenes = {k: stored[k] for k in (f"L{lv}_s{seed}" for lv, seed in jobs)}
        measured = {(e["scene_id"], e["target"]): e for e in old["episodes"]}
        episodes = [measured.get((k, t), {"scene_id": k, "target": t}) for k, s in scenes.items() for t in list(s["objects"])[:MAX_TARGETS]]
        out[split] = {"split": split, "scenes": scenes, "episodes": episodes}
    return out


def measure(objects: dict, targets: list[str]) -> list[dict]:
    sim = build_env(list(objects))
    set_objects(sim, objects)
    out = [{k: sim.visibility(cam, t) for k, cam in CAMERAS.items()} for t in targets]
    sim.close()
    return out


def annotate(pool, manifests: dict, bounds: dict | None = None, again: bool = False) -> None:
    for m in manifests.values():
        by_scene = {k: es for k in m["scenes"] if (es := [e for e in m["episodes"] if e["scene_id"] == k and (again or "visibility" not in e)])}
        if not by_scene:
            continue
        jobs = [(m["scenes"][k]["objects"], [e["target"] for e in es]) for k, es in by_scene.items()]
        for es, measured in zip(by_scene.values(), pool.map(measure, *zip(*jobs))):
            for e, v in zip(es, measured):
                e["visibility"] = v
    if bounds is None:
        # Quartiles of the occluded train episodes. No model result is involved, and the other lists only use them.
        seen = [e["visibility"]["external"] for e in manifests["train"]["episodes"]]
        s = [1 - v["visibility"] for v in seen if v["status"] == "ok" and v["visibility"] < 1]
        q1, q3 = np.percentile(s, [25, 75])
        bounds = {"q1": round(float(q1), 4), "q3": round(float(q3), 4), "camera": "external", "reference": "occluded train episodes", "n": len(s)}
    print(bounds)
    for split, m in manifests.items():
        m["environment_profile"] = PROFILE
        m["occlusion_bounds"] = bounds
        for e in m["episodes"]:
            e["occlusion"] = occlusion_level(e["visibility"]["external"], bounds)
        (OUT / f"{split}.json").write_text(json.dumps(m), encoding="utf-8")
        print(split, len(m["episodes"]), {k: sum(e["occlusion"] == k for e in m["episodes"]) for k in OCCLUSION},
              {c: {st: sum(e["visibility"][c]["status"] == st for e in m["episodes"]) for st in ("ok", "cut_by_image_border", "not_in_view")} for c in CAMERAS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotate", action="store_true", help="keep the stored poses")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="only 2 train and 1 val scene per level; no test generation")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.pilot and (a.fresh or a.annotate):
        ap.error("--pilot cannot be combined with --fresh or --annotate")
    with ProcessPoolExecutor(a.workers) as pool:
        if a.fresh:
            annotate(pool, generate(pool, FRESH), json.loads((OUT / "train.json").read_text(encoding="utf-8"))["occlusion_bounds"])
        else:
            splits = {"train": (0, dict.fromkeys((1, 2, 3, 4), 2)), "val": (10000, dict.fromkeys((1, 2, 3, 4), 1))} if a.pilot else SPLITS
            stored = {s: json.loads((OUT / f"{s}.json").read_text(encoding="utf-8")) for s in splits if (OUT / f"{s}.json").exists()}
            if a.annotate:
                annotate(pool, stored, again=True)
            else:                                          # the bounds stay when the lists grow
                annotate(pool, generate(pool, splits), stored.get("train", {}).get("occlusion_bounds"))
