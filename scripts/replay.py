"""Replay recorded actions open-loop and check that states, images, instruction and outcome match the recording."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.env import CAMERAS, PlushEnv
from plushbench.evaluate import load_manifest, same_profile


def check(job) -> list[str]:
    folder, scene, r = job
    stem = f"{r['scene_id']}_{r['target']}"
    d = np.load(folder / f"{stem}.npz")
    env, errors = PlushEnv(render=False), []
    try:
        obs, meta = env.reset(scene, r["target"])
        if meta["instruction"] != r["instruction"]:
            errors.append("instruction differs")
        done, worst, caps = None, 0.0, {c: cv2.VideoCapture(str(folder / f"{stem}_{c}.mp4")) for c in CAMERAS}
        has_video = all(c.isOpened() for c in caps.values())
        starts = {s["start"]: s["before"] for s in r.get("segments", []) if "before" in s}
        for k, action in enumerate(d["action"]):
            if k in starts:                                 # the subtask boundary must belong to this very step
                worst_mm = max(np.abs(env.sim.data.body(n).xpos - p).max() for n, p in starts.pop(k)["object_pos"].items()) * 1000
                if worst_mm > 0.1:
                    errors.append(f"segment at step {k}: stored scene is off by {worst_mm:.2f} mm")
            if done:
                errors.append(f"ended early at step {k}")
                break
            worst = max(worst, float(np.abs(env.sim.data.qpos - d["qpos"][k]).max()), float(np.abs(obs["state"] - d["state"][k]).max()))
            if has_video:
                for c, cap in caps.items():
                    ok, frame = cap.read()
                    if not ok:
                        errors.append(f"{c} video too short at step {k}")
                    elif k % 25 == 0:                       # recorded frame k must show state k (mp4 is lossy)
                        diff = np.abs(frame[..., ::-1].astype(int) - env.images()[c]).mean()
                        if diff > 5:                     # mp4 colour conversion alone gives 3.8 (white 255 -> 251)
                            errors.append(f"{c} frame {k} differs by {diff:.1f}/255")
            obs, done, _ = env.step(action)
        if has_video and any(cap.read()[0] for cap in caps.values()):
            errors.append("video longer than the action list")
        if worst > 1e-9:
            errors.append(f"state error {worst:.2e}")
        if starts:
            errors.append(f"segments start after the end: {list(starts)}")
        if done != r["termination"] and r["termination"] not in ("model_error", "gave_up"):
            errors.append(f"ended with {done}, recorded {r['termination']}")
    finally:
        env.close()
    return [f"{stem}: {e}" for e in errors[:5]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    rec = json.loads((a.folder / "results.json").read_text(encoding="utf-8"))
    same_profile(rec["config"].get("profile", "legacy"), a.folder)
    scenes = load_manifest(rec["split"])["scenes"]
    with ProcessPoolExecutor(a.workers) as pool:
        errors = sum(pool.map(check, [(a.folder, scenes[r["scene_id"]], r) for r in rec["results"]]), [])
    print("\n".join(errors) or f"replay OK: {len(rec['results'])} episodes reproduced")
    sys.exit(bool(errors))
