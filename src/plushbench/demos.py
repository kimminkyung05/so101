"""Common demonstrations (results.json + training.json + npz + mp4) for the convert.py of every model. Needs numpy and cv2, Python >= 3.10.

Which recorded steps may be imitated is decided once, by `select`, and stored as lists (docs/demonstrations.md)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

CAMERAS = ("external", "wrist")
FPS = 20


MIN_VISIBLE_PX = 100      # external image. Our own choice: in train one target shows 20 px, the next one 529


def select(results: list[dict]) -> dict[str, list[dict]]:
    """Splits recordings into `training` (may be imitated), `recovery` (failures, and what followed them) and `excluded` (whole tasks, with reasons).
    Items: id, episode, scene, view (task: the whole episode; subtask: one pick and place), start, end (steps), instruction. No ground truth."""
    out = {"training": [], "recovery": [], "excluded": []}
    for r in results:
        name, segs = f"{r['scene_id']}_{r['target']}", r["segments"]
        base = {"episode": name, "scene": r["scene_id"]}
        reasons = [] if r["success"] else [f"episode_failed:{r['termination']}"]
        reasons += ["contains_failed_segment"] if r["success"] and any(s["outcome"] != "success" for s in segs) else []
        reasons += ["target_not_visible_at_start"] if segs and "before" in segs[0] and segs[0]["before"]["target_visibility"]["visible_px"] < MIN_VISIBLE_PX else []
        task = {"id": name, **base, "view": "task", "start": 0, "end": round(r["sim_time"] * FPS), "instruction": r["instruction"]["en"]}
        out["excluded" if reasons else "training"].append({**task, **({"reasons": reasons} if reasons else {})})
        for i, s in enumerate(segs):
            if s["kind"] == "give_up":
                continue
            item = {"id": f"{name}_seg{i}", **base, "view": "subtask", "kind": s["kind"], "start": s["start"], "end": s["end"], "instruction": s["instruction"]["en"]}
            if s["outcome"] != "success" or s["after_failure"]:
                out["recovery"].append({**item, "role": "failure" if s["outcome"] != "success" else "recovery", "outcome": s["outcome"]})
            elif s["before"]["object_visible_px"] < MIN_VISIBLE_PX:
                out["excluded"].append({**item, "reasons": ["object_not_visible_at_start"]})
            else:
                out["training"].append(item)
    return out


def read_demos(folder: Path, view: str | None = None):
    """Yields every item of training.json with this view (default: the variable PLUSHBENCH_DEMO_VIEW, else task): {id, instruction, state (T, 6) rad, action (T, 6) rad, frames()}.
    frames() yields {camera: RGB uint8 480x640} for each of the T steps."""
    rec = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if not rec["complete"]:
        raise SystemExit(f"{folder} is an incomplete recording: {rec['error']}")
    if rec["config"]["control_hz"] != FPS:
        raise SystemExit(f"demonstrations at {rec['config']['control_hz']} Hz, the converters expect {FPS}")
    view = view or os.environ.get("PLUSHBENCH_DEMO_VIEW", "task")
    items = [i for i in json.loads((folder / "training.json").read_text(encoding="utf-8"))["items"] if i["view"] == view]
    if not items:
        raise SystemExit(f"no {view} items in {folder / 'training.json'}")
    for item in items:
        stem, a, b = item["episode"], item["start"], item["end"]
        with np.load(folder / f"{stem}.npz") as d:
            state, action = d["state"][a:b].astype(np.float32), d["action"][a:b].astype(np.float32)
        if len(action) != b - a:
            raise SystemExit(f"{item['id']}: the recording is shorter than the list says")

        def frames(stem=stem, a=a, n=b - a):
            caps = {c: cv2.VideoCapture(str(folder / f"{stem}_{c}.mp4")) for c in CAMERAS}
            for cap in caps.values():
                for _ in range(a):                          # reading on is exact, seeking in mp4 is not
                    cap.grab()
            for _ in range(n):
                out = {}
                for c, cap in caps.items():
                    ok, img = cap.read()
                    if not ok:
                        raise RuntimeError(f"{stem}_{c}.mp4 is missing or shorter than its action list")
                    out[c] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                yield out

        yield {"id": item["id"], "instruction": item["instruction"], "state": state, "action": action, "frames": frames}
