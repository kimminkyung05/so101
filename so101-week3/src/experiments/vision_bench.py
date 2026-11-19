"""Vision benchmark per scene: detection quality and pose accuracy, plane projection vs RGB-D.

Run:  python -m src.experiments.vision_bench --backend opencv            (no API)
      python -m src.experiments.vision_bench --backend gemini [--scenes baseline,crowded5]

For every scene: top-camera RGB + depth -> detector -> (a) week-2 plane projection (z = 0.03 m) and
(b) depth pose (src/vision/pose3d.py). Detections are matched to the true objects (simulator state,
EVALUATION ONLY) and we report: missed / duplicate / false detections, wrong colour / shape, xy error
(plane vs depth), centre-z error, yaw error, and how much of each object is visible from the camera.
Outputs: outputs/week3/vision/<backend>_<scene>_{rgb,overlay,depth}.png, <backend>_<scene>.json,
         <backend>_summary.{json,md}
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time

import cv2
import numpy as np

from src import config
from src.simulation.goods import make_env
from src.simulation.goods_scenes import SCENES
from src.vision.camera import SimCamera
from src.vision.color_detector import OpenCVColorDetector
from src.vision.pose3d import enrich_detections, normalize_shape

OUT = config.OUTPUT_DIR / "week3" / "vision"
MATCH_R = 0.035
GT_SHAPE = {"cube": "cube", "sphere": "sphere", "cylinder": "cylinder", "capsule": "capsule", "mesh": "toy"}


def footprint_m2(meta) -> float:
    s = meta["size"]
    return {"cube": (2 * s[0]) * (2 * s[1]), "sphere": np.pi * s[0] ** 2, "cylinder": np.pi * s[0] ** 2,
            "capsule": 2 * s[0] * 2 * s[1] + np.pi * s[0] ** 2, "mesh": 0.6 * (2 * s[0]) * (2 * s[1])}[meta["shape"]]


def visibility(env, cam_model) -> dict:
    seg = env.render_segmentation("top_cam")
    out = {}
    for n in env.active_objects:
        bid = env.model.body(n).id
        px = int((seg == bid).sum())
        top = env.data.body(n).xpos[2] + env.object_info[n]["half_height"]
        exp = footprint_m2(env.object_info[n]) * (cam_model.f / (cam_model.position[2] - top)) ** 2
        out[n] = {"visible_px": px, "visible_fraction": round(min(1.0, px / exp), 2) if exp else None}
    return out


def match(dets, truth):
    """Greedy nearest match within MATCH_R (depth xy). A colour mismatch costs +MATCH_R, so a detection on
    top of a stack is paired with the object of its own colour, not with the one underneath."""
    pairs, used_t, used_d = [], set(), set()
    cand = []
    for i, d in enumerate(dets):
        for j, t in enumerate(truth):
            dist = float(np.hypot(t.position[0] - d.world_xy[0], t.position[1] - d.world_xy[1]))
            cand.append((dist + (0 if d.color == t.color else MATCH_R), dist, i, j))
    for _cost, dist, i, j in sorted(cand):
        if dist > MATCH_R or i in used_d or j in used_t:
            continue
        used_d.add(i)
        used_t.add(j)
        pairs.append((i, j, dist))
    extra = [i for i in range(len(dets)) if i not in used_d]
    # an unmatched detection close to an already matched object is a duplicate, else a false positive
    dup = [i for i in extra if any(np.hypot(truth[j].position[0] - dets[i].world_xy[0],
                                            truth[j].position[1] - dets[i].world_xy[1]) < 0.06 for j in used_t)]
    return pairs, [j for j in range(len(truth)) if j not in used_t], dup, [i for i in extra if i not in dup]


def ang_err(a, b, period):
    d = (a - b + period / 2) % period - period / 2
    return abs(d)


def run_scene(name, backend, client=None, use_depth=True, replay=False):
    sc = SCENES[name]
    env = make_env(list(sc.goods))
    cam = SimCamera(env)
    pin = cam.pinhole()
    rgb, depth = cam.capture(), cam.capture_depth()
    t = time.time()
    if backend == "gemini" and replay:
        # re-use the model's saved answer from an earlier run (no API call): same Gemini output, new pose code
        from src.agent.gemini_client import extract_json
        from src.vision.request_perception import GeminiRequestPerceiver
        prev = json.loads((OUT / f"gemini_{name}.json").read_text(encoding="utf-8"))
        raw = prev["raw_model_output"]
        dets = GeminiRequestPerceiver(None, env.grid).build(extract_json(raw), rgb, pin).detections
        latency = prev["latency_s"]
    elif backend == "gemini":
        from src.vision.request_perception import GeminiRequestPerceiver
        perc = GeminiRequestPerceiver(client, env.grid).perceive(rgb, pin, "Detect every good on the table.")
        dets, raw = perc.detections, perc.raw_text
    else:
        dets, raw = OpenCVColorDetector(env.grid).detect(rgb, pin), None
    if not (backend == "gemini" and replay):
        latency = time.time() - t
    plane = copy.deepcopy([d.world_xy for d in dets])
    notes = enrich_detections(dets, depth, pin, env.grid, rgb) if use_depth else []
    truth = env.all_objects()
    vis = visibility(env, pin)
    pairs, missed, dup, fp = match(dets, truth)
    rows = []
    for i, j, _ in pairs:
        d, o = dets[i], truth[j]
        meta = env.object_info[o.name]
        gt_shape = GT_SHAPE[meta["shape"]]
        e_plane = float(np.hypot(o.position[0] - plane[i][0], o.position[1] - plane[i][1]))
        e_depth = float(np.hypot(o.position[0] - d.world_xy[0], o.position[1] - d.world_xy[1]))
        yaw_err = None
        if meta["shape"] == "cube":
            yaw_err = ang_err(d.yaw, o.yaw, np.pi / 2)
        elif meta["shape"] == "capsule":
            yaw_err = ang_err(d.yaw, o.yaw, np.pi)
        rows.append({"object": o.name, "gt_color": o.color, "gt_shape": gt_shape, "det_color": d.color,
                     "det_shape": d.shape, "color_ok": d.color == o.color,
                     "shape_ok": normalize_shape(d.shape) == gt_shape,
                     "xy_err_plane_mm": round(e_plane * 1000, 1), "xy_err_depth_mm": round(e_depth * 1000, 1),
                     "z_err_mm": None if d.xyz is None else round(abs(d.xyz[2] - o.position[2]) * 1000, 1),
                     "stacked_true": bool(o.position[2] - meta["half_height"] > 0.01),
                     "stacked_est": bool((d.support_z or 0) > 0.01),
                     "yaw_err_deg": None if yaw_err is None else round(float(np.degrees(yaw_err)), 1),
                     "visible_fraction": vis[o.name]["visible_fraction"]})
    res = {"scene": name, "backend": backend, "n_truth": len(truth), "n_detections": len(dets),
           "matched": len(pairs), "missed": [truth[j].name for j in missed],
           "missed_visibility": {truth[j].name: vis[truth[j].name]["visible_fraction"] for j in missed},
           "duplicates": [dets[i].to_dict() for i in dup], "false_positives": [dets[i].to_dict() for i in fp],
           "wrong_color": sum(not r["color_ok"] for r in rows), "wrong_shape": sum(not r["shape_ok"] for r in rows),
           "latency_s": round(latency, 2), "rows": rows, "pose_notes": notes,
           "detections": [d.to_dict() for d in dets], "raw_model_output": raw}
    for key, col in (("xy_err_plane_mm", "plane"), ("xy_err_depth_mm", "depth")):
        vals = [r[key] for r in rows]
        res[f"mean_{key}"] = round(float(np.mean(vals)), 1) if vals else None
        res[f"max_{key}"] = round(float(np.max(vals)), 1) if vals else None
    zs = [r["z_err_mm"] for r in rows if r["z_err_mm"] is not None]
    res["max_z_err_mm"] = round(float(np.max(zs)), 1) if zs else None
    # images
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / f"{backend}_{name}"
    cv2.imwrite(f"{base}_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    ov = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for i, d in enumerate(dets):
        y0, x0, y1, x1 = d.box_2d
        p0, p1 = pin.normalized_to_pixel(x0, y0), pin.normalized_to_pixel(x1, y1)
        col = (0, 0, 255) if i in dup or i in fp else (0, 170, 255)
        cv2.rectangle(ov, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, 2)
        z = f" z{d.xyz[2]*100:.1f}" if d.xyz else ""
        cv2.putText(ov, f"{d.color[:3]}/{(d.shape or '?')[:4]}{z}", (int(p0[0]), max(10, int(p0[1]) - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(ov, f"{backend}: {len(pairs)}/{len(truth)} matched, missed {len(missed)}, dup {len(dup)}, fp {len(fp)}",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.imwrite(f"{base}_overlay.png", ov)
    dz = np.clip((pin.position[2] - depth) / 0.1, 0, 1)
    cv2.imwrite(f"{base}_depth.png", cv2.applyColorMap((dz * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    (OUT / f"{backend}_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                                               encoding="utf-8")
    env.close()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["opencv", "gemini"], default="opencv")
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--replay", action="store_true", help="gemini: reuse saved model outputs (no API calls)")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    client = None
    if a.backend == "gemini" and not a.replay:
        from src.agent.gemini_client import make_client
        client = make_client()
    names = a.scenes.split(",") if a.scenes else list(SCENES)
    summary = []
    for n in names:
        try:
            r = run_scene(n, a.backend, client, replay=a.replay)
        except Exception as e:  # noqa: BLE001 - e.g. API quota: record as BLOCKED, keep going
            print(f"{n:10s} BLOCKED: {type(e).__name__}: {str(e)[:160]}", flush=True)
            summary.append({"scene": n, "status": "BLOCKED", "error": f"{type(e).__name__}: {str(e)[:300]}"})
            continue
        row = {k: r[k] for k in ("scene", "n_truth", "n_detections", "matched", "wrong_color", "wrong_shape",
                                 "mean_xy_err_plane_mm", "max_xy_err_plane_mm", "mean_xy_err_depth_mm",
                                 "max_xy_err_depth_mm", "max_z_err_mm", "latency_s")}
        row.update(status="RUN", missed=r["missed"], duplicates=len(r["duplicates"]),
                   false_positives=len(r["false_positives"]), missed_visibility=r["missed_visibility"])
        summary.append(row)
        print(f"{n:10s} truth={r['n_truth']:2d} det={r['n_detections']:2d} matched={r['matched']:2d} "
              f"missed={r['missed']} dup={len(r['duplicates'])} fp={len(r['false_positives'])} "
              f"wrongC={r['wrong_color']} wrongS={r['wrong_shape']} xy plane mean/max {r['mean_xy_err_plane_mm']}/"
              f"{r['max_xy_err_plane_mm']} mm, depth {r['mean_xy_err_depth_mm']}/{r['max_xy_err_depth_mm']} mm, "
              f"z max {r['max_z_err_mm']} mm", flush=True)
    (OUT / f"{a.backend}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| 장면 | 실제 | 탐지 | 매칭 | 누락 | 중복 | 오탐 | 색 오류 | 형태 오류 | xy 오차 평면(평균/최대) | xy 오차 깊이(평균/최대) | z 최대 오차 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        if s.get("status") == "BLOCKED":
            lines.append(f"| {s['scene']} | BLOCKED: {s['error'][:80]} |" + " |" * 10)
            continue
        lines.append(f"| {s['scene']} | {s['n_truth']} | {s['n_detections']} | {s['matched']} | "
                     f"{', '.join(s['missed']) or 0} | {s['duplicates']} | {s['false_positives']} | {s['wrong_color']} | "
                     f"{s['wrong_shape']} | {s['mean_xy_err_plane_mm']}/{s['max_xy_err_plane_mm']} mm | "
                     f"{s['mean_xy_err_depth_mm']}/{s['max_xy_err_depth_mm']} mm | {s['max_z_err_mm']} mm |")
    (OUT / f"{a.backend}_summary.md").write_text(f"# vision benchmark ({a.backend}) {time.strftime('%Y-%m-%d %H:%M')}\n\n"
                                               + "\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
