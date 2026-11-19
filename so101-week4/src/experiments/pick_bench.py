"""Pick & place experiments on the week-3 scenes (real MuJoCo physics, real agent pipeline).

Run:  python -m src.experiments.pick_bench --backend opencv                 (depth pose, no API)
      python -m src.experiments.pick_bench --backend opencv --no-depth      (week-2 plane projection)
      python -m src.experiments.pick_bench --backend gemini [--tasks crowded5:0,stacked5:0]
      python -m src.experiments.pick_bench --multistep                      (allow moving one blocker first)

Each task starts from a freshly built scene. PASS/FAIL is judged here from the simulator state
(evaluation only): the requested object is in the outlet (C3, centre error <= 10 mm) and no other
object moved more than 10 mm - unless the run used multi-step relocation, where the moved blocker
is allowed to end up in its temporary cell.
Outputs: outputs/week3/pick/<tag>_<scene>_<k>.json + .log, images via the agent artifacts, <tag>_summary.{json,md}
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from src import config
from src.agent.factory import build_sim_agent
from src.simulation.goods import make_env
from src.simulation.goods_scenes import MAIN_SCENES, SCENES
from src.verification.diagnosis import attach_snapshots, diagnose

OUT = config.OUTPUT_DIR / "week3" / "pick"


def evaluate(env, target, before, res, relocated=()):
    after = {o.name: o.position.copy() for o in env.all_objects()}
    moved = {n: round(float(np.linalg.norm(after[n] - before[n])) * 1000, 1) for n in before}
    p = after[target]
    in_outlet = env.grid.world_to_cell(p[0], p[1]) == config.OUTLET_CELL
    err = env.grid.distance_to_cell_center(config.OUTLET_CELL, p[0], p[1]) * 1000
    others_ok = all(v <= 10 for n, v in moved.items() if n != target and n not in relocated)
    at_home = bool(np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05)
    return {"target_in_outlet": bool(in_outlet), "outlet_error_mm": round(err, 1), "others_unmoved": others_ok,
            "robot_at_home": at_home, "displacement_mm": moved, "success": bool(in_outlet and err <= 10 and others_ok)}


def grasp_report(res) -> list:
    out = []
    for r in res.task_responses:
        for e in r.get("events", []):
            if e.get("event") == "grasp_candidates":
                out.append({"object_pose": e.get("object_pose"), "grasp_pose": e.get("grasp_pose"),
                            "tried": len(e["attempts"]),
                            "rejected": [a for a in e["attempts"] if not a["ok"]][:12],
                            "chosen": next((a for a in e["attempts"] if a["ok"]), None)})
    return out


class ReplayPerceiver:
    """First perception: the SAVED real Gemini answer for this scene (vision_bench output, no API call)
    rebuilt on the current image, with the request read by the offline parser. Later perceptions (after a
    relocation the scene has changed) use OpenCV on the live image. Reported as 'gemini_replay'."""

    name = "gemini_replay"

    def __init__(self, scene, grid):
        from src.vision.request_perception import OfflinePerceiver
        self.scene, self.grid, self.calls = scene, grid, 0
        self.offline = OfflinePerceiver(grid)

    def perceive(self, rgb, camera, instruction):
        from src.agent.gemini_client import extract_json
        from src.vision.request_perception import GeminiRequestPerceiver, parse_request_offline
        self.calls += 1
        if self.calls > 1:
            return self.offline.perceive(rgb, camera, instruction)
        saved = json.loads((config.OUTPUT_DIR / "week3" / "vision" / f"gemini_{self.scene}.json").read_text(
            encoding="utf-8"))["raw_model_output"]
        res = GeminiRequestPerceiver(None, self.grid).build(extract_json(saved), rgb, camera)
        res.request = parse_request_offline(instruction)
        res.backend, res.mode, res.raw_text = "gemini_replay", "replay", saved
        return res


def run_task(scene, k, backend, client, use_depth, multistep, tag, controller="mujoco"):
    sc = SCENES[scene]
    instr, target, note = sc.tasks[k]
    env = make_env(list(sc.goods))
    lines = []

    def log(s):
        lines.append(s)
        print(s, flush=True)

    run_id = f"{tag}_{scene}_{k}"
    agent = build_sim_agent(env, backend="opencv" if backend == "gemini_replay" else backend, client=client, log=log,
                            run_id=run_id, use_depth=use_depth, controller=controller)
    if backend == "gemini_replay":
        agent.perceiver = ReplayPerceiver(scene, env.grid)
    agent.multistep = multistep
    snaps = attach_snapshots(agent, env)
    before = {o.name: o.position.copy() for o in env.all_objects()}
    t = time.time()
    res = agent.run(instr)
    relocated = [m["object"] for m in getattr(agent, "relocations", [])]
    ev = evaluate(env, target, before, res, relocated)
    rec = {"id": run_id, "scene": scene, "task": k, "instruction": instr, "target": target, "note": note,
           "backend": backend, "controller": controller, "use_depth": use_depth, "multistep": multistep, "outcome": res.outcome,
           "pass": ev["success"], "evaluation": ev, "user_message": (res.user or {}).get("message"),
           "relocations": getattr(agent, "relocations", []),
           "diagnosis": diagnose(res, env, snaps), "grasp_candidates": grasp_report(res),
           "detections": res.perception[0]["detections"] if res.perception else [],
           "attempts": res.attempts, "failures": res.failures, "wall_time_s": round(time.time() - t, 1),
           "agent_result": res.to_dict()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{run_id}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (OUT / f"{run_id}.log").write_text("\n".join(lines), encoding="utf-8")
    env.close()
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["opencv", "gemini", "gemini_replay"], default="opencv")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--multistep", action="store_true")
    ap.add_argument("--tasks", default=None, help="e.g. crowded5:0,stacked5:1 (default: all tasks of the main scenes)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--controller", choices=["mujoco", "real-sim", "real-dry-run"], default="mujoco",
                    help="week 4: robot controller (real-sim = RealSO101Controller over a MuJoCo bus)")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    client = None
    if a.backend == "gemini":
        from src.agent.gemini_client import make_client
        client = make_client()
    tag = a.tag or (f"{a.backend}_{'plane' if a.no_depth else 'depth'}{'_ms' if a.multistep else ''}"
                    + ("" if a.controller == "mujoco" else f"_{a.controller.replace('-', '')}"))
    if a.tasks:
        todo = [(t.split(":")[0], int(t.split(":")[1])) for t in a.tasks.split(",")]
    else:
        todo = [(s, k) for s in MAIN_SCENES for k in range(len(SCENES[s].tasks))]
    rows = []
    for scene, k in todo:
        print(f"\n===== {scene}:{k} {SCENES[scene].tasks[k][0]} [{tag}] =====", flush=True)
        r = run_task(scene, k, a.backend, client, not a.no_depth, a.multistep, tag, a.controller)
        rows.append({k2: r[k2] for k2 in ("id", "scene", "instruction", "target", "outcome", "pass", "user_message",
                                          "attempts")} | {"diagnosis": r["diagnosis"]["stage"],
                                                         "outlet_error_mm": r["evaluation"]["outlet_error_mm"],
                                                         "others_unmoved": r["evaluation"]["others_unmoved"],
                                                         "relocated": [m["object"] for m in r["relocations"]]})
        print(f"----- {r['id']}: {'PASS' if r['pass'] else 'FAIL'} outcome={r['outcome']} diag={r['diagnosis']['stage']}")
    (OUT / f"{tag}_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["| 장면 | 요청 | 대상 | 결과 | 판정 | 배출구 오차 | 다른 물체 | 진단 | 옮긴 방해물 | 안내 메시지 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['scene']} | {r['instruction']} | {r['target']} | {r['outcome']} (시도 {r['attempts']}) | "
                  f"{'PASS' if r['pass'] else 'FAIL'} | {r['outlet_error_mm']} mm | {'무변화' if r['others_unmoved'] else '이동함'} | "
                  f"{r['diagnosis'] or '-'} | {', '.join(r['relocated']) or '-'} | {r['user_message']} |")
    (OUT / f"{tag}_summary.md").write_text(f"# pick experiments [{tag}] {time.strftime('%Y-%m-%d %H:%M')}\n\n"
                                          + "\n".join(md) + "\n", encoding="utf-8")
    print(f"\n===== {tag}: {sum(r['pass'] for r in rows)}/{len(rows)} PASS =====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
