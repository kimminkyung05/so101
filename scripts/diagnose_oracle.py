"""Why did the oracle fail? Repeats every failed episode of a run under changed conditions. Scenes and judging are never changed.

python scripts/diagnose_oracle.py results/<run id>/oracle --out results/<run id>/oracle_diagnosis.json

again       the same episode once more: is the failure deterministic?
still       nobody moves for 3 s: does the stored scene drift, do bodies overlap at the start?
alone       only the target, same pose: can the oracle grasp this doll there without neighbours?
fine        physics step and solver tolerance refined: does the outcome depend on numerical accuracy?
clear_first the doll lying closest above or beside the target is first moved to a free place in the tray, inside the normal budget
wide        only when no candidate worked: every direction and more places along the doll (about 360 grasps), one per episode
candidates  every grasp the planner found, one per episode, no retry: does any of them solve the unchanged scene?
            Shows that a solution exists. It is chosen after the fact, so it is no success rate.
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench import oracle
from plushbench.config import CONFIG
from plushbench.env import PlushEnv
from plushbench.evaluate import HoldPolicy, load_manifest, rollout, same_profile
from plushbench.scene import inside


class OneGrasp(oracle.OraclePolicy):
    """The oracle with one chosen grasp in the first attempt and nothing after it."""

    def __init__(self, env, index):
        super().__init__(env)
        self.index, self.used = index, False

    def reset(self):
        super().reset()
        self.used = False

    def _plan_grasps(self, target):
        found = [] if self.used else super()._plan_grasps(target)
        self.used = True
        return found[self.index:self.index + 1]


class Wide(OneGrasp):
    yaw_offsets, shifts = tuple(np.linspace(-np.pi / 2, np.pi / 2, 18, endpoint=False)), (-0.020, -0.014, -0.008, 0.0, 0.006, 0.012, 0.018)


class ClearFirst(oracle.OraclePolicy):
    def _run(self):
        env, sim, target = self.env, self.env.sim, self.env.judge.target
        self.ik, self._scratch, self.cmd = oracle.SO101IK(sim.model), oracle.mujoco.MjData(sim.model), oracle.HOME.copy()
        self._robot_ids = {sim.model.body(n).id for n in oracle.ROBOT_BODIES}
        at = {n: sim.data.body(n).xpos.copy() for n in sim.object_names}
        blocker = min((n for n in at if n != target), key=lambda n: np.linalg.norm(at[n][:2] - at[target][:2]) - 2 * max(0, at[n][2] - at[target][2]))
        tray = CONFIG["tray"]
        spots = [np.array(tray["center"]) + np.array(tray["half"]) * [x, y] for x in np.linspace(-0.6, 0.6, 7) for y in np.linspace(-0.6, 0.6, 7)]
        spot = max(spots, key=lambda s: min(np.linalg.norm(s - p[:2]) for n, p in at.items() if n != blocker))
        opening, yaw, hover, path = self._plan_grasps(blocker)[0][2]
        yield from self._move([*hover, opening], 2.0)
        for q in path:
            yield from self._move([*q, opening], 1.2 / len(path))
        yield from self._move([*path[-1], oracle.CLOSED], 1.0)
        for q in [*path[-2::-1], hover]:
            yield from self._move([*q, oracle.CLOSED], 1.2 / len(path))
        over = self.ik.solve([*spot, 0.09], oracle.top_down_rotation(yaw), hover, **oracle.RELAXED)
        down = self.ik.solve([*spot, 0.03], oracle.top_down_rotation(yaw), over.qpos, **oracle.RELAXED)
        yield from self._move([*over.qpos, oracle.CLOSED], 1.5)
        yield from self._move([*down.qpos, oracle.CLOSED], 0.8)
        yield from self._move([*down.qpos, 0.7], 0.5)
        yield from self._move([*over.qpos, 0.7], 0.6)
        yield from self._move(oracle.HOME, 1.0)
        yield from super()._run()


class Fine(PlushEnv):
    def reset(self, scene, target):
        super().reset(scene, target)
        self.sim.model.opt.timestep, self.sim.model.opt.iterations, self.sim.model.opt.tolerance = 0.001, 200, 1e-10
        return super().reset(scene, target)


def story(r: dict, t: dict) -> dict:
    """What the logged signals say: which dolls rose, touched a jaw, reached the bin."""
    names, pos, jaw = [str(n) for n in t["object_names"]], np.array(t["object_pos"]), np.array(t["jaw_contact"])
    rise = pos[..., 2] - pos[0, :, 2]
    binned = [n for i, n in enumerate(names) if inside(CONFIG["bin"], pos[-1, i])]
    first = {n: next(k for k in range(len(pos)) if inside(CONFIG["bin"], pos[k, names.index(n)])) for n in binned}
    return {"termination": r["termination"], "failure_type": r["failure_type"], "first_picked": r["first_picked"], "sim_time": r["sim_time"],
            "in_bin_at_end": binned, "entered_bin_step": first,
            "raised_4cm_with_target": sorted({n for i, n in enumerate(names) if n != r["target"] and ((rise[:, i] > 0.04) & (rise[:, names.index(r["target"])] > 0.04)).any()}),
            "steps_touching_one_jaw": {n: int(jaw[:, i].any(axis=1).sum()) for i, n in enumerate(names) if jaw[:, i].any()}}


def still(scene, target) -> dict:
    env = PlushEnv(render=False)
    env.reset(scene, target)
    d, m = env.sim.data, env.sim.model
    overlap = max((-1000 * c.dist for c in d.contact[:d.ncon]), default=0)
    start = np.array([d.body(n).xpos for n in env.sim.object_names])
    env.sim.step(round(3 / m.opt.timestep))
    drift = np.linalg.norm(np.array([d.body(n).xpos for n in env.sim.object_names]) - start, axis=1)
    env.close()
    return {"deepest_overlap_mm": round(float(overlap), 2), "largest_drift_mm": round(1000 * float(drift.max()), 2), "target_drift_mm": round(1000 * float(drift[list(scene["objects"]).index(target)]), 2)}


def job(j):
    kind, scene, target, index = j
    if kind == "still":
        return still(scene, target)
    env = Fine(render=False) if kind == "fine" else PlushEnv(render=False)
    if kind == "alone":
        scene = {**scene, "objects": {target: scene["objects"][target]}}
    try:
        if kind in ("count", "count_wide"):
            env.reset(scene, target)
            p = oracle.OraclePolicy(env) if kind == "count" else Wide(env, 0)
            p.reset()
            next(p._run(), None)
            return [round(c[0], 1) for c in oracle.OraclePolicy._plan_grasps(p, target)]
        policy = {"candidate": OneGrasp, "wide": Wide}[kind](env, index) if index is not None else ClearFirst(env) if kind == "clear_first" else oracle.OraclePolicy(env)
        return story(*rollout(env, policy, scene, target))
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rec = json.loads((a.folder / "results.json").read_text(encoding="utf-8"))
    same_profile(rec["config"].get("profile", "legacy"), a.folder)
    scenes, failed = load_manifest(rec["split"])["scenes"], [r for r in rec["results"] if not r["success"]]
    out = {}
    with get_context("spawn").Pool(a.workers, maxtasksperchild=20) as pool:
        where = [(scenes[r["scene_id"]], r["target"]) for r in failed]
        kinds = ("again", "still", "alone", "fine", "clear_first", "count")
        done = pool.map(job, [(k, *w, None) for w in where for k in kinds], chunksize=1)
        for i, r in enumerate(failed):
            out[f"{r['scene_id']} {r['target']}"] = dict(zip(kinds, done[i * len(kinds):(i + 1) * len(kinds)]))
        jobs = [(key, ("candidate", *w, k)) for (key, o), w in zip(out.items(), where) for k in range(len(o["count"]))]
        for (key, j), s in zip(jobs, pool.map(job, [j for _, j in jobs], chunksize=1)):
            out[key].setdefault("candidates", []).append({"index": j[3], "cost": out[key]["count"][j[3]], **s})
        hard = [(key, w) for (key, o), w in zip(out.items(), where) if not any(c["termination"] == "success" for c in o["candidates"])]
        for (key, w), costs in zip(hard, pool.map(job, [("count_wide", *w, None) for _, w in hard])):
            out[key]["wide"] = [{"index": k, "cost": costs[k], **s} for k, s in enumerate(pool.map(job, [("wide", *w, k) for k in range(len(costs))], chunksize=1))]
            print(key, "| wide", dict(Counter(c["failure_type"] or "success" for c in out[key]["wide"])))
        good = [r for r in rec["results"] if r["success"]]
        fine = pool.map(job, [("fine", scenes[r["scene_id"]], r["target"], None) for r in good], chunksize=1)
        out["successful episodes with refined physics"] = {f"{r['scene_id']} {r['target']}": f["termination"] for r, f in zip(good, fine)}
        print("successful episodes with refined physics:", dict(Counter(f["termination"] for f in fine)))
    for key, o in list(out.items())[:len(failed)]:
        o.pop("count")
        print(key, "| again", o["again"]["failure_type"], o["again"]["in_bin_at_end"], "| still", o["still"], "| alone", o["alone"]["termination"],
              "| fine", o["fine"]["termination"], o["fine"]["in_bin_at_end"], "| clear_first", o["clear_first"]["termination"], "| candidates", dict(Counter(c["failure_type"] or "success" for c in o.get("candidates", []))),
              "first success", next((c["index"] for c in o.get("candidates", []) if c["termination"] == "success"), None))
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
