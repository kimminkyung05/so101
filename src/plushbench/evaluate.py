"""One evaluation loop for every policy. A policy has `name`, `privileged`, `reset()`, `predict(observation, instruction)`."""
from __future__ import annotations

import hashlib
import json
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import mujoco
import numpy as np

from plushbench.config import CONFIG, ROOT
from plushbench.env import PlushEnv
from plushbench.metrics import SCHEMA_VERSION, summarize
from plushbench.protocol import InfrastructureError, ModelError, RemotePolicy
from plushbench.runtime import runtime_info


ORACLES = ("oracle", "oracle_v2", "oracle_v2_no_lookahead")


class PolicyStop(Exception):
    """A scripted policy gives up; the message is its reason. A scored failure."""


class HoldPolicy:
    """Never moves. Lower bound that checks the timeout and failure path."""
    name, privileged = "hold", False

    def reset(self):
        self._q = None

    def predict(self, observation, instruction):
        if self._q is None:
            self._q = observation["state"].copy()
        return self._q


def policy_kind(policy) -> str:
    """One of metrics.KINDS."""
    return "dummy" if policy.name == "hold" else "oracle" if policy.privileged else (getattr(policy, "settings", None) or {}).get("weights", "unknown")


def make_policy(name: str, env: PlushEnv):
    """`name`: hold, oracle (version 1, frozen as the baseline), oracle_v2, oracle_v2_no_lookahead, or host:port of a model server (models/<model>/server.py)."""
    if name == "hold":
        return HoldPolicy()
    if name == "oracle":
        from plushbench.oracle import OraclePolicy
        return OraclePolicy(env)
    if name in ORACLES:
        from plushbench.oracle2 import RetrievalOracle
        return RetrievalOracle(env, lookahead=name == "oracle_v2")
    return RemotePolicy(name)


def load_manifest(split: str) -> dict:
    return json.loads((ROOT / "configs" / "scenes" / f"{split}.json").read_text(encoding="utf-8"))


class VideoWriter:
    """One mp4 per camera; frame k is the image the policy saw at step k. mp4 is lossy: for training images,
    set the stored qpos[k] and render again."""

    def __init__(self, stem: Path):
        self.stem, self.out = stem, {}

    def __call__(self, images: dict) -> None:
        for cam, img in images.items():
            if cam not in self.out:
                path = f"{self.stem}_{cam}.mp4"
                w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), CONFIG["control_hz"], img.shape[1::-1])
                if not w.isOpened():
                    raise RuntimeError(f"cannot write {path}")
                self.out[cam] = w
            self.out[cam].write(img[..., ::-1])

    def close(self) -> None:
        for w in self.out.values():
            w.release()


def rollout(env: PlushEnv, policy, scene: dict, target: str, on_images=lambda images: None) -> tuple[dict, dict]:
    """Returns (result, trajectory). state/action/qpos[k]: what the policy saw at step k and what it commanded then.
    The judge signals have one more row: row 0 is the reset, row k + 1 follows action k."""
    obs, meta = env.reset(scene, target)
    policy.reset()
    traj = {"state": [], "action": [], "qpos": [], **{k: [v] for k, v in env.signals.items()}}
    wall, done, info = time.perf_counter(), None, {}
    while done is None:
        try:
            action = np.asarray(policy.predict(obs, meta["instruction"]["en"]), float)
        except PolicyStop as e:
            done, info = "gave_up", {**env.abort("gave_up"), "give_up_reason": str(e)}
            traj["gave_up"] = str(e)
            break
        except ModelError as e:                             # a scored failure, never dropped from the denominator
            done, info = "model_error", {**env.abort("model_error"), "model_error": str(e)}
            traj["model_error"] = str(e)
            break
        traj["state"].append(obs["state"])
        traj["action"].append(action)
        traj["qpos"].append(env.sim.data.qpos.copy())
        on_images(obs["images"])
        obs, done, info = env.step(action)
        if done != "control_failure":                        # a rejected action is not simulated: no new signals
            for k, v in env.signals.items():
                traj[k].append(v)
    traj["object_names"] = env.sim.object_names
    if hasattr(policy, "finish"):
        policy.finish(info)
    return {**meta, "level": scene["level"], "seed": scene["seed"], "policy": policy.name, "policy_kind": policy_kind(policy), "checkpoint": getattr(policy, "checkpoint", None),
            "settings": getattr(policy, "settings", None), "privileged_input": policy.privileged, **info,
            "wall_time": round(time.perf_counter() - wall, 2), "inference": getattr(policy, "inference", []),
            **({"segments": policy.segments} if hasattr(policy, "segments") else {})}, traj


def _episode(job) -> dict:
    policy_name, scene, episode, out, video = job
    target = episode["target"]
    blind = policy_name in (*ORACLES, "hold")           # ignores images, so they are rendered from qpos afterwards
    env = PlushEnv(render=not blind)
    stem = out / f"{scene['scene_id']}_{target}"
    writer, policy = VideoWriter(stem), None
    try:
        policy = make_policy(policy_name, env)
        result, traj = rollout(env, policy, scene, target,
                               writer if video and not blind else lambda images: None)
        if blind and (video == "all" or video == "success" and result["success"]):
            for q in traj["qpos"]:
                env.sim.data.qpos[:] = q
                mujoco.mj_forward(env.sim.model, env.sim.data)
                writer(env.images())
    finally:
        writer.close()
        env.close()
        if isinstance(policy, RemotePolicy):
            policy.close()
    np.savez_compressed(f"{stem}.npz", **traj)
    return {**result, "visibility": episode.get("visibility"), "occlusion": episode.get("occlusion", "unmeasured")}


def evaluate(policy_name: str, split: str, out: Path, workers: int = 1, video: str | None = None, limit: int | None = None, note: str = "",
             check: bool = False, episodes: list[dict] | None = None) -> list[dict]:
    """`check`: the time limit was cut to test the connection, so success rates stay null. `limit`, `episodes`: a partial list, marked as such.
    Raises InfrastructureError when the server is lost: finished episodes are kept in a file marked incomplete."""
    manifest = load_manifest(split)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(policy_name, manifest["scenes"][e["scene_id"]], e, out, video) for e in (episodes or manifest["episodes"])[:limit]]
    if policy_name in ORACLES:
        note = f"Privileged oracle: reads exact poses. Not comparable with sensor-based policies. {note}"
    elif policy_name == "hold":
        note = f"Dummy policy: environment check only, not a VLA result. {note}"
    results, error = [], None
    try:
        if workers > 1:
            # Workers are replaced to return renderer memory. Not ProcessPoolExecutor(max_tasks_per_child=...): on
            # Python 3.12 it stopped forever once every first-generation worker had retired.
            with get_context("spawn").Pool(workers, maxtasksperchild=8) as pool:
                for r in pool.imap(_episode, jobs):
                    results.append(r)
        else:
            for job in jobs:
                results.append(_episode(job))
    except InfrastructureError as e:
        error = str(e)
        raise
    finally:
        listed = [[s["scene_id"], e["target"], s["objects"]] for _, s, e, *_ in jobs]
        record = {"schema_version": SCHEMA_VERSION, "episode_list_sha256": hashlib.sha256(json.dumps(listed).encode()).hexdigest(),
                  "occlusion_bounds": manifest.get("occlusion_bounds"), "purpose": "connection_check" if check else "evaluation", "complete": len(results) == len(jobs), "error": error, "note": note.strip(), "runtime": runtime_info(), "config": CONFIG, "split": split,
                  "episodes_planned": len(jobs), "episodes_in_split": len(manifest["episodes"]), "results": results}
        (out / "results.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "summary.md").write_text(f"# {results[0]['policy']} ({results[0]['policy_kind']}) on {split} (rigid doll approximation)\n\n{note.strip()}\n\n{summarize(record)}\n", encoding="utf-8")
    return results
