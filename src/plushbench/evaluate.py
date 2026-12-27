"""One evaluation loop for every policy. A policy has `name`, `privileged`, `reset()`, `predict(observation, instruction)`."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import zipfile
from multiprocessing import get_context
from pathlib import Path

import cv2
import mujoco
import numpy as np

from plushbench.config import CONFIG, PROFILE, SCENES_DIR
from plushbench.env import CAMERAS, PlushEnv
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


def same_profile(profile: str, source) -> None:
    """Scene ids are equal in every environment, so results of another one would be taken for this one's."""
    if profile != PROFILE:
        raise ValueError(f"Scene/environment profile mismatch: {source} belongs to {profile}, this run uses {PROFILE}. "
                         "Use another output folder, or set PLUSHBENCH_ENV_CONFIG (legacy: configs/env.toml).")


def load_manifest(split: str) -> dict:
    path = SCENES_DIR / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(f"No scenes for profile {PROFILE}: {path}. Generate this profile's scenes; do not copy legacy poses.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    same_profile(manifest.get("environment_profile", "legacy"), path)
    return manifest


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
    return {**meta, "environment_profile": PROFILE, "level": scene["level"], "seed": scene["seed"], "policy": policy.name, "policy_kind": policy_kind(policy), "checkpoint": getattr(policy, "checkpoint", None),
            "settings": getattr(policy, "settings", None), "privileged_input": policy.privileged, **info,
            "wall_time": round(time.perf_counter() - wall, 2), "inference": getattr(policy, "inference", []),
            **({"segments": policy.segments} if hasattr(policy, "segments") else {})}, traj


def finished(stem: Path) -> dict | None:
    """The trajectory of a completely written recording with video, else None. The npz is written after the videos."""
    try:
        with np.load(f"{stem}.npz") as d:
            traj = dict(d)
        n = len(traj["action"])
        if not n or any(len(traj[k]) != n for k in ("state", "qpos")):
            return None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None
    for cam in CAMERAS:
        cap, frames = cv2.VideoCapture(f"{stem}_{cam}.mp4"), 0
        while cap.grab():
            frames += 1
        cap.release()
        if frames != n:
            return None
    return traj


def recording(stem: Path) -> list[Path]:
    """The files of one episode; the npz after the videos, so that an interrupted copy does not count as finished."""
    return [Path(f"{stem}{end}") for end in (*(f"_{c}.mp4" for c in CAMERAS), ".npz")]


def _reuse(job, traj: dict | None = None) -> dict | None:
    """The first finished recording of this episode in the `reuse` folders, copied to `out`; the source stays.
    Without `traj` it needs the stored result beside it; with `traj` (the same rollout, just repeated) it must be equal to it."""
    policy_name, scene, episode, out, _, reuse = job
    name = f"{scene['scene_id']}_{episode['target']}"
    for folder in reuse:
        result = None
        if traj is None:
            try:
                result = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if result["policy"] != policy_name:
                continue
        old = finished(folder / name)
        if old is None or traj is not None and not all(np.array_equal(old[k], traj[k]) for k in ("state", "action", "qpos")):
            continue
        if folder.resolve() != out.resolve():
            for f in recording(folder / name):
                shutil.copy2(f, out / f.name)
        return result or {}
    return None


def _resume(job, policy) -> dict | None:
    """The stored result of the same checkpoint and settings in `reuse`. A model server cannot be checked by its trajectory like an oracle."""
    _, scene, episode, _, video, reuse = job
    for folder in reuse:
        stem = folder / f"{scene['scene_id']}_{episode['target']}"
        try:
            result = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if all(result[k] == getattr(policy, a) for k, a in (("policy", "name"), ("checkpoint", "checkpoint"), ("settings", "settings"))) \
                and (video != "all" or finished(stem) is not None):
            return result
    return None


def _episode(job) -> dict:
    policy_name, scene, episode, out, video, reuse = job
    target = episode["target"]
    if reuse and (result := _reuse(job)):
        return _store(job, result, "reused")
    blind = policy_name in (*ORACLES, "hold")           # ignores images, so they are rendered from qpos afterwards
    env = PlushEnv(render=not blind)
    stem = out / f"{scene['scene_id']}_{target}"
    writer, policy = VideoWriter(stem), None
    try:
        policy = make_policy(policy_name, env)
        if reuse and not blind and (result := _resume(job, policy)):
            return _store(job, result, "reused")
        result, traj = rollout(env, policy, scene, target,
                               writer if video and not blind else lambda images: None)
        if blind and reuse and _reuse(job, traj) is not None:         # recorded before results were stored per episode: the videos are kept
            return _store(job, _listed(result, episode), "reused")
        if blind and reuse and finished(stem) is not None:            # complete, but not what this policy does: keep it aside
            aside = out / f"replaced_{time.strftime('%Y%m%d_%H%M%S')}"
            aside.mkdir(exist_ok=True)
            for f in recording(stem):
                f.replace(aside / f.name)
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
    result = _listed(result, episode)
    return _store(job, result, "generated") if reuse else result


def _listed(result: dict, episode: dict) -> dict:
    return {**result, "visibility": episode.get("visibility"), "occlusion": episode.get("occlusion", "unmeasured")}


def _store(job, result: dict, how: str) -> dict:
    """Beside the recording and at once, so that a stopped run can go on without repeating this episode."""
    result = {**result, "recording": how}
    f = job[3] / f"{result['scene_id']}_{result['target']}.json"
    part = f.with_suffix(".json.partial")
    part.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    part.replace(f)
    return result


def evaluate(policy_name: str, split: str, out: Path, workers: int = 1, video: str | None = None, limit: int | None = None, note: str = "",
             check: bool = False, episodes: list[dict] | None = None, reuse: tuple[Path, ...] = ()) -> list[dict]:
    """`check`: the time limit was cut to test the connection, so success rates stay null. `limit`, `episodes`: a partial list, marked as such.
    `reuse`: folders with recordings of the same oracle; episodes finished there are checked and taken over instead of recorded again.
    For a model server only `out` itself: episodes finished there by the same checkpoint are kept.
    Raises InfrastructureError when the server is lost: finished episodes are kept in a file marked incomplete."""
    manifest = load_manifest(split)
    for folder in {out, *reuse}:
        for f in [*folder.glob("L*_s*.json"), *folder.glob("results.json")]:
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:                               # cut off while writing: recorded again, never reused
                continue
            same_profile(r["config"].get("profile", "legacy") if f.name == "results.json" else r.get("environment_profile", "legacy"), f)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(policy_name, manifest["scenes"][e["scene_id"]], e, out, video, reuse) for e in (episodes or manifest["episodes"])[:limit]]
    if policy_name in ORACLES:
        note = f"Privileged oracle: reads exact poses. Not comparable with sensor-based policies. {note}"
    elif policy_name == "hold":
        note = f"Dummy policy: environment check only, not a VLA result. {note}"
    results, error, t0 = [], None, time.time()

    def add(r: dict) -> None:
        results.append(r)
        print(f"[{len(results)}/{len(jobs)}] {r['scene_id']}_{r['target']}: {r.get('recording', 'finished')}, {time.time() - t0:.0f} s elapsed", flush=True)

    try:
        if workers > 1:
            # Workers are replaced to return renderer memory. Not ProcessPoolExecutor(max_tasks_per_child=...): on
            # Python 3.12 it stopped forever once every first-generation worker had retired.
            with get_context("spawn").Pool(workers, maxtasksperchild=8) as pool:
                for r in pool.imap(_episode, jobs):
                    add(r)
        else:
            for job in jobs:
                add(_episode(job))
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
