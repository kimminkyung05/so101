import json

import numpy as np
import pytest

from plushbench.config import CONFIG
from plushbench.env import PlushEnv
from plushbench.scene import generate_scene, inside
from plushbench.evaluate import HoldPolicy, load_manifest, make_policy, rollout


@pytest.fixture(scope="module")
def scene():
    return generate_scene(2, 7)


@pytest.fixture
def env():
    e = PlushEnv(render=False)
    yield e
    e.close()


def test_oracle_physically_delivers_and_replay_is_exact(env, scene):
    target = list(scene["objects"])[0]
    result, traj = rollout(env, make_policy("oracle", env), scene, target)
    assert result["success"] and all(result["stages"].values())
    env.reset(scene, target)                               # same env object, second reset
    for k, a in enumerate(traj["action"]):
        np.testing.assert_array_equal(env.sim.data.qpos, traj["qpos"][k])
        _, done, _ = env.step(a)
    assert done == "success"


def test_delivering_another_doll_is_not_success(env, scene):
    asked, other = list(scene["objects"])[:2]
    _, traj = rollout(env, make_policy("oracle", env), scene, other)      # recorded for `other` ...
    env.reset(scene, asked)                                         # ... executed while `asked` is the target
    for a in traj["action"]:
        _, done, info = env.step(a)
        if done:
            break
    assert done == "wrong_object_delivered" and not info["success"] and info["first_picked"] == other


def test_hold_policy_times_out(env, scene):
    result, traj = rollout(env, HoldPolicy(), scene, list(scene["objects"])[0])
    assert (result["termination"], result["failure_type"]) == ("timeout", "no_object_picked")
    assert len(traj["action"]) == CONFIG["time_limit"] * CONFIG["control_hz"]


def test_passing_over_the_bin_while_gripped_is_not_success(env, scene):
    """Same trajectory, but the gripper never opens."""
    target = list(scene["objects"])[0]
    _, traj = rollout(env, make_policy("oracle", env), scene, target)
    env.reset(scene, target)
    closed = False
    for a in traj["action"]:
        closed |= a[5] < 0
        _, done, info = env.step([*a[:5], -0.1 if closed else a[5]])
    assert done is None and info["stages"]["transported"] and not info["success"]


def test_bad_and_too_fast_actions(env, scene):
    obs, _ = env.reset(scene, list(scene["objects"])[0])
    _, done, info = env.step(obs["state"] + 1.0)
    assert done is None and info["clipped_steps"] == 1
    _, done, _ = env.step([np.nan] * 6)
    assert done == "control_failure"


def test_observation_has_no_ground_truth():
    s = generate_scene(1, 3)
    e = PlushEnv(render=True)
    obs, _ = e.reset(s, list(s["objects"])[0])
    assert set(obs) == {"images", "state"} and set(obs["images"]) == {"external", "wrist"}
    assert obs["images"]["external"].shape == (*CONFIG["image_size"], 3) and obs["state"].shape == (6,)
    e.close()


def test_manifests_are_disjoint_and_settled():
    m = {k: load_manifest(k) for k in ("train", "val", "test")}
    ids = [set(v["scenes"]) for v in m.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    layouts = [json.dumps(s["objects"]) for v in m.values() for s in v["scenes"].values()]
    assert len(set(layouts)) == len(layouts)
    for v in m.values():
        for s in v["scenes"].values():
            assert all(inside(CONFIG["tray"], p) for p in s["objects"].values())
        assert all(e["target"] in v["scenes"][e["scene_id"]]["objects"] for e in v["episodes"])


def test_attempt_limit(env, scene):
    obs, _ = env.reset(scene, list(scene["objects"])[0])
    done, k = None, 0
    while done is None:
        done = env.step([*obs["state"][:5], 0.7 if k // 10 % 2 == 0 else -0.1])[1]
        k += 1
    assert done == "attempt_limit" and env.judge.attempts == CONFIG["max_grasp_attempts"] + 1


def test_evaluation_outlives_worker_replacement(tmp_path, monkeypatch):
    """18 episodes on 2 workers: more than both workers' 8-task lifetimes (this hung once)."""
    monkeypatch.setattr("plushbench.evaluate.load_manifest", lambda s: {
        "scenes": {"x": generate_scene(1, 5)}, "episodes": [{"scene_id": "x", "target": list(generate_scene(1, 5)["objects"])[0]}] * 18})
    from plushbench.evaluate import evaluate
    assert len(evaluate("oracle", "val", tmp_path, workers=2)) == 18
