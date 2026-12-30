import numpy as np

from plushbench.config import CONFIG
from plushbench.env import Judge, PlushEnv
from plushbench.evaluate import HoldPolicy, load_manifest, make_policy, rollout
from plushbench.metrics import KINDS, compute, occlusion_level, rejudge, summarize
from plushbench.scene import build_env, generate_scene, set_objects

BIN = [*CONFIG["bin"]["center"], 0.012]


def row(target_pos, other_pos, touch=(False, False), speed=0.0):
    return {"object_pos": np.array([target_pos, other_pos], float), "object_speed": np.array([speed, 0.0]),
            "jaw_contact": np.array([touch, (False, False)]), "gripper_command": 0.0}


def run(rows, start=([0.2, 0, 0.012], [0.2, 0.05, 0.012])):
    judge = Judge(["target", "other"], "target", row(*start))
    for r in rows:
        if reason := judge.update(r):
            return reason, judge.steps
    return None, judge.steps


def test_task_success_needs_a_released_resting_target_alone_in_the_bin():
    hold, tray = round(CONFIG["success"]["place_hold"] * CONFIG["control_hz"]), [0.2, 0.05, 0.012]
    assert run([row(BIN, tray)] * hold) == ("success", hold)
    assert run([row(BIN, tray)] * (hold - 1))[0] is None                          # passing through
    assert run([row(BIN, tray, touch=(True, False))] * 3 * hold)[0] is None       # still touched by the gripper
    assert run([row([*BIN[:2], 0.10], tray)] * 3 * hold)[0] is None               # held above the bin
    assert run([row(BIN, tray, speed=1.0)] * 3 * hold)[0] is None                 # not settled
    assert run([row(tray, BIN)] * hold)[0] == "wrong_object_delivered"
    assert run([row(BIN, tray)] * 3 + [row(BIN, BIN)] * 2 * hold)[0] == "wrong_object_delivered"      # both dropped, target first


def test_an_episode_can_be_judged_again_from_its_log(tmp_path):
    scene = generate_scene(1, 7)
    target = next(iter(scene["objects"]))
    env = PlushEnv(render=False)

    class Broken(HoldPolicy):
        def predict(self, observation, instruction):
            assert set(observation) == {"images", "state"} and isinstance(instruction, str)       # no ground truth for a policy
            self.n = getattr(self, "n", 0) + 1
            return np.full(6, np.nan) if self.n > 5 else super().predict(observation, instruction)

    for policy, reason in ((make_policy("oracle", env), "success"), (Broken(), "control_failure")):
        result, traj = rollout(env, policy, scene, target)
        np.savez_compressed(tmp_path / "e.npz", **traj)
        with np.load(tmp_path / "e.npz") as log:
            again = rejudge(log, target, CONFIG)
        assert again["termination"] == reason and all(result[k] == v for k, v in again.items())
    env.close()


def test_visibility_is_measured_without_touching_the_physics():
    m = load_manifest("train")
    e = min((e for e in m["episodes"] if e["visibility"]["external"]["status"] == "ok"), key=lambda e: e["visibility"]["external"]["visibility"])
    objects = m["scenes"][e["scene_id"]]["objects"]
    a, b = build_env(list(objects)), build_env(list(objects))
    for sim in (a, b):
        set_objects(sim, objects)
        sim.step(3)
    v = a.visibility("external", e["target"])
    assert abs(v["visibility"] - v["visible_px"] / v["alone_px"]) < 1e-4 and v["visibility"] < 0.5
    for sim in (a, b):
        sim.step(20)
    np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
    np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
    a.object_qpos(e["target"])[:3] = [5, 5, 0]                       # far outside the image
    a.step()
    assert a.visibility("external", e["target"]) == {"visible_px": 0, "alone_px": 0, "visibility": None, "status": "not_in_view"}
    a.close(), b.close()


def test_occlusion_level_uses_fixed_bounds():
    bounds = {"q1": 0.1, "q3": 0.4}
    levels = [occlusion_level({"status": "ok", "visibility": v}, bounds) for v in (1.0, 0.95, 0.75, 0.5, 0.0)]
    assert levels == ["none", "light", "medium", "heavy", "heavy"]
    assert occlusion_level({"status": "not_in_view", "visibility": None}, bounds) == "unmeasured"
    manifests = [load_manifest(s) for s in ("train", "val", "test")]
    assert all(m["occlusion_bounds"] == manifests[0]["occlusion_bounds"] for m in manifests)
    for m in manifests:
        assert all(e["occlusion"] == occlusion_level(e["visibility"]["external"], m["occlusion_bounds"]) for e in m["episodes"])


def episode(target="a", success=True, grasps=(), **kw):
    return {"success": success, "level": 1, "occlusion": "none", "target": target, "termination": "success" if success else "timeout",
            "target_dropped": False, "failure_type": None if success else "no_object_picked", "policy_kind": "finetuned",
            "stages": dict.fromkeys(("selected", "lifted", "transported", "placed"), success), "wall_time": 3.0, "sim_time": 2.0,
            "inference": [{"step": 0, "round_trip_s": 0.2, "model_s": 0.1}],
            "manipulation": {"grasp_attempts": [{"step": 1, "object": o, "success": ok} for o, ok in grasps], "pushes": None}, **kw}


def record(*results, validated=False, **kw):
    return {"results": list(results), "complete": True, "purpose": "evaluation", "config": {"grasp_events": {"validated": validated}}, **kw}


def test_results_are_split_into_single_and_cluster_scenes():
    r = record(episode(), episode(level=2), episode(success=False, level=3), episode(level=4))
    assert compute(r)["task_sr"]["scene"] == {"single": {"successes": 1, "episodes": 1, "rate": 1.0}, "cluster": {"successes": 2, "episodes": 3, "rate": 0.6667}}
    assert "| cluster | 2/3 | 66.7% |" in summarize(r)


def test_success_rate_depends_on_valid_episodes_not_on_the_kind_of_checkpoint():
    m = compute(record(episode(), episode(success=False, inference=[])))
    assert m["task_sr"]["all"] == {"successes": 1, "episodes": 2, "rate": 0.5} and m["task_sr"]["occlusion"]["heavy"]["rate"] is None
    assert (m["time"]["inference_requests"], m["time"]["inference_round_trip_ms_median"], m["time"]["inference_model_ms_median"]) == (1, 200, 100)
    assert all(m[k]["value"] is None and not m[k]["supported"] for k in ("grasping_sr", "action_steps", "retrieval_action_steps"))
    for kind in KINDS:                                               # labelled, never hidden
        r = record(episode(policy_kind=kind, settings={"trained_steps": 2}), episode(policy_kind=kind, success=False), episodes_in_split=30)
        m, text = compute(r), summarize(r)
        assert m["task_sr"]["all"]["rate"] == 0.5 and m["policy_kind"] == [kind] and KINDS[kind] in text and "2 of 30 episodes" in text
        assert m["episodes"] == {"valid": 2, "executed": 2, "in_split": 30, "full_list": False}
    for bad in (record(episode(), purpose="connection_check"), record(episode(), complete=False), record()):
        assert not compute(bad)["valid_evaluation"] and compute(bad)["task_sr"]["all"] is None and "null" in summarize(bad)


def test_grasping_sr_is_a_mean_of_episode_ratios():
    m = compute(record(episode(grasps=[("a", True)]), episode(grasps=[("b", True), (None, False), ("a", False), (None, False)]), episode(grasps=[]), validated=True))
    everything, target = m["grasping_sr"]["all_dolls"], m["grasping_sr"]["target_doll"]
    assert everything["value"] == 0.625 and everything["pooled"] == {"successes": 2, "attempts": 5, "rate": 0.4}
    assert (everything["episodes_with_attempts"], everything["episodes_without_attempts"]) == (2, 1)
    assert target["value"] == 0.5 and target["pooled"]["attempts"] == 2


def test_one_closing_is_one_grasp_attempt():
    tray, up = [0.2, 0, 0.012], [0.2, 0, 0.10]
    judge = Judge(["target", "other"], "target", {**row(tray, tray), "gripper_command": 0.7})
    for command, pos, touch, n in ((0.7, tray, False, 5), (0.0, tray, True, 5), (0.0, tray, False, 2), (0.0, up, True, 30), (0.7, tray, False, 5), (0.0, tray, False, 5)):
        for _ in range(n):
            judge.update({**row(pos, tray, touch=(touch, touch)), "gripper_command": command})
    assert [(g["object"], g["success"]) for g in judge.grasps] == [("target", True), (None, False)]
