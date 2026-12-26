"""Shared environment: reset(scene, target) / step(action). Every policy goes through this controller and this judge.

Action: 6 absolute joint targets in rad (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper).
Observation: {"images": {"external", "wrist"}: uint8 RGB, "state": the 6 measured joint positions in rad}.
`info` holds simulator ground truth for scoring; it must not be passed to a policy.
"""
from __future__ import annotations

import mujoco
import numpy as np

from plushbench.config import CONFIG
from plushbench.scene import build_env, inside, instruction, set_objects

CAMERAS = {"external": "external", "wrist": "wrist_cam"}
GRIPPER_CLOSE_CMD, GRIPPER_OPEN_CMD = 0.35, 0.45       # rad; open -> close uses up one gripper closing (gap: ignore jitter)


def signals(sim) -> dict:
    """Everything the judge reads after one control step. Logged as it is, so an episode can be judged again."""
    grasps = [sim.grasp_state(n) for n in sim.object_names]
    bodies = [sim.data.body(n) for n in sim.object_names]
    return {"object_pos": np.array([b.xpos for b in bodies]),
            "object_speed": np.array([np.linalg.norm(b.cvel[3:]) for b in bodies]),
            "jaw_contact": np.array([[g.fixed_jaw_contact, g.moving_jaw_contact] for g in grasps]),
            "gripper_command": float(sim.data.ctrl[sim.gripper_act])}


class Judge:
    """Success and failure stages from `signals` (definitions: docs/metrics.md). Used live and by metrics.rejudge."""

    def __init__(self, names: list[str], target: str, first: dict, cfg: dict = CONFIG):
        self.names, self.target, self.cfg = names, target, cfg
        self.z0 = first["object_pos"][:, 2].copy()
        self.steps = 0
        self.first_picked = None
        self.lifted = self.transported = self.dropped = False
        self.attempts = 0
        self.events = []                                    # raw signal changes
        self.grasps = []                                    # one entry per gripper closing, see docs/metrics.md
        self._grasp_t = dict.fromkeys(names, 0.0)
        self._lift_t = 0.0
        self._bin_t = dict.fromkeys(names, 0.0)
        self._closed = first["gripper_command"] < GRIPPER_CLOSE_CMD
        self._held = first["jaw_contact"].all(axis=1)

    def _event(self, kind: str, **extra) -> None:
        self.events.append({"step": self.steps, "type": kind, **extra})

    def update(self, s: dict) -> str | None:
        """Returns a termination reason or None."""
        c, dt, box = self.cfg["success"], 1.0 / self.cfg["control_hz"], self.cfg["bin"]
        self.steps += 1
        if not self._closed and s["gripper_command"] < GRIPPER_CLOSE_CMD:
            self._closed = True
            self.attempts += 1
            self._event("gripper_close_command")
            self.grasps.append({"step": self.steps, "object": None, "success": False})
            self._grasp_t = dict.fromkeys(self.names, 0.0)
        elif self._closed and s["gripper_command"] > GRIPPER_OPEN_CMD:
            self._closed = False
            self._event("gripper_open_command")
        delivered, other_in_bin = [], False
        for i, n in enumerate(self.names):
            pos, touch = s["object_pos"][i], s["jaw_contact"][i]
            held = bool(touch.all())
            if held != self._held[i]:
                self._held[i] = held
                self._event("both_jaws_contact" if held else "both_jaws_contact_lost", object=n)
            rise = pos[2] - self.z0[i]
            if self._closed and self.grasps:
                g, last = self.cfg["grasp_events"], self.grasps[-1]
                if held and last["object"] is None:
                    last["object"] = n                      # first doll gripped in this attempt; a miss stays None
                self._grasp_t[n] = self._grasp_t[n] + dt if held and rise > g["lift_height"] else 0.0
                if self._grasp_t[n] >= g["hold"] - 1e-9 and not last["success"]:
                    last.update(object=n, success=True)
            if self.first_picked is None and held and rise > c["select_height"]:
                self.first_picked = n
            in_bin = inside(box, pos)
            if n == self.target:
                self._lift_t = self._lift_t + dt if held and rise > c["lift_height"] else 0.0
                self.lifted |= self._lift_t >= c["lift_hold"] - 1e-9
                self.transported |= bool(self.lifted and in_bin)
                self.dropped |= bool(self.lifted and not held and not in_bin)
            low = in_bin and pos[2] < box["wall_height"]
            other_in_bin |= bool(low and n != self.target)
            resting = low and not touch.any() and s["object_speed"][i] < c["max_speed"]
            self._bin_t[n] = self._bin_t[n] + dt if resting else 0.0
            if self._bin_t[n] >= c["place_hold"] - 1e-9:
                delivered.append(n)
            if pos[2] < c["workspace_min_z"] and n == self.target:
                return "target_out_of_workspace"
        if delivered and delivered != [self.target]:
            return "wrong_object_delivered"
        if delivered and not other_in_bin:                  # another doll still settling in the bin: wait for it
            return "success"
        if self.attempts > self.cfg["max_grasp_attempts"]:
            return "attempt_limit"
        return "timeout" if self.steps * dt >= self.cfg["time_limit"] - 1e-9 else None

    def report(self, reason: str) -> dict:
        ok = reason == "success"
        if ok:
            failure = None
        elif reason in ("wrong_object_delivered", "target_out_of_workspace", "control_failure", "model_error"):
            failure = reason
        elif self.first_picked is None:
            failure = "no_object_picked"
        elif self.dropped:
            failure = "target_dropped"
        elif self.first_picked != self.target:
            failure = "wrong_object_picked"
        elif not self.lifted:
            failure = "target_slipped"
        else:
            failure = "not_released_in_bin"
        return {"success": ok, "termination": reason, "failure_type": failure, "first_picked": self.first_picked,
                "stages": {"selected": self.first_picked == self.target, "lifted": self.lifted,
                           "transported": self.transported, "placed": ok},
                "gripper_closings": self.attempts, "events": self.events, "target_dropped": self.dropped,
                "manipulation": {"grasp_attempts": self.grasps, "pushes": None}}       # pushes: no detector, not "0 observed"


class PlushEnv:
    def __init__(self, render: bool = True):
        self.render = render
        self.sim = None
        self._ids = None

    def reset(self, scene: dict, target: str) -> tuple[dict, dict]:
        ids = list(scene["objects"])
        if target not in ids:
            raise KeyError(f"target {target} is not in scene {scene['scene_id']}")
        if ids != self._ids:
            self.close()
            self.sim, self._ids = build_env(ids), ids
        sim = self.sim
        set_objects(sim, scene["objects"])
        self.dt = 1.0 / CONFIG["control_hz"]
        self._substeps = round(self.dt / sim.model.opt.timestep)
        self.limits = sim.model.actuator_ctrlrange[sim.act]
        self.clipped, self.done = 0, None
        self.signals = signals(sim)
        self.judge = Judge(sim.object_names, target, self.signals)
        return self.observe(), {"scene_id": scene["scene_id"], "target": target, "instruction": instruction(target)}

    def images(self) -> dict:
        return {k: self.sim.render(cam, *CONFIG["image_size"]) for k, cam in CAMERAS.items()}

    def observe(self) -> dict:
        return {"images": self.images() if self.render else {}, "state": self.sim.data.qpos[self.sim.qadr].copy()}

    def step(self, action) -> tuple[dict, str | None, dict]:
        """Returns (observation, termination reason or None, info)."""
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        a = np.asarray(action, float)
        if a.shape != (6,) or not np.isfinite(a).all():
            self.done = "control_failure"
            return self.observe(), self.done, self._info()
        prev = self.sim.data.ctrl[self.sim.act].copy()
        dmax = CONFIG["max_joint_speed"] * self.dt
        cmd = np.clip(np.clip(a, prev - dmax, prev + dmax), self.limits[:, 0], self.limits[:, 1])
        self.clipped += bool(np.abs(cmd - a).max() > 1e-6)
        for i in range(1, self._substeps + 1):
            self.sim.data.ctrl[self.sim.act] = prev + (cmd - prev) * i / self._substeps
            self.sim.step()
        # mj_step leaves body poses one physics step behind qpos; refresh them so image, state and judge agree
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        mujoco.mj_camlight(self.sim.model, self.sim.data)
        self.signals = signals(self.sim)
        self.done = self.judge.update(self.signals)
        return self.observe(), self.done, self._info()

    def abort(self, reason: str) -> dict:
        """End the episode for a reason outside the simulation."""
        self.done = reason
        return self._info()

    def _info(self) -> dict:
        return {**self.judge.report(self.done or "running"), "sim_time": round(self.judge.steps * self.dt, 3), "clipped_steps": self.clipped}

    def close(self):
        if self.sim is not None:
            self.sim.close()
            self.sim = None
            self._ids = None
