"""Scripted pick-and-drop ORACLE: reads exact object poses from the simulator.

For debugging the environment and recording demonstrations only. It is not a sensor-based baseline and its
success rate must not be compared with one. It moves the doll by friction only: nothing is attached or teleported.
"""
from __future__ import annotations

import mujoco
import numpy as np

from plushbench.config import CONFIG
from plushbench.ik import SO101IK, top_down_rotation
from plushbench.sim import HOME, ROBOT_BODIES

# IK tolerances: the grasp must be vertical, travel poses may tilt a little
STRICT = dict(pos_tol=1.5e-3, rot_tol=0.05, rot_weight=0.15)
RELAXED = dict(pos_tol=2.5e-3, rot_tol=0.30, rot_weight=0.05)
CLOSED = -0.1                             # rad; commanded below contact so the servo squeezes
GRASP_Z = CONFIG.get("oracle", {}).get("grasp_z", 0.012)   # lowest grasp frame height above the table
OPENINGS = (0.7, 0.5)                     # rad; the narrower one fits between neighbours
HOVER_Z = tuple(CONFIG.get("oracle", {}).get("hover_z", (0.10, 0.09, 0.075)))
BIN_Z = CONFIG.get("oracle", {}).get("bin_drop_z", 0.065)
MAX_ATTEMPTS = 3
# The fixed jaw is 20 mm from the grasp frame. Shifting it towards the object by 4 mm
# left 1 mm beside a 30 mm object and the jaw landed on top, so it is shifted the other way; the moving jaw closes the remaining gap.
GRASP_OFFSET = -0.002


def wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class OraclePolicy:
    name = "oracle_scripted"
    privileged = True
    yaw_offsets, shifts = (0, 0.35, -0.35), (-0.008, 0.0, 0.010)      # grasps tried around the doll's long axis (rad, m)

    def __init__(self, env):
        self.env = env

    def reset(self):
        self._gen = None

    def predict(self, observation, instruction):
        if self._gen is None:
            self._gen = self._run()
        self._last = next(self._gen, getattr(self, "_last", HOME))
        return self._last

    # ------------------------------------------------------------------
    def _run(self):
        env, sim, target = self.env, self.env.sim, self.env.judge.target
        self.ik = SO101IK(sim.model)
        self._scratch = mujoco.MjData(sim.model)
        self._robot_ids = {sim.model.body(n).id for n in ROBOT_BODIES}
        self.cmd = HOME.copy()
        for attempt in range(MAX_ATTEMPTS):
            grasps = self._plan_grasps(target)
            grasp = grasps[min(attempt * 3, len(grasps) - 1)][2] if grasps else None       # a retry uses a different grasp
            if grasp is None:
                return
            opening, yaw, q_hover, path = grasp
            yield from self._move([*q_hover, opening], 2.0)
            for q in path:
                yield from self._move([*q, opening], 1.2 / len(path))
            yield from self._move([*path[-1], CLOSED], 0.8)
            yield from self._move(self.cmd, 0.3)
            for q in [*path[-2::-1], q_hover]:
                yield from self._move([*q, CLOSED], 1.2 / len(path))
            if sim.grasp_state(target).is_grasping:
                # turn only the base pan (plus a small reach change) so the doll is not swung around
                c = np.array(CONFIG["bin"]["center"])
                pan_yaw = yaw + self._azimuth(c) - self._azimuth(self.ik.forward(q_hover)[0][:2])
                q_bin = np.array(q_hover)
                q_bin[0] -= pan_yaw - yaw
                over = self.ik.solve([*c, CONFIG.get("oracle", {}).get("bin_hover_z", HOVER_Z[-1])], top_down_rotation(pan_yaw), q_bin, **RELAXED)
                down = self.ik.solve([*c, BIN_Z], top_down_rotation(pan_yaw), over.qpos, **RELAXED)
                if over.success and down.success:
                    yield from self._move([*over.qpos, CLOSED], 2.5)
                    yield from self._move([*down.qpos, CLOSED], 0.6)
                    yield from self._move([*down.qpos, OPENINGS[0]], 0.6)
                    yield from self._move([*over.qpos, OPENINGS[0]], 0.6)
                    yield from self._move(HOME, 2.0)
                    return
            yield from self._move([*q_hover, OPENINGS[0]], 0.5)

    def _azimuth(self, xy):
        return float(np.arctan2(xy[1], xy[0] - 0.0388))     # pan axis position in so101.xml

    def _move(self, goal, seconds):
        start, goal = self.cmd.copy(), np.asarray(goal, float)
        n = max(1, round(seconds * CONFIG["control_hz"]))
        for i in range(1, n + 1):
            s = i / n
            self.cmd = start + (goal - start) * s * s * (3 - 2 * s)
            yield self.cmd.copy()

    def _collisions(self, q_arm, gripper, ignore=()) -> list[tuple[str, str]]:
        """Penetrating robot contacts if the robot stood at this pose in the current scene."""
        m, d = self.env.sim.model, self._scratch
        d.qpos[:] = self.env.sim.data.qpos
        d.qpos[self.env.sim.qadr] = [*q_arm, gripper]
        mujoco.mj_kinematics(m, d)                          # contacts need poses only: half the time of mj_forward
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        skip, out = {m.body(n).id for n in ignore}, []
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
            if c.dist <= -1e-4 and pair & self._robot_ids and not pair & skip:
                out.append((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))
        return out

    def _plan_grasps(self, target):
        """Reachable vertical grasps across the doll's long axis, fewest predicted contacts first."""
        sim = self.env.sim
        pos, axis = sim.data.body(target).xpos.copy(), sim.data.body(target).xmat.reshape(3, 3)[:, 0]
        flat = np.hypot(axis[0], axis[1])
        long_yaw = np.arctan2(axis[1], axis[0])
        natural = self._azimuth(pos[:2]) + np.pi / 2
        if flat > 0.5:
            yaws = [long_yaw + np.pi / 2 + d + s for d in self.yaw_offsets for s in (0, np.pi)]
            shifts = self.shifts
        else:                                               # doll standing on its head or bottom
            yaws, shifts = [natural + k * np.pi / 4 for k in range(8)], (0.0,)
        found = []
        for yaw in map(wrap_pi, yaws):
            for shift in shifts:
                p = pos + shift * axis
                xy = p[:2] + GRASP_OFFSET * np.array([np.cos(yaw), np.sin(yaw)])
                z = max(GRASP_Z, p[2] - 0.004)
                rot = top_down_rotation(yaw)
                low = self.ik.solve([*xy, z], rot, restarts=0, max_iters=80, **STRICT)
                if not low.success:
                    continue
                path = [low.qpos]
                for h in np.linspace(z, z + 0.045, 4)[1:]:
                    path.append(self.ik.solve([*xy, h], rot, path[-1], restarts=0, max_iters=80, **RELAXED).qpos)
                hover = next((r.qpos for h in HOVER_Z if (r := self.ik.solve(
                    [*xy, h], rot, path[-1], restarts=0, max_iters=80, **RELAXED)).success), None)
                if hover is None:
                    continue
                for opening in OPENINGS:
                    hits = [h for q in path for h in self._collisions(q, opening)]
                    # the closing jaw sweeps an arc and can land on a wall it clears when open
                    hits += [h for g in np.arange(opening - 0.1, 0.2, -0.1) for h in self._collisions(path[0], g, (target,))]
                    # pushing a neighbour is possible, pushing the table, a wall or the arm itself is not
                    rigid = sum(not (set(h) & set(sim.object_names)) for h in hits)
                    on_target = sum(target in h for h in hits)
                    cost = 100 * rigid + 5 * on_target + len(hits) + abs(wrap_pi(yaw - natural)) + 30 * abs(shift) + (opening < 0.6) * 0.2
                    found.append((cost, len(found), (opening, yaw, hover, path[::-1])))
        return sorted(found, key=lambda f: f[:2])
