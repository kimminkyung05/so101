"""Pick & place motion planning: Cartesian waypoints -> IK -> joint-space trajectory.

Sequence: Home -> Pre-grasp -> Approach -> Grasp -> Lift -> Transport -> Place -> Release -> Retreat -> Home
Every Cartesian segment is subdivided (<= 1.5 cm) and solved with IK seeded from the previous
solution, so consecutive joint targets stay continuous. Every waypoint is collision-checked
(self-collision, other objects, table) on a private MjData before anything is executed.
Nothing coming from an LLM reaches this module directly: it only receives validated world coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from src import config
from src.robot.inverse_kinematics import SO101IK, top_down_rotation


class PlanningError(RuntimeError):
    def __init__(self, stage: str, reason: str):
        super().__init__(f"[{stage}] {reason}")
        self.stage = stage
        self.reason = reason


@dataclass
class Waypoint:
    stage: str
    q_arm: np.ndarray
    gripper: float
    duration: float
    ee_target: np.ndarray | None = None


@dataclass
class Plan:
    waypoints: list[Waypoint] = field(default_factory=list)
    grasp_yaw: float = 0.0
    place_yaw: float = 0.0

    def stages(self) -> list[str]:
        out = []
        for w in self.waypoints:
            if not out or out[-1] != w.stage:
                out.append(w.stage)
        return out

    def summary(self) -> dict:
        return {"num_waypoints": len(self.waypoints), "stages": self.stages(),
                "grasp_yaw_deg": round(float(np.degrees(self.grasp_yaw)), 1),
                "place_yaw_deg": round(float(np.degrees(self.place_yaw)), 1)}


# IK tolerance profiles: grasp/place poses must be vertical, travel poses may tilt a little
STRICT = dict(pos_tol=1.5e-3, rot_tol=0.05, rot_weight=0.15)
RELAXED = dict(pos_tol=2.5e-3, rot_tol=0.30, rot_weight=0.05)
WORKSPACE_Z_MIN = 0.005      # site never commanded below 5 mm above the table
MAX_JOINT_JUMP = 0.35        # rad between consecutive IK waypoints
ROBOT_BODIES = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")
STAGE_ORDER = ["pre_grasp", "approach", "grasp", "lift", "pre_place", "transport", "place", "release",
               "retreat", "home"]


def wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def yaw_candidates(xy: np.ndarray, object_yaw: float, symmetry: str = "box") -> list[float]:
    """Jaw-closing yaws to try, best (closest to the arm's natural yaw) first.

    box       4 face-aligned yaws (cube, every 90 deg)
    round     8 yaws every 45 deg around the natural one (sphere / upright cylinder: any yaw works)
    elongated 2 yaws perpendicular to the long axis (capsule: jaws must close across it)
    The natural closing axis is perpendicular to the radial direction from the robot base.
    """
    natural = np.arctan2(xy[1], xy[0]) + np.pi / 2
    if symmetry == "round":
        cands = [wrap_pi(natural + k * np.pi / 4) for k in range(8)]
    elif symmetry == "elongated":
        cands = [wrap_pi(object_yaw + np.pi / 2), wrap_pi(object_yaw - np.pi / 2)]
    else:
        cands = [wrap_pi(object_yaw + k * np.pi / 2) for k in range(4)]
    return sorted(cands, key=lambda c: abs(wrap_pi(c - natural)))


def choose_closing_yaw(xy: np.ndarray, object_yaw: float, symmetry: str = "box") -> float:
    return yaw_candidates(xy, object_yaw, symmetry)[0]


class MotionPlanner:
    def __init__(self, ik: SO101IK, grasp_offset: float = 0.0):
        self.ik = ik
        self.model = ik.model
        # offset of the grasp point along the jaw-closing axis (compensates the single moving jaw)
        self.grasp_offset = grasp_offset
        self._cdata = mujoco.MjData(self.model)
        self._robot_body_ids = {self.model.body(n).id for n in ROBOT_BODIES}
        self._gripper_qadr = self.model.jnt_qposadr[self.model.joint(config.GRIPPER_JOINT).id]
        self._world_qpos: np.ndarray | None = None

    # ------------------------------------------------------------------ collision checking
    def set_world_state(self, qpos: np.ndarray) -> None:
        """Snapshot of the current scene (object poses) used for collision checking."""
        self._world_qpos = np.asarray(qpos, float).copy()

    def collisions(self, q_arm, gripper, ignore_bodies=()) -> list[tuple[str, str]]:
        """Penetrating robot contacts at a static configuration: self, other objects, table."""
        d = self._cdata
        if self._world_qpos is not None:
            d.qpos[:] = self._world_qpos
        d.qpos[self.ik.qadr] = q_arm
        d.qpos[self._gripper_qadr] = gripper
        mujoco.mj_forward(self.model, d)
        ignore = {self.model.body(n).id for n in ignore_bodies}
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -1e-4:
                continue
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if not (b1 in self._robot_body_ids or b2 in self._robot_body_ids) or b1 in ignore or b2 in ignore:
                continue
            out.append((self.model.body(b1).name, self.model.body(b2).name))
        return out

    def _check(self, stage, wps: list[Waypoint], ignore_bodies, gripper_override=None) -> None:
        for w in wps:
            g = w.gripper if gripper_override is None else gripper_override
            hits = self.collisions(w.q_arm, g, ignore_bodies)
            if hits:
                raise PlanningError(stage, f"collision predicted: {sorted(set(hits))}")

    def _check_carried_clearance(self, seg, held, grasp_height, radius: float = 0.03, margin: float = 0.005):
        """The carried object hangs `grasp_height` below the site. Reject the plan if along the transport
        path its bottom would come within `margin` of the top of another object (bounding-sphere top)."""
        d = self._cdata
        if self._world_qpos is not None:
            d.qpos[:] = self._world_qpos
            mujoco.mj_forward(self.model, d)
        held_ids = {self.model.body(n).id for n in held}
        tops = []
        for g in range(self.model.ngeom):
            b = int(self.model.geom_bodyid[g])
            if b in self._robot_body_ids or b in held_ids or b == 0 or self.model.geom_contype[g] == 0:
                continue
            if self.model.body_jntnum[b] == 0 and not self.model.body(b).name.startswith("obs_"):
                continue                                  # static scenery (table etc.); perceived obstacles count
            c = d.geom_xpos[g]
            tops.append((c[0], c[1], c[2] + self.model.geom_rbound[g], self.model.body(b).name))
        for w in seg:
            bottom = w.ee_target[2] - grasp_height
            for x, y, top, name in tops:
                if np.hypot(w.ee_target[0] - x, w.ee_target[1] - y) < radius + 0.02 and bottom < top + margin:
                    raise PlanningError("transport", f"carried object would hit {name} "
                                                     f"(bottom {bottom:.3f} m < top {top:.3f} m)")

    # ------------------------------------------------------------------ IK helpers
    def _ik(self, stage, pos, yaw, q_seed, profile):
        if pos[2] < WORKSPACE_Z_MIN:
            raise PlanningError(stage, f"target z={pos[2]:.3f} below workspace limit")
        res = self.ik.solve(pos, top_down_rotation(yaw), q_seed, **profile)
        if not res.success:
            raise PlanningError(stage, f"IK failed for {np.round(pos, 3).tolist()} "
                                       f"(pos err {res.pos_error*1000:.1f} mm, rot err {np.degrees(res.rot_error):.1f} deg)")
        if q_seed is not None and np.max(np.abs(res.qpos - q_seed)) > MAX_JOINT_JUMP:
            # retry from the seed only (avoid configuration flips)
            res2 = self.ik.solve(pos, top_down_rotation(yaw), q_seed, restarts=0, **profile)
            if res2.success and np.max(np.abs(res2.qpos - q_seed)) <= MAX_JOINT_JUMP:
                res = res2
            else:
                raise PlanningError(stage, "IK solution discontinuous (joint jump "
                                           f"{np.max(np.abs(res.qpos - q_seed)):.2f} rad)")
        return res.qpos

    def _travel_ik(self, stage, xy, yaw, q_seed):
        """Highest feasible travel height above a cell (near cells cannot keep the tool vertical high up)."""
        last = None
        cap = getattr(self, "_travel_z_cap", config.TRAVEL_Z_CANDIDATES[0])
        for z in [z for z in config.TRAVEL_Z_CANDIDATES if z <= cap + 1e-9]:
            try:
                return self._ik(stage, np.array([*xy, z]), yaw, q_seed, RELAXED), z
            except PlanningError as e:
                last = e
        raise last

    def cartesian_segment(self, stage, start, end, yaw_start, yaw_end, q_seed, gripper,
                          duration, profile, step=0.015) -> list[Waypoint]:
        start, end = np.asarray(start, float), np.asarray(end, float)
        n = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
        dyaw = wrap_pi(yaw_end - yaw_start)
        wps, q = [], q_seed
        for i in range(1, n + 1):
            t = i / n
            p = start + t * (end - start)
            q = self._ik(stage, p, yaw_start + t * dyaw, q, profile)
            wps.append(Waypoint(stage, q.copy(), gripper, duration / n, p))
        return wps

    def joint_segment(self, stage, q_from, q_to, gripper, duration, ignore, samples=15) -> Waypoint:
        """Joint-space move; intermediate configurations are collision-checked."""
        q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
        for t in np.linspace(0, 1, samples):
            hits = self.collisions(q_from + t * (q_to - q_from), gripper, ignore)
            if hits:
                raise PlanningError(stage, f"collision predicted on joint-space path: {sorted(set(hits))}")
        return Waypoint(stage, q_to.copy(), gripper, duration, None)

    # ------------------------------------------------------------------ pick & place
    def plan_pick_and_place(self, obj_pos, obj_yaw, place_xy, q_start=None, obj_half_height: float = 0.015,
                            object_body: str | None = None, grasp_height: float = config.GRASP_Z,
                            symmetry: str = "box") -> Plan:
        """Try the grasp / place yaws allowed by the object's symmetry (best first); return the first
        collision-free plan. Every attempt is recorded in self.last_attempts (grasp-candidate report)."""
        obj_pos = np.asarray(obj_pos, float)
        place_xy = np.asarray(place_xy, float)[:2]
        errors: list[PlanningError] = []
        self.last_attempts = []
        self._grasp_height = grasp_height
        # Week 2: if no plan exists at the normal travel height (e.g. A3 -> C3 crosses the area in
        # front of the base where the wrist cannot stay vertical high up), lower the travel ceiling.
        for z_cap in config.TRAVEL_Z_CANDIDATES:
            self._travel_z_cap = z_cap
            for gy in yaw_candidates(obj_pos[:2], obj_yaw, symmetry):
                for py in yaw_candidates(place_xy, gy, "round" if symmetry == "round" else "box"):
                    att = {"grasp_yaw_deg": round(float(np.degrees(gy)), 1),
                           "place_yaw_deg": round(float(np.degrees(py)), 1), "travel_cap_m": z_cap}
                    try:
                        plan = self._plan_once(obj_pos, gy, place_xy, py, q_start, obj_half_height, object_body)
                        self.last_attempts.append({**att, "ok": True})
                        return plan
                    except PlanningError as e:
                        errors.append(e)
                        self.last_attempts.append({**att, "ok": False, "stage": e.stage, "reason": e.reason[:160]})
        self._travel_z_cap = config.TRAVEL_Z_CANDIDATES[0]
        worst = max(errors, key=lambda e: STAGE_ORDER.index(e.stage) if e.stage in STAGE_ORDER else -1)
        # report distinct causes, collisions first (they usually explain the failure best)
        causes: dict[str, int] = {}
        for e in errors:
            key = f"[{e.stage}] {e.reason.split(' for [')[0] if 'IK failed' in e.reason else e.reason}"
            causes[key] = causes.get(key, 0) + 1
        ranked = sorted(causes.items(), key=lambda kv: ("collision" not in kv[0], -kv[1]))
        summary = " | ".join(f"{k} x{n}" for k, n in ranked[:4])
        raise PlanningError(worst.stage, f"no feasible plan over {len(errors)} grasp/place orientations; "
                                         f"causes: {summary}")

    def _plan_once(self, obj_pos, grasp_yaw, place_xy, place_yaw, q_start, obj_half_height, object_body):
        home = np.array(config.HOME_ARM_QPOS)
        q_start = home if q_start is None else np.asarray(q_start, float)
        g_open, g_closed = config.GRIPPER_OPEN, config.GRIPPER_CLOSED
        held = (object_body,) if object_body else ()

        def offset(xy, yaw):
            return xy + self.grasp_offset * np.array([np.cos(yaw), np.sin(yaw)])

        gxy = offset(obj_pos[:2], grasp_yaw)
        pxy = offset(place_xy, place_yaw)
        gh = getattr(self, "_grasp_height", config.GRASP_Z)
        grasp_z = obj_pos[2] - obj_half_height + gh            # bottom of the object + grasp height
        # the object's bottom hangs `gh` below the site while held -> release it PLACE_CLEARANCE above the table
        place_z = gh + config.PLACE_CLEARANCE

        q_pre, z_pre = self._travel_ik("pre_grasp", gxy, grasp_yaw, None)
        pre_grasp = np.array([*gxy, z_pre])
        grasp = np.array([*gxy, grasp_z])
        _, z_pp = self._travel_ik("pre_place", pxy, place_yaw, None)
        pre_place = np.array([*pxy, z_pp])
        place = np.array([*pxy, place_z])

        plan = Plan(grasp_yaw=grasp_yaw, place_yaw=place_yaw)
        W = plan.waypoints
        wp = self.joint_segment("pre_grasp", q_start, q_pre, g_open, 2.5, held)
        wp.ee_target = pre_grasp
        W.append(wp)
        seg = self.cartesian_segment("approach", pre_grasp, grasp, grasp_yaw, grasp_yaw, q_pre, g_open, 1.5, STRICT)
        self._check("approach", seg, held)
        W += seg
        q = W[-1].q_arm
        W.append(Waypoint("grasp", q.copy(), g_closed, 1.0, grasp))
        for stage, a, b, ya, yb, prof, dur, step in (
                ("lift", grasp, pre_grasp, grasp_yaw, grasp_yaw, RELAXED, 1.5, 0.015),
                ("transport", pre_grasp, pre_place, grasp_yaw, place_yaw, RELAXED, 3.0, 0.012),
                ("place", pre_place, place, place_yaw, place_yaw, STRICT, 1.5, 0.015)):
            seg = self.cartesian_segment(stage, a, b, ya, yb, q, g_closed, dur, prof, step=step)
            # the jaws stay around the held cube (~0.2 rad); the held cube itself is ignored
            self._check(stage, seg, held, gripper_override=0.2)
            if stage == "transport":
                self._check_carried_clearance(seg, held, gh)
            W += seg
            q = W[-1].q_arm
        W.append(Waypoint("release", q.copy(), g_open, 0.8, place))
        self._check("release", W[-1:], held)
        seg = self.cartesian_segment("retreat", place, pre_place, place_yaw, place_yaw, q, g_open, 1.2, RELAXED)
        self._check("retreat", seg, held)
        W += seg
        # the world snapshot still has the cube at its pick pose, so it stays ignored; the retreat
        # has already lifted the open jaws above the placed cube before this joint-space move.
        W.append(self.joint_segment("home", W[-1].q_arm, home, 0.0, 2.5, held))
        return plan
