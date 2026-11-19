"""Agent <-> Robot Controller contract (week 2; API v1.1 fixed in week 4 - see docs/controller_api.md).

TaskRequest  : what the agent asks for  (object, observed source pose, target, task type)
TaskResponse : what the controller reports - ONE schema for success and failure.

Implementations
  * MujocoTaskController : physics execution on the SO-101 MuJoCo model
  * MockController       : no physics; scripted outcomes for testing the agent flow
  * RealSO101Controller  : src/robot/real_so101.py (LeRobot SO-101 follower; dry-run by default)
The source coordinates in a request come from perception (camera image). The MuJoCo controller
plans with them; it reads the simulator only to *measure* the outcome (final pose, contacts).

Units / frames (src/robot/frames.py): positions in metres in the `robot_base` frame, angles in rad.
Week-4 additions are optional fields with defaults, so week-2 callers keep working unchanged.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from src import config
from src.robot.controller import PickPlaceController
from src.robot.gripper import FIXED_JAW_BODY, MOVING_JAW_BODY
from src.robot.motion_planner import Plan, PlanningError
from src.simulation.grid_mapping import InvalidGridCell, normalize_cell

CUBE_HALF = 0.015
TASK_TYPES = ("pick_and_place",)
API_VERSION = "1.1"
# required keys of robot_state() for every controller (extra keys allowed)
ROBOT_STATE_KEYS = ("controller", "connected", "at_home", "arm_joints_rad", "gripper_rad")
FAILURE_STAGES = ("validation", "planning", "pre_grasp", "approach", "grasp", "lift", "transport", "place",
                  "release", "retreat", "home", "verification",
                  "dry_run", "aborted", "hardware", "safety")     # week 4: real controller


@dataclass
class TaskRequest:
    task_type: str
    object_id: str                       # id assigned by perception (e.g. "blue_1")
    object_color: str
    source_xy: tuple[float, float]       # world metres, from the camera detection
    source_cell: str | None
    target_cell: str
    source_yaw: float = 0.0              # rad, from the camera detection
    expected_sim_body: str | None = None  # simulation only: body matched to the detection (for checks)
    # week 3 (all optional: None = week-2 behaviour, a 3 cm cube resting on the table)
    shape: str | None = None             # cube | sphere | cylinder | capsule | toy
    source_z: float | None = None        # object centre height (m), from the depth camera
    object_half_height: float | None = None
    grasp_height: float | None = None    # grasp point above the object's bottom (m)
    symmetry: str | None = None          # box | round | elongated -> allowed jaw directions
    # ---- week 4 (optional, backward compatible) ----
    frame: str = "robot_base"            # frame of source_xy; only robot_base is accepted
    speed_scale: float = 1.0             # 0 < s <= 1; the real controller scales its speed limit by this
    request_id: str | None = None        # caller-chosen id echoed in logs
    # perceived scene for collision checking (src/robot/scene_model.py): other detected goods and
    # support columns. Used by the real controller; the MuJoCo controller plans on the simulator state.
    obstacles: list | None = None

    def validate(self) -> None:
        if self.task_type not in TASK_TYPES:
            raise ValueError(f"unsupported task_type '{self.task_type}'")
        if self.frame != "robot_base":
            raise ValueError(f"unsupported frame '{self.frame}' (transform to robot_base first)")
        if not (isinstance(self.speed_scale, (int, float)) and 0 < float(self.speed_scale) <= 1):
            raise ValueError("speed_scale must be in (0, 1]")
        if not np.isfinite(self.source_yaw):
            raise ValueError("source_yaw must be finite")
        normalize_cell(self.target_cell)
        if not (isinstance(self.source_xy, (list, tuple)) and len(self.source_xy) == 2
                and all(np.isfinite(v) for v in self.source_xy)):
            raise ValueError("source_xy must be two finite numbers")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source_xy"] = [round(float(v), 4) for v in self.source_xy]
        d["source_yaw_deg"] = round(float(np.degrees(d.pop("source_yaw"))), 1)
        return d


@dataclass
class TaskResponse:
    success: bool
    object_id: str
    target_cell: str
    failed_stage: str | None = None
    failure_reason: str | None = None
    final_position: list[float] | None = None     # world xyz of the requested object after the task
    final_cell: str | None = None
    position_error_mm: float | None = None        # distance from target cell centre
    execution_time_s: float = 0.0
    grasped_object: str | None = None
    events: list[dict] = field(default_factory=list)
    # ---- week 4 ----
    controller: str | None = None        # "mujoco" | "mock" | "real_so101"
    dry_run: bool = False                # true: plan + safety checks only, NOTHING moved (success is False)

    def to_dict(self) -> dict:
        return asdict(self)


RESPONSE_KEYS = tuple(TaskResponse.__dataclass_fields__)


@runtime_checkable
class ControllerInterface(Protocol):
    """Contract every controller implements (details: docs/controller_api.md).

    execute(request)      Never raises for task-level problems: every outcome (validation error,
                          planning failure, grasp failure, abort, hardware fault) is a TaskResponse
                          with success=False, failed_stage in FAILURE_STAGES and a reason. After a
                          failure during motion the controller has already attempted safe_home().
                          success=True means the controller's own checks passed - the agent still
                          verifies the result independently.
    check_reachable(cell) (ok, reason) for a vertical grasp at the cell centre. Pure computation, no motion.
    safe_home()           Open the gripper, rise vertically, joint move to HOME. Idempotent. May raise
                          only if the robot cannot be moved safely (e.g. hardware not connected).
    robot_state()         dict with at least ROBOT_STATE_KEYS; joints in rad (robot convention).
    """

    def execute(self, request: TaskRequest) -> TaskResponse: ...
    def check_reachable(self, cell: str) -> tuple[bool, str]: ...
    def safe_home(self) -> None: ...
    def robot_state(self) -> dict: ...


# ============================================================================ MuJoCo
class MujocoTaskController:
    name = "mujoco"

    def __init__(self, env, robot=None, log=print):
        self.env = env
        self.pp = PickPlaceController(env, robot=robot)
        self.log = log

    def check_reachable(self, cell: str) -> tuple[bool, str]:
        return self.pp.check_reachable(cell)

    def safe_home(self) -> None:
        self.pp.safe_home()

    def robot_state(self) -> dict:
        ee, _ = self.env.ee_pose()
        return {"controller": self.name, "connected": True,
                "arm_joints_rad": [round(float(v), 3) for v in self.env.arm_qpos()],
                "gripper_rad": round(self.env.gripper_qpos(), 3),
                "end_effector_xyz_m": [round(float(v), 4) for v in ee],
                "at_home": bool(np.linalg.norm(self.env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05)}

    def _held_objects(self) -> list[str]:
        held = []
        for n in self.env.active_objects:
            b = self.env.contact_bodies(n)
            if FIXED_JAW_BODY in b and MOVING_JAW_BODY in b:
                held.append(n)
        return held

    def execute(self, req: TaskRequest) -> TaskResponse:
        t0 = time.time()
        body = req.expected_sim_body

        def resp(success, stage=None, reason=None, events=(), grasped=None):
            r = TaskResponse(success, req.object_id, req.target_cell, stage, reason,
                             execution_time_s=round(time.time() - t0, 2), grasped_object=grasped,
                             events=list(events), controller=self.name)
            if body is not None:
                o = self.env.object_state(body)
                r.final_position = [round(float(v), 4) for v in o.position]
                r.final_cell = o.grid_cell
                try:
                    r.position_error_mm = round(self.env.grid.distance_to_cell_center(
                        req.target_cell, o.position[0], o.position[1]) * 1000, 1)
                except InvalidGridCell:
                    r.position_error_mm = None          # invalid target: no error to report
            return r

        try:
            req.validate()
            target = normalize_cell(req.target_cell)
        except (ValueError, InvalidGridCell) as e:
            return resp(False, "validation", str(e))
        if body is None:
            return resp(False, "validation", "simulation needs expected_sim_body to measure the outcome")
        # plan from the PERCEIVED pose (camera), never from the simulator pose
        half = req.object_half_height if req.object_half_height is not None else CUBE_HALF
        obj_pos = np.array([req.source_xy[0], req.source_xy[1], req.source_z if req.source_z is not None else half])
        gh = req.grasp_height if req.grasp_height is not None else config.GRASP_Z
        self.pp.planner.set_world_state(self.env.data.qpos)
        grasp_pose = {"xyz": [round(float(obj_pos[0]), 4), round(float(obj_pos[1]), 4),
                              round(float(obj_pos[2] - half + gh), 4)], "approach": "top-down (-z)",
                      "symmetry": req.symmetry or "box"}
        try:
            plan = self.pp.planner.plan_pick_and_place(obj_pos, req.source_yaw,
                                                       self.env.grid.cell_center(target)[:2],
                                                       self.env.arm_qpos(), obj_half_height=half,
                                                       object_body=body, grasp_height=gh,
                                                       symmetry=req.symmetry or "box")
        except PlanningError as e:
            r = resp(False, "planning", str(e))
            r.events.append({"event": "grasp_candidates", "object_pose": {"xyz": obj_pos.round(4).tolist(),
                             "yaw_deg": round(float(np.degrees(req.source_yaw)), 1)}, "grasp_pose": grasp_pose,
                             "attempts": list(getattr(self.pp.planner, "last_attempts", []))})
            return r
        grasp_pose["closing_yaw_deg"] = round(float(np.degrees(plan.grasp_yaw)), 1)
        cand_event = {"event": "grasp_candidates", "object_pose": {"xyz": obj_pos.round(4).tolist(),
                      "yaw_deg": round(float(np.degrees(req.source_yaw)), 1)}, "grasp_pose": grasp_pose,
                      "attempts": list(getattr(self.pp.planner, "last_attempts", []))}

        # part 1: up to and including the grasp, then check WHICH object is between the jaws
        stages = plan.stages()
        cut = stages.index("lift")
        part1 = Plan([w for w in plan.waypoints if w.stage in stages[:cut]], plan.grasp_yaw, plan.place_yaw)
        part2 = Plan([w for w in plan.waypoints if w.stage in stages[cut:]], plan.grasp_yaw, plan.place_yaw)
        r1 = self.pp.execute(part1, body, log=self.log)
        events = [cand_event] + list(r1.events)
        if not r1.success:
            self.pp.safe_home()
            return resp(False, r1.stage, r1.reason, events)
        held = self._held_objects()
        grasped = held[0] if held else None
        events.append({"stage": "grasp", "event": "identity_check", "held": held, "expected": body})
        if grasped != body:
            self.pp.safe_home()
            reason = f"wrong object grasped: {grasped}" if grasped else "grasp failed: nothing held between both jaws"
            return resp(False, "grasp", reason, events, grasped)
        # part 2: lift ... home (the week-1 controller monitors lift / hold / place)
        r2 = self.pp.execute(part2, body, log=self.log)
        events += r2.events
        if not r2.success:
            self.pp.safe_home()
            return resp(False, r2.stage, r2.reason, events, grasped)
        return resp(True, None, None, events, grasped)


# ============================================================================ Mock
class MockController:
    """No physics. Keeps a dict world {object_id: [x, y, z]} and returns scripted outcomes.

    script: list of None (succeed) or (stage, reason) failures, consumed one per execute().
    """

    name = "mock"

    def __init__(self, world: dict[str, list[float]], grid, script=None, unreachable=()):
        self.world = {k: list(v) for k, v in world.items()}
        self.grid = grid
        self.script = list(script or [])
        self.unreachable = set(unreachable)
        self.calls: list[TaskRequest] = []
        self.home_calls = 0

    def check_reachable(self, cell):
        return (cell not in self.unreachable, "ok" if cell not in self.unreachable else "mock: unreachable")

    def safe_home(self):
        self.home_calls += 1

    def robot_state(self):
        return {"mock": True, "controller": self.name, "connected": True, "at_home": True,
                "arm_joints_rad": list(config.HOME_ARM_QPOS), "gripper_rad": 0.0}

    def execute(self, req: TaskRequest) -> TaskResponse:
        self.calls.append(req)
        try:
            req.validate()
        except (ValueError, InvalidGridCell) as e:
            return TaskResponse(False, req.object_id, req.target_cell, "validation", str(e), controller=self.name)
        outcome = self.script.pop(0) if self.script else None
        key = req.expected_sim_body or req.object_id
        if outcome is not None:
            stage, reason = outcome
            self.safe_home()
            p = self.world.get(key)
            return TaskResponse(False, req.object_id, req.target_cell, stage, reason,
                                final_position=p, final_cell=self.grid.world_to_cell(*p[:2]) if p else None,
                                execution_time_s=0.01, controller=self.name)
        c = self.grid.cell_center(req.target_cell)
        self.world[key] = [float(c[0]), float(c[1]), 0.015]
        return TaskResponse(True, req.object_id, req.target_cell, final_position=self.world[key],
                            final_cell=req.target_cell, position_error_mm=0.0, execution_time_s=0.01,
                            grasped_object=key, controller=self.name)
