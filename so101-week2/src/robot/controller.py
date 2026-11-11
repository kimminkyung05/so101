"""Robot controller: one high-level interface for simulation and (later) real hardware.

`RobotInterface` is the contract the agent/planner uses. `MujocoRobot` implements it on top of
MujocoEnv. `SO101HardwareRobot` is a guarded placeholder: real hardware must be enabled
explicitly after a safety check (not implemented in this phase).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from src import config
from src.robot.gripper import grasp_state
from src.robot.inverse_kinematics import SO101IK
from src.robot.motion_planner import MotionPlanner, Plan, PlanningError


class RobotInterface(ABC):
    @abstractmethod
    def arm_qpos(self) -> np.ndarray: ...

    @abstractmethod
    def gripper_qpos(self) -> float: ...

    @abstractmethod
    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def move(self, q_arm: np.ndarray, gripper: float, duration: float) -> None: ...

    @abstractmethod
    def wait(self, seconds: float) -> None: ...


class MujocoRobot(RobotInterface):
    def __init__(self, env):
        self.env = env

    def arm_qpos(self):
        return self.env.arm_qpos()

    def gripper_qpos(self):
        return self.env.gripper_qpos()

    def ee_pose(self):
        return self.env.ee_pose()

    def move(self, q_arm, gripper, duration):
        """Smooth (smoothstep) interpolation of position-actuator targets."""
        env = self.env
        dt = env.model.opt.timestep
        q0 = env.arm_ctrl()
        g0 = float(env.data.ctrl[env.gripper_act])
        q_arm = np.asarray(q_arm, float)
        steps = max(1, int(round(duration / dt)))
        for i in range(1, steps + 1):
            t = i / steps
            s = t * t * (3 - 2 * t)
            env.set_arm_ctrl(q0 + s * (q_arm - q0))
            env.set_gripper_ctrl(g0 + s * (gripper - g0))
            env.step()

    def wait(self, seconds):
        self.env.step(max(1, int(seconds / self.env.model.opt.timestep)))


class SO101HardwareRobot(RobotInterface):  # pragma: no cover - hardware phase (priority 8)
    def __init__(self, port: str, *, i_confirm_safety_check_done: bool = False):
        if not i_confirm_safety_check_done:
            raise PermissionError("Real SO-101 control requires explicit user approval and a safety check.")
        raise NotImplementedError("Hardware backend (LeRobot / Feetech bus) is not implemented yet.")

    def arm_qpos(self): ...
    def gripper_qpos(self): ...
    def ee_pose(self): ...
    def move(self, q_arm, gripper, duration): ...
    def wait(self, seconds): ...


@dataclass
class ExecutionResult:
    success: bool
    stage: str
    reason: str = ""
    events: list[dict] = field(default_factory=list)
    max_tracking_error: float = 0.0

    def to_dict(self) -> dict:
        return {"success": self.success, "stage": self.stage, "reason": self.reason,
                "events": self.events, "max_tracking_error_mm": round(self.max_tracking_error * 1000, 1)}


class PickPlaceController:
    """Plans and executes a physically simulated pick & place with runtime monitoring."""

    # contact between object and BOTH jaws is required after `grasp`; object must rise after `lift`
    MIN_LIFT = 0.02
    MAX_POSE_ERROR = 0.01     # m, at the end of approach / place

    def __init__(self, env, robot: RobotInterface | None = None, grasp_offset: float = config.GRASP_OFFSET):
        self.env = env
        self.robot = robot or MujocoRobot(env)
        self.ik = SO101IK(env.model)
        self.planner = MotionPlanner(self.ik, grasp_offset=grasp_offset)
        # optional hook: called with the motion stage name when it starts (used by the web UI)
        self.on_stage = None

    # ------------------------------------------------------------------ planning
    def plan(self, object_name: str, target_cell: str) -> Plan:
        obj = self.env.object_state(object_name)
        target = self.env.grid.cell_center(target_cell)
        self.planner.set_world_state(self.env.data.qpos)
        return self.planner.plan_pick_and_place(obj.position, obj.yaw, target[:2], self.robot.arm_qpos(),
                                                obj_half_height=self.env.object_half_height(object_name),
                                                object_body=object_name)

    def check_reachable(self, cell: str) -> tuple[bool, str]:
        """Can a vertical grasp be made at the centre of `cell` (grasp + pre-grasp height)?"""
        from src.robot.inverse_kinematics import top_down_rotation
        from src.robot.motion_planner import RELAXED, STRICT, choose_closing_yaw
        p = self.env.grid.cell_center(cell)
        yaw = choose_closing_yaw(p[:2], 0.0)
        r = self.ik.solve([p[0], p[1], config.GRASP_Z + config.PLACE_CLEARANCE], top_down_rotation(yaw), **STRICT)
        if not r.success:
            return False, f"no vertical grasp pose (pos err {r.pos_error*1000:.1f} mm)"
        for z in config.TRAVEL_Z_CANDIDATES:
            if self.ik.solve([p[0], p[1], z], top_down_rotation(yaw), **RELAXED).success:
                return True, f"ok (travel height {z:.3f} m)"
        return False, "no safe travel height above the cell"

    def safe_home(self, open_gripper: bool = True) -> None:
        """Recovery move: open, rise vertically to travel height, then joint-space move to HOME."""
        from src.robot.inverse_kinematics import top_down_rotation
        from src.robot.motion_planner import RELAXED
        if self.on_stage:
            self.on_stage("safe_home")
        g = config.GRIPPER_OPEN if open_gripper else float(self.env.data.ctrl[self.env.gripper_act])
        self.robot.move(self.robot.arm_qpos(), g, 0.5)
        ee, rot = self.robot.ee_pose()
        if ee[2] < config.TRAVEL_Z:
            yaw = float(np.arctan2(rot[1, 2], rot[0, 2]))        # current jaw-closing axis
            res = self.ik.solve([ee[0], ee[1], config.TRAVEL_Z], top_down_rotation(yaw),
                                self.robot.arm_qpos(), restarts=0, **RELAXED)
            if res.success:
                self.robot.move(res.qpos, g, 1.0)
        self.robot.move(np.array(config.HOME_ARM_QPOS), 0.0, 2.5)
        self.robot.wait(0.3)

    # ------------------------------------------------------------------ execution
    def execute(self, plan: Plan, object_name: str, log=print) -> ExecutionResult:
        env = self.env
        events: list[dict] = []
        max_err = 0.0
        start_z = env.object_state(object_name).position[2]
        prev_stage = None
        wps = plan.waypoints
        for k, wp in enumerate(wps):
            stage_end = k + 1 == len(wps) or wps[k + 1].stage != wp.stage
            if wp.stage != prev_stage:
                log(f"  -> {wp.stage}")
                if self.on_stage:
                    self.on_stage(wp.stage)
                if prev_stage is not None:
                    res = self._stage_check(prev_stage, object_name, start_z, events)
                    if res is not None:
                        return ExecutionResult(False, prev_stage, res, events, max_err)
                prev_stage = wp.stage
            self.robot.move(wp.q_arm, wp.gripper, wp.duration)
            if wp.stage in ("grasp", "release"):
                self.robot.wait(0.4)
            if wp.stage in ("approach", "place") and stage_end:
                self.robot.wait(0.3)          # settle, then require the precise pose to be reached
                err = float(np.linalg.norm(self.robot.ee_pose()[0] - wp.ee_target))
                events.append({"stage": wp.stage, "event": "pose_check", "ee_error_mm": round(err * 1000, 1)})
                if err > self.MAX_POSE_ERROR:
                    self.robot.move(self.robot.arm_qpos(), self.env.data.ctrl[self.env.gripper_act], 0.2)
                    return ExecutionResult(False, wp.stage, f"end-effector blocked: {err*1000:.0f} mm from "
                                           "target (unexpected contact?)", events, max(max_err, err))
            if wp.ee_target is not None:
                max_err = max(max_err, float(np.linalg.norm(self.robot.ee_pose()[0] - wp.ee_target)))
            hits = env.robot_contacts_with()
            if hits:
                events.append({"stage": wp.stage, "event": "robot_table_contact", "links": sorted({h[0] for h in hits})})
                if any(h[0] not in ("gripper", "moving_jaw_so101_v1") for h in hits):
                    self.safe_home()
                    return ExecutionResult(False, wp.stage, "arm link collided with the table; aborted", events, max_err)
        self.robot.wait(0.5)
        return ExecutionResult(True, "home", "", events, max_err)

    def _stage_check(self, stage, object_name, start_z, events) -> str | None:
        env = self.env
        if stage == "grasp":
            gs = grasp_state(env, object_name)
            events.append({"stage": "grasp", "event": "grasp_check", **gs.to_dict()})
            if not gs.is_grasping:
                self.robot.move(self.robot.arm_qpos(), config.GRIPPER_OPEN, 0.5)
                return "grasp failed: object not held between both jaws"
        if stage == "lift":
            z = env.object_state(object_name).position[2]
            gs = grasp_state(env, object_name)
            events.append({"stage": "lift", "event": "lift_check", "object_dz": round(float(z - start_z), 4),
                           **gs.to_dict()})
            if z - start_z < self.MIN_LIFT or not gs.is_grasping:
                return f"lift failed: object rose only {100*(z-start_z):.1f} cm"
        if stage == "transport":
            gs = grasp_state(env, object_name)
            events.append({"stage": "transport", "event": "hold_check", **gs.to_dict()})
            if not gs.is_grasping:
                return "object dropped during transport"
        return None


__all__ = ["RobotInterface", "MujocoRobot", "SO101HardwareRobot", "PickPlaceController",
           "ExecutionResult", "PlanningError"]
