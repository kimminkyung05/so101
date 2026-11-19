"""Real SO-101 follower controller (week 4) - same TaskRequest / TaskResponse API as MuJoCo.

Layers (each one replaceable; everything above the bus is tested without hardware):

  RealSO101Controller   ControllerInterface: plan (same IK/planner as MuJoCo) -> safety-check the whole
                        trajectory -> dry-run (default) or execute with runtime checks.
  SO101HardwareRobot    RobotInterface (arm_qpos / gripper_qpos / ee_pose / move / wait) in robot units
                        (rad). Rate- and step-limited interpolation, limit checks, stop flag, tracking check.
  JointMap              robot units (rad, MuJoCo joint convention) <-> LeRobot units (deg / 0..100).
  SO101Bus              minimal bus protocol: LeRobotSO101Bus (real, lerobot>=0.7 `SO101Follower`)
                        or FakeSO101Bus (ideal servos + fault injection, for tests and dry runs).

Safety rules (docs/hardware_integration.md):
  * Nothing is ever sent to the bus in mode="dry_run" (the default).
  * mode="hardware" needs hardware_enabled=True (CLI: --execute-hardware --confirm-workspace-clear)
    AND a passing preflight: connected, calibrated, joint map verified, joints inside limits,
    home path collision-free, stop flag clear.
  * Every commanded configuration is checked against joint limits (shrunk by a margin) and a
    minimum tool height before it is sent; each command step is bounded (max_step_rad) and speed
    is limited (max_joint_speed * speed_scale). LeRobot's max_relative_target clips again on the bus.
  * request_stop() (thread-safe) halts at the next control tick and HOLDS the current position
    (torque stays on: a limp arm would fall). execute() refuses until clear_stop().
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

from src import config
from src.robot.controller import RobotInterface, cell_reachability
from src.robot.inverse_kinematics import SO101IK, top_down_rotation
from src.robot.motion_planner import RELAXED, WORKSPACE_Z_MIN, MotionPlanner, Plan, PlanningError
from src.robot.task_interface import CUBE_HALF, TaskRequest, TaskResponse
from src.simulation.grid_mapping import DEFAULT_GRID, InvalidGridCell, normalize_cell

ARM_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
MOTORS = ARM_MOTORS + ("gripper",)
MOTOR_IDS = {m: i + 1 for i, m in enumerate(MOTORS)}       # LeRobot so_follower: shoulder_pan=1 ... gripper=6
DEFAULT_JOINT_MAP = config.PROJECT_ROOT / "config" / "so101_joint_map.json"

# gripper reading (rad) below this after closing = the jaws closed on nothing. Sim: empty ~ -0.1 rad,
# holding a 3 cm cube ~ 0.2 rad. MUST be re-measured on the real gripper (docs/hardware_integration.md).
EMPTY_GRIPPER_RAD = 0.05


class HardwareFault(RuntimeError):
    """Bus / servo problem (disconnect, read error, tracking error, stall)."""


class SafetyViolation(RuntimeError):
    """A command would leave the allowed envelope; it was NOT sent."""


class MotionAborted(RuntimeError):
    """request_stop() was called; the arm is holding position."""


# ============================================================================ bus
class SO101Bus(Protocol):
    """Subset of lerobot's Robot API we depend on. Units: '<motor>.pos' deg (arm), 0..100 (gripper)."""
    @property
    def is_connected(self) -> bool: ...
    @property
    def is_calibrated(self) -> bool: ...
    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def get_observation(self) -> dict[str, float]: ...
    def send_action(self, action: dict[str, float]) -> dict[str, float]: ...


class LeRobotSO101Bus:  # pragma: no cover - needs the physical arm
    """lerobot >= 0.7 (`pip install "lerobot[feetech]"`): SO101Follower / SO101FollowerConfig.

    connect(calibrate=False): never starts the interactive calibration; an uncalibrated arm is
    rejected (run `lerobot-calibrate --robot.type=so101_follower --robot.port=<PORT> --robot.id=<ID>`).
    """

    def __init__(self, port: str, robot_id: str, *, calibration_dir: str | None = None,
                 max_relative_target_deg: float = 5.0):
        self.port, self.robot_id = port, robot_id
        self.calibration_dir = calibration_dir
        self.max_relative_target = float(max_relative_target_deg)   # must be float (lerobot isinstance check)
        self.robot = None

    @property
    def is_connected(self) -> bool:
        return bool(self.robot is not None and self.robot.is_connected)

    @property
    def is_calibrated(self) -> bool:
        return bool(self.robot is not None and self.robot.is_calibrated)

    def connect(self) -> None:
        try:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        except ImportError as e:
            raise HardwareFault('lerobot is not installed: pip install "lerobot[feetech]" (Python >= 3.12)') from e
        kw = dict(port=self.port, id=self.robot_id, use_degrees=True, max_relative_target=self.max_relative_target,
                  disable_torque_on_disconnect=True, cameras={})
        if self.calibration_dir:
            kw["calibration_dir"] = Path(self.calibration_dir)
        self.robot = SO101Follower(SO101FollowerConfig(**kw))
        try:
            self.robot.connect(calibrate=False)
        except Exception as e:  # noqa: BLE001
            self.robot = None
            raise HardwareFault(f"cannot connect to SO-101 on {self.port}: {type(e).__name__}: {e}") from e
        if not self.robot.is_calibrated:
            self.disconnect()
            raise HardwareFault(f"SO-101 '{self.robot_id}' is not calibrated: run lerobot-calibrate first")

    def disconnect(self) -> None:
        if self.robot is not None and self.robot.is_connected:
            self.robot.disconnect()

    def get_observation(self) -> dict[str, float]:
        obs = self.robot.get_observation()
        return {k: float(v) for k, v in obs.items() if k.endswith(".pos")}

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        return {k: float(v) for k, v in self.robot.send_action(dict(action)).items()}


class FakeSO101Bus:
    """Ideal servos in LeRobot units, with fault injection. Used by tests and offline dry runs.

    grip_stop       : gripper value (0..100) where the jaws stall on a held object; None = empty gripper
    stuck           : motors that ignore commands (servo fault -> tracking error)
    fail_after      : raise IOError on the n-th send_action (cable pulled)
    on_send         : callback(action) after every command (tests use it to call request_stop)
    """

    def __init__(self, start: dict[str, float] | None = None, *, connected: bool = True, calibrated: bool = True,
                 grip_stop: float | None = None, stuck=(), fail_after: int | None = None,
                 max_relative_target: float | None = 5.0, on_send=None):
        self._connected, self._calibrated = connected, calibrated
        self.pos = dict(start or {m: 0.0 for m in MOTORS})
        self.grip_stop, self.stuck, self.fail_after = grip_stop, set(stuck), fail_after
        self.max_relative_target = max_relative_target
        self.sent: list[dict[str, float]] = []
        self.on_send = on_send
        self.connect_calls = 0

    @property
    def is_connected(self):
        return self._connected

    @property
    def is_calibrated(self):
        return self._calibrated

    def connect(self):
        self.connect_calls += 1
        self._connected = True

    def disconnect(self):
        self._connected = False

    def get_observation(self):
        if not self._connected:
            raise ConnectionError("bus not connected")
        return {f"{m}.pos": float(v) for m, v in self.pos.items()}

    def send_action(self, action):
        if not self._connected:
            raise ConnectionError("bus not connected")
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            self._connected = False
            raise IOError("serial port closed (injected)")
        out = {}
        for k, v in action.items():
            m = k.removesuffix(".pos")
            v = float(v)
            if self.max_relative_target is not None:         # same rule as lerobot ensure_safe_goal_position
                d = float(np.clip(v - self.pos[m], -self.max_relative_target, self.max_relative_target))
                v = self.pos[m] + d
            out[k] = v
            if m in self.stuck:
                continue
            if m == "gripper" and self.grip_stop is not None and v < self.grip_stop:
                v = self.grip_stop                              # jaws stall on the object
            self.pos[m] = v
        self.sent.append(out)
        if self.on_send:
            self.on_send(out)
        return out


# ============================================================================ units
@dataclass
class JointMap:
    """robot units (rad, MuJoCo joint convention)  <->  LeRobot units.

    arm:     deg_real = sign * degrees(q_sim) + offset_deg        (LeRobot use_degrees=True)
    gripper: pct_real = (g_sim - g_lo) / (g_hi - g_lo) * 100       (LeRobot RANGE_0_100)
    `verified` must be set to true only after the procedure in docs/hardware_integration.md
    (compare poses on the real arm); hardware execution is refused while it is false.
    """
    sign: dict[str, float] = field(default_factory=lambda: {m: 1.0 for m in ARM_MOTORS})
    offset_deg: dict[str, float] = field(default_factory=lambda: {m: 0.0 for m in ARM_MOTORS})
    gripper_sim_range: tuple[float, float] = (-0.17453, 1.74533)     # rad, = MJCF gripper range
    verified: bool = False
    notes: str = "default (identity) map - NOT measured on the real arm"

    def sim_to_real(self, q_arm, gripper: float) -> dict[str, float]:
        q_arm = np.asarray(q_arm, float)
        out = {f"{m}.pos": float(self.sign[m] * np.degrees(q_arm[i]) + self.offset_deg[m])
               for i, m in enumerate(ARM_MOTORS)}
        lo, hi = self.gripper_sim_range
        out["gripper.pos"] = float(np.clip((gripper - lo) / (hi - lo) * 100.0, 0.0, 100.0))
        return out

    def real_to_sim(self, obs: dict[str, float]) -> tuple[np.ndarray, float]:
        missing = [m for m in MOTORS if f"{m}.pos" not in obs]
        if missing:
            raise HardwareFault(f"observation missing motors: {missing}")
        q = np.array([np.radians((obs[f"{m}.pos"] - self.offset_deg[m]) / self.sign[m]) for m in ARM_MOTORS])
        lo, hi = self.gripper_sim_range
        return q, float(lo + obs["gripper.pos"] / 100.0 * (hi - lo))

    def validate(self) -> None:
        for m in ARM_MOTORS:
            if self.sign.get(m) not in (1.0, -1.0, 1, -1):
                raise ValueError(f"sign[{m}] must be +1 or -1")
            if not np.isfinite(self.offset_deg.get(m, np.nan)):
                raise ValueError(f"offset_deg[{m}] missing")
        if not self.gripper_sim_range[0] < self.gripper_sim_range[1]:
            raise ValueError("gripper_sim_range must be increasing")

    def to_dict(self) -> dict:
        return {"sign": self.sign, "offset_deg": self.offset_deg, "gripper_sim_range": list(self.gripper_sim_range),
                "verified": self.verified, "notes": self.notes,
                "units": {"real_arm": "deg (lerobot use_degrees=True)", "real_gripper": "0..100",
                          "sim": "rad (MuJoCo joint)"}}

    @staticmethod
    def from_dict(d: dict) -> "JointMap":
        jm = JointMap({k: float(v) for k, v in d["sign"].items()}, {k: float(v) for k, v in d["offset_deg"].items()},
                      tuple(d.get("gripper_sim_range", (-0.17453, 1.74533))), bool(d.get("verified", False)),
                      d.get("notes", ""))
        jm.validate()
        return jm

    @staticmethod
    def load(path: Path | str = DEFAULT_JOINT_MAP) -> "JointMap":
        return JointMap.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================================ limits / kinematics
@dataclass
class SafetyLimits:
    joint_lower: np.ndarray
    joint_upper: np.ndarray
    gripper_range: tuple[float, float] = (-0.17, 1.0)    # rad; never open wider than needed
    max_joint_speed: float = 0.5        # rad/s at speed_scale = 1 (sim plans use up to ~1.5 rad/s)
    max_gripper_speed: float = 1.5      # rad/s
    max_step_rad: float = 0.05          # largest change of any joint in one command
    # 100 Hz, not 30: with stiff position servos a 30 Hz staircase of goals jolts the arm 30x/s and a held
    # ball works its way out of the jaws (week-3 crowded5: dropped in transport at 30 Hz, carried at 100 Hz).
    # Smaller steps per command - speed / step limits are unchanged. Re-measure the loop rate on hardware.
    control_hz: float = 100.0
    max_tracking_error: float = 0.12    # rad, measured vs commanded after a move (stall / collision)
    min_tool_z: float = WORKSPACE_Z_MIN  # m, gripperframe site above the table
    jog_max_rad: float = 0.10           # largest single-joint jog in the first-motion test
    # end-of-approach / place tool position check. Gravity sag alone gives ~10-11 mm at B2 in MuJoCo
    # (shoulder_lift -0.054 rad, no contact), so 10 mm (week-2 sim value) is marginal; re-measure on hardware.
    pose_tolerance: float = 0.015       # m
    margin: float = 0.03                # already subtracted from joint_lower / joint_upper

    @staticmethod
    def from_model(kin: "KinematicModel", margin: float = 0.03, **kw) -> "SafetyLimits":
        return SafetyLimits(kin.raw_lower + margin, kin.raw_upper - margin, margin=margin, **kw)

    def violations(self, q_arm, gripper: float | None = None) -> list[str]:
        q = np.asarray(q_arm, float)
        out = []
        if q.shape != (5,) or not np.all(np.isfinite(q)):
            return ["arm command must be 5 finite joint values"]
        for i, m in enumerate(ARM_MOTORS):
            if not self.joint_lower[i] <= q[i] <= self.joint_upper[i]:
                out.append(f"{m}={q[i]:.3f} rad outside [{self.joint_lower[i]:.3f}, {self.joint_upper[i]:.3f}]")
        if gripper is not None and not self.gripper_range[0] <= gripper <= self.gripper_range[1]:
            out.append(f"gripper={gripper:.3f} rad outside {self.gripper_range}")
        return out


class KinematicModel:
    """MuJoCo model used ONLY for kinematics / collision prediction of the real arm (no physics).
    Free objects of the simulation scene are parked far away (the simulator state is never used).
    What the planner knows about the scene comes from PERCEPTION: `set_obstacles()` adds the detected
    objects as static collision shapes (see src/robot/scene_model.py). Without obstacles only table +
    self collisions are predicted (the week-4 behaviour before the scene model)."""

    def __init__(self, scene_path=config.SCENE_XML, grasp_offset: float = config.GRASP_OFFSET,
                 planning_margin: float = 0.035):
        self.scene_path, self.grasp_offset, self.planning_margin = scene_path, grasp_offset, planning_margin
        self.obstacles: list[dict] = []
        self._obstacle_key = "[]"
        self._build(mujoco.MjModel.from_xml_path(str(scene_path)))

    def set_obstacles(self, obstacles: list[dict] | None) -> None:
        """Rebuild the collision model with these perceived obstacles (no-op if unchanged)."""
        obstacles = list(obstacles or [])
        key = json.dumps(obstacles, sort_keys=True)
        if key == self._obstacle_key:
            return
        if obstacles:
            from src.robot.scene_model import add_obstacles_to_spec
            spec = mujoco.MjSpec.from_file(str(self.scene_path))
            add_obstacles_to_spec(spec, obstacles)
            model = spec.compile()
        else:
            model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self._build(model)
        self.obstacles, self._obstacle_key = obstacles, key

    def _build(self, model) -> None:
        grasp_offset, planning_margin = self.grasp_offset, self.planning_margin
        self.model = model
        self.ik = SO101IK(self.model)
        # hardware limits = model limits; the planner stays `planning_margin` inside them so that every
        # planned waypoint also passes SafetyLimits (model limits - 0.03 rad). The MuJoCo planner plans
        # up to the hard limit (e.g. wrist_flex 1.658 rad on B1 -> C3), which the real arm must not do.
        self.raw_lower, self.raw_upper = self.ik.lower.copy(), self.ik.upper.copy()
        self.ik.lower = self.raw_lower + planning_margin
        self.ik.upper = self.raw_upper - planning_margin
        self.planner = MotionPlanner(self.ik, grasp_offset=grasp_offset)
        qpos = self.model.qpos0.copy()
        k = 0
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                a = self.model.jnt_qposadr[j]
                qpos[a:a + 3] = [-2.0 - k, 2.0, -1.0]
                qpos[a + 3:a + 7] = [1, 0, 0, 0]
                k += 1
        self.world_qpos = qpos
        self.planner.set_world_state(qpos)

    def tool_pose(self, q_arm) -> tuple[np.ndarray, np.ndarray]:
        return self.ik.forward(np.asarray(q_arm, float))

    def collisions(self, q_arm, gripper) -> list:
        self.planner.set_world_state(self.world_qpos)
        return self.planner.collisions(q_arm, gripper)


# ============================================================================ robot
class SO101HardwareRobot(RobotInterface):
    """RobotInterface for the real arm. All public values in robot units (rad)."""

    def __init__(self, bus: SO101Bus, joint_map: JointMap, limits: SafetyLimits, kin: KinematicModel, *,
                 stop_event: threading.Event | None = None, sleep=time.sleep, log=print):
        self.bus, self.jm, self.limits, self.kin = bus, joint_map, limits, kin
        self.stop_event = stop_event or threading.Event()
        self.sleep, self.log = sleep, log
        self.speed_scale = 1.0
        self.commands_sent = 0
        self.max_step_sent = 0.0
        self.max_tracking_error = 0.0
        self._last_cmd: tuple[np.ndarray, float] | None = None

    # ---------------------------------------------------------------- feedback
    def _read(self) -> tuple[np.ndarray, float]:
        if not self.bus.is_connected:
            raise HardwareFault("SO-101 bus is not connected")
        try:
            return self.jm.real_to_sim(self.bus.get_observation())
        except HardwareFault:
            raise
        except Exception as e:  # noqa: BLE001
            raise HardwareFault(f"read failed: {type(e).__name__}: {e}") from e

    def arm_qpos(self) -> np.ndarray:
        return self._read()[0]

    def gripper_qpos(self) -> float:
        return self._read()[1]

    def ee_pose(self):
        return self.kin.tool_pose(self.arm_qpos())

    # ---------------------------------------------------------------- commands
    def _send(self, q: np.ndarray, g: float) -> None:
        try:
            self.bus.send_action(self.jm.sim_to_real(q, g))
        except Exception as e:  # noqa: BLE001
            raise HardwareFault(f"write failed: {type(e).__name__}: {e}") from e
        if self._last_cmd is not None:
            self.max_step_sent = max(self.max_step_sent, float(np.max(np.abs(q - self._last_cmd[0]))))
        self._last_cmd = (q.copy(), g)
        self.commands_sent += 1

    def check_target(self, q_arm, gripper) -> None:
        bad = self.limits.violations(q_arm, gripper)
        if bad:
            raise SafetyViolation("; ".join(bad))
        z = float(self.kin.tool_pose(q_arm)[0][2])
        if z < self.limits.min_tool_z:
            raise SafetyViolation(f"tool would be {z*1000:.1f} mm above the table (< {self.limits.min_tool_z*1000:.0f} mm)")

    def hold(self) -> None:
        """Command the measured position (stops any residual motion, torque stays on)."""
        self._last_cmd = None
        try:
            q, g = self._read()
            self.bus.send_action(self.jm.sim_to_real(q, g))
        except Exception as e:  # noqa: BLE001
            self.log(f"[HW] hold failed: {e}")

    def move(self, q_arm, gripper, duration) -> None:
        if self.stop_event.is_set():
            raise MotionAborted("stop requested")
        q1 = np.asarray(q_arm, float)
        g1 = float(gripper)
        self.check_target(q1, g1)
        q0, g0 = self._read()
        if self._last_cmd is not None and np.max(np.abs(q0 - self._last_cmd[0])) < self.limits.max_tracking_error:
            q0, g0 = self._last_cmd[0].copy(), self._last_cmd[1]   # continue from the last command (servo lag)
        lim, s = self.limits, self.speed_scale
        dq, dg = float(np.max(np.abs(q1 - q0))), abs(g1 - g0)
        # smoothstep peak velocity = 1.5 x average -> size the duration by the PEAK speed
        t = max(float(duration), 1.5 * dq / (lim.max_joint_speed * s), 1.5 * dg / lim.max_gripper_speed)
        n = max(1, int(np.ceil(t * lim.control_hz)), int(np.ceil(max(dq, dg) / lim.max_step_rad)))
        for i in range(1, n + 1):
            if self.stop_event.is_set():
                self.hold()
                raise MotionAborted(f"stop requested ({i - 1}/{n} steps done)")
            a = i / n
            sm = a * a * (3 - 2 * a)
            q = q0 + sm * (q1 - q0)
            g = g0 + sm * (g1 - g0)
            self.check_target(q, g)
            self._send(q, g)
            self.sleep(t / n)
        self._settle_and_check(q1)

    def _settle_and_check(self, q_cmd: np.ndarray) -> None:
        self.sleep(0.1)
        q, _ = self._read()
        err = float(np.max(np.abs(q - q_cmd)))
        self.max_tracking_error = max(self.max_tracking_error, err)
        if err > self.limits.max_tracking_error:
            self.hold()
            joint = ARM_MOTORS[int(np.argmax(np.abs(q - q_cmd)))]
            raise HardwareFault(f"tracking error {np.degrees(err):.1f} deg on {joint} (stall / collision?)")

    def wait(self, seconds) -> None:
        end = float(seconds)
        while end > 1e-6:
            if self.stop_event.is_set():
                self.hold()
                raise MotionAborted("stop requested")
            dt = min(0.05, end)
            self.sleep(dt)
            end -= dt


# ============================================================================ controller
class RealSO101Controller:
    """ControllerInterface for the real SO-101. mode: "dry_run" (default, never moves) | "hardware"."""
    name = "real_so101"

    def __init__(self, robot: SO101HardwareRobot | None, kin: KinematicModel | None = None, grid=DEFAULT_GRID, *,
                 mode: str = "dry_run", hardware_enabled: bool = False, log=print):
        if mode not in ("dry_run", "hardware"):
            raise ValueError("mode must be 'dry_run' or 'hardware'")
        if mode == "hardware" and not hardware_enabled:
            raise PermissionError("hardware mode needs hardware_enabled=True "
                                  "(CLI: --execute-hardware --confirm-workspace-clear)")
        if mode == "hardware" and robot is None:
            raise ValueError("hardware mode needs a robot")
        self.robot, self.grid, self.mode, self.log = robot, grid, mode, log
        self.kin = kin or (robot.kin if robot is not None else KinematicModel())
        self.limits = robot.limits if robot is not None else SafetyLimits.from_model(self.kin)
        self.stop_event = robot.stop_event if robot is not None else threading.Event()
        self.on_stage = None
        self.last_plan_summary: dict | None = None

    # ---------------------------------------------------------------- stop
    def request_stop(self) -> None:
        """Thread-safe. Motion halts at the next control tick and holds position."""
        self.stop_event.set()
        self.log("[HW] STOP requested")

    def clear_stop(self) -> None:
        self.stop_event.clear()

    # ---------------------------------------------------------------- state / preflight
    def _connected(self) -> bool:
        return bool(self.robot is not None and self.robot.bus.is_connected)

    def robot_state(self) -> dict:
        st = {"controller": self.name, "mode": self.mode, "connected": self._connected(),
              "calibrated": bool(self.robot is not None and self.robot.bus.is_calibrated),
              "joint_map_verified": bool(self.robot is not None and self.robot.jm.verified),
              "stop_requested": self.stop_event.is_set(), "at_home": None, "arm_joints_rad": None,
              "gripper_rad": None, "end_effector_xyz_m": None}
        if st["connected"]:
            try:
                q, g = self.robot._read()
                st["arm_joints_rad"] = [round(float(v), 3) for v in q]
                st["gripper_rad"] = round(g, 3)
                st["end_effector_xyz_m"] = [round(float(v), 4) for v in self.kin.tool_pose(q)[0]]
                st["at_home"] = bool(np.linalg.norm(q - np.array(config.HOME_ARM_QPOS)) < 0.05)
            except HardwareFault as e:
                st["error"] = str(e)
        elif self.mode == "dry_run":
            st["at_home"] = True          # nothing can be moved; treat the (virtual) arm as parked
        return st

    def preflight(self) -> dict:
        """Read-only checks that must all pass before any motion command."""
        checks, problems = {}, []

        def chk(key, ok, why):
            checks[key] = bool(ok)
            if not ok:
                problems.append(why)

        r = self.robot
        chk("robot_configured", r is not None, "no robot/bus configured")
        connected = self._connected()
        chk("connected", connected, "SO-101 bus not connected (check USB port / power)")
        chk("calibrated", connected and r.bus.is_calibrated, "arm not calibrated (lerobot-calibrate)")
        chk("joint_map_verified", r is not None and r.jm.verified,
            "joint map sim<->real not verified (docs/hardware_integration.md §4)")
        chk("stop_clear", not self.stop_event.is_set(), "stop flag is set (call clear_stop after inspection)")
        q = None
        if connected:
            try:
                q, g = r._read()
                bad = self.limits.violations(q)
                chk("joints_within_limits", not bad, "current pose outside limits: " + "; ".join(bad))
                chk("gripper_reading_valid", -0.3 < g < 1.9, f"gripper reading {g:.2f} rad implausible")
            except HardwareFault as e:
                chk("feedback_readable", False, str(e))
        else:
            checks["joints_within_limits"] = False
        home_ok, why = self.home_path_check(q)
        chk("home_path_feasible", home_ok, why)
        return {"ok": not problems, "checks": checks, "problems": problems, "mode": self.mode}

    def home_path_check(self, q_now=None) -> tuple[bool, str]:
        """Is the safe-home motion (rise, then joint move to HOME) free of predicted collisions?"""
        home = np.array(config.HOME_ARM_QPOS)
        if self.limits.violations(home):
            return False, "HOME pose itself violates limits"
        if q_now is None:
            return True, "home pose valid (current pose unknown)"
        q_rise = self._rise_target(q_now)
        for a, b in ((q_now, q_rise), (q_rise, home)):
            for t in np.linspace(0, 1, 15):
                q = a + t * (b - a)
                if self.kin.collisions(q, config.GRIPPER_OPEN):
                    return False, f"collision predicted on the way home at t={t:.2f}"
        return True, "ok"

    def _rise_target(self, q_now) -> np.ndarray:
        ee, rot = self.kin.tool_pose(q_now)
        if ee[2] >= config.TRAVEL_Z:
            return np.asarray(q_now, float)
        yaw = float(np.arctan2(rot[1, 2], rot[0, 2]))
        res = self.kin.ik.solve([ee[0], ee[1], config.TRAVEL_Z], top_down_rotation(yaw), np.asarray(q_now, float),
                                restarts=0, **RELAXED)
        return res.qpos if res.success else np.asarray(q_now, float)

    # ---------------------------------------------------------------- API
    def check_reachable(self, cell: str) -> tuple[bool, str]:
        return cell_reachability(self.kin.ik, self.grid, cell)

    def safe_home(self) -> None:
        if self.mode == "dry_run":
            self.log("[HW] dry-run: safe_home not sent")
            return
        if self.on_stage:
            self.on_stage("safe_home")
        r = self.robot
        q_now, _ = r._read()
        ok, why = self.home_path_check(q_now)
        if not ok:
            r.hold()
            raise SafetyViolation(f"safe_home refused: {why} - move the arm manually")
        r.move(q_now, config.GRIPPER_OPEN, 0.5)
        r.move(self._rise_target(q_now), config.GRIPPER_OPEN, 1.0)
        r.move(np.array(config.HOME_ARM_QPOS), 0.0, 2.5)
        r.wait(0.3)

    def validate_plan(self, plan: Plan) -> list[str]:
        """Static safety check of every waypoint + interpolated joint path, before anything moves."""
        problems = []
        prev = None
        for k, wp in enumerate(plan.waypoints):
            bad = self.limits.violations(wp.q_arm, wp.gripper)
            if bad:
                problems.append(f"waypoint {k} ({wp.stage}): {'; '.join(bad)}")
            z = float(self.kin.tool_pose(wp.q_arm)[0][2])
            if z < self.limits.min_tool_z:
                problems.append(f"waypoint {k} ({wp.stage}): tool z {z*1000:.1f} mm below limit")
            if prev is not None:
                for t in np.linspace(0, 1, 6)[1:-1]:
                    q = prev + t * (wp.q_arm - prev)
                    if float(self.kin.tool_pose(q)[0][2]) < self.limits.min_tool_z:
                        problems.append(f"segment to waypoint {k} ({wp.stage}) dips below the table limit")
                        break
            prev = wp.q_arm
        return problems

    def execute(self, req: TaskRequest) -> TaskResponse:
        t0 = time.time()
        events: list[dict] = []

        def resp(success, stage=None, reason=None, grasped=None, dry=False):
            return TaskResponse(success, req.object_id, req.target_cell, stage, reason,
                                execution_time_s=round(time.time() - t0, 2), grasped_object=grasped,
                                events=list(events), controller=self.name, dry_run=dry)

        try:
            req.validate()
            target = normalize_cell(req.target_cell)
        except (ValueError, InvalidGridCell) as e:
            return resp(False, "validation", str(e))
        if self.stop_event.is_set():
            return resp(False, "aborted", "stop flag is set; call clear_stop() after inspecting the robot")
        if self.mode == "hardware":
            pf = self.preflight()
            events.append({"stage": "preflight", **pf})
            if not pf["ok"]:
                return resp(False, "hardware", "preflight failed: " + "; ".join(pf["problems"]))
        q_start = self.robot.arm_qpos() if self._connected() else np.array(config.HOME_ARM_QPOS)
        # week-3 object geometry (all optional; None = 3 cm cube on the table), same rule as MuJoCo
        half = req.object_half_height if req.object_half_height is not None else CUBE_HALF
        obj = np.array([req.source_xy[0], req.source_xy[1], req.source_z if req.source_z is not None else half])
        gh = req.grasp_height if req.grasp_height is not None else config.GRASP_Z
        try:
            # perceived scene (other detected goods + support columns) -> collision shapes for planning
            self.kin.set_obstacles(req.obstacles)
            if req.obstacles:
                events.append({"stage": "planning", "event": "scene_model",
                               "obstacles": [o["name"] for o in req.obstacles]})
            self.kin.planner.set_world_state(self.kin.world_qpos)
            plan = self.kin.planner.plan_pick_and_place(obj, req.source_yaw, self.grid.cell_center(target)[:2],
                                                        q_start, obj_half_height=half, grasp_height=gh,
                                                        symmetry=req.symmetry or "box")
        except PlanningError as e:
            r = resp(False, "planning", str(e))
            r.events.append({"event": "grasp_candidates",
                             "attempts": list(getattr(self.kin.planner, "last_attempts", []))})
            return r
        problems = self.validate_plan(plan)
        speed = self.limits.max_joint_speed * float(req.speed_scale)
        est = sum(max(w.duration, 0.0) for w in plan.waypoints)
        summary = {"waypoints": len(plan.waypoints), "stages": plan.stages(),
                   "grasp_yaw_deg": round(float(np.degrees(plan.grasp_yaw)), 1),
                   "place_yaw_deg": round(float(np.degrees(plan.place_yaw)), 1),
                   "nominal_duration_s": round(est, 1), "speed_limit_rad_s": round(speed, 3),
                   "safety_problems": problems}
        self.last_plan_summary = summary
        events.append({"stage": "planning", "event": "plan_validated", **summary})
        if problems:
            return resp(False, "safety", "; ".join(problems[:3]))
        if self.mode == "dry_run":
            return resp(False, "dry_run", f"dry-run: plan with {len(plan.waypoints)} waypoints passed all "
                                          "safety checks; NO motion was sent", dry=True)
        return self._run_plan(plan, req, resp, events)

    def _run_plan(self, plan: Plan, req, resp, events):
        r = self.robot
        r.speed_scale = float(req.speed_scale)
        r.max_tracking_error = 0.0
        events.append({"stage": "pre_grasp", "event": "motion_started"})   # the agent counts "executed" from here
        wps, prev = plan.waypoints, None
        grasped = None
        try:
            for k, wp in enumerate(wps):
                if wp.stage != prev:
                    self.log(f"  -> {wp.stage}")
                    if self.on_stage:
                        self.on_stage(wp.stage)
                    if prev is not None:
                        why = self._stage_check(prev, events)
                        if why:
                            self._recover()
                            return resp(False, prev, why, grasped)
                        if prev == "grasp":
                            grasped = req.object_id
                    prev = wp.stage
                r.move(wp.q_arm, wp.gripper, wp.duration)
                if wp.stage in ("grasp", "release"):
                    r.wait(0.4)
                stage_end = k + 1 == len(wps) or wps[k + 1].stage != wp.stage
                if wp.stage in ("approach", "place") and stage_end and wp.ee_target is not None:
                    r.wait(0.3)                     # settle first (same as the MuJoCo controller)
                    err = float(np.linalg.norm(r.ee_pose()[0] - wp.ee_target))
                    events.append({"stage": wp.stage, "event": "pose_check", "ee_error_mm": round(err * 1000, 1)})
                    if err > self.limits.pose_tolerance:
                        self._recover()
                        return resp(False, wp.stage, f"end-effector {err*1000:.0f} mm from target (blocked?)", grasped)
        except MotionAborted as e:
            events.append({"stage": prev, "event": "aborted", "detail": str(e)})
            return resp(False, "aborted", f"stopped by operator during {prev}; arm holding position", grasped)
        except SafetyViolation as e:
            r.hold()
            events.append({"stage": prev, "event": "safety_violation", "detail": str(e)})
            return resp(False, "safety", f"{prev}: {e}", grasped)
        except HardwareFault as e:
            r.hold()
            events.append({"stage": prev, "event": "hardware_fault", "detail": str(e)})
            return resp(False, "hardware", f"{prev}: {e}", grasped)
        events.append({"stage": "home", "event": "done", "commands_sent": r.commands_sent,
                       "max_step_rad": round(r.max_step_sent, 4),
                       "max_tracking_error_deg": round(float(np.degrees(r.max_tracking_error)), 2)})
        return resp(True, None, None, grasped)

    def _stage_check(self, stage, events) -> str | None:
        """Real-arm equivalents of the simulation checks, from servo feedback only."""
        if stage not in ("grasp", "lift", "transport"):
            return None
        g = self.robot.gripper_qpos()
        events.append({"stage": stage, "event": "gripper_check", "gripper_rad": round(g, 3),
                       "empty_threshold_rad": EMPTY_GRIPPER_RAD})
        if g < EMPTY_GRIPPER_RAD:
            return {"grasp": "grasp failed: gripper closed to {g:.2f} rad (nothing held)",
                    "lift": "lift failed: object slipped (gripper {g:.2f} rad)",
                    "transport": "object dropped during transport (gripper {g:.2f} rad)"}[stage].format(g=g)
        return None

    def _recover(self) -> None:
        try:
            self.safe_home()
        except (SafetyViolation, HardwareFault, MotionAborted) as e:
            self.log(f"[HW] recovery failed: {e}")
