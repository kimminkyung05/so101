"""Wiring for the PickAgent: simulation, mock and (week 4) real SO-101 controllers.

Controller selection (same agent, same TaskRequest):
  mujoco        MujocoTaskController (week 2 physics controller)
  real-sim      RealSO101Controller in hardware mode over SimSO101Bus -> the real-arm stack drives MuJoCo
  real-dry-run  RealSO101Controller in dry-run mode: plan + safety checks only, nothing moves
  (hardware)    build_real_agent(...) with a LeRobotSO101Bus - see real_main.py
"""
from __future__ import annotations

import time

import numpy as np

from src.agent.pick_agent import PickAgent
from src.robot.faults import make_robot
from src.robot.task_interface import MockController, MujocoTaskController
from src.verification.dispense_verifier import MockDispenseVerifier, SimDispenseVerifier
from src.vision.camera import SimCamera
from src.vision.request_perception import GeminiRequestPerceiver, OfflinePerceiver

MATCH_RADIUS = 0.05   # m


def sim_body_resolver(env):
    """Detection -> simulator body, used ONLY to measure the outcome (verification, grasp identity).

    Planning always uses the detection's own coordinates. The body is whatever cube PHYSICALLY lies
    nearest to the detected position (any colour), so a mislabelled detection is measured as the
    cube that is really there and the verifier's colour check can catch it. Returns None if no cube
    is within MATCH_RADIUS (then nothing is executed).
    """
    def resolve(det):
        best, best_d = None, MATCH_RADIUS
        xyz = getattr(det, "xyz", None)          # week 3: with a depth pose, match in 3D (stacks share xy)
        for o in env.all_objects():
            d = float(np.hypot(o.position[0] - det.world_xy[0], o.position[1] - det.world_xy[1]))
            if xyz is not None:
                d = float(np.linalg.norm(o.position - np.array(xyz)))
            if d < best_d:
                best, best_d = o.name, d
        return best
    return resolve


CONTROLLERS = ("mujoco", "real-sim", "real-dry-run")


def build_real_controller(*, bus=None, joint_map=None, mode: str = "dry_run", hardware_enabled: bool = False,
                          kin=None, sleep=time.sleep, log=print, limits=None):
    """RealSO101Controller with its robot stack. bus=None -> dry-run without any hardware."""
    from src.robot.real_so101 import (JointMap, KinematicModel, RealSO101Controller, SafetyLimits,
                                      SO101HardwareRobot)
    kin = kin or KinematicModel()
    robot = None
    if bus is not None:
        jm = joint_map or JointMap.load()
        robot = SO101HardwareRobot(bus, jm, limits or SafetyLimits.from_model(kin), kin, sleep=sleep, log=log)
    return RealSO101Controller(robot, kin, mode=mode, hardware_enabled=hardware_enabled, log=log)


def build_sim_agent(env, *, backend: str = "gemini", client=None, fault: str | None = None, log=print,
                    run_id: str | None = None, save_artifacts: bool = True, max_retries: int = 2,
                    perception_mode: str = "json", use_depth: bool = True,
                    controller: str = "mujoco") -> PickAgent:
    """perception_mode (gemini backend): "json" structured output | "function_call" report_scene tool.
    controller: one of CONTROLLERS (week 4)."""
    if backend == "gemini":
        if client is None:
            raise ValueError("gemini backend needs a client")
        perceiver = GeminiRequestPerceiver(client, env.grid, mode=perception_mode)
    elif backend == "opencv":
        perceiver = OfflinePerceiver(env.grid)
    else:
        raise ValueError(f"unknown backend '{backend}'")
    camera = SimCamera(env, "top_cam")
    exec_log = lambda s: log(f"[EXEC]{s}")  # noqa: E731
    if controller == "mujoco":
        ctl = MujocoTaskController(env, robot=make_robot(env, fault), log=exec_log)
    elif controller == "real-sim":
        from src.robot.sim_bus import SimSO101Bus
        if fault:
            raise ValueError("fault injection is only available for the mujoco controller")
        bus = SimSO101Bus(env)
        ctl = build_real_controller(bus=bus, joint_map=bus.jm, mode="hardware", hardware_enabled=True,
                                    sleep=bus.sleep, log=exec_log)
    elif controller == "real-dry-run":
        ctl = build_real_controller(bus=None, mode="dry_run", log=exec_log)
    else:
        raise ValueError(f"unknown controller '{controller}' (known: {', '.join(CONTROLLERS)})")
    verifier = SimDispenseVerifier(env, camera)
    return PickAgent(camera=camera, perceiver=perceiver, controller=ctl, verifier=verifier, grid=env.grid,
                     body_resolver=sim_body_resolver(env), max_retries=max_retries, log=log, run_id=run_id,
                     save_artifacts=save_artifacts, client=client, use_depth=use_depth)


def build_mock_agent(perceiver, world: dict, grid, *, script=None, unreachable=(), log=print,
                     max_retries: int = 2, client=None) -> tuple[PickAgent, MockController]:
    """Agent with a MockController (no MuJoCo). `world` = {object_key: [x, y, z]}; detections are
    matched to the nearest world key (any colour), like the simulation resolver."""
    ctl = MockController(world, grid, script=script, unreachable=unreachable)

    def resolve(det):
        best, best_d = None, MATCH_RADIUS
        for k, p in ctl.world.items():
            d = float(np.hypot(p[0] - det.world_xy[0], p[1] - det.world_xy[1]))
            if d < best_d:
                best, best_d = k, d
        return best

    agent = PickAgent(camera=None, perceiver=perceiver, controller=ctl, verifier=MockDispenseVerifier(ctl),
                      grid=grid, body_resolver=resolve, max_retries=max_retries, log=log,
                      save_artifacts=False, client=client)
    return agent, ctl


def build_real_agent(controller, camera, perceiver, grid, *, verifier=None, log=print, client=None,
                     run_id: str | None = None, save_artifacts: bool = True, max_retries: int = 2) -> PickAgent:
    """Agent for the real robot: no simulator anywhere. The tracking key of a detection is its colour
    (ambiguous colours are refused by dispense.decide before execution); verification is camera-only."""
    from src.verification.camera_verifier import CameraDispenseVerifier
    verifier = verifier or CameraDispenseVerifier(camera, grid)
    return PickAgent(camera=camera, perceiver=perceiver, controller=controller, verifier=verifier, grid=grid,
                     body_resolver=lambda det: det.color, max_retries=max_retries, log=log, run_id=run_id,
                     save_artifacts=save_artifacts, client=client)
