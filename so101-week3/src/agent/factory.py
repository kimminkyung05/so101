"""Wiring for the week-2 PickAgent (simulation and mock)."""
from __future__ import annotations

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


def build_sim_agent(env, *, backend: str = "gemini", client=None, fault: str | None = None, log=print,
                    run_id: str | None = None, save_artifacts: bool = True, max_retries: int = 2,
                    perception_mode: str = "json", use_depth: bool = True) -> PickAgent:
    """perception_mode (gemini backend): "json" structured output | "function_call" report_scene tool."""
    if backend == "gemini":
        if client is None:
            raise ValueError("gemini backend needs a client")
        perceiver = GeminiRequestPerceiver(client, env.grid, mode=perception_mode)
    elif backend == "opencv":
        perceiver = OfflinePerceiver(env.grid)
    else:
        raise ValueError(f"unknown backend '{backend}'")
    camera = SimCamera(env, "top_cam")
    controller = MujocoTaskController(env, robot=make_robot(env, fault), log=lambda s: log(f"[EXEC]{s}"))
    verifier = SimDispenseVerifier(env, camera)
    return PickAgent(camera=camera, perceiver=perceiver, controller=controller, verifier=verifier, grid=env.grid,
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
