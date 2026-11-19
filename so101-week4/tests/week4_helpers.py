"""Shared builders for the week-4 tests (no hardware, no network)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src import config
from src.robot.real_so101 import (FakeSO101Bus, JointMap, KinematicModel, RealSO101Controller, SafetyLimits,
                                  SO101HardwareRobot)
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.vision.object_detector import Detection
from src.vision.request_perception import PerceptionResult, RequestReading

_KIN = None


def kin() -> KinematicModel:
    global _KIN
    if _KIN is None:
        _KIN = KinematicModel()
    return _KIN


def quiet(*_):
    pass


VERIFIED = JointMap(verified=True, notes="test")
GRIP_HOLD = VERIFIED.sim_to_real(np.zeros(5), 0.2)["gripper.pos"]    # jaws stall on a 3 cm cube


def home_real(jm: JointMap = VERIFIED) -> dict:
    return {k.removesuffix(".pos"): v for k, v in jm.sim_to_real(config.HOME_ARM_QPOS, 0.0).items()}


def fake_stack(*, mode="hardware", jm: JointMap = VERIFIED, start=None, sleep_log=None, **bus_kw):
    """RealSO101Controller + SO101HardwareRobot + FakeSO101Bus (instant clock)."""
    bus_kw.setdefault("grip_stop", GRIP_HOLD)
    bus = FakeSO101Bus(start or home_real(jm), **bus_kw)
    sleeps = sleep_log if sleep_log is not None else []
    robot = SO101HardwareRobot(bus, jm, SafetyLimits.from_model(kin()), kin(), sleep=sleeps.append, log=quiet)
    ctl = RealSO101Controller(robot, kin(), mode=mode, hardware_enabled=(mode == "hardware"), log=quiet)
    return ctl, robot, bus


def det(color, cell=None, xy=None):
    xy = xy or tuple(G.cell_center(cell)[:2])
    return Detection(f"{color} cube", color, G.world_to_cell(*xy), (float(xy[0]), float(xy[1])), [0, 0, 1, 1])


def perc(dets, color, status="ok", action="dispense"):
    return PerceptionResult(dets, RequestReading(action, color, status, "", [], "test"), "test")


SCENE_A = [det("red", "A2"), det("blue", "B1"), det("green", "C2")]
WORLD_A = {"red_box": [0.20, 0.07, 0.015], "blue_box": [0.27, 0.0, 0.015], "green_box": [0.20, -0.07, 0.015]}


class ScriptedPerceiver:
    name = "scripted"

    def __init__(self, results):
        self.results = list(results)

    def perceive(self, rgb, camera, instruction):
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def model_turn(calls=(), text=None):
    """One scripted Gemini turn (function calls or final text), same shape as google-genai responses."""
    from google.genai import types
    return SimpleNamespace(function_calls=[SimpleNamespace(name=n, args=a) for n, a in calls], text=text,
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))])


class ScriptedClient:
    """Stands in for genai.Client: returns the scripted turns in order and records every request."""

    def __init__(self, turns):
        self.turns, self.models, self.requests = list(turns), self, []

    def generate_content(self, **kw):
        self.requests.append(kw)
        return self.turns.pop(0)
