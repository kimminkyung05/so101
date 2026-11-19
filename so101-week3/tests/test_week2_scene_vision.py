"""Week 2: layouts, outlet, image-based detection (OpenCV + Gemini parsing with a mocked model)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import config
from src.simulation.layouts import LAYOUTS, apply_layout
from src.vision.camera import SimCamera
from src.vision.color_detector import OpenCVColorDetector
from src.vision.request_perception import GeminiRequestPerceiver, parse_request_offline


def test_three_cubes_and_outlet(env):
    apply_layout(env, "A")
    objs = {o.name: o for o in env.all_objects()}
    assert {o.color for o in objs.values()} == {"red", "green", "blue"}
    assert [o.grid_cell for o in objs.values()].count(config.OUTLET_CELL) == 0
    for name in ("outlet_n", "outlet_s", "outlet_e", "outlet_w"):
        env.model.geom(name)
    assert "blue_box_2" not in objs                      # parked cubes are not part of the scene


def test_layout_b_moves_every_colour(env):
    a, b = LAYOUTS["A"].placements, LAYOUTS["B"].placements
    for name in ("red_box", "green_box", "blue_box"):
        assert a[name] != b[name]
    apply_layout(env, "B")
    assert {o.name: o.grid_cell for o in env.all_objects()} == {"red_box": "C1", "blue_box": "A3", "green_box": "B2"}


def test_default_reset_is_week1_scene(env):
    assert {o.name: o.grid_cell for o in env.all_objects()} == {"red_box": "A2", "blue_box": "B3"}


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_opencv_detection_matches_scene(env, layout):
    apply_layout(env, layout)
    cam = SimCamera(env)
    dets = OpenCVColorDetector(env.grid).detect(cam.capture(), cam.pinhole())
    truth = env.all_objects()
    assert len(dets) == len(truth)                       # no robot / strip / outlet false positives
    for d in dets:
        o = min((o for o in truth if o.color == d.color),
                key=lambda o: np.hypot(o.position[0] - d.world_xy[0], o.position[1] - d.world_xy[1]))
        assert np.hypot(o.position[0] - d.world_xy[0], o.position[1] - d.world_xy[1]) < 0.005
        assert d.grid_cell == o.grid_cell


def test_yaw_estimate(env):
    env.reset(placements={"red_box": (0.20, 0.0, np.radians(25))})
    cam = SimCamera(env)
    d = OpenCVColorDetector(env.grid).detect(cam.capture(), cam.pinhole())[0]
    assert abs(np.degrees(d.yaw) - 25) < 3


@pytest.mark.parametrize("text,color,status", [
    ("파란 굿즈 뽑아줘.", "blue", "ok"), ("빨간 굿즈 하나 줘.", "red", "ok"),
    ("초록색 상자 가져다줘.", "green", "ok"), ("노란 굿즈 뽑아줘.", "yellow", "ok"),
    ("굿즈 뽑아줘", None, "unsupported"), ("오늘 날씨 어때?", None, "unsupported"),
])
def test_offline_request_parsing(text, color, status):
    r = parse_request_offline(text)
    assert (r.color, r.status) == (color, status)


class _Client:
    def __init__(self, text):
        self.models = self
        self.text = text

    def generate_content(self, **_):
        return SimpleNamespace(text=self.text)


def test_gemini_perceiver_projects_boxes(env):
    """Box from the model -> refined with OpenCV inside the box -> table coordinates."""
    apply_layout(env, "A")
    cam = SimCamera(env)
    pin = cam.pinhole()
    # build a plausible model answer: a slightly loose box around the blue cube
    blue = env.object_state("blue_box").position
    u, v = pin.world_to_pixel([blue[0], blue[1], 0.03])
    box = [int((v - 30) / pin.height * 1000), int((u - 30) / pin.width * 1000),
           int((v + 30) / pin.height * 1000), int((u + 30) / pin.width * 1000)]
    text = json.dumps({"objects": [{"box_2d": box, "label": "blue cube", "color": "blue"}],
                       "request": {"action": "dispense", "color": "blue", "status": "ok", "matching_indices": [0]}})
    res = GeminiRequestPerceiver(_Client(text), env.grid).perceive(cam.capture(), pin, "파란 굿즈 뽑아줘")
    d = res.detections[0]
    assert d.refined and d.grid_cell == "B1"
    assert np.hypot(d.world_xy[0] - blue[0], d.world_xy[1] - blue[1]) < 0.004
    assert res.request.color == "blue" and res.request.status == "ok"


def test_gemini_perceiver_rejects_garbage(env):
    cam = SimCamera(env)
    with pytest.raises(ValueError):
        GeminiRequestPerceiver(_Client("sorry, I can't"), env.grid).perceive(cam.capture(), cam.pinhole(), "x")
