"""Object detection: Gemini Robotics ER 2 (vision) and simulator ground truth.

Both detectors return the same `Detection` records, so the agent can swap them
(e.g. offline tests, or zero-/few-shot comparisons with another vision model later).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.agent.gemini_client import extract_json, generate
from src.simulation.grid_mapping import GridMap
from src.vision.camera import PinholeCamera, encode_png

KNOWN_COLORS = ("red", "blue", "green", "yellow", "orange", "purple", "white", "black")


@dataclass
class Detection:
    label: str
    color: str
    grid_cell: str | None
    world_xy: tuple[float, float] | None
    box_2d: list[int] = field(default_factory=list)   # [ymin, xmin, ymax, xmax] normalised 0..1000
    source: str = "gemini"
    sim_name: str | None = None                       # matched simulator object (if any)
    yaw: float = 0.0                                  # estimated cube yaw (rad), week 2
    pixel_center: list | None = None                  # [u, v] pixel used for the projection
    refined: bool = False                             # centre refined with OpenCV inside the box
    bbox_center_xy: list | None = None                # table xy of the raw box centre (before refinement)

    def to_dict(self) -> dict:
        return {"label": self.label, "color": self.color, "grid_cell": self.grid_cell,
                "world_xy": None if self.world_xy is None else [round(v, 4) for v in self.world_xy],
                "yaw_deg": round(float(np.degrees(self.yaw)), 1), "box_2d": self.box_2d,
                "pixel_center": self.pixel_center, "bbox_center_xy": self.bbox_center_xy,
                "refined": self.refined,
                "source": self.source, "object_id": self.sim_name}


DETECTION_PROMPT = """You are the perception module of a tabletop robot.
The image is a top-down view of a table with a 3x3 grid drawn on it.
Detect every small cube/box object lying on the table (ignore the robot arm, grid lines,
coloured border strips and the translucent green target highlight).

Return ONLY a JSON array. One element per object:
{"box_2d": [ymin, xmin, ymax, xmax], "label": "<color> box", "color": "<one word color>"}
Coordinates are normalised to 0-1000. Return [] if there is no object."""


def _parse_color(label: str, color: str | None) -> str:
    text = f"{color or ''} {label}".lower()
    for c in KNOWN_COLORS:
        if c in text:
            return c
    return (color or "unknown").lower()


class GeminiObjectDetector:
    def __init__(self, client, grid: GridMap):
        self.client = client
        self.grid = grid
        self.last_raw: str | None = None

    def detect(self, rgb: np.ndarray, camera: PinholeCamera, object_height: float = 0.03) -> list[Detection]:
        from google.genai import types
        resp = generate(self.client, [types.Part.from_bytes(data=encode_png(rgb), mime_type="image/png"),
                                      DETECTION_PROMPT],
                        config_kwargs=dict(temperature=0.0, response_mime_type="application/json",
                                           thinking_config=types.ThinkingConfig(thinking_level="low")))
        self.last_raw = resp.text
        items = extract_json(resp.text)
        if isinstance(items, dict):
            items = [items]
        dets = []
        for it in items:
            box = it.get("box_2d")
            if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                continue
            y0, x0, y1, x1 = [float(np.clip(v, 0, 1000)) for v in box]
            u, v = camera.normalized_to_pixel((x0 + x1) / 2, (y0 + y1) / 2)
            # the box centre is seen on the object's top face -> intersect at mid height
            p = camera.pixel_to_table(u, v, plane_z=object_height / 2)
            label = str(it.get("label", "object"))
            dets.append(Detection(label, _parse_color(label, it.get("color")),
                                  self.grid.world_to_cell(p[0], p[1]), (float(p[0]), float(p[1])),
                                  [int(y0), int(x0), int(y1), int(x1)], "gemini"))
        return dets


class SimGroundTruthDetector:
    """'Perfect' detector reading object poses from MuJoCo (offline mode & verification)."""

    def __init__(self, env):
        self.env = env

    def detect(self, *_args, **_kw) -> list[Detection]:
        out = []
        for o in self.env.all_objects():
            out.append(Detection(f"{o.color} {o.shape}", o.color, o.grid_cell,
                                 (float(o.position[0]), float(o.position[1])), [], "simulator", o.name))
        return out


def match_to_simulation(dets: list[Detection], env, max_dist: float = 0.04) -> list[dict]:
    """Associate vision detections with simulator objects (same colour, nearest within max_dist).

    Returns a list of discrepancy notes; matched detections get `sim_name` filled in.
    """
    notes = []
    sim = env.all_objects()
    used = set()
    for d in dets:
        best, best_dist = None, max_dist
        for o in sim:
            if o.name in used or o.color != d.color or d.world_xy is None:
                continue
            dist = float(np.hypot(o.position[0] - d.world_xy[0], o.position[1] - d.world_xy[1]))
            if dist < best_dist:
                best, best_dist = o, dist
        if best is not None:
            d.sim_name = best.name
            used.add(best.name)
            if best.grid_cell != d.grid_cell:
                notes.append(f"{d.label}: vision cell {d.grid_cell} != simulator cell {best.grid_cell}")
        else:
            notes.append(f"{d.label} at {d.grid_cell}: no matching simulator object")
    for o in sim:
        if o.name not in used:
            notes.append(f"{o.name} ({o.grid_cell}) not detected by vision")
    return notes
