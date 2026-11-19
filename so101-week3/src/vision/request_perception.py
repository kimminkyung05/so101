"""Week-2 perception: camera image + natural-language request -> detections + requested colour.

GeminiRequestPerceiver : ONE Gemini Robotics ER 2 call with the image and the request. Returns
                         bounding boxes of all cubes and the model's reading of the request.
                         Each box centre is refined with OpenCV inside the box and projected to
                         the table with the camera model.
OfflinePerceiver       : OpenCV colour detection + rule-based request parsing (no API).

The model's interpretation is advisory: `src/agent/dispense.py` re-checks it in Python.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.agent.location import parse_location
from src.vision.pose3d import normalize_shape

import numpy as np

from src.agent.gemini_client import extract_json, generate
from src.simulation.grid_mapping import GridMap
from src.vision.camera import PinholeCamera, encode_png
from src.vision.color_detector import DETECT_PLANE_Z, OpenCVColorDetector, blob_to_world, refine_box
from src.vision.object_detector import Detection, _parse_color


@dataclass
class RequestReading:
    action: str                    # "dispense" | "unsupported"
    color: str | None              # requested colour (english)
    status: str                    # ok | not_found | ambiguous | unsupported
    reason: str = ""
    matching_indices: list[int] = field(default_factory=list)
    source: str = "gemini"
    location: dict | None = None   # location words in the request (src/agent/location.py), e.g. {"col": "A", "row": 1}
    shape: str | None = None       # week 3: requested shape (cube | sphere | cylinder | capsule | toy), optional

    def to_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class PerceptionResult:
    detections: list[Detection]
    request: RequestReading
    backend: str
    raw_text: str | None = None
    latency_s: float = 0.0
    mode: str = ""                                            # json | function_call | offline
    rejected_boxes: list[dict] = field(default_factory=list)  # boxes that failed format/range checks
    pose_notes: list[dict] = field(default_factory=list)      # week 3: depth pose estimation notes

    def to_dict(self) -> dict:
        return {"backend": self.backend, "mode": self.mode, "latency_s": round(self.latency_s, 2),
                "request": self.request.to_dict(), "detections": [d.to_dict() for d in self.detections],
                "rejected_boxes": self.rejected_boxes, "pose_notes": self.pose_notes,
                "raw_model_output": self.raw_text}


_SCENE_RULES = """You are the vision and language module of a goods-dispensing robot arm ("뽑기" machine).
The image is a top-down camera view of a table with a 3x3 grid. Small objects on the table are the
goods: cubes, balls (spheres), cylinders, capsules lying on their side, and small toy figures.
Objects may touch, be stacked on top of each other or be partly hidden. Ignore the robot arm, the
grid lines, the dark square frame (the outlet) and the thin grey/beige border strips.

1. Detect EVERY good on the table, including goods outside the grid and goods partly hidden under
   or behind others (give a box around the visible part).
2. For each good give its colour and shape (cube | sphere | cylinder | capsule | toy).
3. Read the user's request and decide which good they want (colour, optionally shape).
Box coordinates are [ymin, xmin, ymax, xmax] normalised to 0-1000. status is "not_found" when no
detected good matches the request, "ambiguous" when more than one does.
If the user also names a location (a grid cell such as A1, or words such as 왼쪽/오른쪽/위/아래/가운데;
A = left, C = right, row 1 = top of the image), only goods there match the request.
"""

PROMPT = _SCENE_RULES + """
Return ONLY this JSON:
{{"objects": [{{"box_2d": [ymin, xmin, ymax, xmax], "label": "<color> <shape>", "color": "<red|green|blue|orange|purple|pink|gray|...>", "shape": "<cube|sphere|cylinder|capsule|toy>"}}],
  "request": {{"action": "dispense" | "unsupported",
               "color": "<requested colour in English, or null>",
               "shape": "<requested shape, or null>",
               "status": "ok" | "not_found" | "ambiguous" | "unsupported",
               "matching_indices": [<indices into objects that match the request>],
               "reason": "<short>"}}}}

User request: {instruction}"""

FC_PROMPT = _SCENE_RULES + """
Report your result by calling the function report_scene exactly once. Do not answer in text.

User request: {instruction}"""

STATUSES = ("ok", "not_found", "ambiguous", "unsupported")

# JSON schema of the report_scene arguments (function-calling mode)
REPORT_SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {"type": "array", "description": "every cube on the table", "items": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "description": "e.g. 'blue cube'"},
                "color": {"type": "string", "description": "one English colour word"},
                "shape": {"type": "string", "description": "cube | sphere | cylinder | capsule | toy"},
                "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4,
                           "description": "[ymin, xmin, ymax, xmax] normalised 0-1000"}},
            "required": ["label", "color", "box_2d"]}},
        "request": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["dispense", "unsupported"]},
            "color": {"type": "string", "description": "requested colour in English, empty if none"},
            "shape": {"type": "string", "description": "requested shape, empty if none"},
            "status": {"type": "string", "enum": list(STATUSES)},
            "matching_indices": {"type": "array", "items": {"type": "integer"}},
            "reason": {"type": "string"}},
            "required": ["action", "status"]}},
    "required": ["objects", "request"],
}


class PerceptionFormatError(ValueError):
    pass


def check_box(box):
    """Format + range check of one [ymin, xmin, ymax, xmax] box (0..1000). Returns (box, error)."""
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return None, "box_2d must be a list of 4 numbers"
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box):
        return None, "box_2d values must be numbers"
    y0, x0, y1, x1 = (float(v) for v in box)
    if not all(0.0 <= v <= 1000.0 for v in (y0, x0, y1, x1)):
        return None, f"box_2d out of range 0..1000: {list(box)}"
    if not (y1 > y0 and x1 > x0):
        return None, f"box_2d has min >= max: {list(box)}"
    return [y0, x0, y1, x1], None


class GeminiRequestPerceiver:
    """mode="json":          structured JSON output (response_mime_type=application/json)
    mode="function_call": the model must call report_scene(objects, request) (tool_config mode ANY);
                          the call arguments go through exactly the same validation as the JSON."""

    name = "gemini"

    def __init__(self, client, grid: GridMap, refine: bool = True, mode: str = "json"):
        if mode not in ("json", "function_call"):
            raise ValueError(f"unknown perception mode {mode}")
        self.client, self.grid, self.refine, self.mode = client, grid, refine, mode

    def perceive(self, rgb: np.ndarray, camera: PinholeCamera, instruction: str) -> PerceptionResult:
        import time
        from google.genai import types
        t = time.time()
        image = types.Part.from_bytes(data=encode_png(rgb), mime_type="image/png")
        if self.mode == "json":
            resp = generate(self.client, [image, PROMPT.format(instruction=instruction)],
                            config_kwargs=dict(temperature=0.0, response_mime_type="application/json",
                                               thinking_config=types.ThinkingConfig(thinking_level="low")))
            data, raw = extract_json(resp.text), resp.text
        else:
            tool = types.Tool(function_declarations=[types.FunctionDeclaration(
                name="report_scene", description="Report every detected cube and the reading of the request.",
                parameters_json_schema=REPORT_SCENE_SCHEMA)])
            resp = generate(self.client, [image, FC_PROMPT.format(instruction=instruction)], config_kwargs=dict(
                temperature=0.0, tools=[tool],
                tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                    mode="ANY", allowed_function_names=["report_scene"])),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                thinking_config=types.ThinkingConfig(thinking_level="low")))
            calls = [c for c in (resp.function_calls or []) if c.name == "report_scene"]
            if not calls:
                raise PerceptionFormatError(f"model did not call report_scene (text: {(resp.text or '')[:120]!r})")
            data = _to_plain(calls[0].args)
            raw = json.dumps({"function_call": "report_scene", "args": data}, ensure_ascii=False)
        res = self.build(data, rgb, camera)
        res.request.location = parse_location(instruction)
        res.raw_text, res.latency_s, res.mode = raw, time.time() - t, self.mode
        return res

    def build(self, data, rgb, camera) -> PerceptionResult:
        """Model output (JSON or function-call args) -> validated detections + request reading."""
        if not isinstance(data, dict):
            raise PerceptionFormatError("model output is not an object")
        objs = data.get("objects")
        if not isinstance(objs, list):
            raise PerceptionFormatError("'objects' must be a list")
        dets, rejected = [], []
        for i, it in enumerate(objs):
            if not isinstance(it, dict):
                rejected.append({"index": i, "error": "object entry is not a dict"})
                continue
            box, err = check_box(it.get("box_2d"))
            if err:
                rejected.append({"index": i, "error": err, "item": it})
                continue
            y0, x0, y1, x1 = box
            label = str(it.get("label", "object"))
            color = _parse_color(label, it.get("color"))
            u, v = camera.normalized_to_pixel((x0 + x1) / 2, (y0 + y1) / 2)
            p = camera.pixel_to_table(u, v, plane_z=DETECT_PLANE_Z)
            d = Detection(label, color, None, (float(p[0]), float(p[1])),
                          [int(y0), int(x0), int(y1), int(x1)], "gemini")
            d.pixel_center = [round(u, 1), round(v, 1)]
            d.bbox_center_xy = [round(float(p[0]), 4), round(float(p[1]), 4)]
            if self.refine:
                blob = refine_box(rgb, color, (y0, x0, y1, x1), camera)
                if blob is not None:
                    pr, yaw = blob_to_world(blob, camera)
                    d.world_xy, d.yaw, d.refined = (float(pr[0]), float(pr[1])), yaw, True
                    d.pixel_center = [round(blob.center_px[0], 1), round(blob.center_px[1], 1)]
                    d.blob = blob
            d.shape = normalize_shape(it.get("shape") or label) or (
                {"square": "cube", "round": "round", "elongated": "capsule"}[d.blob.shape2d] if d.blob else None)
            d.grid_cell = self.grid.world_to_cell(*d.world_xy)
            dets.append(d)
        r = data.get("request") if isinstance(data.get("request"), dict) else {}
        status = r.get("status") if r.get("status") in STATUSES else "unsupported"
        color = r.get("color")
        color = color.lower().strip() if isinstance(color, str) and color.strip() else None
        idx = [i for i in (r.get("matching_indices") or []) if isinstance(i, int) and 0 <= i < len(objs)]
        reading = RequestReading(str(r.get("action") or "unsupported"), color, status, str(r.get("reason") or ""),
                                 idx, "gemini", shape=normalize_shape(r.get("shape")))
        return PerceptionResult(dets, reading, "gemini", rejected_boxes=rejected)


def _to_plain(o):
    """google-genai function-call args (map/list composites) -> plain Python."""
    if isinstance(o, dict) or hasattr(o, "items"):
        return {k: _to_plain(v) for k, v in dict(o).items()}
    if isinstance(o, (list, tuple)):
        return [_to_plain(v) for v in o]
    if isinstance(o, float) and o.is_integer():
        return int(o)
    return o


# ------------------------------------------------------------------ offline
_COLOR_WORDS = {"red": ("빨간", "빨강", "붉은", "red"), "blue": ("파란", "파랑", "blue"),
                "green": ("초록", "녹색", "green"), "yellow": ("노란", "노랑", "yellow"),
                "purple": ("보라", "purple"), "orange": ("주황", "orange"), "white": ("흰", "하얀", "white"),
                "black": ("검은", "검정", "black"), "pink": ("분홍", "핑크", "pink"),
                "gray": ("회색", "그레이", "gray", "grey")}
_SHAPE_WORDS = {"sphere": ("공", "구슬", "볼", "ball", "sphere"), "cylinder": ("원통", "실린더", "기둥", "cylinder"),
                "capsule": ("캡슐", "알약", "capsule"), "cube": ("상자", "큐브", "박스", "cube", "box"),
                "toy": ("인형", "피규어", "장난감", "상어", "toy", "figure", "doll")}
_DISPENSE_VERBS = ("뽑아", "줘", "주세요", "가져다", "꺼내", "dispense", "give", "bring")


def parse_request_offline(instruction: str) -> RequestReading:
    text = instruction.strip().lower()
    color = next((c for c, ws in _COLOR_WORDS.items() if any(w in text for w in ws)), None)
    if not any(v in text for v in _DISPENSE_VERBS):
        return RequestReading("unsupported", color, "unsupported", "not a dispense request", source="rule")
    if color is None:
        return RequestReading("dispense", None, "unsupported", "no colour in request", source="rule")
    shape = next((sh for sh, ws in _SHAPE_WORDS.items() if any(w in text for w in ws)), None)
    return RequestReading("dispense", color, "ok", "rule-based", source="rule", location=parse_location(instruction),
                          shape=shape)


class OfflinePerceiver:
    name = "opencv"

    def __init__(self, grid: GridMap):
        self.detector = OpenCVColorDetector(grid)

    def perceive(self, rgb, camera, instruction) -> PerceptionResult:
        import time
        t = time.time()
        dets = self.detector.detect(rgb, camera)
        for d in dets:
            d.refined = True
        reading = parse_request_offline(instruction)
        if reading.status == "ok":
            reading.matching_indices = [i for i, d in enumerate(dets) if d.color == reading.color]
        return PerceptionResult(dets, reading, "opencv", None, time.time() - t, mode="offline")
