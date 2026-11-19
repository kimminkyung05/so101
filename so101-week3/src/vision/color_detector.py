"""Image-only goods detection with OpenCV (HSV colour segmentation + 2D shape).

Used for two things:
  1. `refine_box`: tighten a Gemini bounding box to the object blob inside it -> better centre + yaw.
  2. `OpenCVColorDetector`: offline perception backend (no Gemini) for tests and demos.
Both work purely on the rendered camera image + camera model; the simulator's object poses
are never read here.

Week 3: more colours (orange, purple, pink) and a 2D shape class per blob:
  square -> cube, round -> sphere or upright cylinder (told apart with depth, see pose3d.py),
  elongated -> capsule lying on its side (yaw = direction of its long axis).
Grey / unsaturated objects (e.g. the scanned toy) cannot be segmented by colour -> not detected offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.simulation.grid_mapping import GridMap
from src.vision.camera import PinholeCamera

# OpenCV hue range is 0..179. Measured rendered hues: red 0, orange 16, green 67, blue 106, purple 130, pink 158
HSV_RANGES = {
    "red": [((0, 120, 70), (6, 255, 255)), ((172, 120, 70), (179, 255, 255))],
    "orange": [((10, 140, 90), (22, 255, 255))],
    "green": [((45, 110, 60), (85, 255, 255))],
    "blue": [((95, 120, 70), (121, 255, 255))],
    "purple": [((123, 120, 60), (142, 255, 255))],
    "pink": [((150, 120, 60), (167, 255, 255))],
}
CUBE_EDGE = 0.03            # m
DETECT_PLANE_Z = CUBE_EDGE  # the camera looks straight down, so the blob is mostly the top face
SHAPE_FROM_2D = {"square": "cube", "round": "round", "elongated": "capsule"}


@dataclass
class Blob:
    color: str
    center_px: tuple[float, float]
    box_px: tuple[int, int, int, int]        # x0, y0, x1, y1
    area: float
    corners_px: np.ndarray                   # 4x2 minAreaRect corners
    shape2d: str = "square"                  # square | round | elongated
    aspect: float = 1.0
    fill: float = 1.0                        # contour area / minAreaRect area (square ~1, disc ~0.785)
    contour: np.ndarray | None = field(default=None, repr=False)


def color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def expected_area_px(camera: PinholeCamera) -> float:
    depth = camera.position[2] - DETECT_PLANE_Z
    side = camera.f * CUBE_EDGE / depth
    return side * side


def classify_2d(aspect: float, fill: float) -> str:
    if aspect > 1.7:
        return "elongated"
    return "square" if fill >= 0.87 else "round"


def find_blobs(rgb: np.ndarray, color: str, camera: PinholeCamera, roi=None) -> list[Blob]:
    """Goods-sized blobs of `color` (optionally only inside roi = x0, y0, x1, y1 pixels)."""
    mask = color_mask(rgb, color)
    if roi is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in roi]
        keep = np.zeros_like(mask)
        keep[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 255
        mask &= keep
    exp = expected_area_px(camera)
    blobs = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.25 * exp <= area <= 3.5 * exp):
            continue
        rect = cv2.minAreaRect(c)
        (cx, cy), (w, h), _ang = rect
        if min(w, h) <= 0:
            continue
        aspect = max(w, h) / min(w, h)
        if aspect > 3.5:                                   # long strips (borders, grid) are not goods
            continue
        fill = float(area / (w * h))
        m = cv2.moments(c)
        center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        x, y, bw, bh = cv2.boundingRect(c)
        blobs.append(Blob(color, center, (x, y, x + bw, y + bh), area, cv2.boxPoints(rect),
                          classify_2d(aspect, fill), round(aspect, 2), round(fill, 3), c))
    return sorted(blobs, key=lambda b: -b.area)


def blob_to_world(blob: Blob, camera: PinholeCamera, plane_z: float = DETECT_PLANE_Z) -> tuple[np.ndarray, float]:
    """Blob centre -> table xy on the plane z = plane_z, and a yaw estimate:
    square: face direction in [-45, 45) deg; elongated: long-axis direction in [-90, 90) deg; round: 0."""
    p = camera.pixel_to_table(*blob.center_px, plane_z=plane_z)
    c = [camera.pixel_to_table(u, v, plane_z=plane_z)[:2] for u, v in blob.corners_px]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    if blob.shape2d == "round":
        return p, 0.0
    if blob.shape2d == "elongated":
        long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        yaw = float(np.arctan2(long_edge[1], long_edge[0]))
        return p, (yaw + np.pi / 2) % np.pi - np.pi / 2
    yaw = float(np.arctan2(e1[1], e1[0]))
    return p, (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4  # a cube is symmetric every 90 deg


def refine_box(rgb, color, box_2d_norm, camera: PinholeCamera, margin: float = 0.25):
    """Best blob of `color` inside a Gemini box (0..1000 [ymin, xmin, ymax, xmax])."""
    if color not in HSV_RANGES:
        return None
    y0, x0, y1, x1 = box_2d_norm
    u0, v0 = camera.normalized_to_pixel(x0, y0)
    u1, v1 = camera.normalized_to_pixel(x1, y1)
    du, dv = (u1 - u0) * margin, (v1 - v0) * margin
    blobs = find_blobs(rgb, color, camera, (u0 - du, v0 - dv, u1 + du, v1 + dv))
    return blobs[0] if blobs else None


class OpenCVColorDetector:
    """Offline perception backend: finds coloured goods (cube / round / capsule) from the image alone."""

    name = "opencv"

    def __init__(self, grid: GridMap):
        self.grid = grid

    def detect(self, rgb: np.ndarray, camera: PinholeCamera):
        from src.vision.object_detector import Detection
        out = []
        for color in HSV_RANGES:
            for b in find_blobs(rgb, color, camera):
                p, yaw = blob_to_world(b, camera)
                x0, y0, x1, y1 = b.box_px
                box = [int(1000 * y0 / camera.height), int(1000 * x0 / camera.width),
                       int(1000 * y1 / camera.height), int(1000 * x1 / camera.width)]
                shape = SHAPE_FROM_2D[b.shape2d]
                d = Detection(f"{color} {shape if shape != 'cube' else 'box'}", color,
                              self.grid.world_to_cell(p[0], p[1]), (float(p[0]), float(p[1])), box, "opencv")
                d.yaw = yaw
                d.shape = shape
                d.pixel_center = [round(b.center_px[0], 1), round(b.center_px[1], 1)]
                d.blob = b
                out.append(d)
        return out
