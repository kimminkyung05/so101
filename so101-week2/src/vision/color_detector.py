"""Image-only cube detection with OpenCV (HSV colour segmentation).

Used for two things:
  1. `refine_box`: tighten a Gemini bounding box to the cube blob inside it -> better centre + yaw.
  2. `OpenCVColorDetector`: offline perception backend (no Gemini) for tests and demos.
Both work purely on the rendered camera image + camera model; the simulator's object poses
are never read here.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.simulation.grid_mapping import GridMap
from src.vision.camera import PinholeCamera

# OpenCV hue range is 0..179
HSV_RANGES = {
    "red": [((0, 120, 70), (8, 255, 255)), ((170, 120, 70), (179, 255, 255))],
    "green": [((45, 110, 60), (85, 255, 255))],
    "blue": [((95, 120, 70), (130, 255, 255))],
}
CUBE_EDGE = 0.03            # m
DETECT_PLANE_Z = CUBE_EDGE  # the camera looks straight down, so the blob is mostly the top face


@dataclass
class Blob:
    color: str
    center_px: tuple[float, float]
    box_px: tuple[int, int, int, int]        # x0, y0, x1, y1
    area: float
    corners_px: np.ndarray                   # 4x2 minAreaRect corners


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


def find_blobs(rgb: np.ndarray, color: str, camera: PinholeCamera, roi=None) -> list[Blob]:
    """Cube-like blobs of `color` (optionally only inside roi = x0, y0, x1, y1 pixels)."""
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
        if not (0.35 * exp <= area <= 2.2 * exp):
            continue
        (cx, cy), (w, h), _ang = cv2.minAreaRect(c)
        if min(w, h) <= 0 or max(w, h) / min(w, h) > 1.6:         # long strips are not cubes
            continue
        m = cv2.moments(c)
        center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        x, y, bw, bh = cv2.boundingRect(c)
        blobs.append(Blob(color, center, (x, y, x + bw, y + bh), area,
                          cv2.boxPoints(cv2.minAreaRect(c))))
    return sorted(blobs, key=lambda b: -b.area)


def blob_to_world(blob: Blob, camera: PinholeCamera) -> tuple[np.ndarray, float]:
    """Blob centre -> table xy (top-face plane) and cube yaw estimate in [-45, 45) deg."""
    p = camera.pixel_to_table(*blob.center_px, plane_z=DETECT_PLANE_Z)
    c = [camera.pixel_to_table(u, v, plane_z=DETECT_PLANE_Z)[:2] for u, v in blob.corners_px]
    edge = c[1] - c[0]
    yaw = float(np.arctan2(edge[1], edge[0]))
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4          # a cube is symmetric every 90 deg
    return p, yaw


def refine_box(rgb, color, box_2d_norm, camera: PinholeCamera, margin: float = 0.25):
    """Best cube blob of `color` inside a Gemini box (0..1000 [ymin, xmin, ymax, xmax])."""
    if color not in HSV_RANGES:
        return None
    y0, x0, y1, x1 = box_2d_norm
    u0, v0 = camera.normalized_to_pixel(x0, y0)
    u1, v1 = camera.normalized_to_pixel(x1, y1)
    du, dv = (u1 - u0) * margin, (v1 - v0) * margin
    blobs = find_blobs(rgb, color, camera, (u0 - du, v0 - dv, u1 + du, v1 + dv))
    return blobs[0] if blobs else None


class OpenCVColorDetector:
    """Offline perception backend: finds red/green/blue cubes from the image alone."""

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
                d = Detection(f"{color} box", color, self.grid.world_to_cell(p[0], p[1]),
                              (float(p[0]), float(p[1])), box, "opencv")
                d.yaw = yaw
                d.pixel_center = [round(b.center_px[0], 1), round(b.center_px[1], 1)]
                out.append(d)
        return out
