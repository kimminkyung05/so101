"""Camera abstraction + pinhole projection between image pixels and the table plane.

In simulation the intrinsics/extrinsics come straight from the MuJoCo camera (exact
"calibration"). For the real robot, `PinholeCamera` can be filled from an OpenCV calibration
and used with the same `pixel_to_table` / `table_to_pixel` API.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.simulation.grid_mapping import ALL_CELLS, GridMap


@dataclass
class PinholeCamera:
    width: int
    height: int
    f: float                   # focal length in pixels (square pixels)
    position: np.ndarray       # camera centre in world
    rotation: np.ndarray       # world-from-camera rotation (MuJoCo convention: looks along -z, y up)
    cx: float | None = None    # week 4: principal point (pixels); None = image centre (simulation)
    cy: float | None = None

    @property
    def _c(self) -> tuple[float, float]:
        return (self.width / 2 if self.cx is None else self.cx, self.height / 2 if self.cy is None else self.cy)

    def world_to_pixel(self, p) -> np.ndarray:
        pc = self.rotation.T @ (np.asarray(p, float) - self.position)
        if pc[2] >= 0:
            raise ValueError("point is behind the camera")
        cx, cy = self._c
        u = cx + self.f * pc[0] / -pc[2]
        v = cy - self.f * pc[1] / -pc[2]
        return np.array([u, v])

    def pixel_to_table(self, u: float, v: float, plane_z: float = 0.0) -> np.ndarray:
        cx, cy = self._c
        d_cam = np.array([(u - cx) / self.f, -(v - cy) / self.f, -1.0])
        d = self.rotation @ d_cam
        if abs(d[2]) < 1e-9:
            raise ValueError("ray parallel to table")
        t = (plane_z - self.position[2]) / d[2]
        return self.position + t * d

    def normalized_to_pixel(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Gemini 0..1000 normalised coordinates -> pixels."""
        return x_norm / 1000.0 * self.width, y_norm / 1000.0 * self.height


class SimCamera:
    """Renders a MuJoCo camera of a MujocoEnv."""

    def __init__(self, env, name: str = "top_cam", width: int = 640, height: int = 480):
        self.env, self.name, self.width, self.height = env, name, width, height

    def capture(self) -> np.ndarray:
        return self.env.render(self.name, self.height, self.width)

    def capture_depth(self) -> np.ndarray:
        """Depth along the optical axis in metres (simulated RGB-D camera, e.g. a RealSense on the real robot)."""
        return self.env.render_depth(self.name, self.height, self.width)

    def pinhole(self) -> PinholeCamera:
        m, d = self.env.model, self.env.data
        cid = m.camera(self.name).id
        fovy = np.radians(m.cam_fovy[cid])
        f = (self.height / 2) / np.tan(fovy / 2)
        return PinholeCamera(self.width, self.height, f, d.cam_xpos[cid].copy(), d.cam_xmat[cid].reshape(3, 3).copy())


def encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def draw_grid_overlay(rgb: np.ndarray, cam: PinholeCamera, grid: GridMap, detections=None,
                      highlight: dict[str, tuple] | None = None) -> np.ndarray:
    """Grid labels (A1..C3) + optional detection boxes, for the user / debugging."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for cell in ALL_CELLS:
        c = grid.cell_center(cell)
        h = grid.cell_size / 2
        corners = [cam.world_to_pixel([c[0] + dx, c[1] + dy, 0]) for dx, dy in ((h, h), (h, -h), (-h, -h), (-h, h))]
        color = (highlight or {}).get(cell)
        if color:
            cv2.polylines(img, [np.int32(corners)], True, color, 3)
        tl = cam.world_to_pixel([c[0] + h * 0.7, c[1] + h * 0.85, 0])
        cv2.putText(img, cell, (int(tl[0]), int(tl[1]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
    for det in detections or []:
        y0, x0, y1, x1 = det.box_2d
        p0 = cam.normalized_to_pixel(x0, y0)
        p1 = cam.normalized_to_pixel(x1, y1)
        cv2.rectangle(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 200, 255), 2)
        cv2.putText(img, f"{det.label} [{det.grid_cell}]", (int(p0[0]), int(p0[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 255), 1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
