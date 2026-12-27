"""Geometry from the user's four-page construction PDF. No hardware commands.

PDF frame: forward, right, up from P (pan-axis table projection).
Simulator frame: +x forward, +y left, +z up from robot base.
"""
from __future__ import annotations

import numpy as np


def pdf_to_world(cfg: dict, point) -> np.ndarray:
    forward, right, up = point
    return np.asarray(cfg["layout"]["pan_axis_table_world"], float) + [forward, -right, up]


def parts(cfg: dict) -> list[dict]:
    """Nine boards as full dimensions and centre positions in world coordinates."""
    layout = cfg["layout"]
    side, t = layout["board_side"], layout["board_thickness"]
    front, outer = layout["front_from_pan"], layout["bin_outer_side"]
    back, left, right = front + side, -side / 2, side / 2
    bin_front, bin_left = back - outer, right - outer
    bh, oh = layout["basket_wall_above_board"], layout["bin_wall_above_board"]
    rows = [
        ("board_A", (front + side / 2, 0, t / 2), (side, side, t)),
        ("basket_B", (front + t / 2, 0, t + bh / 2), (t, side, bh)),
        ("basket_C", ((front + t + back) / 2, left + t / 2, t + bh / 2), (side - t, t, bh)),
        ("basket_D_back", (back - t / 2, (left + t + bin_left) / 2, t + bh / 2), (t, bin_left - left - t, bh)),
        ("basket_D_right", ((front + t + bin_front) / 2, right - t / 2, t + bh / 2), (bin_front - front - t, t, bh)),
        ("bin_E_front", (bin_front + t / 2, (bin_left + right) / 2, t + oh / 2), (t, outer, oh)),
        ("bin_E_back", (back - t / 2, (bin_left + right) / 2, t + oh / 2), (t, outer, oh)),
        ("bin_F_left", ((bin_front + back) / 2, bin_left + t / 2, t + oh / 2), (outer - 2 * t, t, oh)),
        ("bin_F_right", ((bin_front + back) / 2, right - t / 2, t + oh / 2), (outer - 2 * t, t, oh)),
    ]
    return [{"name": name, "pos": pdf_to_world(cfg, p), "full_size": np.asarray(size)} for name, p, size in rows]


def add_board(spec, cfg: dict) -> None:
    import mujoco
    for p in parts(cfg):
        color = [0.93, 0.88, 0.76, 1] if p["name"] == "board_A" else [0.67, 0.31, 0.13, 1] if p["name"].startswith("bin_") else [0.14, 0.36, 0.38, 1]
        spec.worldbody.add_geom(name=p["name"], type=mujoco.mjtGeom.mjGEOM_BOX,
                               pos=p["pos"].tolist(), size=(p["full_size"] / 2).tolist(),
                               rgba=color, friction=[1, 0.005, 0.0001])


def corner_points(cfg: dict) -> np.ndarray:
    l = cfg["layout"]
    front, back = l["front_from_pan"], l["front_from_pan"] + l["board_side"]
    left, right = -l["board_side"] / 2, l["board_side"] / 2
    basket_top = l["board_thickness"] + l["basket_wall_above_board"]
    bin_top = l["board_thickness"] + l["bin_wall_above_board"]
    return np.array([pdf_to_world(cfg, p) for p in (
        (front, left, basket_top), (front, right, basket_top),
        (back, left, basket_top), (back, right, bin_top))])


def project_corners(model, data, cfg: dict) -> np.ndarray:
    """Pinhole projection, nominal PDF comparison only. Assumes no distortion."""
    camera = model.camera("external").id
    rotation = data.cam_xmat[camera].reshape(3, 3)
    local = (corner_points(cfg) - data.cam_xpos[camera]) @ rotation
    assert (local[:, 2] < 0).all(), "a reference corner is behind the camera"
    height, width = cfg["image_size"]
    focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[camera]) / 2))
    return np.column_stack((width / 2 + focal * local[:, 0] / -local[:, 2],
                            height / 2 - focal * local[:, 1] / -local[:, 2]))
