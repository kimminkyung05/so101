"""Object pose from an RGB-D top camera (week 3).

Week 2 projected every detection onto the plane z = 0.03 m (cube top). That breaks for objects of
other heights and for stacked objects (parallax + unknown grasp height). With a depth image we
back-project the object's pixels to 3D and estimate:

  top_z      highest visible surface (95th percentile of the object's points)
  centre xy  centroid of the top-surface points (no parallax error)
  shape      'round' -> 'sphere' or 'cylinder' by how flat the top is
  support_z  bottom of the object = top_z - catalogue height (0 = on the table, > 0 = stacked)
  xyz        object centre = (x, y, support_z + height / 2)
  tilt_deg   tilt of the top face (plane fit) - roll/pitch indicator
The catalogue (SHAPE_PRIORS) plays the role of a product database: nominal heights of known goods.
Only the camera images are used here, never the simulator state.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.vision.camera import PinholeCamera

# nominal full height, grasp height above the bottom, grasp symmetry (product catalogue prior)
SHAPE_PRIORS = {
    "cube": dict(height=0.030, grasp_height=0.012, symmetry="box"),
    "sphere": dict(height=0.032, grasp_height=0.016, symmetry="round"),
    "cylinder": dict(height=0.040, grasp_height=0.014, symmetry="round"),
    "capsule": dict(height=0.024, grasp_height=0.012, symmetry="elongated"),
    "round": dict(height=0.032, grasp_height=0.015, symmetry="round"),
    "toy": dict(height=None, grasp_height=0.011, symmetry="box"),       # height measured from depth
}
SHAPE_ALIASES = {"cube": "cube", "box": "cube", "block": "cube", "sphere": "sphere", "ball": "sphere",
                 "cylinder": "cylinder", "can": "cylinder", "cup": "cylinder", "capsule": "capsule",
                 "pill": "capsule", "round": "round", "toy": "toy", "figure": "toy", "figurine": "toy",
                 "shark": "toy", "doll": "toy", "animal": "toy", "plush": "toy", "mesh": "toy"}
TABLE_EPS = 0.004       # points higher than this above the table belong to objects


def normalize_shape(s) -> str | None:
    if not s:
        return None
    s = str(s).lower().strip()
    for word, canon in SHAPE_ALIASES.items():
        if word in s:
            return canon
    return None


def depth_to_points(depth: np.ndarray, camera: PinholeCamera) -> np.ndarray:
    """H x W x 3 world points for every pixel (MuJoCo depth = distance along the optical axis)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xc = (u - w / 2) / camera.f * depth
    yc = -(v - h / 2) / camera.f * depth
    pc = np.stack([xc, yc, -depth], axis=-1)
    return pc @ camera.rotation.T + camera.position


def object_mask(det, depth_pts: np.ndarray, camera: PinholeCamera, rgb=None, exclude=None) -> np.ndarray:
    """Pixels of the object, best evidence first:
      1. its colour blob (OpenCV contour)
      2. its colour inside its box - also a small visible sliver of a mostly hidden object
      3. depth foreground inside its box minus pixels claimed by other detections (colourless goods)"""
    h, w = depth_pts.shape[:2]
    fg = depth_pts[..., 2] > TABLE_EPS
    mask = np.zeros((h, w), np.uint8)
    blob = getattr(det, "blob", None)
    if blob is not None and getattr(blob, "contour", None) is not None:
        cv2.drawContours(mask, [blob.contour], -1, 255, -1)
        return (mask > 0) & fg
    if not det.box_2d:
        return mask > 0
    y0, x0, y1, x1 = det.box_2d
    u0, v0 = camera.normalized_to_pixel(x0, y0)
    u1, v1 = camera.normalized_to_pixel(x1, y1)
    box = np.zeros((h, w), bool)
    box[max(0, int(v0)):min(h, int(v1) + 1), max(0, int(u0)):min(w, int(u1) + 1)] = True
    from src.vision.color_detector import HSV_RANGES, color_mask
    if rgb is not None and det.color in HSV_RANGES:
        col = (color_mask(rgb, det.color) > 0) & box & fg
        if col.sum() >= 15:
            return col
    m = box & fg
    if exclude is not None:
        m &= ~exclude
    return m


def estimate_pose(det, depth_pts: np.ndarray, camera: PinholeCamera, grid, rgb=None, exclude=None) -> dict:
    m = object_mask(det, depth_pts, camera, rgb, exclude)
    pts = depth_pts[m]
    plane_xy = list(det.world_xy) if det.world_xy is not None else None
    if len(pts) < 15:
        return {"ok": False, "reason": f"too few object pixels with depth ({len(pts)})"}
    z = pts[:, 2]
    top_z = float(np.percentile(z, 95))
    top = pts[z >= top_z - 0.003]
    cx, cy = float(top[:, 0].mean()), float(top[:, 1].mean())
    flat_frac = float(np.mean(z >= top_z - 0.002))
    shape = normalize_shape(det.shape) or "cube"
    if shape == "round":
        shape = "cylinder" if flat_frac > 0.45 else "sphere"
    prior = SHAPE_PRIORS.get(shape, SHAPE_PRIORS["cube"])
    height = prior["height"] if prior["height"] is not None else top_z
    support = top_z - height
    if support < 0.006:                       # within tolerance of the table
        support, height = 0.0, (top_z if prior["height"] is None else height)
    tilt = None
    if len(top) >= 20 and shape in ("cube", "cylinder"):
        c = top - top.mean(0)
        normal = np.linalg.svd(c, full_matrices=False)[2][-1]
        tilt = float(np.degrees(np.arccos(min(1.0, abs(normal[2])))))
    det.plane_xy = [round(v, 4) for v in plane_xy] if plane_xy else None
    det.world_xy = (cx, cy)
    det.grid_cell = grid.world_to_cell(cx, cy)
    det.shape = shape
    det.top_z, det.support_z, det.tilt_deg = top_z, support, tilt
    det.xyz = [round(cx, 4), round(cy, 4), round(support + height / 2, 4)]
    det.pose_source = "depth"
    footprint = None
    if shape == "toy":
        # irregular toy: principal axes of its footprint -> yaw of the long axis + extents (jaws close across
        # the SHORT side, see grasp_params)
        xy = pts[:, :2] - pts[:, :2].mean(0)
        evals, evecs = np.linalg.eigh(np.cov(xy.T))
        long_axis = evecs[:, np.argmax(evals)]
        proj_l, proj_s = xy @ long_axis, xy @ evecs[:, np.argmin(evals)]
        footprint = [float(np.percentile(proj_l, 98) - np.percentile(proj_l, 2)),
                     float(np.percentile(proj_s, 98) - np.percentile(proj_s, 2))]
        det.yaw = float((np.arctan2(long_axis[1], long_axis[0]) + np.pi / 2) % np.pi - np.pi / 2)
    det.footprint = footprint
    return {"ok": True, "points": int(len(pts)), "flat_fraction": round(flat_frac, 2), "height": round(height, 4),
            "footprint_m": None if footprint is None else [round(v, 4) for v in footprint]}


def enrich_detections(dets, depth: np.ndarray, camera: PinholeCamera, grid, rgb=None) -> list[dict]:
    """Update every detection in place with its depth-based pose; returns per-detection notes.
    `rgb` (optional) lets objects without a blob use their own colour pixels instead of the whole box."""
    pts = depth_to_points(depth, camera)
    claimed = np.zeros(depth.shape, bool)                 # pixels that belong to colour-identified objects
    for d in dets:
        if getattr(d, "blob", None) is not None or (rgb is not None and d.color != "gray"):
            claimed |= object_mask(d, pts, camera, rgb)
    notes = []
    for d in dets:
        own = object_mask(d, pts, camera, rgb)
        notes.append(estimate_pose(d, pts, camera, grid, rgb, exclude=claimed & ~own))
    return notes


def grasp_params(det) -> dict:
    """Grasp parameters for the controller from the detection (shape prior + estimated pose)."""
    shape = normalize_shape(det.shape) or "cube"
    prior = SHAPE_PRIORS.get(shape, SHAPE_PRIORS["cube"])
    support = det.support_z or 0.0
    if det.xyz is not None:
        centre_z = det.xyz[2]
        half = centre_z - support
    else:                                      # week-2 behaviour: assume a cube on the table
        half = (prior["height"] or 0.03) / 2
        centre_z = support + half
    gh = prior["grasp_height"]
    symmetry = prior["symmetry"]
    width = None                                # size across the jaws
    if prior["height"] is None:                # toy: grasp a bit below half its measured height
        gh = min(gh, max(0.006, half))
        fp = getattr(det, "footprint", None)
        if fp:
            width = fp[1]
            if fp[0] > 1.08 * fp[1]:
                symmetry = "elongated"         # close across the short side (yaw = long axis)
    return {"shape": shape, "centre_z": round(centre_z, 4), "half_height": round(half, 4),
            "grasp_height": gh, "symmetry": symmetry, "support_z": round(support, 4),
            "width_across_jaws": None if width is None else round(width, 4)}
