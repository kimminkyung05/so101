"""Week 4: perception-based scene model for the REAL arm's collision checking.

The MuJoCo controller plans against the simulator state, so it "knows" every object. The real
controller cannot: until now its KinematicModel parked all objects far away and only predicted
table/self collisions, so in crowded scenes it planned straight through neighbouring goods
(week-3 scenes with the real stack: 2/9 vs 7/9 with the MuJoCo controller).

Here every DETECTED object except the target becomes a static collision shape, built only from
what the camera reported (centre, height, yaw, shape class, footprint) plus the catalogue prior of
its shape, inflated by a safety margin for perception error. An object that rests on something
(support_z > 0) also gets a support column below it - the hidden object it is standing on.

Obstacle dicts are plain JSON (they travel inside TaskRequest.obstacles):
    {"name": "obs_purple_1", "source_id": "purple_1", "kind": "box"|"cylinder",
     "pos": [x, y, z], "yaw": rad, "half": [hx, hy, hz]}      # cylinder: half = [r, r, hz]
"""
from __future__ import annotations

import numpy as np

OBSTACLE_PREFIX = "obs_"
SUPPORT_SUFFIX = "_support"
INFLATE = 0.002          # m added to every half-extent (perception error margin)

# footprint priors (half-extents in the horizontal plane) per shape class, from the goods catalogue
_FOOTPRINT = {
    "cube": ("box", 0.015, 0.015),
    "sphere": ("cylinder", 0.016, 0.016),
    "cylinder": ("cylinder", 0.015, 0.015),
    "round": ("cylinder", 0.016, 0.016),
    "capsule": ("box", 0.028, 0.012),       # lying capsule: long axis along the detection yaw
    "toy": ("box", 0.025, 0.012),
}


def _shape_of(det) -> str:
    from src.vision.pose3d import normalize_shape
    return normalize_shape(getattr(det, "shape", None)) or "cube"


def _obstacle_from(det, det_id: str) -> list[dict]:
    from src.vision.pose3d import grasp_params
    shape = _shape_of(det)
    kind, hx, hy = _FOOTPRINT.get(shape, _FOOTPRINT["cube"])
    fp = getattr(det, "footprint", None)
    if fp and shape == "toy":                       # measured (long, short) full lengths from depth PCA
        hx, hy = fp[0] / 2, fp[1] / 2
    g = grasp_params(det)
    centre_z, half_h, support = g["centre_z"], g["half_height"], g["support_z"]
    x, y = (det.xyz[:2] if getattr(det, "xyz", None) is not None else det.world_xy)
    yaw = float(det.yaw or 0.0)
    out = [{"name": OBSTACLE_PREFIX + det_id, "source_id": det_id, "kind": kind,
            "pos": [round(float(x), 4), round(float(y), 4), round(float(centre_z), 4)],
            "yaw": round(yaw, 4),
            "half": [round(hx + INFLATE, 4), round(hy + INFLATE, 4), round(max(half_h, 0.005) + INFLATE, 4)]}]
    out.extend(support_column(det, det_id))
    return out


def support_column(det, det_id: str) -> list[dict]:
    """The (possibly hidden) object under a stacked detection: a column from the table to support_z."""
    from src.vision.pose3d import grasp_params
    support = grasp_params(det)["support_z"]
    if support <= 0.01:
        return []
    x, y = (det.xyz[:2] if getattr(det, "xyz", None) is not None else det.world_xy)
    h = support / 2
    return [{"name": OBSTACLE_PREFIX + det_id + SUPPORT_SUFFIX, "source_id": det_id, "kind": "box",
             "pos": [round(float(x), 4), round(float(y), 4), round(h, 4)], "yaw": round(float(det.yaw or 0.0), 4),
             "half": [0.015 + INFLATE, 0.015 + INFLATE, round(h - 0.0005, 4)]}]   # 0.5 mm off the table


def obstacles_from_detections(detections, ids, target_index: int | None) -> list[dict]:
    """All detections except the target -> obstacles; the target only contributes its support column."""
    out: list[dict] = []
    for k, (d, i) in enumerate(zip(detections, ids)):
        if k == target_index:
            out.extend(support_column(d, i))
        else:
            out.extend(_obstacle_from(d, i))
    return out


def source_of(body_name: str) -> str | None:
    """'obs_purple_1' / 'obs_pink_1_support' -> 'purple_1' / 'pink_1' (detection id), else None."""
    if not body_name.startswith(OBSTACLE_PREFIX):
        return None
    s = body_name[len(OBSTACLE_PREFIX):]
    return s[: -len(SUPPORT_SUFFIX)] if s.endswith(SUPPORT_SUFFIX) else s


def add_obstacles_to_spec(spec, obstacles: list[dict]) -> None:
    """Static (welded) collision geoms in an MjSpec; they never render (group 4) or move."""
    import mujoco
    for o in obstacles:
        c, s = np.cos(o["yaw"] / 2), np.sin(o["yaw"] / 2)
        body = spec.worldbody.add_body(name=o["name"], pos=o["pos"], quat=[c, 0, 0, s])
        hx, hy, hz = o["half"]
        if o["kind"] == "cylinder":
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[hx, hz, 0], group=4,
                          contype=1, conaffinity=1, rgba=[1, 0.5, 0, 0.3])
        else:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], group=4,
                          contype=1, conaffinity=1, rgba=[1, 0.5, 0, 0.3])
