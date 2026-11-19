"""3D goods catalog + runtime scene builder (MjSpec).

Every good is a free body with
  * a COLLISION geom  (primitive, group 3 = hidden, carries the mass and friction)
  * a separate VISUAL geom (same primitive, or a textured mesh; contype/conaffinity 0, no mass)
so visuals can be swapped (e.g. a scanned toy mesh) without changing the physics.

The registry entry (`object_info`) keeps: id, shape, colour, size, initial pose, resting half-height,
grasp height and grasp symmetry. The base scene (robot, table, grid, cameras, outlet) is the week-2
scene.xml with its four cubes removed, so nothing in the week-2 scene changes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from src import config

GOODS_DIR = config.PROJECT_ROOT / "models" / "goods"

# rgba per colour name (saturated colours that the OpenCV detector can separate; no yellow = robot colour)
COLORS = {
    "red": (0.9, 0.1, 0.1, 1), "blue": (0.1, 0.3, 0.9, 1), "green": (0.1, 0.75, 0.2, 1),
    # the scene lighting brightens colours ~2.8x and clips at 1.0, so new colours are chosen DARK enough that
    # their hue survives the clipping (measured in the top camera on OpenCV hue 0-179: red 0, orange 16, green 67, blue 106, purple 130, pink 158)
    "orange": (0.9, 0.28, 0.0, 1), "purple": (0.2, 0.05, 0.5, 1), "pink": (0.5, 0.05, 0.38, 1),
    "gray": (0.25, 0.25, 0.26, 1),
}
COLOR_KO = {"red": "빨간", "blue": "파란", "green": "초록", "orange": "주황", "purple": "보라", "pink": "분홍",
            "gray": "회색"}
SHAPE_KO = {"cube": "상자", "sphere": "공", "cylinder": "원통", "capsule": "캡슐", "mesh": "인형"}

# shape defaults: size (MuJoCo geom size), resting half-height, grasp height above the bottom, symmetry
SHAPES = {
    "cube": dict(size=(0.015, 0.015, 0.015), half_height=0.015, grasp_height=0.012, symmetry="box", mass=0.03),
    "sphere": dict(size=(0.016, 0, 0), half_height=0.016, grasp_height=0.016, symmetry="round", mass=0.025),
    "cylinder": dict(size=(0.015, 0.02, 0), half_height=0.02, grasp_height=0.014, symmetry="round", mass=0.03),
    # capsule lies on its side: local z axis (the long axis) is turned horizontal along `yaw`
    "capsule": dict(size=(0.012, 0.016, 0), half_height=0.012, grasp_height=0.012, symmetry="elongated",
                    mass=0.025),
}
GEOM_TYPE = {"cube": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
             "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}

# scanned toy (Google Scanned Objects, CC BY 4.0), see models/goods/gso_weisshai_shark/LICENSE.txt
MESH_ASSETS = {
    "shark": dict(dir="gso_weisshai_shark", scale=0.3,
                  # bbox of the original OBJ (m): min (-0.0733, -0.0851, 0), max (0.0704, 0.082, 0.0748)
                  bbox_min=(-0.0733, -0.0851, 0.0), bbox_max=(0.0704, 0.082, 0.0748), mass=0.03),
}

WEEK2_CUBES = ("red_box", "blue_box", "green_box", "blue_box_2")


@dataclass
class Good:
    id: str
    shape: str                      # cube | sphere | cylinder | capsule | mesh
    color: str
    x: float
    y: float
    z: float | None = None          # body centre height; None = resting on the table
    yaw: float = 0.0                # rad; for a capsule: direction of its long axis
    mesh: str | None = None         # MESH_ASSETS key when shape == "mesh"
    size: tuple | None = None       # override the shape default
    extra: dict = field(default_factory=dict)

    def info(self) -> dict:
        if self.shape == "mesh":
            a = MESH_ASSETS[self.mesh]
            ext = (np.array(a["bbox_max"]) - np.array(a["bbox_min"])) * a["scale"]
            half = (ext / 2).tolist()
            d = dict(size=tuple(half), half_height=half[2], grasp_height=min(0.011, half[2]), symmetry="box",
                     mass=a["mass"])
        else:
            d = dict(SHAPES[self.shape])
            if self.size:
                d["size"] = tuple(self.size)
        z = self.z if self.z is not None else d["half_height"]
        return {"id": self.id, "shape": self.shape, "color": self.color, "mesh": self.mesh,
                "size": [round(float(v), 4) for v in d["size"]], "half_height": d["half_height"],
                "grasp_height": d["grasp_height"], "symmetry": d["symmetry"], "mass": d["mass"],
                "initial_pose": {"xyz": [self.x, self.y, round(z, 4)], "yaw_deg": round(float(np.degrees(self.yaw)), 1)},
                "label_ko": f"{COLOR_KO.get(self.color, self.color)} {SHAPE_KO.get(self.shape, self.shape)}",
                **self.extra}


def _quat_yaw(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def body_quat(g: Good) -> np.ndarray:
    q = _quat_yaw(g.yaw)
    if g.shape == "capsule":                                  # lay the capsule axis (local z) along +x, then yaw
        q = _quat_mul(q, [np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
    return q


def build_scene(goods: list[Good]) -> tuple[mujoco.MjModel, dict]:
    """Week-2 scene minus its cubes, plus `goods`. Returns (model, object_info)."""
    spec = mujoco.MjSpec.from_file(str(config.SCENE_XML))
    for name in WEEK2_CUBES:
        spec.delete(spec.body(name))
    info = {}
    for g in goods:
        if g.id in info:
            raise ValueError(f"duplicate good id {g.id}")
        meta = g.info()
        z = meta["initial_pose"]["xyz"][2]
        body = spec.worldbody.add_body(name=g.id, pos=[g.x, g.y, z], quat=body_quat(g).tolist())
        body.add_freejoint(name=f"{g.id}_joint")
        rgba = list(COLORS.get(g.color, (0.7, 0.7, 0.7, 1)))
        common = dict(friction=[1.5, 0.01, 0.002], priority=2, solref=[0.01, 1])
        if g.shape == "mesh":
            a = MESH_ASSETS[g.mesh]
            half = np.array(meta["size"])
            d = GOODS_DIR / a["dir"]
            spec.add_mesh(name=f"{g.id}_mesh", file=str(d / "model.obj"), scale=[a["scale"]] * 3)
            centre = (np.array(a["bbox_min"]) + np.array(a["bbox_max"])) / 2 * a["scale"]
            if a.get("collision", "hull") == "box":
                # collision: bounding box of the scaled mesh (coarse: much bigger than a curved toy)
                body.add_geom(name=g.id, type=mujoco.mjtGeom.mjGEOM_BOX, size=half.tolist(), mass=meta["mass"],
                              group=3, condim=4, rgba=[1, 0, 0, 0.3], **common)
            else:
                # collision: CONVEX HULL of the same mesh (MuJoCo builds it), hidden group 3. A box around the
                # whole toy was ~2x wider than its visible body: the robot planned for the body it saw and
                # then hit the invisible box (week-3 live Gemini run), so the hull is the default.
                body.add_geom(name=g.id, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{g.id}_mesh",
                              pos=(-centre).tolist(), mass=meta["mass"], group=3, condim=4,
                              rgba=[1, 0, 0, 0.3], **common)
            # visual: textured mesh, origin shifted so the mesh centre sits at the body origin
            tex = f"{g.id}_tex"
            spec.add_texture(name=tex, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(d / "texture.png"))
            mat = spec.add_material(name=f"{g.id}_mat")
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
            body.add_geom(name=f"{g.id}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{g.id}_mesh",
                          material=f"{g.id}_mat", pos=(-centre).tolist(), contype=0, conaffinity=0, group=1,
                          mass=0)
        else:
            size = list(meta["size"]) + [0] * (3 - len(meta["size"]))
            gtype = GEOM_TYPE[g.shape]
            condim = 4 if g.shape == "cube" else 6           # 6 = rolling resistance (spheres/cylinders/capsules)
            body.add_geom(name=g.id, type=gtype, size=size, mass=meta["mass"], group=3, condim=condim,
                          rgba=[rgba[0], rgba[1], rgba[2], 0.4], **common)
            body.add_geom(name=f"{g.id}_visual", type=gtype, size=size, rgba=rgba, contype=0, conaffinity=0,
                          group=1, mass=0)
        meta["initial_quat"] = [round(float(v), 6) for v in body_quat(g)]
        info[g.id] = meta
    return spec.compile(), info


def make_env(goods: list[Good], **kw):
    from src.simulation.mujoco_env import MujocoEnv
    model, info = build_scene(goods)
    return MujocoEnv(model=model, object_info=info, default_active=tuple(info), **kw)


# ---------------------------------------------------------------------------- physical sanity of a scene
def stability_report(env, seconds: float = 2.0, max_shift: float = 0.005, max_tilt_deg: float = 5.0,
                     max_penetration: float = 0.0015) -> dict:
    """Let the scene settle and check: no object drifts / tips over / sinks into another one."""
    env.reset(settle_time=0.0)                      # back to the authored initial poses, nothing settled yet
    start = {n: (np.array(env.object_info[n]["initial_pose"]["xyz"], float),
                 np.array(env.object_info[n]["initial_quat"], float)) for n in env.active_objects}
    obj_bodies = {env.model.body(n).id for n in env.active_objects}
    worst_pen = 0.0
    for _ in range(int(seconds / env.model.opt.timestep)):
        env.step()
        for i in range(env.data.ncon):
            c = env.data.contact[i]
            if int(env.model.geom_bodyid[c.geom1]) in obj_bodies or int(env.model.geom_bodyid[c.geom2]) in obj_bodies:
                worst_pen = min(worst_pen, float(c.dist))
    per = {}
    for n, (p0, q0) in start.items():
        p1, q1 = env.data.body(n).xpos.copy(), env.data.body(n).xquat.copy()
        dq = np.zeros(3)
        mujoco.mju_subQuat(dq, q1, q0)
        per[n] = {"shift_mm": round(float(np.linalg.norm(p1 - p0)) * 1000, 2),
                  "tilt_change_deg": round(float(np.degrees(np.linalg.norm(dq[:2]))), 2),
                  "speed": round(float(np.linalg.norm(env.data.body(n).cvel[3:])), 4),
                  "z_mm": round(float(p1[2]) * 1000, 1)}
    ok = (all(v["shift_mm"] <= max_shift * 1000 and v["tilt_change_deg"] <= max_tilt_deg and v["speed"] < 0.005
              for v in per.values()) and worst_pen >= -max_penetration)
    return {"stable": ok, "settle_s": seconds, "max_penetration_mm": round(-worst_pen * 1000, 2),
            "objects": per}


def registry_table(env) -> list[dict]:
    """Current id / shape / colour / size / pose of every good (for reports)."""
    out = []
    for n in env.active_objects:
        meta = env.object_info[n]
        b = env.data.body(n)
        out.append({**{k: meta[k] for k in ("id", "shape", "color", "size", "label_ko")},
                    "position": [round(float(v), 4) for v in b.xpos],
                    "quat": [round(float(v), 4) for v in b.xquat]})
    return out


__all__ = ["Good", "build_scene", "make_env", "stability_report", "registry_table", "COLORS", "COLOR_KO",
           "SHAPE_KO", "asdict"]
