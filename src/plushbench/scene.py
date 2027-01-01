"""Tray + bin + RIGID plush-like dolls (stage A of proposal.md section 5) and the settled-scene generator."""
from __future__ import annotations

import mujoco
import numpy as np

from plushbench.config import CONFIG, ROOT
from plushbench.plush import DOLLS, add_doll
from plushbench.sim import Sim

# Dark values on purpose: the lighting brightens colours about 2.8x and clips at 1.
COLORS = {"brown": (0.22, 0.10, 0.04), "blue": (0.05, 0.14, 0.45), "pink": (0.50, 0.17, 0.27), "white": (0.42, 0.42, 0.40),
          "green": (0.06, 0.32, 0.08), "purple": (0.20, 0.06, 0.40), "red": (0.50, 0.04, 0.04), "orange": (0.55, 0.17, 0.02)}
COLOR_KO = {"brown": "갈색", "blue": "파란", "pink": "분홍", "white": "흰", "green": "초록", "purple": "보라", "red": "빨간",
            "orange": "주황"}
KIND_KO = {"bear": "곰", "rabbit": "토끼", "duck": "오리", "frog": "개구리", "cube": "상자"}
CATALOG = ["brown_bear", "blue_bear", "red_bear", "pink_rabbit", "white_rabbit", "purple_rabbit", "orange_duck",
           "white_duck", "blue_duck", "green_frog", "purple_frog", "orange_frog"]
PLUSH = CONFIG.get("dolls")                                # the vinish.dev models; without it (legacy) the primitive dolls below
if PLUSH:
    CATALOG = list(DOLLS)
DOLL_MASS = 0.03

_ELL, _SPH, _BOX = mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_BOX
_BLACK, _CREAM, _BEAK = (0.01, 0.01, 0.01), (0.40, 0.33, 0.24), (0.55, 0.30, 0.0)
# Collision shape (all dolls): body + head. Local +x = head, +z = face. (type, size, pos)
_SOLID = [(_ELL, (0.019, 0.0145, 0.013), (-0.008, 0, 0)), (_SPH, (0.013, 0, 0), (0.018, 0, 0))]


def _details(kind):
    """Visual-only parts: (type, size, pos, rgb or None for the doll colour)."""
    out = [(_SPH, (0.0018, 0, 0), (0.022, s * 0.005, 0.0115), _BLACK) for s in (-1, 1)]
    out += [(_SPH, (0.0055, 0, 0), (x, s * 0.0125, 0.002), None) for s in (-1, 1) for x in (0.002, -0.021)]
    if kind == "bear":
        out += [(_SPH, (0.0055, 0, 0), (0.027, s * 0.010, 0), None) for s in (-1, 1)]
        out += [(_ELL, (0.005, 0.006, 0.004), (0.016, 0, 0.011), _CREAM), (_ELL, (0.011, 0.009, 0.003), (-0.009, 0, 0.011), _CREAM)]
    elif kind == "rabbit":
        out += [(_ELL, (0.013, 0.0042, 0.003), (0.038, s * 0.006, 0), None) for s in (-1, 1)]
        out += [(_SPH, (0.002, 0, 0), (0.017, 0, 0.0125), (0.5, 0.1, 0.15))]
    elif kind == "duck":
        out += [(_ELL, (0.004, 0.008, 0.006), (0.016, 0, 0.013), _BEAK)]
        out += [(_ELL, (0.010, 0.004, 0.007), (-0.006, s * 0.0145, 0), None) for s in (-1, 1)]
    elif kind == "frog":
        out += [(_SPH, (0.005, 0, 0), (0.028, s * 0.007, 0.007), None) for s in (-1, 1)]
        out += [(_ELL, (0.0012, 0.008, 0.002), (0.014, 0, 0.0122), _BLACK)]
        out += [(_ELL, (0.012, 0.010, 0.003), (-0.009, 0, 0.011), (0.35, 0.42, 0.15))]
    return out


def describe(obj_id: str) -> tuple[str, str]:
    if PLUSH and obj_id in DOLLS:
        return DOLLS[obj_id][1:3]
    color, kind = obj_id.split("_")
    return f"{color} {kind}", f"{COLOR_KO[color]} {KIND_KO[kind]}"


def instruction(obj_id: str) -> dict:
    en, ko = describe(obj_id)
    return {"en": f"Pick up the {en} and drop it in the bin.", "ko": f"{ko}{'' if obj_id.endswith('cube') else ' 인형'}을 집어서 배출구에 놓아줘."}


def _add_box(spec, name, box):
    cx, cy = box["center"]
    hx, hy = box["half"]
    h, t = box["wall_height"] / 2, 0.002
    for k, (x, y, sx, sy) in enumerate(((cx - hx - t, cy, t, hy + 2 * t), (cx + hx + t, cy, t, hy + 2 * t),
                                        (cx, cy - hy - t, hx, t), (cx, cy + hy + t, hx, t))):
        spec.worldbody.add_geom(name=f"{name}_wall{k}", type=_BOX, pos=[x, y, h], size=[sx, sy, h], rgba=[0.16, 0.17, 0.2, 1])


def build_env(object_ids: list[str]) -> Sim:
    spec = mujoco.MjSpec.from_file(str(ROOT / "assets" / "scene.xml"))
    if CONFIG.get("layout", {}).get("kind") == "pdf_shared_board":
        from plushbench.real_layout import add_board
        add_board(spec, CONFIG)
    else:
        _add_box(spec, "tray", CONFIG["tray"])
        _add_box(spec, "bin", CONFIG["bin"])
    area = CONFIG["safe_area"]                             # painted mark, so an instruction can refer to it
    if area.get("enabled", True):
        spec.worldbody.add_geom(name="safe_area", type=_BOX, pos=[*area["center"], 0.0003], size=[*area["half"], 0.0003], rgba=[0.10, 0.28, 0.30, 1], contype=0, conaffinity=0)
    # fixed external camera: opposite the robot, sees tray and bin
    if "external_camera" in CONFIG:
        from plushbench.real_layout import pdf_to_world
        camera = CONFIG["external_camera"]
        pos = pdf_to_world(CONFIG, camera["pos_from_pan_forward_right_up"])
        spec.worldbody.add_camera(name="external", pos=pos.tolist(), xyaxes=camera["xyaxes"], fovy=camera["fovy"])
    else:
        spec.worldbody.add_camera(name="external", pos=[0.46, -0.06, 0.44], xyaxes=[0, 1, 0, -0.804, 0, 0.594], fovy=40)
    for i, oid in enumerate(object_ids):
        color, kind = oid.split("_")
        body = spec.worldbody.add_body(name=oid, pos=[0.2, 0, 0.05 + 0.05 * i])
        body.add_freejoint(name=f"{oid}_joint")
        contact = dict(condim=6, friction=[1.5, 0.01, 0.002], priority=2, solref=[0.01, 1])
        if PLUSH and kind != "cube":
            add_doll(spec, body, oid, PLUSH["length"], DOLL_MASS, contact)
            continue
        solid = [(_BOX, (0.015,) * 3, (0, 0, 0))] if kind == "cube" else _SOLID
        for k, (t, size, pos) in enumerate(solid):
            body.add_geom(name=f"{oid}_solid{k}", type=t, size=list(size), pos=list(pos), rgba=[*COLORS[color], 1],
                          mass=DOLL_MASS / len(solid), **contact)
        for t, size, pos, rgb in ([] if kind == "cube" else _details(kind)):
            body.add_geom(type=t, size=list(size), pos=list(pos), rgba=[*(rgb or COLORS[color]), 1], contype=0,
                          conaffinity=0, mass=0)
    return Sim(spec.compile(), list(object_ids))


def set_objects(sim: Sim, poses: dict[str, list[float]]) -> None:
    """Robot to HOME, objects to the stored poses at rest. No settling, so every reset is identical."""
    sim.reset()
    for n, q in poses.items():
        sim.object_qpos(n)[:] = q
    mujoco.mj_forward(sim.model, sim.data)


def inside(box: dict, xy, margin: float = 0.0) -> bool:
    return (box.get("enabled", True)
            and all(abs(xy[k] - box["center"][k]) <= box["half"][k] - margin for k in (0, 1))
            and not any(inside(cutout, xy, -margin) for cutout in box.get("exclude", [])))


def _stays(sim: Sim, ids: list[str]) -> bool:
    """A slow pile can pass the speed limit and still collapse later: load the poses like a reset does and wait."""
    poses = {n: sim.object_qpos(n).copy() for n in ids}
    set_objects(sim, poses)
    sim.step(int(3.0 / sim.model.opt.timestep))
    moved = max(np.linalg.norm(sim.object_qpos(n)[:3] - poses[n][:3]) for n in ids)
    set_objects(sim, poses)
    return moved < 0.003


def generate_scene(level: int, seed: int, objects: list[str] | None = None) -> dict:
    """Drop dolls into the tray, let them settle, store the settled poses."""
    tray, rng = CONFIG["tray"], np.random.default_rng(seed)
    n = CONFIG["levels"][str(level)]
    if dropped := isinstance(n, list):
        n = int(rng.integers(n[0], n[1] + 1))
    ids = objects or [str(s) for s in rng.choice(CATALOG, n, replace=False)]
    sim = build_env(ids)
    # half a doll from the walls, layers that do not start inside each other, separated dolls that do not touch
    margin, layer, apart, first = (PLUSH["length"] / 2, 0.7 * PLUSH["length"], PLUSH["length"], PLUSH["length"] / 3) if PLUSH else (0.03, 0.03, 0.06, 0.02)
    lo = np.array(tray["center"]) - np.array(tray["half"]) + margin
    hi = np.array(tray["center"]) + np.array(tray["half"]) - margin
    for _ in range(400 if dropped else 50):                 # a heap from one point often rolls apart or stays too high
        sim.reset()
        xy = rng.uniform(lo, hi, (len(ids), 2))
        for i in range(len(xy)):
            for _ in range(10000):
                if inside(tray, xy[i], margin=margin):
                    break
                xy[i] = rng.uniform(lo, hi)
            else:
                raise RuntimeError("the tray has no usable spawn region with the requested margin")
        while level == 2 and min(np.linalg.norm(a - b) for i, a in enumerate(xy) for b in xy[:i]) < apart:
            xy = rng.uniform(lo, hi, (len(ids), 2))
            if not all(inside(tray, p, margin=margin) for p in xy):
                # Keep invalid samples in the loop rather than accepting points in the bin cutout.
                xy[:] = lo
        if dropped:                                        # the last ones start above each other, within 20 mm
            k = min(len(ids), int(rng.integers(3, 7)))
            xy[-k:] = xy[-1] + rng.uniform(-0.02, 0.02, (k, 2))
        for i, oid in enumerate(ids):
            yaw = rng.uniform(-np.pi, np.pi)
            z = tray.get("floor_z", 0.0) + (first if level <= 2 else 0.03 + layer * i)
            sim.object_qpos(oid)[:] = [*xy[i], z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        sim.step(int(4.0 / sim.model.opt.timestep))
        bodies = [sim.data.body(o) for o in ids]
        if all(inside(tray, b.xpos) and b.xpos[2] < 0.08 and np.linalg.norm(b.cvel[3:]) < 0.01 for b in bodies) and (not PLUSH or _stays(sim, ids)):
            break
    else:
        raise RuntimeError(f"no settled scene for level {level} seed {seed}")
    poses = {o: [float(v) for v in sim.object_qpos(o)] for o in ids}
    return {"scene_id": f"L{level}_s{seed}", "level": level, "seed": seed, "objects": poses}
