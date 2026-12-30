"""The 12 plush models of vinish.dev (assets/vinish_plush): mesh and colours for the cameras, ellipsoids for the physics."""
from __future__ import annotations

import json
import struct
from functools import lru_cache

import cv2
import mujoco
import numpy as np

from plushbench.config import ROOT

FOLDER = ROOT / "assets" / "vinish_plush"
# id: (file, English, Korean, model axes that become the body's x and z). In the files y is up and z is the front.
# Body x = long side. Sitting dolls lie on their back (face up), the others stand on their feet.
_LYING, _STANDING = ("y", "z"), ("z", "y")
DOLLS = {
    "brown_bear": ("patchwork-teddy-bear", "brown bear", "갈색 곰", _LYING),
    "beige_bear": ("giant-teddy-bear", "beige bear with a red heart", "빨간 하트를 든 베이지색 곰", _LYING),
    "white_panda": ("panda-plush", "panda", "판다", _LYING),
    "purple_rabbit": ("bunny-plush", "purple rabbit", "보라 토끼", _LYING),
    "gray_elephant": ("elephant-plush", "gray elephant", "회색 코끼리", _STANDING),
    "white_unicorn": ("unicorn-plush", "white unicorn", "흰 유니콘", _STANDING),
    "green_dinosaur": ("dinosaur-plush", "green dinosaur", "초록 공룡", _STANDING),
    "purple_octopus": ("octopus-plush", "purple octopus", "보라 문어", _STANDING),
    "blue_whale": ("whale-plush", "blue whale", "파란 고래", _STANDING),
    "orange_fox": ("fox-plush", "orange fox", "주황 여우", _LYING),
    "black_penguin": ("penguin-plush", "black penguin", "검은 펭귄", _LYING),
    "gray_cat": ("sleepy-cat-plush", "gray cat", "회색 고양이", _STANDING),
}
_TEXELS = 160                                               # colour image per doll, one pixel per triangle (at most 160 * 160)


@lru_cache(maxsize=None)
def load(obj_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(corners [triangle, 3, xyz], normals, sRGB colour of each triangle), longest side 1, in body axes."""
    raw = (FOLDER / f"{DOLLS[obj_id][0]}.glb").read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    doc, data = json.loads(raw[20:20 + n]), raw[28 + n:]

    def array(i):
        a, v = doc["accessors"][i], doc["bufferViews"][doc["accessors"][i]["bufferView"]]
        width, dtype = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]], {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        step = np.dtype(dtype).itemsize * width
        return np.ndarray((a["count"], width), dtype, data, v.get("byteOffset", 0) + a.get("byteOffset", 0), (v.get("byteStride", step), np.dtype(dtype).itemsize))

    corners, normals, colors = [], [], []
    for p in doc["meshes"][0]["primitives"]:
        tri, at = array(p["indices"]).reshape(-1, 3), p["attributes"]
        corners.append(array(at["POSITION"])[tri])
        normals.append(array(at["NORMAL"])[tri])
        look = doc["materials"][p["material"]].get("pbrMetallicRoughness", {})
        if "baseColorTexture" in look:
            v = doc["bufferViews"][doc["images"][doc["textures"][look["baseColorTexture"]["index"]]["source"]]["bufferView"]]
            image = cv2.imdecode(np.frombuffer(data, np.uint8, v["byteLength"], v.get("byteOffset", 0)), cv2.IMREAD_COLOR)[..., ::-1]
            h, w = image.shape[:2]
            uv = array(at["TEXCOORD_0"])[tri].mean(1) % 1
            colors.append(image[(uv[:, 1] * h).astype(int) % h, (uv[:, 0] * w).astype(int) % w])
        else:
            linear = np.array(look.get("baseColorFactor", [1, 1, 1, 1])[:3])
            colors.append(np.tile(np.round(255 * linear ** (1 / 2.2)).astype(np.uint8), (len(tri), 1)))
    x, z = (np.eye(3)["xyz".index(a)] for a in DOLLS[obj_id][3])
    turn = np.array([x, np.cross(z, x), z])
    corners, normals, colors = np.concatenate(corners) @ turn.T, np.concatenate(normals) @ turn.T, np.concatenate(colors)
    return corners / np.ptp(corners.reshape(-1, 3), axis=0).max(), normals, colors


@lru_cache(maxsize=None)
def _solids() -> dict:
    return json.loads((FOLDER / "collision.json").read_text(encoding="utf-8"))


def add_doll(spec: mujoco.MjSpec, body, obj_id: str, length: float, mass: float, contact: dict) -> None:
    """The mesh is only seen; contacts and mass belong to the ellipsoids fitted by scripts/fit_plush.py. The body origin is their centre of mass."""
    solid = _solids()[obj_id]
    volume = sum(np.prod(e["size"]) for e in solid["ellipsoids"])
    for k, e in enumerate(solid["ellipsoids"]):
        body.add_geom(name=f"{obj_id}_solid{k}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=np.array(e["size"]) * length, pos=np.array(e["pos"]) * length,
                      quat=e["quat"], mass=mass * np.prod(e["size"]) / volume, group=3, **contact)
    corners, normals, colors = load(obj_id)
    n = len(corners)
    pixels = np.zeros((_TEXELS * _TEXELS, 3), np.uint8)
    pixels[:n] = colors
    uv = np.stack([np.arange(n) % _TEXELS + 0.5, np.arange(n) // _TEXELS + 0.5], 1) / _TEXELS
    spec.add_texture(name=obj_id, type=mujoco.mjtTexture.mjTEXTURE_2D, width=_TEXELS, height=_TEXELS, nchannel=3, data=pixels.ravel())
    material = spec.add_material(name=obj_id, specular=0.05, shininess=0.1)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = obj_id
    flat = np.arange(3 * n)
    spec.add_mesh(name=obj_id, uservert=((corners.reshape(-1, 3) - solid["center"]) * length).ravel(), usernormal=normals.ravel(), usertexcoord=np.repeat(uv, 3, 0).ravel(),
                  userface=flat, userfacenormal=flat, userfacetexcoord=flat, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=obj_id, material=obj_id, contype=0, conaffinity=0, mass=0)
