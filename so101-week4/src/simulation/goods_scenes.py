"""Week-3 scenes. Grid centres: row 1 x=0.27, row 2 x=0.20, row 3 x=0.13; col A y=+0.07, B 0, C -0.07.
C3 (0.13, -0.07) is the outlet and stays free in every scene.

  baseline   3 cubes, one per cell (= week-2 layout A)
  crowded3   3 cubes in a row with 1 cm gaps (grasp axis must avoid the neighbours)
  crowded5   5 different shapes packed around B1/B2: cube, sphere, cylinder, capsule, scanned toy mesh
  occluded   target cube with a capsule lying ACROSS its top (partly hidden from the top camera)
  stacked5   5 goods with real contact: cube on cube, cylinder on cube, sphere and cube beside
  crowded20  20 goods on a 4 x 5 lattice (8-10 mm gaps) - extension, stability + perception only
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.simulation.goods import Good

CUBE_TOP = 0.030


@dataclass(frozen=True)
class Scene:
    name: str
    description: str
    goods: tuple
    tasks: tuple = ()              # (instruction, expected target id, note) for pick experiments
    extension: bool = False


def _crowded20() -> tuple:
    shapes = ("cube", "sphere", "cylinder")
    colors = ("red", "blue", "green", "orange", "purple", "pink")
    out, k = [], 0
    for x in (0.29, 0.25, 0.21, 0.17):
        for y in (0.084, 0.042, 0.0, -0.042, -0.084):
            s, c = shapes[k % 3], colors[k % 6]
            out.append(Good(f"g{k:02d}_{c}_{s}", s, c, x, y))
            k += 1
    return tuple(out)


SCENES = {
    "baseline": Scene("baseline", "3 cubes in separate cells (week-2 layout A)", (
        Good("red_cube", "cube", "red", 0.20, 0.07),
        Good("blue_cube", "cube", "blue", 0.27, 0.0),
        Good("green_cube", "cube", "green", 0.20, -0.07),
    ), tasks=(("파란 굿즈 뽑아줘.", "blue_cube", "normal"),)),
    "crowded3": Scene("crowded3", "3 cubes in a row along y with 1 cm gaps", (
        Good("red_cube", "cube", "red", 0.20, 0.04),
        Good("blue_cube", "cube", "blue", 0.20, 0.0),
        Good("green_cube", "cube", "green", 0.20, -0.04),
    ), tasks=(("파란 굿즈 뽑아줘.", "blue_cube", "middle cube: jaws must close along x"),)),
    "crowded5": Scene("crowded5", "5 different shapes packed around B1/B2 (incl. scanned toy mesh)", (
        Good("red_cube", "cube", "red", 0.215, 0.045),
        Good("orange_ball", "sphere", "orange", 0.262, 0.022),
        Good("purple_cyl", "cylinder", "purple", 0.262, -0.028),
        Good("pink_capsule", "capsule", "pink", 0.165, 0.035, yaw=np.pi / 2),
        Good("gray_shark", "mesh", "gray", 0.205, -0.02, mesh="shark"),
    ), tasks=(("보라색 원통 뽑아줘.", "purple_cyl", "cylinder"),
              ("주황 공 줘.", "orange_ball", "sphere"),
              ("분홍 캡슐 가져다줘.", "pink_capsule", "capsule (elongated grasp)"),
              ("회색 인형 뽑아줘.", "gray_shark", "scanned toy mesh"))),
    "occluded": Scene("occluded", "green target cube with a pink capsule lying across its top", (
        Good("green_cube", "cube", "green", 0.20, 0.0),
        Good("pink_capsule", "capsule", "pink", 0.20, 0.006, z=CUBE_TOP + 0.0121, yaw=0.0),
        Good("red_cube", "cube", "red", 0.27, 0.07),
        Good("blue_cube", "cube", "blue", 0.27, -0.07),
    ), tasks=(("초록 굿즈 뽑아줘.", "green_cube", "target under a capsule: needs multi-step"),)),
    "stacked5": Scene("stacked5", "cube on cube, cylinder on cube, sphere and cube beside", (
        Good("red_cube", "cube", "red", 0.20, 0.07),
        Good("blue_cube", "cube", "blue", 0.204, 0.072, z=CUBE_TOP + 0.0151),
        Good("green_cube", "cube", "green", 0.27, 0.0),
        Good("purple_cyl", "cylinder", "purple", 0.27, 0.0, z=CUBE_TOP + 0.0201),
        Good("orange_ball", "sphere", "orange", 0.20, -0.07),
    ), tasks=(("파란 굿즈 뽑아줘.", "blue_cube", "top of a stack (needs height)"),
              ("빨간 굿즈 뽑아줘.", "red_cube", "bottom of a stack: needs multi-step"))),
    "crowded20": Scene("crowded20", "20 goods on a 4x5 lattice (extension)", _crowded20(), extension=True),
}

MAIN_SCENES = ("baseline", "crowded3", "crowded5", "occluded", "stacked5")


def get(name: str) -> Scene:
    return SCENES[name]


_ = field
