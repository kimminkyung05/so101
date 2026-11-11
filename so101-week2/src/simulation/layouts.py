"""Week-2 scene layouts (scenario setup only).

The fixed outlet (배출구) is cell C3, so no layout puts a cube there.
Layouts A and B use every colour in a *different* cell, so a planner that remembered
an old position would pick the wrong cube - perception must find the new one.
"""
from __future__ import annotations

from dataclasses import dataclass

from src import config


@dataclass(frozen=True)
class Layout:
    name: str
    description: str
    placements: dict          # object -> cell | (x, y) | (x, y, yaw)


LAYOUTS = {
    "A": Layout("A", "red A2, blue B1, green C2",
                {"red_box": "A2", "blue_box": "B1", "green_box": "C2"}),
    "B": Layout("B", "red C1, blue A3, green B2 (every colour moved)",
                {"red_box": "C1", "blue_box": "A3", "green_box": "B2"}),
    # E2: two blue candidates
    "E2": Layout("E2", "two blue cubes (A1, C1) + red B2",
                 {"blue_box": "A1", "blue_box_2": "C1", "red_box": "B2"}),
    # E3: green cube on the table but outside the 3x3 grid (y = +0.165 m, grid edge is +0.105 m)
    "E3": Layout("E3", "green outside the grid (x 0.20, y +0.165), red A1, blue B1",
                 {"green_box": (0.20, 0.165), "red_box": "A1", "blue_box": "B1"}),
}

assert all(config.OUTLET_CELL not in p.placements.values() for p in LAYOUTS.values())


def apply_layout(env, name: str) -> Layout:
    layout = LAYOUTS[name]
    env.reset(placements=layout.placements)
    return layout
