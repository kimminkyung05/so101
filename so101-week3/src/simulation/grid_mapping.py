"""3x3 grid <-> robot world coordinates.

Layout (user / top-camera view, robot at the bottom of the image):

    A1 | B1 | C1     row 1 = far from the robot   (+x)
    A2 | B2 | C2
    A3 | B3 | C3     row 3 = near the robot       (-x)

    column A = left (+y), B = centre, C = right (-y)

Must stay consistent with the grid lines drawn in scene.xml.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

COLUMNS = ("A", "B", "C")
ROWS = (1, 2, 3)
ALL_CELLS = tuple(f"{c}{r}" for r in ROWS for c in COLUMNS)

_CELL_RE = re.compile(r"^\s*([ABCabc])\s*-?\s*([123])\s*$")


class InvalidGridCell(ValueError):
    pass


def normalize_cell(cell: str) -> str:
    """'a2' / ' A-2 ' -> 'A2'. Raises InvalidGridCell for anything else (e.g. 'D4')."""
    if not isinstance(cell, str):
        raise InvalidGridCell(f"grid cell must be a string, got {type(cell).__name__}")
    m = _CELL_RE.match(cell)
    if not m:
        raise InvalidGridCell(f"invalid grid cell '{cell}' (valid: {', '.join(ALL_CELLS)})")
    return f"{m.group(1).upper()}{m.group(2)}"


def is_valid_cell(cell: str) -> bool:
    try:
        normalize_cell(cell)
        return True
    except InvalidGridCell:
        return False


@dataclass(frozen=True)
class GridMap:
    center_x: float = 0.20
    center_y: float = 0.0
    cell_size: float = 0.07
    table_z: float = 0.0

    # ---- grid -> world ---------------------------------------------------
    def cell_center(self, cell: str, z: float | None = None) -> np.ndarray:
        cell = normalize_cell(cell)
        col = COLUMNS.index(cell[0])          # 0..2 (A..C)
        row = int(cell[1])                    # 1..3
        x = self.center_x + (2 - row) * self.cell_size      # row 1 -> +x
        y = self.center_y + (1 - col) * self.cell_size      # col A -> +y
        return np.array([x, y, self.table_z if z is None else z])

    # ---- world -> grid ---------------------------------------------------
    def world_to_cell(self, x: float, y: float) -> str | None:
        """Cell containing (x, y) or None if outside the 3x3 area."""
        row_f = 2 - (x - self.center_x) / self.cell_size     # continuous row index
        col_f = 1 - (y - self.center_y) / self.cell_size
        row = int(np.floor(row_f + 0.5))
        col = int(np.floor(col_f + 0.5))
        if row not in ROWS or col not in (0, 1, 2):
            return None
        return f"{COLUMNS[col]}{row}"

    def distance_to_cell_center(self, cell: str, x: float, y: float) -> float:
        c = self.cell_center(cell)
        return float(np.hypot(x - c[0], y - c[1]))

    def bounds(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) of the whole grid."""
        h = 1.5 * self.cell_size
        return (self.center_x - h, self.center_x + h, self.center_y - h, self.center_y + h)

    def describe(self) -> dict:
        return {c: [round(v, 3) for v in self.cell_center(c)[:2]] for c in ALL_CELLS}


DEFAULT_GRID = GridMap()
