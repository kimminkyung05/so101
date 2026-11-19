"""Location words in a request -> which grid cells the user means.

  "A1의 파란 굿즈 뽑아줘"        -> {"col": "A", "row": 1}          (explicit cell)
  "왼쪽 위 파란 굿즈 줘"          -> {"col": "A", "row": 1}
  "오른쪽에 있는 파란 굿즈"       -> {"col": "C"}                    (column only)
  "아래쪽 빨간 굿즈"              -> {"row": 3}
  "가운데 초록 상자"              -> {"col": "B", "row": 2}
  "파란 굿즈 뽑아줘"              -> None                            (no location)

Parsed deterministically from the user's text, so the Gemini and offline backends behave the same.
Grid convention (user view): A = left, C = right, row 1 = top/far, row 3 = bottom/near.
"""
from __future__ import annotations

import re

_CELL = re.compile(r"(?<![A-Za-z0-9])([A-Ca-c])\s*-?\s*([1-3])(?![0-9])")
_LEFT = re.compile(r"왼쪽|좌측|왼편|left", re.I)
_RIGHT = re.compile(r"오른쪽|우측|오른편|right", re.I)
_UP = re.compile(r"맨\s*위|위쪽|위에|위의|위\s|위$|상단|top|upper", re.I)
_DOWN = re.compile(r"맨\s*아래|아래쪽|아래에|아래의|아래\s|아래$|하단|bottom|lower", re.I)
_MID = re.compile(r"가운데|중앙|중간|center|centre|middle", re.I)


def parse_location(text: str) -> dict | None:
    if not text:
        return None
    m = _CELL.search(text)
    if m:
        return {"col": m.group(1).upper(), "row": int(m.group(2)), "text": m.group(0)}
    col = "A" if _LEFT.search(text) else ("C" if _RIGHT.search(text) else None)
    row = 1 if _UP.search(text) else (3 if _DOWN.search(text) else None)
    if _MID.search(text):
        if col is None and row is None:
            col, row = "B", 2              # "가운데" alone = the centre cell
        elif col is None:
            col = "B"                      # "위쪽 가운데" = B1
        elif row is None:
            row = 2                        # "왼쪽 가운데" = A2
    if col is None and row is None:
        return None
    out = {}
    if col:
        out["col"] = col
    if row:
        out["row"] = row
    out["text"] = describe(out)
    return out


def matches(location: dict | None, cell: str | None) -> bool:
    if location is None:
        return True
    if cell is None:
        return False
    if "col" in location and cell[0] != location["col"]:
        return False
    if "row" in location and int(cell[1]) != location["row"]:
        return False
    return True


def describe(location: dict) -> str:
    """Korean description for messages: {"col": "A", "row": 1} -> "A1", {"col": "C"} -> "오른쪽 열"."""
    if "col" in location and "row" in location:
        return f"{location['col']}{location['row']}"
    if "col" in location:
        return {"A": "왼쪽", "B": "가운데", "C": "오른쪽"}[location["col"]] + " 열"
    return {1: "위쪽", 2: "가운데", 3: "아래쪽"}[location["row"]] + " 줄"
