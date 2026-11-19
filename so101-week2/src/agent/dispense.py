"""Dispense decision: perception result -> executable TaskRequest, or a refusal / question.

Python is the authority. The model's reading (status / matching indices) can only make the
decision MORE conservative: if the model says not_found / ambiguous / unsupported we do not
execute, and if it says ok we still recount the candidates from the detections ourselves.
"""
from __future__ import annotations

from dataclasses import dataclass

from src import config
from src.agent.location import describe as loc_describe
from src.agent.location import matches as loc_matches
from src.robot.task_interface import TaskRequest
from src.vision.request_perception import PerceptionResult

COLOR_KO = {"red": "빨간", "blue": "파란", "green": "초록", "yellow": "노란", "purple": "보라",
            "orange": "주황", "white": "흰", "black": "검은"}


@dataclass
class DispenseDecision:
    ok: bool
    code: str                         # ok | not_found | ambiguous | out_of_workspace | unsupported | ...
    message: str                      # Korean message / question for the user
    request: TaskRequest | None = None
    candidates: list[dict] | None = None

    @property
    def needs_user(self) -> bool:
        return self.code == "ambiguous"

    def to_dict(self) -> dict:
        return {"ok": self.ok, "code": self.code, "message": self.message,
                "request": self.request.to_dict() if self.request else None, "candidates": self.candidates}


# Korean particle 과/와 after a grid label: depends on how the last character is read
_GWA_DIGITS = {"0": "과", "1": "과", "2": "와", "3": "과", "4": "와", "5": "와", "6": "과", "7": "과",
               "8": "과", "9": "와"}


def sorted_cells(cells) -> list[str]:
    """Grid reading order A1, B1, C1, A2 ... ; cells outside the grid last."""
    from src.simulation.grid_mapping import ALL_CELLS
    return [c or "격자 밖" for c in sorted(cells, key=lambda c: ALL_CELLS.index(c) if c in ALL_CELLS else 99)]


def join_korean(items: list[str]) -> str:
    """["A1", "C1"] -> "A1과 C1", ["A1", "B2", "C1"] -> "A1, B2, C1"."""
    if len(items) == 2:
        last = items[0][-1]
        return f"{items[0]}{_GWA_DIGITS.get(last, '과')} {items[1]}"
    return ", ".join(items)


def assign_ids(perc: PerceptionResult) -> list[str]:
    """Stable ids per detection: blue_1, blue_2, red_1 ... (order of the detections)."""
    counts, ids = {}, []
    for d in perc.detections:
        counts[d.color] = counts.get(d.color, 0) + 1
        ids.append(f"{d.color}_{counts[d.color]}")
    return ids


def decide(perc: PerceptionResult, reachable, outlet: str = config.OUTLET_CELL) -> DispenseDecision:
    r = perc.request
    ids = assign_ids(perc)
    if r.action != "dispense" or r.status == "unsupported" or not r.color:
        return DispenseDecision(False, "unsupported",
                                "어떤 색의 굿즈를 원하시는지 알려 주세요. (예: 파란 굿즈 뽑아줘)")
    ko = COLOR_KO.get(r.color, r.color)
    cands = [(i, d) for i, d in enumerate(perc.detections) if d.color == r.color]
    cand_info = [{"object_id": ids[i], "grid_cell": d.grid_cell,
                  "world_xy": [round(v, 4) for v in d.world_xy]} for i, d in cands]
    # not found: the model or Python sees no cube of that colour
    if not cands:
        return DispenseDecision(False, "not_found",
                                f"요청하신 {ko} 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요.", None, [])
    # the user named a location ("A1의 파란 굿즈", "왼쪽 위 ..."): keep only candidates there
    loc = getattr(r, "location", None)
    if loc:
        at = [(i, d) for i, d in cands if loc_matches(loc, d.grid_cell)]
        if not at:
            return DispenseDecision(False, "not_found",
                                    f"{loc_describe(loc)}에서 {ko} 굿즈를 찾을 수 없습니다. "
                                    f"다른 위치나 굿즈를 선택해 주세요.", None, cand_info)
        cands = at
        cand_info = [c for c in cand_info if loc_matches(loc, c["grid_cell"])]
    if r.status == "not_found":
        # the model judged it absent: stay conservative, same user wording
        return DispenseDecision(False, "not_found",
                                f"요청하신 {ko} 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요.", None, cand_info)
    # ambiguous: more than one candidate -> ask, never guess
    # the model's "ambiguous" is overruled only when the user's location leaves exactly one cube
    if len(cands) > 1 or (r.status == "ambiguous" and not loc):
        cells = join_korean(sorted_cells([c["grid_cell"] for c in cand_info]))
        return DispenseDecision(False, "ambiguous",
                                f"{ko} 굿즈가 {len(cands)}개 발견되었습니다. {cells} 중 어떤 굿즈를 원하시나요?",
                                None, cand_info)
    i, d = cands[0]
    if d.grid_cell is None:
        return DispenseDecision(False, "out_of_workspace",
                                "요청하신 굿즈가 로봇의 작업 범위 밖에 있어 이동할 수 없습니다.", None, cand_info)
    if d.grid_cell == outlet:
        return DispenseDecision(False, "already_in_outlet", f"요청하신 {ko} 굿즈는 이미 배출구에 있습니다.",
                                None, cand_info)
    occupied = [ids[j] for j, o in enumerate(perc.detections) if o.grid_cell == outlet]
    if occupied:
        return DispenseDecision(False, "outlet_occupied",
                                "배출구에 다른 굿즈가 있어 지금은 옮길 수 없습니다. 배출구를 비운 뒤 다시 요청해 주세요.",
                                None, cand_info)
    for cell in (d.grid_cell, outlet):
        ok, why = reachable(cell)
        if not ok:
            return DispenseDecision(False, "unreachable",
                                    f"{cell} 칸은 로봇이 닿을 수 없는 위치라 이동할 수 없습니다.", None,
                                    cand_info + [{"reachability": why}])
    req = TaskRequest("pick_and_place", ids[i], d.color, tuple(d.world_xy), d.grid_cell, outlet, d.yaw)
    return DispenseDecision(True, "ok", f"{ko} 굿즈({d.grid_cell})를 배출구({outlet})로 옮깁니다.", req, cand_info)
