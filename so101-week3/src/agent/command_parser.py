"""Natural language -> validated pick & place command.

Gemini (or the offline rule-based parser) proposes a structured command; this module's
`validate_command` is the authority that decides whether it may be executed. A command is
only executable when the object exists, is unambiguous, its observed cell matches, and the
target cell is valid, free and reachable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from src.agent.gemini_client import extract_json, generate
from src.simulation.grid_mapping import ALL_CELLS, InvalidGridCell, normalize_cell

ALLOWED_ACTIONS = ("pick_and_place",)
STATUSES = ("ok", "ambiguous", "not_found", "invalid_target", "unsupported")

# Named locations used in demo commands. "배출구" (outlet) is mapped to C3 for the simulator demo:
# this is a project assumption and should be changed to match the physical setup.
NAMED_LOCATIONS = {"배출구": "C3", "outlet": "C3"}


@dataclass
class SceneObject:
    object_id: str
    color: str
    grid_cell: str | None
    shape: str = "box"


@dataclass
class TaskCommand:
    action: str
    object: str | None
    source_grid: str | None
    target_grid: str | None
    object_color: str | None = None
    status: str = "ok"
    reason: str = ""

    def to_dict(self) -> dict:
        return {"action": self.action, "object": self.object, "source_grid": self.source_grid,
                "target_grid": self.target_grid}


@dataclass
class ValidationResult:
    ok: bool
    command: TaskCommand | None
    errors: list[str] = field(default_factory=list)
    error_code: str | None = None          # not_found / ambiguous / invalid_target / ...
    clarification: str | None = None       # question to ask the user when not executable

    def to_dict(self) -> dict:
        return {"ok": self.ok, "command": self.command.to_dict() if self.command else None,
                "errors": self.errors, "error_code": self.error_code, "clarification": self.clarification}


class CommandSchemaError(ValueError):
    pass


# ---------------------------------------------------------------------------- schema
def command_from_json(data) -> TaskCommand:
    """Strict schema check of the model output (types, allowed values). Raises CommandSchemaError."""
    if not isinstance(data, dict):
        raise CommandSchemaError(f"expected a JSON object, got {type(data).__name__}")
    for key in ("action", "status"):
        if key not in data:
            raise CommandSchemaError(f"missing key '{key}'")
    action = data["action"]
    status = data["status"]
    if status not in STATUSES:
        raise CommandSchemaError(f"invalid status '{status}'")
    if status == "ok" and action not in ALLOWED_ACTIONS:
        raise CommandSchemaError(f"unsupported action '{action}'")
    for key in ("object", "source_grid", "target_grid", "object_color", "reason"):
        v = data.get(key)
        if v is not None and not isinstance(v, str):
            raise CommandSchemaError(f"'{key}' must be a string or null")
    return TaskCommand(action=str(action), object=data.get("object"), source_grid=data.get("source_grid"),
                       target_grid=data.get("target_grid"), object_color=data.get("object_color"),
                       status=status, reason=data.get("reason") or "")


# ---------------------------------------------------------------------------- validation
def validate_command(cmd: TaskCommand, scene: list[SceneObject],
                     reachable: Callable[[str], tuple[bool, str]] | None = None) -> ValidationResult:
    def fail(code, msg, question=None):
        return ValidationResult(False, cmd, [msg], code, question or msg)

    if cmd.status != "ok":
        return fail(cmd.status, f"parser reported '{cmd.status}': {cmd.reason}")
    if cmd.action not in ALLOWED_ACTIONS:
        return fail("unsupported", f"unsupported action '{cmd.action}'")

    # target
    if cmd.target_grid is None:
        return fail("invalid_target", "no target cell given", "어느 칸으로 옮길까요? (A1~C3)")
    try:
        target = normalize_cell(cmd.target_grid)
    except InvalidGridCell as e:
        return fail("invalid_target", str(e), f"'{cmd.target_grid}'는 없는 칸입니다. A1~C3 중에서 골라 주세요.")

    # object resolution against the *observed* scene
    cands = scene
    if cmd.object:
        by_id = [o for o in scene if o.object_id == cmd.object]
        if by_id:
            cands = by_id
        elif cmd.object_color is None:
            # tolerate "red_box"-style names that are not exact ids
            col = cmd.object.split("_")[0].lower()
            cands = [o for o in scene if o.color == col]
    if cmd.object_color:
        cands = [o for o in cands if o.color == cmd.object_color.lower()]
    source = None
    if cmd.source_grid:
        try:
            source = normalize_cell(cmd.source_grid)
        except InvalidGridCell as e:
            return fail("invalid_source", str(e))
        cands_at = [o for o in cands if o.grid_cell == source]
        if not cands_at:
            if cands:
                where = ", ".join(f"{o.object_id}@{o.grid_cell}" for o in cands)
                return fail("source_mismatch", f"no matching object in {source} (observed: {where})",
                            f"{source}에는 해당 물체가 없습니다. 관측된 위치: {where}")
            return fail("not_found", f"no object in {source}")
        cands = cands_at
    if not cands:
        desc = cmd.object_color or cmd.object or "object"
        return fail("not_found", f"requested object '{desc}' not found in the scene",
                    f"요청한 물체({desc})를 작업 공간에서 찾을 수 없습니다.")
    if len(cands) > 1:
        where = ", ".join(f"{o.object_id}@{o.grid_cell}" for o in cands)
        return fail("ambiguous", f"ambiguous object: {where}", f"어느 물체를 말씀하시는 건가요? 후보: {where}")
    obj = cands[0]
    if obj.grid_cell is None:
        return fail("out_of_workspace", f"{obj.object_id} is outside the grid")

    if obj.grid_cell == target:
        return fail("already_there", f"{obj.object_id} is already in {target}")
    occupied = [o for o in scene if o.grid_cell == target and o.object_id != obj.object_id]
    if occupied:
        return fail("target_occupied", f"target {target} is occupied by {occupied[0].object_id}",
                    f"{target} 칸에 이미 {occupied[0].object_id}가 있습니다. 다른 칸을 지정해 주세요.")
    if reachable is not None:
        for cell in (obj.grid_cell, target):
            ok, why = reachable(cell)
            if not ok:
                return fail("unreachable", f"{cell} is not reachable: {why}")

    resolved = TaskCommand("pick_and_place", obj.object_id, obj.grid_cell, target, obj.color)
    return ValidationResult(True, resolved)


# ---------------------------------------------------------------------------- Gemini parser
PARSE_PROMPT = """You convert a user's Korean or English instruction for a tabletop robot arm into JSON.

Workspace: a 3x3 grid, as seen by the user (robot at the bottom):
  A1 | B1 | C1    row 1 = top / far   (위, 맨 위, 위쪽)
  A2 | B2 | C2    row 2 = middle      (가운데, 중간)
  A3 | B3 | C3    row 3 = bottom/near (아래, 맨 아래, 아래쪽)
  column A = left (왼쪽), B = centre (가운데), C = right (오른쪽).
  Examples: "오른쪽 맨 위" = C1, "왼쪽 가운데" = A2, "오른쪽 아래" = C3, "가운데" (alone) = B2.
Named locations: {named}

Objects currently observed by the camera (object_id, color, grid cell):
{objects}

Rules:
- Choose the object ONLY from the observed list. Use positional words ("맨 왼쪽", "A2에 있는")
  together with the colour to pick it. "맨 왼쪽에 있는 X" means the X in the left-most column.
- If no observed object matches -> status "not_found".
- If more than one object matches and the instruction does not disambiguate -> status "ambiguous".
- If the destination is not one of A1..C3 or a named location -> status "invalid_target".
- If the request is not a pick-and-place -> status "unsupported".
- Never invent objects or cells.

Return ONLY this JSON object:
{{"action": "pick_and_place", "object": <object_id or null>, "object_color": <color or null>,
  "source_grid": <cell or null>, "target_grid": <cell string as written/derived, or null>,
  "status": "ok" | "ambiguous" | "not_found" | "invalid_target" | "unsupported",
  "reason": <short explanation>}}

Instruction: {instruction}"""


def scene_to_text(scene: list[SceneObject]) -> str:
    if not scene:
        return "(no objects observed)"
    return "\n".join(f"- {o.object_id}, {o.color}, {o.grid_cell}" for o in scene)


class GeminiCommandParser:
    def __init__(self, client):
        self.client = client
        self.last_raw: str | None = None

    def parse(self, instruction: str, scene: list[SceneObject]) -> TaskCommand:
        from google.genai import types
        prompt = PARSE_PROMPT.format(named=NAMED_LOCATIONS, objects=scene_to_text(scene), instruction=instruction)
        resp = generate(self.client, prompt, config_kwargs=dict(
            temperature=0.0, response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_level="low")))
        self.last_raw = resp.text
        cmd = command_from_json(extract_json(resp.text))
        if cmd.target_grid in NAMED_LOCATIONS:
            cmd.target_grid = NAMED_LOCATIONS[cmd.target_grid]
        return cmd


# ---------------------------------------------------------------------------- offline parser
_COLOR_WORDS = {"red": ("빨간", "빨강", "붉은", "red"), "blue": ("파란", "파랑", "blue"),
                "green": ("초록", "녹색", "green"), "yellow": ("노란", "노랑", "yellow")}
_COL_WORDS = (("A", ("왼쪽", "좌측", "left")), ("C", ("오른쪽", "우측", "right")))
_ROW_WORDS = ((1, ("위", "상단", "top", "upper")), (3, ("아래", "하단", "bottom", "lower")))
_CELL_TOKEN = re.compile(r"(?<![A-Za-z])([A-Ca-c][1-3]|[D-Zd-z][0-9]+|[A-Ca-c][04-9])(?![0-9])")


def _phrase_cell(text: str) -> tuple[str | None, int | None, bool]:
    """Column letter, row number and whether 'centre' was mentioned in a Korean/English phrase."""
    col = next((c for c, ws in _COL_WORDS if any(w in text for w in ws)), None)
    row = next((r for r, ws in _ROW_WORDS if any(w in text for w in ws)), None)
    centre = any(w in text for w in ("가운데", "중앙", "중간", "center", "centre", "middle"))
    return col, row, centre


class RuleBasedCommandParser:
    """Deterministic fallback (no API). Covers the demo phrasings; anything unclear -> not ok."""

    def parse(self, instruction: str, scene: list[SceneObject]) -> TaskCommand:
        text = instruction.strip()
        # split into object part / destination part on the object particle 을/를
        m = re.search(r"(을|를)\s", text)
        obj_part, dst_part = (text[:m.start()], text[m.end():]) if m else (text, "")

        color = next((c for c, ws in _COLOR_WORDS.items() if any(w in obj_part for w in ws)), None)
        src_tokens = _CELL_TOKEN.findall(obj_part)
        dst_tokens = _CELL_TOKEN.findall(dst_part)
        source = src_tokens[0].upper() if src_tokens else None
        target = dst_tokens[-1].upper() if dst_tokens else None
        for name, cell in NAMED_LOCATIONS.items():
            if target is None and name in dst_part:
                target = cell
        if target is None and dst_part:
            col, row, centre = _phrase_cell(dst_part)
            if col or row or centre:
                target = f"{col or 'B'}{row or 2}"

        cands = [o for o in scene if color is None or o.color == color]
        obj_id = None
        if source is None and obj_part:
            col, row, centre = _phrase_cell(obj_part)
            extreme = "맨" in obj_part or "가장" in obj_part
            if col and extreme and row is None:
                # "맨 왼쪽에 있는 X": X in the extreme column
                col_idx = {"A": 0, "C": 2}[col]
                on_side = [o for o in cands if o.grid_cell]
                if on_side:
                    key = (lambda o: "ABC".index(o.grid_cell[0])) if col_idx == 0 else \
                          (lambda o: -"ABC".index(o.grid_cell[0]))
                    best = min(key(o) for o in on_side)
                    cands = [o for o in on_side if key(o) == best]
            elif col or row or centre:
                source = f"{col or 'B'}{row or 2}"
        if source:
            cands = [o for o in cands if o.grid_cell == source]
        if len(cands) == 1:
            obj_id = cands[0].object_id

        if target is None:
            return TaskCommand("pick_and_place", obj_id, source, None, color, "invalid_target", "no destination")
        if not cands:
            return TaskCommand("pick_and_place", None, source, target, color, "not_found", "no matching object")
        if len(cands) > 1:
            return TaskCommand("pick_and_place", None, source, target, color, "ambiguous",
                               f"{len(cands)} candidates")
        status = "ok"
        if target not in ALL_CELLS:
            status = "invalid_target"
        return TaskCommand("pick_and_place", obj_id, cands[0].grid_cell, target, cands[0].color, status, "rule-based")


def scene_from_detections(dets) -> list[SceneObject]:
    """Detections -> SceneObjects with stable ids (simulator id when matched, else color_box_N)."""
    out, counts = [], {}
    for d in dets:
        oid = d.sim_name
        if oid is None:
            counts[d.color] = counts.get(d.color, 0) + 1
            oid = f"{d.color}_box" if counts[d.color] == 1 else f"{d.color}_box_{counts[d.color]}"
        out.append(SceneObject(oid, d.color, d.grid_cell))
    return out
