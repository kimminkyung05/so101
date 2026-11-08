import pytest

from src.agent.command_parser import (CommandSchemaError, GeminiCommandParser, RuleBasedCommandParser, SceneObject,
                                      TaskCommand, command_from_json, validate_command)
from src.agent.gemini_client import extract_json

SCENE = [SceneObject("red_box", "red", "A2"), SceneObject("blue_box", "blue", "B3")]
TWO_RED = SCENE + [SceneObject("red_box_2", "red", "C2")]


# ------------------------------------------------------------------ JSON / schema
def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": 2} thanks') == {"a": 2}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_schema_ok():
    c = command_from_json({"action": "pick_and_place", "object": "red_box", "source_grid": "A2",
                           "target_grid": "C1", "status": "ok"})
    assert c.to_dict() == {"action": "pick_and_place", "object": "red_box", "source_grid": "A2", "target_grid": "C1"}


@pytest.mark.parametrize("bad", [
    [],                                                                  # not an object
    {"action": "pick_and_place"},                                        # missing status
    {"action": "throw", "status": "ok"},                                 # unsupported action
    {"action": "pick_and_place", "status": "maybe"},                     # bad status
    {"action": "pick_and_place", "status": "ok", "target_grid": 5},      # wrong type
])
def test_schema_rejects(bad):
    with pytest.raises(CommandSchemaError):
        command_from_json(bad)


# ------------------------------------------------------------------ validation (authority)
def ok(cmd, scene=SCENE, reach=None):
    return validate_command(cmd, scene, reach)


def test_validate_expected_command():
    v = ok(TaskCommand("pick_and_place", "red_box", "A2", "C1"))
    assert v.ok and v.command.to_dict() == {"action": "pick_and_place", "object": "red_box",
                                            "source_grid": "A2", "target_grid": "C1"}


def test_model_says_ok_but_source_is_wrong():
    v = ok(TaskCommand("pick_and_place", "red_box", "B2", "C1"))
    assert not v.ok and v.error_code == "source_mismatch"


def test_not_found_ambiguous_invalid_target_occupied_already_there():
    assert ok(TaskCommand("pick_and_place", None, None, "C1", "green")).error_code == "not_found"
    assert ok(TaskCommand("pick_and_place", None, None, "C1", "red"), TWO_RED).error_code == "ambiguous"
    assert ok(TaskCommand("pick_and_place", "red_box", "A2", "D4")).error_code == "invalid_target"
    assert ok(TaskCommand("pick_and_place", "red_box", "A2", "B3")).error_code == "target_occupied"
    assert ok(TaskCommand("pick_and_place", "red_box", "A2", "A2")).error_code == "already_there"
    assert ok(TaskCommand("pick_and_place", "red_box", "A2", None)).error_code == "invalid_target"


def test_unreachable_is_rejected():
    v = ok(TaskCommand("pick_and_place", "red_box", "A2", "C1"), reach=lambda c: (c != "C1", "too far"))
    assert not v.ok and v.error_code == "unreachable"


def test_parser_status_not_ok_is_never_executed():
    v = ok(TaskCommand("pick_and_place", "red_box", "A2", "C1", status="ambiguous", reason="?"))
    assert not v.ok


# ------------------------------------------------------------------ rule-based parser
@pytest.mark.parametrize("text,scene,expected", [
    ("맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘.", SCENE, ("A2", "C1")),
    ("A2의 빨간 상자를 C1으로 옮겨줘.", SCENE, ("A2", "C1")),
    ("A2에 있는 물체를 C1으로 이동시켜줘.", SCENE, ("A2", "C1")),
    ("왼쪽 가운데 상자를 오른쪽 위로 옮겨줘.", SCENE, ("A2", "C1")),
    ("파란 상자를 C3으로 이동시켜줘.", SCENE, ("B3", "C3")),
    ("파란색 상자를 오른쪽 아래로 옮겨줘.", SCENE, ("B3", "C3")),
    ("빨간 상자를 배출구로 가져다줘.", SCENE, ("A2", "C3")),
    ("초록색 상자를 C1으로 옮겨줘.", SCENE, None),
    ("빨간 상자를 C1으로 옮겨줘.", TWO_RED, None),
    ("맨 왼쪽에 있는 빨간 상자를 C1으로 옮겨줘.", TWO_RED, ("A2", "C1")),   # '맨 왼쪽' disambiguates
    ("빨간 상자를 D4로 옮겨줘.", SCENE, None),
])
def test_rule_parser(text, scene, expected):
    cmd = RuleBasedCommandParser().parse(text, scene)
    v = validate_command(cmd, scene)
    if expected is None:
        assert not v.ok
    else:
        assert v.ok, v.errors
        assert (v.command.source_grid, v.command.target_grid) == expected


# ------------------------------------------------------------------ Gemini parser (mocked)
class _Resp:
    def __init__(self, text):
        self.text = text


class _Models:
    def __init__(self, text):
        self._text = text

    def generate_content(self, **_):
        return _Resp(self._text)


class _Client:
    def __init__(self, text):
        self.models = _Models(text)


def test_gemini_parser_valid_output():
    p = GeminiCommandParser(_Client('{"action":"pick_and_place","object":"red_box","object_color":"red",'
                                    '"source_grid":"A2","target_grid":"C1","status":"ok","reason":""}'))
    v = validate_command(p.parse("맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘.", SCENE), SCENE)
    assert v.ok and v.command.target_grid == "C1"


def test_gemini_parser_garbage_output_raises():
    p = GeminiCommandParser(_Client("I think you want to move it."))
    with pytest.raises(ValueError):
        p.parse("...", SCENE)


def test_gemini_parser_named_location():
    p = GeminiCommandParser(_Client('{"action":"pick_and_place","object":"red_box","source_grid":"A2",'
                                    '"target_grid":"배출구","status":"ok"}'))
    assert p.parse("빨간 상자를 배출구로", SCENE).target_grid == "C3"
