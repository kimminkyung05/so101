"""Live evaluation of natural-language parsing (Gemini vs rule-based) on the demo scene.

Run:  .venv\\Scripts\\python.exe -m tests.nl_eval [--offline]
Requires GEMINI_API_KEY unless --offline. Not part of the pytest suite (network, latency).
"""
from __future__ import annotations

import json
import sys
import time

from src.agent.command_parser import (GeminiCommandParser, RuleBasedCommandParser, SceneObject,
                                      validate_command)

SCENE = [SceneObject("red_box", "red", "A2"), SceneObject("blue_box", "blue", "B3")]
TWO_RED = [SceneObject("red_box", "red", "A2"), SceneObject("red_box_2", "red", "C2"),
           SceneObject("blue_box", "blue", "B3")]

CASES = [
    # (instruction, scene, expected: ("ok", source, target) or ("reject", None, None))
    ("맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘.", SCENE, ("ok", "A2", "C1")),
    ("A2의 빨간 상자를 C1으로 옮겨줘.", SCENE, ("ok", "A2", "C1")),
    ("왼쪽 가운데 상자를 오른쪽 위로 옮겨줘.", SCENE, ("ok", "A2", "C1")),
    ("파란 상자를 C3으로 이동시켜줘.", SCENE, ("ok", "B3", "C3")),
    ("초록색 상자를 C1으로 옮겨줘.", SCENE, ("reject", None, None)),           # does not exist
    ("빨간 상자를 C1으로 옮겨줘.", TWO_RED, ("reject", None, None)),           # ambiguous
    ("빨간 상자를 D4로 옮겨줘.", SCENE, ("reject", None, None)),               # invalid target
]


def run(parser, name):
    passed = 0
    for text, scene, (exp, src, dst) in CASES:
        t = time.time()
        try:
            cmd = parser.parse(text, scene)
            v = validate_command(cmd, scene)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] ERROR {text}: {e}")
            continue
        got = ("ok", v.command.source_grid, v.command.target_grid) if v.ok else ("reject", None, None)
        ok = got == (exp, src, dst)
        passed += ok
        print(f"[{name}] {'PASS' if ok else 'FAIL'} ({time.time()-t:4.1f}s) {text}")
        print(f"        parsed={json.dumps(cmd.__dict__, ensure_ascii=False)}")
        print(f"        validated={json.dumps(v.to_dict(), ensure_ascii=False)}")
    print(f"[{name}] {passed}/{len(CASES)} passed")
    return passed


if __name__ == "__main__":
    run(RuleBasedCommandParser(), "rule")
    if "--offline" not in sys.argv:
        from src.agent.gemini_client import make_client
        run(GeminiCommandParser(make_client()), "gemini")
