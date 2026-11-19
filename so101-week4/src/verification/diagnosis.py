"""Post-run diagnosis: WHERE did a wrong / failed pick go wrong?

    target_selection      the chosen detection is not the requested colour in reality
                          (e.g. Gemini mislabelled a red cube as blue)
    coordinate_transform  the right cube was chosen but its estimated table position is off
                          (box / projection error > COORD_TOL), or it points at empty space
    robot_control         selection and coordinates were right, the robot still failed
                          (grasp / lift / transport / place)
    None                  nothing wrong

EVALUATION ONLY: this reads the simulator ground truth after the run (like src/scenarios.py).
It is never used by the agent to perceive or plan.
"""
from __future__ import annotations

import numpy as np

COORD_TOL = 0.010     # m - perception error considered "correct" (cube half-width is 15 mm)
MATCH_TOL = 0.060     # m - farther than this from every cube = pointing at empty space


def _nearest(env, xy):
    best, best_d = None, float("inf")
    for o in env.all_objects():
        d = float(np.hypot(o.position[0] - xy[0], o.position[1] - xy[1]))
        if d < best_d:
            best, best_d = o, d
    return best, best_d


def snapshot(env) -> dict:
    """{body: (x, y, color)} of the cubes on the workspace (evaluation only)."""
    return {o.name: (float(o.position[0]), float(o.position[1]), o.color) for o in env.all_objects()}


def attach_snapshots(agent, env) -> list:
    """Record a ground-truth snapshot each time the agent starts executing (state -> EXECUTING).
    Chains any existing on_event hook. Returns the list that fills up during the run."""
    snaps, prev = [], agent.on_event

    def hook(kind, payload):
        if (kind == "state" and payload.get("state") == "EXECUTING") or kind == "relocation":
            snaps.append(snapshot(env))
        if prev:
            prev(kind, payload)
    agent.on_event = hook
    return snaps


def diagnose(result, env, truth_at_exec: list | None = None) -> dict:
    """result: PickResult (to_dict or object). truth_at_exec: one snapshot per execution (from
    attach_snapshots) so each attempt is judged against where the cubes were when it started."""
    r = result if isinstance(result, dict) else result.to_dict()
    if not r.get("executed"):
        return {"stage": None, "stage_ko": "실행 안 함", "summary": "로봇이 실행되지 않음 (판단 단계에서 정지)",
                "attempts": []}
    attempts = []
    responses = r.get("task_responses") or []
    for i, req in enumerate(r.get("task_requests") or []):
        if str(req.get("object_id", "")).startswith("blocker_"):
            continue                      # multi-step relocation of a blocker, not the requested object
        xy = req["source_xy"]
        want = req["object_color"]
        if truth_at_exec and i < len(truth_at_exec) and truth_at_exec[i]:
            cands = [(n, c, float(np.hypot(px - xy[0], py - xy[1]))) for n, (px, py, c) in truth_at_exec[i].items()]
            name, color, dist = min(cands, key=lambda t: t[2])
        else:
            o, dist = _nearest(env, xy)
            name, color = (o.name, o.color) if o else (None, None)
        resp = responses[i] if i < len(responses) else {}
        a = {"attempt": i + 1, "requested_color": want, "planned_xy": [round(v, 4) for v in xy],
             "actual_object_there": name, "actual_color": color, "position_error_mm": round(dist * 1000, 1),
             "controller_success": resp.get("success"), "failed_stage": resp.get("failed_stage"),
             "failure_reason": resp.get("failure_reason")}
        if name is None or dist > MATCH_TOL:
            a["stage"], a["why"] = "coordinate_transform", "계획 좌표 근처에 큐브가 없음 (좌표 변환/박스 오류)"
        elif color != want:
            a["stage"], a["why"] = "target_selection", f"요청 {want}인데 실제로는 {color} 큐브를 선택함 (대상 선택 오류)"
        elif resp and resp.get("failed_stage") == "planning" and "collision" in (resp.get("failure_reason") or ""):
            a["stage"], a["why"] = "grasp_blocked", "주변 물체와 충돌하지 않는 파지 후보가 없음 (밀집/가림)"
        elif dist > COORD_TOL:
            a["stage"], a["why"] = "coordinate_transform", f"올바른 큐브지만 위치 오차 {dist*1000:.0f} mm (좌표 변환 오류)"
        elif resp and not resp.get("success"):
            a["stage"], a["why"] = "robot_control", f"인식·좌표는 정상, 로봇 {resp.get('failed_stage')} 단계 실패"
        else:
            a["stage"], a["why"] = None, "정상"
        attempts.append(a)
    ver = r.get("verification") or {}
    # report the cause of the LAST attempt (earlier attempts may have been fixed by a relocation)
    stage = next((a["stage"] for a in reversed(attempts) if a["stage"]), None)
    if r.get("outcome") == "completed":
        stage = None
    if stage is None and ver and not ver.get("success"):
        stage = "robot_control"
    labels = {"target_selection": "대상 선택", "coordinate_transform": "좌표 변환", "robot_control": "로봇 제어",
              "grasp_blocked": "파지 차단(밀집·가림)", None: "문제 없음"}
    return {"stage": stage, "stage_ko": labels[stage],
            "summary": next((a["why"] for a in reversed(attempts) if a["stage"] == stage), "정상") if stage else "정상",
            "attempts": attempts}
