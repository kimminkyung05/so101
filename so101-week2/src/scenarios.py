"""Week-2 required scenarios: 6 normal (N1-N6) + 4 exception (E1-E4).

Run:  python -m src.scenarios --backend gemini      (real Gemini Robotics ER 2)
      python -m src.scenarios --backend opencv      (offline: OpenCV + rule parser)
      python -m src.scenarios --backend opencv --ids N1,E4

Every scenario starts from a fresh reset of its layout. The PASS/FAIL judgement below is made
independently of the agent, from the simulator state (ground truth is used ONLY here, for
evaluation, never for perception or planning).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass

import numpy as np

from src import config
from src.agent.factory import build_sim_agent
from src.robot.faults import FAULTS
from src.simulation.layouts import LAYOUTS, apply_layout
from src.simulation.mujoco_env import MujocoEnv
from src.verification.diagnosis import attach_snapshots, diagnose


@dataclass(frozen=True)
class Scenario:
    id: str
    layout: str
    instruction: str
    expect: str                   # completed | rejected | clarification_needed | failed
    target_body: str | None = None
    expect_code: str | None = None
    fault: str | None = None
    note: str = ""


SCENARIOS = [
    Scenario("N1", "A", "파란 굿즈 뽑아줘.", "completed", "blue_box"),
    Scenario("N2", "A", "빨간 굿즈 하나 줘.", "completed", "red_box"),
    Scenario("N3", "A", "초록색 상자 가져다줘.", "completed", "green_box"),
    Scenario("N4", "B", "파란 굿즈 뽑아줘.", "completed", "blue_box"),
    Scenario("N5", "B", "빨간 굿즈 하나 줘.", "completed", "red_box"),
    Scenario("N6", "B", "초록색 상자 가져다줘.", "completed", "green_box"),
    Scenario("E1", "A", "노란 굿즈 뽑아줘.", "rejected", expect_code="not_found",
             note="no yellow cube on the table"),
    Scenario("E2", "E2", "파란 굿즈 뽑아줘.", "clarification_needed", expect_code="ambiguous",
             note="two blue cubes (A1, C1)"),
    Scenario("E3", "E3", "초록색 상자 가져다줘.", "rejected", expect_code="out_of_workspace",
             note="green cube at (0.20, +0.165) m, outside the grid (|y| <= 0.105)"),
    Scenario("E4", "A", "파란 굿즈 뽑아줘.", "failed", "blue_box", fault="gripper_stuck_open",
             note=f"fault injected: {FAULTS['gripper_stuck_open']}"),
]


def evaluate(sc: Scenario, res, env, before: dict, arm_before) -> dict:
    """Independent judgement from the simulator state."""
    after = {o.name: o.position.copy() for o in env.all_objects()}
    moved = {n: round(float(np.linalg.norm(after[n] - before[n])) * 1000, 1) for n in before}
    at_home = bool(np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05)
    in_outlet = [n for n, p in after.items() if env.grid.world_to_cell(p[0], p[1]) == config.OUTLET_CELL]
    checks = {"outcome_as_expected": res.outcome == sc.expect, "robot_at_home": at_home}
    if sc.expect == "completed":
        p = after[sc.target_body]
        checks["requested_cube_in_outlet"] = in_outlet == [sc.target_body]
        checks["center_error_le_10mm"] = env.grid.distance_to_cell_center(config.OUTLET_CELL, p[0], p[1]) <= 0.01
        checks["other_cubes_unmoved"] = all(v <= 10 for n, v in moved.items() if n != sc.target_body)
        checks["executed"] = res.executed
    else:
        if sc.expect_code:
            checks["reason_code"] = bool(res.decision and res.decision.get("code") == sc.expect_code)
        if sc.expect in ("rejected", "clarification_needed"):
            checks["not_executed"] = not res.executed
            checks["no_cube_moved"] = all(v <= 1 for v in moved.values())
            np_arm = np.asarray(arm_before)
            checks["arm_did_not_move"] = bool(np.linalg.norm(env.arm_qpos() - np_arm) < 0.02)
        if sc.expect == "failed":
            checks["failure_recorded"] = len(res.failures) >= 1
            checks["retries_bounded_3_attempts"] = res.attempts == 3
            checks["nothing_in_outlet"] = in_outlet == []
            checks["final_state_FAILED"] = res.state_path[-1] == "FAILED"
    final_positions = {n: [round(float(v), 4) for v in p] for n, p in after.items()}
    return {"pass": all(checks.values()), "checks": checks, "cube_displacement_mm": moved,
            "final_positions": final_positions, "cubes_in_outlet": in_outlet, "robot_at_home": at_home}


def run(backend: str, ids=None, client=None, tag: str | None = None, perception_mode: str = "json") -> list[dict]:
    for d in (config.OUTPUT_IMAGES, config.OUTPUT_LOGS, config.OUTPUT_RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    tag = tag or backend
    env = MujocoEnv()
    summary = []
    for sc in SCENARIOS:
        if ids and sc.id not in ids:
            continue
        lines: list[str] = []

        def log(s, _lines=lines):
            _lines.append(s)
            print(s, flush=True)

        print(f"\n===== {sc.id} [{backend}] layout {sc.layout}: {sc.instruction} =====", flush=True)
        apply_layout(env, sc.layout)
        before = {o.name: o.position.copy() for o in env.all_objects()}
        arm_before = env.arm_qpos()
        run_id = f"{tag}_{sc.id}"
        agent = build_sim_agent(env, backend=backend, client=client, fault=sc.fault, log=log, run_id=run_id,
                                perception_mode=perception_mode)
        snaps = attach_snapshots(agent, env)
        t = time.time()
        res = agent.run(sc.instruction)
        ev = evaluate(sc, res, env, before, arm_before)
        diag = diagnose(res, env, snaps)
        robot = agent.controller.pp.robot
        record = {
            "id": sc.id, "backend": backend, "layout": sc.layout, "layout_description": LAYOUTS[sc.layout].description,
            "instruction": sc.instruction, "expected_outcome": sc.expect, "expected_code": sc.expect_code,
            "fault_injected": sc.fault, "note": sc.note,
            "fault_evidence": ({"blocked_close_commands": getattr(robot, "blocked_close_commands", None)}
                               if sc.fault else None),
            "perception_mode": perception_mode if backend == "gemini" else "offline",
            "pass": ev["pass"], "evaluation": ev, "diagnosis": diag, "wall_time_s": round(time.time() - t, 1),
            "agent_result": res.to_dict(),
        }
        (config.OUTPUT_RESULTS / f"{run_id}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
        (config.OUTPUT_LOGS / f"{run_id}.log").write_text("\n".join(lines), encoding="utf-8")
        print(f"----- {sc.id}: {'PASS' if ev['pass'] else 'FAIL'}  outcome={res.outcome}  checks={ev['checks']}")
        det = res.perception[0]["detections"] if res.perception else []
        summary.append({"id": sc.id, "layout": sc.layout, "instruction": sc.instruction, "expected": sc.expect,
                        "outcome": res.outcome, "code": (res.decision or {}).get("code"), "executed": res.executed,
                        "attempts": res.attempts, "pass": ev["pass"],
                        "detected": [f"{d['color']}@{d['grid_cell'] or 'outside'}" for d in det],
                        "requested_color": res.perception[0]["request"]["color"] if res.perception else None,
                        "final_position": res.final_position,
                        "outlet_error_mm": (res.verification or {}).get("distance_to_center_mm"),
                        "perception_s": res.timings.get("perception_s"), "total_s": res.timings.get("total_s"),
                        "diagnosis": diag["stage"],
                        "user_kind": (res.user or {}).get("kind"), "user_message": (res.user or {}).get("message"),
                        "message": res.message})
    (config.OUTPUT_RESULTS / f"{tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=_default), encoding="utf-8")
    _write_md(tag, backend, summary)
    env.close()
    n = sum(s["pass"] for s in summary)
    print(f"\n===== {tag}: {n}/{len(summary)} PASS =====")
    return summary


def _write_md(tag, backend, summary):
    rows = ["| ID | 배치 | 요청 | 인식(요청색 / 탐지) | 기대 | 결과 | 실행 | 시도 | 배출구 오차 | 판정 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        err = "-" if s["outlet_error_mm"] is None else f"{s['outlet_error_mm']} mm"
        rows.append(f"| {s['id']} | {s['layout']} | {s['instruction']} | {s['requested_color']} / "
                    f"{', '.join(s['detected'])} | {s['expected']} | {s['outcome']}"
                    f"{' (' + s['code'] + ')' if s['code'] and s['code'] != 'ok' else ''} | "
                    f"{'O' if s['executed'] else 'X'} | {s['attempts']} | {err} | {'PASS' if s['pass'] else 'FAIL'} |")
    (config.OUTPUT_RESULTS / f"{tag}_summary.md").write_text(
        f"# {tag} ({backend}) - {time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n".join(rows) + "\n", encoding="utf-8")


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["gemini", "opencv"], default="gemini")
    ap.add_argument("--ids", default=None, help="comma separated, e.g. N1,E4")
    ap.add_argument("--tag", default=None, help="file prefix (default: backend name)")
    ap.add_argument("--perception", choices=["json", "function_call"], default="json",
                    help="gemini perception: structured JSON or report_scene function call")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    client = None
    if a.backend == "gemini":
        from src.agent.gemini_client import make_client
        client = make_client()
    summary = run(a.backend, set(a.ids.split(",")) if a.ids else None, client, a.tag, a.perception)
    return 0 if all(s["pass"] for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
