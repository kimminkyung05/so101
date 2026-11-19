"""Wrong-pick diagnosis experiments: induce each failure cause on purpose and check that
`src/verification/diagnosis.py` attributes it to the right stage.

  D1 target_selection     perception swaps the colour labels red <-> blue (model mislabels objects)
  D2 coordinate_transform every detected position is shifted 45 mm towards the robot (-x)
                          (box / projection error); the jaws close on empty space
  D3 robot_control        perception is correct, the gripper servo is stuck open

Run:  python -m src.diagnostics [--backend opencv|gemini] [--ids D1,D2]
Outputs: outputs/test_results/diag_<ID>.json, outputs/logs/diag_<ID>.log, outputs/images/diag_<ID>_*
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass

from src import config
from src.agent.factory import build_sim_agent
from src.simulation.layouts import apply_layout
from src.simulation.mujoco_env import MujocoEnv
from src.verification.diagnosis import attach_snapshots, diagnose


class MutatingPerceiver:
    """Wraps a perceiver and corrupts its output (fault injection for the experiments)."""

    def __init__(self, inner, mutate, note):
        self.inner, self.mutate, self.note = inner, mutate, note
        self.name = getattr(inner, "name", "perceiver")

    def perceive(self, rgb, camera, instruction):
        res = self.inner.perceive(rgb, camera, instruction)
        res = copy.deepcopy(res)
        self.mutate(res)
        return res


def swap_red_blue(res):
    for d in res.detections:
        if d.color in ("red", "blue"):
            d.color = "blue" if d.color == "red" else "red"
            d.label = f"{d.color} cube"
    if res.request.color:
        res.request.matching_indices = [i for i, d in enumerate(res.detections) if d.color == res.request.color]


def shift_positions(dx=-0.045, dy=0.0):
    """Localisation error of the REQUESTED object only (the other detections stay correct,
    otherwise e.g. a neighbour could be shifted into the outlet cell and block the task)."""
    def mutate(res):
        from src.simulation.grid_mapping import DEFAULT_GRID
        for d in res.detections:
            if d.color == res.request.color:
                d.world_xy = (d.world_xy[0] + dx, d.world_xy[1] + dy)
                d.grid_cell = DEFAULT_GRID.world_to_cell(*d.world_xy)
    return mutate


@dataclass(frozen=True)
class DiagCase:
    id: str
    expected_stage: str
    induced: str
    instruction: str = "파란 굿즈 뽑아줘."
    layout: str = "A"
    fault: str | None = None
    mutate: object = None


CASES = [
    DiagCase("D1", "target_selection", "인식 결과의 색 라벨을 빨강↔파랑으로 뒤바꿈 (모델 오인식 모사)",
             mutate=swap_red_blue),
    DiagCase("D2", "coordinate_transform", "요청 대상(파랑)의 탐지 좌표만 로봇 쪽(-x)으로 45 mm 이동 (박스/투영 오차 모사)",
             mutate=shift_positions()),
    DiagCase("D3", "robot_control", "그리퍼 서보 고착 (닫기 명령 무시, 0.7 rad 유지)",
             fault="gripper_stuck_open"),
]


def run(backend="opencv", ids=None, client=None, tag="diag"):
    for d in (config.OUTPUT_IMAGES, config.OUTPUT_LOGS, config.OUTPUT_RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    env = MujocoEnv()
    out = []
    for c in CASES:
        if ids and c.id not in ids:
            continue
        lines = []

        def log(s, _l=lines):
            _l.append(s)
            print(s, flush=True)

        print(f"\n===== {c.id} expected={c.expected_stage}: {c.induced} =====", flush=True)
        apply_layout(env, c.layout)
        run_id = f"{tag}_{c.id}"
        # use_depth=False: the injected position error (D2) must reach the planner; the week-3 depth pose
        # re-measures the position from the object pixels and would silently correct it
        agent = build_sim_agent(env, backend=backend, client=client, fault=c.fault, log=log, run_id=run_id,
                                use_depth=False)
        if c.mutate:
            agent.perceiver = MutatingPerceiver(agent.perceiver, c.mutate, c.induced)
        snaps = attach_snapshots(agent, env)
        t = time.time()
        res = agent.run(c.instruction)
        diag = diagnose(res, env, snaps)
        ok = diag["stage"] == c.expected_stage and not res.success
        rec = {"id": c.id, "backend": backend, "induced_fault": c.induced, "instruction": c.instruction,
               "layout": c.layout, "expected_stage": c.expected_stage, "diagnosed_stage": diag["stage"],
               "pass": ok, "diagnosis": diag, "outcome": res.outcome, "executed": res.executed,
               "attempts": res.attempts, "message": res.message, "wall_time_s": round(time.time() - t, 1),
               "final_positions": {o.name: [round(float(v), 4) for v in o.position] for o in env.all_objects()},
               "agent_result": res.to_dict()}
        (config.OUTPUT_RESULTS / f"{run_id}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (config.OUTPUT_LOGS / f"{run_id}.log").write_text("\n".join(lines), encoding="utf-8")
        print(f"----- {c.id}: {'PASS' if ok else 'FAIL'} diagnosed={diag['stage']} ({diag['summary']})")
        out.append(rec)
    env.close()
    rows = ["| ID | 유도한 오류 | 기대 진단 | 진단 결과 | 근거 | 결과 | 판정 |", "|---|---|---|---|---|---|---|"]
    for r in out:
        rows.append(f"| {r['id']} | {r['induced_fault']} | {r['expected_stage']} | {r['diagnosed_stage']} | "
                    f"{r['diagnosis']['summary']} | {r['outcome']} (시도 {r['attempts']}) | "
                    f"{'PASS' if r['pass'] else 'FAIL'} |")
    (config.OUTPUT_RESULTS / f"{tag}_summary.md").write_text(
        f"# 잘못된 파지 원인 진단 ({backend}) - {time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8")
    print(f"\n===== {sum(r['pass'] for r in out)}/{len(out)} diagnosis cases PASS =====")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["opencv", "gemini"], default="opencv")
    ap.add_argument("--ids", default=None)
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    client = None
    if a.backend == "gemini":
        from src.agent.gemini_client import make_client
        client = make_client()
    out = run(a.backend, set(a.ids.split(",")) if a.ids else None, client)
    return 0 if all(r["pass"] for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
