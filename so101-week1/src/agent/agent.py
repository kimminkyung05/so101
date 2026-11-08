"""Closed-loop single agent: Perception -> Planning -> Action -> Observation -> Verification -> Replanning.

Two drivers share the same tools and state machine:

* `run_pipeline()`         deterministic loop (Gemini parses the instruction + detects objects;
                             Python validates, plans, executes, verifies, retries).
* `run_function_calling()` Gemini drives the loop by calling the tools itself
                             (detect_objects, get_grid_position, get_robot_state,
                             plan_pick_and_place, execute_robot_action, verify_task).

In both, success is decided ONLY by `verify_task` (simulator state / camera re-detection),
never by the model's text. Tools validate every argument; the model cannot send joint commands.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from src import config
from src.agent.command_parser import (GeminiCommandParser, RuleBasedCommandParser, SceneObject, TaskCommand,
                                      ValidationResult, scene_from_detections, validate_command)
from src.agent.state_manager import AgentState, InvalidTransition, RetryLimitExceeded, StateManager
from src.robot.controller import PickPlaceController
from src.robot.motion_planner import Plan, PlanningError
from src.simulation.grid_mapping import InvalidGridCell, normalize_cell
from src.verification.task_verifier import TaskVerifier
from src.vision.camera import SimCamera
from src.vision.object_detector import GeminiObjectDetector, SimGroundTruthDetector, match_to_simulation

S = AgentState


@dataclass
class AgentResult:
    success: bool
    message: str
    command: dict | None = None
    attempts: int = 0
    state_path: list[str] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    verification: dict | None = None
    tool_calls: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class PickPlaceAgent:
    def __init__(self, env, *, client=None, use_vision: bool = True, use_gemini_parser: bool = True,
                 vision_verify: bool = False, max_retries: int = config.MAX_RETRIES, log=print,
                 controller: PickPlaceController | None = None):
        self.env = env
        self.client = client
        self.log = log
        self.controller = controller or PickPlaceController(env)
        self.camera = SimCamera(env, "top_cam")
        self.sim_detector = SimGroundTruthDetector(env)
        self.vision_detector = GeminiObjectDetector(client, env.grid) if (client and use_vision) else None
        self.parser = GeminiCommandParser(client) if (client and use_gemini_parser) else RuleBasedCommandParser()
        self.vision_verify = vision_verify and self.vision_detector is not None
        self.verifier = TaskVerifier(env)
        self.sm = StateManager(max_retries, on_change=lambda s, n: self.log(f"[STATE] {s.value}  {n}"))
        self.scene: list[SceneObject] = []
        self.plans: dict[str, tuple[Plan, TaskCommand]] = {}
        self._plan_counter = 0
        self.last_execution: dict | None = None
        self.last_verification: dict | None = None
        self.active_command: TaskCommand | None = None
        self.timings: dict[str, float] = {}

    # =================================================================== tools
    def _goto(self, state: AgentState, note: str = ""):
        if self.sm.state != state or state in (S.PERCEPTION, S.PLANNING):
            self.sm.transition(state, note)

    def tool_detect_objects(self) -> dict:
        """Capture the top camera and detect objects (Gemini vision, or simulator ground truth offline)."""
        t = time.time()
        self._goto(S.PERCEPTION, "capture top camera + detect objects")
        if np.linalg.norm(self.env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) > 0.05:
            self.controller.safe_home()                           # keep the camera view clear
        notes = []
        if self.vision_detector is not None:
            try:
                dets = self.vision_detector.detect(self.camera.capture(), self.camera.pinhole())
                notes = match_to_simulation(dets, self.env)
                source = "gemini_vision"
            except Exception as e:  # noqa: BLE001
                self.log(f"[WARN] vision failed ({e}); falling back to simulator state")
                dets, source = self.sim_detector.detect(), "simulator_fallback"
        else:
            dets, source = self.sim_detector.detect(), "simulator"
        self.scene = scene_from_detections(dets)
        self.timings["perception_s"] = self.timings.get("perception_s", 0) + time.time() - t
        out = {"ok": True, "source": source,
               "objects": [{"object_id": o.object_id, "color": o.color, "grid_cell": o.grid_cell} for o in self.scene],
               "vision_vs_simulator_notes": notes}
        self.log(f"[PERCEPTION] {source}: " + ", ".join(f"{o.object_id}@{o.grid_cell}" for o in self.scene))
        if notes:
            self.log(f"[PERCEPTION] discrepancies: {notes}")
        return out

    def tool_get_grid_position(self, cell: str) -> dict:
        try:
            cell = normalize_cell(cell)
        except InvalidGridCell as e:
            return {"ok": False, "error": str(e)}
        p = self.env.grid.cell_center(cell)
        reachable, why = self.controller.check_reachable(cell)
        occupant = [o.object_id for o in self.scene if o.grid_cell == cell]
        return {"ok": True, "cell": cell, "world_xyz_m": [round(float(v), 3) for v in p], "reachable": reachable,
                "reachability_note": why, "occupied_by": occupant}

    def tool_get_robot_state(self) -> dict:
        ee, _ = self.env.ee_pose()
        return {"ok": True, "agent_state": self.sm.state.value,
                "arm_joints_rad": dict(zip(config.ARM_JOINTS, [round(float(v), 3) for v in self.env.arm_qpos()])),
                "gripper_rad": round(self.env.gripper_qpos(), 3),
                "end_effector_xyz_m": [round(float(v), 3) for v in ee],
                "retries_used": self.sm.retries, "max_retries": self.sm.max_retries}

    def tool_plan_pick_and_place(self, object_id: str | None = None, source_grid: str | None = None,
                                 target_grid: str | None = None, object_color: str | None = None) -> dict:
        if not self.scene:
            return {"ok": False, "error": "no perception yet: call detect_objects first"}
        self._goto(S.PLANNING, f"{object_id or object_color}@{source_grid} -> {target_grid}")
        cmd = TaskCommand("pick_and_place", object_id, source_grid, target_grid, object_color)
        v: ValidationResult = validate_command(cmd, self.scene, self.controller.check_reachable)
        if not v.ok:
            return {"ok": False, "error_code": v.error_code, "errors": v.errors, "ask_user": v.clarification}
        cmd = v.command
        try:
            plan = self.controller.plan(cmd.object, cmd.target_grid)
        except PlanningError as e:
            return {"ok": False, "error_code": "planning_failed", "errors": [str(e)]}
        self._plan_counter += 1
        plan_id = f"plan_{self._plan_counter}"
        self.plans[plan_id] = (plan, cmd)
        self.active_command = cmd
        self.env.set_target_marker(cmd.target_grid)
        self.log(f"[PLANNING] {plan_id}: {cmd.to_dict()}  {plan.summary()}")
        return {"ok": True, "plan_id": plan_id, "command": cmd.to_dict(), "plan": plan.summary()}

    def tool_execute_robot_action(self, plan_id: str) -> dict:
        if plan_id not in self.plans:
            return {"ok": False, "error": f"unknown plan_id '{plan_id}' (plan first)"}
        if self.sm.state != S.PLANNING:
            return {"ok": False, "error": f"cannot execute in state {self.sm.state.value}; plan again"}
        plan, cmd = self.plans.pop(plan_id)
        self._goto(S.EXECUTING, f"{plan_id}")
        t = time.time()
        res = self.controller.execute(plan, cmd.object, log=lambda s: self.log(f"[EXEC]{s}"))
        self.timings["execution_s"] = self.timings.get("execution_s", 0) + time.time() - t
        self.last_execution = res.to_dict()
        if not res.success:
            self.sm.record_failure(res.stage, res.reason)
            self.log(f"[EXEC] FAILED at {res.stage}: {res.reason}")
            self.controller.safe_home()
        return {"ok": res.success, **res.to_dict()}

    def tool_verify_task(self) -> dict:
        if self.active_command is None:
            return {"ok": False, "error": "nothing to verify"}
        if self.sm.state != S.EXECUTING:
            return {"ok": False, "error": f"verify only after execution (state {self.sm.state.value})"}
        self._goto(S.VERIFYING, "observe object pose")
        cmd = self.active_command
        vr = self.verifier.verify(cmd.object, cmd.target_grid,
                                  self.vision_detector if self.vision_verify else None,
                                  self.camera if self.vision_verify else None)
        self.last_verification = vr.to_dict()
        self.log(f"[VERIFY] success={vr.success} observed={vr.observed_cell} "
                 f"dist={vr.distance_to_center_mm:.1f}mm checks={vr.checks}"
                 + (f" vision={ {k: v for k, v in vr.vision.items() if k != 'detections'} }" if vr.vision else ""))
        if vr.success:
            self._goto(S.COMPLETED, f"{cmd.object} verified in {cmd.target_grid}")
        else:
            self.sm.record_failure("verify", vr.failure_reason())
        return {"ok": True, "task_success": vr.success, **vr.to_dict()}

    def request_replan(self, reason: str) -> dict:
        """Enter REPLANNING (bounded). Returns {'ok': False} when the retry limit is reached."""
        try:
            self.sm.transition(S.REPLANNING, reason)
            return {"ok": True, "retries_used": self.sm.retries}
        except RetryLimitExceeded as e:
            return {"ok": False, "error": str(e)}

    # =================================================================== deterministic loop
    def run_pipeline(self, instruction: str) -> AgentResult:
        self.sm.reset()
        self.timings = {}
        t0 = time.time()
        self.log(f"[USER] {instruction}")
        self.tool_detect_objects()

        # ---- language understanding (once); the resolved object id is kept for retries
        self._goto(S.PLANNING, "parse instruction")
        t = time.time()
        try:
            cmd = self.parser.parse(instruction, self.scene)
        except Exception as e:  # noqa: BLE001
            self.sm.transition(S.FAILED, f"parse error: {e}")
            return self._result(False, f"명령을 해석하지 못했습니다: {e}")
        self.timings["parse_s"] = time.time() - t
        self.log(f"[PARSE] {json.dumps(cmd.__dict__, ensure_ascii=False)}")
        v = validate_command(cmd, self.scene, self.controller.check_reachable)
        if not v.ok:
            self.sm.transition(S.FAILED, f"rejected: {v.error_code}")
            return self._result(False, f"실행하지 않았습니다 ({v.error_code}): {v.clarification}", v.command)
        resolved = v.command
        self.log(f"[VALIDATED] {resolved.to_dict()}")

        while True:
            r = self.tool_plan_pick_and_place(resolved.object, resolved.source_grid, resolved.target_grid)
            if not r["ok"]:
                if r.get("error_code") == "planning_failed":
                    self.sm.record_failure("planning", "; ".join(r["errors"]))
                    if self._retry_or_fail("planning failed"):
                        continue
                    return self._result(False, f"경로 계획 실패: {r['errors']}", resolved)
                self.sm.transition(S.FAILED, f"rejected: {r.get('error_code')}")
                return self._result(False, f"실행하지 않았습니다 ({r.get('error_code')}): {r.get('ask_user')}", resolved)
            ex = self.tool_execute_robot_action(r["plan_id"])
            if ex["ok"]:
                vr = self.tool_verify_task()
                if vr["task_success"]:
                    self.timings["total_s"] = time.time() - t0
                    return self._result(True, f"완료: {resolved.object}를 {resolved.source_grid}에서 "
                                              f"{resolved.target_grid}로 옮겼습니다 (중심 오차 "
                                              f"{vr['distance_to_center_mm']:.1f} mm).", resolved)
                reason = f"verification failed: {self.sm.failures[-1]['reason']}"
            else:
                reason = f"execution failed at {ex['stage']}: {ex['reason']}"
            if not self._retry_or_fail(reason):
                return self._result(False, f"재시도 한도 초과로 중단했습니다. 마지막 오류: {reason}", resolved)
            # re-observe: the object may have moved / dropped
            self.tool_detect_objects()
            current = next((o for o in self.scene if o.object_id == resolved.object), None)
            if current is None or current.grid_cell is None:
                self.sm.transition(S.FAILED, "object lost")
                return self._result(False, f"{resolved.object}를 다시 찾을 수 없어 안전하게 중단했습니다.", resolved)
            if current.grid_cell == resolved.target_grid:
                self.log("[REPLAN] object already in target cell after failure; verifying again")
            resolved = TaskCommand("pick_and_place", resolved.object, current.grid_cell, resolved.target_grid,
                                   resolved.object_color)

    def _retry_or_fail(self, reason: str) -> bool:
        r = self.request_replan(reason)
        if not r["ok"]:
            self.log(f"[STATE] FAILED  {r['error']}")
            return False
        return True

    def _result(self, success: bool, message: str, cmd: TaskCommand | None = None, tool_calls=None) -> AgentResult:
        self.log(f"[RESULT] {'SUCCESS' if success else 'NOT DONE'}: {message}")
        return AgentResult(success, message, cmd.to_dict() if cmd else None, self.sm.retries + 1,
                           self.sm.path(), list(self.sm.failures), self.last_verification, tool_calls or [],
                           dict(self.timings))

    # =================================================================== Gemini function calling
    SYSTEM_PROMPT = """You are the task agent of an SO-101 robot arm doing tabletop pick-and-place on a 3x3 grid
(A1|B1|C1 top/far row, A2|B2|C2 middle, A3|B3|C3 bottom/near; A=left, B=centre, C=right;
"오른쪽 맨 위"=C1, "왼쪽 가운데"=A2). The user speaks Korean; answer in Korean.

Procedure (always):
1. detect_objects  - observe the scene. Choose objects only from what it returns.
2. Resolve the user's object and destination. If the object does not exist, is ambiguous, or the
   destination is not A1..C3, DO NOT plan: explain and ask the user.
3. plan_pick_and_place(object_id, source_grid, target_grid) - Python validates and plans.
   If it returns ok=false, do not execute; explain the error (or ask the user).
4. execute_robot_action(plan_id)
5. verify_task - the ONLY source of truth for success.
6. If execution or verification failed: call request_replan, then detect_objects again and
   plan from the newly observed source cell. Stop when request_replan returns ok=false.
Never claim success unless verify_task returned task_success=true."""

    def _function_declarations(self):
        from google.genai import types

        def fd(name, desc, props=None, required=None):
            schema = {"type": "object", "properties": props or {}}
            if required:
                schema["required"] = required
            return types.FunctionDeclaration(name=name, description=desc, parameters_json_schema=schema)

        cell = {"type": "string", "description": "grid cell A1..C3"}
        return [types.Tool(function_declarations=[
            fd("detect_objects", "Capture the top camera image and detect the objects with their grid cells."),
            fd("get_grid_position", "World coordinates, reachability and occupancy of a grid cell.",
               {"cell": cell}, ["cell"]),
            fd("get_robot_state", "Current joint angles, gripper, end-effector position and agent state."),
            fd("plan_pick_and_place", "Validate and plan moving one observed object to a target cell.",
               {"object_id": {"type": "string", "description": "object_id from detect_objects"},
                "source_grid": cell, "target_grid": cell}, ["object_id", "target_grid"]),
            fd("execute_robot_action", "Execute a previously created plan on the robot.",
               {"plan_id": {"type": "string"}}, ["plan_id"]),
            fd("verify_task", "Observe whether the object really is in the target cell after execution."),
            fd("request_replan", "Enter the bounded REPLANNING state after a failure.",
               {"reason": {"type": "string"}}, ["reason"]),
        ])]

    def _dispatch(self, name: str, args: dict) -> dict:
        table = {
            "detect_objects": lambda: self.tool_detect_objects(),
            "get_grid_position": lambda: self.tool_get_grid_position(str(args.get("cell", ""))),
            "get_robot_state": lambda: self.tool_get_robot_state(),
            "plan_pick_and_place": lambda: self.tool_plan_pick_and_place(
                args.get("object_id"), args.get("source_grid"), args.get("target_grid")),
            "execute_robot_action": lambda: self.tool_execute_robot_action(str(args.get("plan_id", ""))),
            "verify_task": lambda: self.tool_verify_task(),
            "request_replan": lambda: self.request_replan(str(args.get("reason", ""))),
        }
        if name not in table:
            return {"ok": False, "error": f"unknown tool '{name}'"}
        try:
            return table[name]()
        except InvalidTransition as e:
            return {"ok": False, "error": f"not allowed now: {e}"}
        except Exception as e:  # noqa: BLE001 - tool errors go back to the model, never crash the loop
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def run_function_calling(self, instruction: str, max_turns: int = 14) -> AgentResult:
        if self.client is None:
            raise RuntimeError("function-calling mode needs a Gemini client")
        from google.genai import types
        from src.agent.gemini_client import generate
        self.sm.reset()
        self.timings, self.last_verification, self.active_command, self.plans = {}, None, None, {}
        t0 = time.time()
        self.log(f"[USER] {instruction}")
        cfg = dict(system_instruction=self.SYSTEM_PROMPT, tools=self._function_declarations(), temperature=0.0,
                   automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=instruction)])]
        calls_log, final_text = [], ""
        for _turn in range(max_turns):
            t = time.time()
            resp = generate(self.client, contents, config_kwargs=cfg)
            self.timings["llm_s"] = self.timings.get("llm_s", 0) + time.time() - t
            cand = resp.candidates[0].content if resp.candidates else None
            calls = resp.function_calls or []
            if cand is not None:
                contents.append(cand)              # keeps thought signatures for the next turn
            if not calls:
                final_text = resp.text or ""
                break
            parts = []
            for fc in calls:
                args = dict(fc.args or {})
                self.log(f"[GEMINI→TOOL] {fc.name}({json.dumps(args, ensure_ascii=False)})")
                out = self._dispatch(fc.name, args)
                brief = {k: v for k, v in out.items() if k not in ("events", "detections")}
                self.log(f"[TOOL→GEMINI] {json.dumps(brief, ensure_ascii=False)[:300]}")
                calls_log.append({"tool": fc.name, "args": args, "ok": out.get("ok")})
                parts.append(types.Part.from_function_response(name=fc.name, response=out))
            contents.append(types.Content(role="user", parts=parts))
        else:
            final_text = "(max turns reached)"
        self.log(f"[GEMINI] {final_text}")
        self.timings["total_s"] = time.time() - t0
        # ground truth decides, not the model's words
        success = bool(self.last_verification and self.last_verification["success"] and self.sm.state == S.COMPLETED)
        if not success and self.sm.state not in (S.FAILED, S.IDLE, S.COMPLETED):
            try:
                self.sm.transition(S.FAILED, "agent ended without verified success")
            except InvalidTransition:
                pass
        return self._result(success, final_text.strip(), self.active_command, calls_log)
