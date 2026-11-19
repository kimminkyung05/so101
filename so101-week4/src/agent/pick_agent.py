"""PickAgent (week 2): "파란 굿즈 뽑아줘" -> the requested cube is moved to the fixed outlet (C3).

Closed loop:  PERCEPTION (camera image + request -> Gemini/OpenCV) -> PLANNING (Python decision)
              -> EXECUTING (controller, TaskRequest/TaskResponse) -> VERIFYING (measured state +
              image re-check) -> COMPLETED | REPLANNING (max 2) | FAILED | AWAITING_USER

Two drivers over the same tools:
  run()                    deterministic loop
  run_function_calling()   Gemini decides which tool to call next
Success is decided by the verifier only.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src import config
from src.agent.dispense import COLOR_KO, DispenseDecision, decide
from src.agent.user_messages import build_user_message, classify_exception
from src.agent.state_manager import AgentState, InvalidTransition, RetryLimitExceeded, StateManager
from src.robot.task_interface import TaskRequest, TaskResponse
from src.vision.request_perception import PerceptionResult

S = AgentState
# week 4: failures that must NOT be retried automatically (operator stop, hardware fault, safety refusal)
NON_RETRYABLE_STAGES = ("aborted", "hardware", "safety")


@dataclass
class PickResult:
    run_id: str
    instruction: str
    outcome: str                      # completed | rejected | clarification_needed | failed | dry_run (week 4)
    success: bool
    message: str
    executed: bool
    attempts: int
    state_path: list[str]
    perception: list[dict] = field(default_factory=list)
    decision: dict | None = None
    task_requests: list[dict] = field(default_factory=list)
    task_responses: list[dict] = field(default_factory=list)
    verification: dict | None = None
    final_position: list[float] | None = None
    failures: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    tool_calls: list[dict] = field(default_factory=list)
    error: dict | None = None          # classified perception/API error (api_rate_limit / api_unavailable / recognition)
    user: dict | None = None           # short Korean message for the UI (src/agent/user_messages.py)
    relocations: list[dict] = field(default_factory=list)   # week 3: blockers moved before the target

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class ArtifactWriter:
    """Saves raw image, detection overlay and coordinate-transform JSON for every perception."""

    def __init__(self, run_id: str, enabled: bool = True):
        self.run_id, self.enabled = run_id, enabled
        self.paths: dict[str, str] = {}

    def save_perception(self, tag, rgb, camera_model, grid, perc: PerceptionResult, chosen_index=None):
        if not self.enabled or rgb is None:
            return
        import cv2
        from src.vision.camera import draw_grid_overlay
        config.OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
        base = config.OUTPUT_IMAGES / f"{self.run_id}_{tag}"
        cv2.imwrite(f"{base}_raw.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        hl = {config.OUTLET_CELL: (60, 60, 60)}
        overlay = draw_grid_overlay(rgb, camera_model, grid, perc.detections, highlight=hl)
        bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        for i, d in enumerate(perc.detections):
            if d.pixel_center:
                u, v = int(d.pixel_center[0]), int(d.pixel_center[1])
                col = (0, 200, 0) if i == chosen_index else (255, 255, 255)
                cv2.drawMarker(bgr, (u, v), col, cv2.MARKER_CROSS, 14, 2)
        cv2.putText(bgr, f"{perc.backend}: {perc.request.color} / {perc.request.status}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
        cv2.imwrite(f"{base}_detection.png", bgr)
        coords = {
            "camera": {"name": "top_cam", "width": camera_model.width, "height": camera_model.height,
                       "focal_px": round(camera_model.f, 3),
                       "position_m": [round(float(v), 4) for v in camera_model.position],
                       "rotation_world_from_cam": np.round(camera_model.rotation, 5).tolist()},
            "projection": "pixel ray intersected with the plane z = 0.03 m (cube top face)",
            "box_format": "box_2d = [ymin, xmin, ymax, xmax] normalised 0..1000",
            "detections": [d.to_dict() for d in perc.detections],
            "request": perc.request.to_dict(),
        }
        Path(f"{base}_coords.json").write_text(json.dumps(coords, ensure_ascii=False, indent=2), encoding="utf-8")
        self.paths[f"{tag}_raw"] = f"{base}_raw.png"
        self.paths[f"{tag}_detection"] = f"{base}_detection.png"
        self.paths[f"{tag}_coords"] = f"{base}_coords.json"

    def save_image(self, tag, rgb):
        if not self.enabled or rgb is None:
            return
        import cv2
        p = config.OUTPUT_IMAGES / f"{self.run_id}_{tag}.png"
        cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.paths[tag] = str(p)


class PickAgent:
    def __init__(self, *, camera, perceiver, controller, verifier, grid, body_resolver,
                 max_retries: int = config.MAX_RETRIES, log=print, run_id: str | None = None,
                 save_artifacts: bool = True, client=None, on_event=None, use_depth: bool = True):
        self.camera, self.perceiver, self.controller = camera, perceiver, controller
        self.verifier, self.grid, self.body_resolver = verifier, grid, body_resolver
        self.log, self.client = log, client
        self.on_event = on_event          # optional: (kind, payload) for live UIs; never changes behaviour
        self.use_depth = use_depth        # week 3: RGB-D pose (pose3d) when the camera provides depth
        self.multistep = False            # week 3: allow moving ONE blocking object before the target
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        self.art = ArtifactWriter(self.run_id, save_artifacts)
        self.sm = StateManager(max_retries, on_change=self._state_changed)
        self._reset_run()

    def _emit(self, kind, payload):
        if self.on_event:
            self.on_event(kind, payload)

    def _state_changed(self, s, note):
        self.log(f"[STATE] {s.value}  {note}")
        self._emit("state", {"state": s.value, "note": note, "retries": self.sm.retries})

    def _reset_run(self):
        self.sm.reset()
        self.instruction = ""
        self.perceptions: list[PerceptionResult] = []
        self.decision: DispenseDecision | None = None
        self.pending: dict[str, TaskRequest] = {}
        self.requests: list[dict] = []
        self.responses: list[TaskResponse] = []
        self.verification = None
        self.executed = False
        self.active_body: str | None = None
        self.timings: dict[str, float] = {}
        self.error: dict | None = None
        self.dry_run = False
        self.relocations: list[dict] = []

    def _t(self, key, dt):
        self.timings[key] = round(self.timings.get(key, 0.0) + dt, 2)

    # ================================================================== tools
    def tool_perceive(self) -> dict:
        if self.sm.state not in (S.PERCEPTION,):
            self.sm.transition(S.PERCEPTION, "capture top camera")
        state = self.controller.robot_state()
        if not state.get("at_home", True):
            self.controller.safe_home()                 # keep the camera view clear
        rgb = self.camera.capture() if self.camera is not None else None      # mock runs have no camera
        cam = self.camera.pinhole() if self.camera is not None else None
        t = time.time()
        perc = self.perceiver.perceive(rgb, cam, self.instruction)
        if self.use_depth and self.camera is not None and hasattr(self.camera, "capture_depth"):
            from src.vision.pose3d import enrich_detections
            perc.pose_notes = enrich_detections(perc.detections, self.camera.capture_depth(), cam, self.grid, rgb)
        self._t("perception_s", time.time() - t)
        self.perceptions.append(perc)
        tag = f"perception{len(self.perceptions)}"
        chosen = next(iter(perc.request.matching_indices), None) if len(perc.request.matching_indices) == 1 else None
        self.art.save_perception(tag, rgb, cam, self.grid, perc, chosen)
        self._emit("perception", {**perc.to_dict(), "ids": _ids(perc), "artifacts": dict(self.art.paths)})
        self.log(f"[PERCEPTION] {perc.backend} ({perc.latency_s:.1f}s) request={perc.request.color}/"
                 f"{perc.request.status}  objects=" +
                 ", ".join(f"{d.color}@{d.grid_cell or 'outside'}({d.world_xy[0]:.3f},{d.world_xy[1]:.3f})"
                           for d in perc.detections))
        return {"ok": True, "backend": perc.backend, "request": perc.request.to_dict(),
                "objects": [{"object_id": oid, "color": d.color, "grid_cell": d.grid_cell,
                             "world_xy": [round(v, 4) for v in d.world_xy]}
                            for oid, d in zip(_ids(perc), perc.detections)]}

    def tool_plan(self) -> dict:
        if not self.perceptions:
            return {"ok": False, "error": "perceive first"}
        if self.sm.state != S.PLANNING:
            self.sm.transition(S.PLANNING, "decide target")
        perc = self.perceptions[-1]
        self.decision = decide(perc, self.controller.check_reachable)
        self.log(f"[DECISION] {self.decision.code}: {self.decision.message}")
        self._emit("decision", self.decision.to_dict())
        if not self.decision.ok:
            return {"ok": False, "code": self.decision.code, "message": self.decision.message,
                    "candidates": self.decision.candidates}
        req = self.decision.request
        idx = _ids(perc).index(req.object_id)
        req.expected_sim_body = self.body_resolver(perc.detections[idx])
        from src.robot.scene_model import obstacles_from_detections
        req.obstacles = obstacles_from_detections(perc.detections, _ids(perc), idx)
        task_id = f"task_{len(self.requests) + 1}"
        self.pending[task_id] = req
        self.requests.append(req.to_dict())
        return {"ok": True, "task_id": task_id, "request": req.to_dict(), "message": self.decision.message}

    def tool_execute(self, task_id: str) -> dict:
        if task_id not in self.pending:
            return {"ok": False, "error": f"unknown task_id '{task_id}'"}
        if self.sm.state != S.PLANNING:
            return {"ok": False, "error": f"cannot execute in state {self.sm.state.value}"}
        req = self.pending.pop(task_id)
        self.sm.transition(S.EXECUTING, f"{req.object_id} {req.source_cell} -> {req.target_cell}")
        self.verifier.snapshot()
        self.active_body = req.expected_sim_body
        resp = self.controller.execute(req)
        if getattr(resp, "dry_run", False):
            self.dry_run = True              # week 4: dry-run = plan + safety checks only, nothing moved
        elif _robot_moved(resp):             # week 3: only count a task as executed if the robot moved
            self.executed = True
        self._t("execution_s", resp.execution_time_s)
        self.responses.append(resp)
        self._emit("execution", {k: v for k, v in resp.to_dict().items() if k != "events"})
        if resp.success:
            self.log(f"[EXEC] ok  final={resp.final_cell} err={resp.position_error_mm} mm  ({resp.execution_time_s}s)")
        else:
            self.log(f"[EXEC] FAILED at {resp.failed_stage}: {resp.failure_reason}")
            self.sm.record_failure(resp.failed_stage, resp.failure_reason)
        return {"ok": resp.success, **{k: v for k, v in resp.to_dict().items() if k != "events"}}

    def tool_verify(self) -> dict:
        if self.sm.state != S.EXECUTING or self.active_body is None:
            return {"ok": False, "error": "verify only right after an execution"}
        self.sm.transition(S.VERIFYING, "measure object + re-check image")
        req = self.decision.request if self.decision else None
        v = self.verifier.verify(self.active_body, config.OUTLET_CELL,
                                 requested_color=req.object_color if req else None)
        self.verification = v.to_dict()
        self._emit("verification", self.verification)
        self.log(f"[VERIFY] success={v.success} observed={v.observed_cell} dist={v.distance_to_center_mm} mm "
                 f"failed={v.failure_reason() or '-'}")
        if v.success:
            self.sm.transition(S.COMPLETED, f"{self.active_body} verified in {config.OUTLET_CELL}")
        else:
            self.sm.record_failure("verification", v.failure_reason())
        return {"ok": True, "task_success": v.success, **{k: v2 for k, v2 in v.to_dict().items()}}

    def tool_replan(self, reason: str) -> dict:
        if self.dry_run:
            return {"ok": False, "error": "dry-run mode: nothing was executed, there is nothing to retry"}
        if self.responses and self.responses[-1].failed_stage in NON_RETRYABLE_STAGES:
            return {"ok": False, "error": f"'{self.responses[-1].failed_stage}' failures are not retried "
                                          "automatically; an operator must inspect the robot"}
        try:
            self.sm.transition(S.REPLANNING, reason)
            return {"ok": True, "retries_used": self.sm.retries}
        except RetryLimitExceeded as e:
            self.controller.safe_home()
            return {"ok": False, "error": str(e)}

    def tool_robot_state(self) -> dict:
        return {"ok": True, "agent_state": self.sm.state.value, **self.controller.robot_state()}

    # ================================================================== deterministic loop
    def run(self, instruction: str) -> PickResult:
        self._reset_run()
        self.instruction = instruction
        t0 = time.time()
        self.log(f"[USER] {instruction}")
        while True:
            err = self._perceive_with_retry()
            if err is not None:
                self.sm.transition(S.FAILED, "perception error")
                return self._finish("failed", f"인식 단계 오류로 중단했습니다 (재촬영 재시도 포함): {err}", t0)
            p = self.tool_plan()
            if not p["ok"]:
                if self.decision and self.decision.needs_user:
                    self.sm.transition(S.AWAITING_USER, "ambiguous request")
                    return self._finish("clarification_needed", self.decision.message, t0)
                if self.executed:
                    # we already moved once and now the scene no longer allows it -> stop safely
                    self.sm.transition(S.FAILED, f"replan rejected: {p.get('code')}")
                    self.controller.safe_home()
                    return self._finish("failed", f"재계획 불가: {p.get('message')}", t0)
                self.sm.transition(S.FAILED, f"rejected: {p.get('code')}")
                return self._finish("rejected", p["message"], t0)
            ex = self.tool_execute(p["task_id"])
            if ex.get("dry_run"):
                self.sm.transition(S.FAILED, "dry-run: no motion sent")
                return self._finish("dry_run", str(ex.get('failure_reason')), t0)
            if ex["ok"]:
                v = self.tool_verify()
                if not v.get("ok"):
                    # nothing measurable (e.g. no object matched the target): a failed verification
                    self.sm.record_failure("verification", v.get("error", "verification unavailable"))
                    if self.sm.state == S.EXECUTING:
                        self.sm.transition(S.VERIFYING, "verification unavailable")
                if v.get("task_success"):
                    resp = self.responses[-1]
                    return self._finish("completed",
                                        f"완료: {COLOR_KO.get(self.decision.request.object_color, '')} 굿즈를 "
                                        f"{self.decision.request.source_cell}에서 배출구({config.OUTLET_CELL})로 "
                                        f"옮겼습니다 (중심 오차 {resp.position_error_mm} mm).", t0)
                reason = f"verification failed: {self.sm.failures[-1]['reason']}"
            else:
                reason = f"{ex['failed_stage']}: {ex['failure_reason']}"
                if ex.get("failed_stage") in NON_RETRYABLE_STAGES:
                    self.sm.transition(S.FAILED, f"{ex['failed_stage']}: not retried")
                    return self._finish("failed", f"안전 중단 ({ex['failed_stage']}): {ex['failure_reason']} "
                                                  "- 자동 재시도하지 않습니다. 로봇 상태를 확인해 주세요.", t0)
                if ex["failed_stage"] in ("planning", "validation"):
                    # deterministic: the same scene gives the same answer, so retrying is pointless ...
                    moved = self.multistep and self._try_relocate(ex)
                    if not moved:                     # ... unless a blocker could be moved out of the way
                        self.sm.transition(S.FAILED, "no collision-free grasp")
                        return self._finish("failed", f"파지 계획 실패: {ex['failure_reason']}", t0)
                    reason = f"blocker {self.relocations[-1]['object']} moved to {self.relocations[-1]['to_cell']}"
            r = self.tool_replan(reason)
            if not r["ok"]:
                return self._finish("failed", f"재시도 {self.sm.max_retries}회 후에도 실패해 안전 위치로 복귀하고 "
                                              f"중단했습니다. 마지막 원인: {reason}", t0)

    MAX_RELOCATIONS = 1

    def _try_relocate(self, ex) -> bool:
        """Multi-step: the target cannot be grasped because a jaw would hit another DETECTED object.
        Move that object to a free, reachable cell (normal pick & place, verified), then the caller
        re-perceives and plans the target again. Returns True when the blocker was moved."""
        import re

        from src.robot.task_interface import TaskRequest
        from src.simulation.grid_mapping import ALL_CELLS
        if len(self.relocations) >= self.MAX_RELOCATIONS or not self.perceptions or not self.decision:
            return False
        perc, target_req = self.perceptions[-1], self.decision.request
        from src.robot.scene_model import obstacles_from_detections, source_of
        named = set(re.findall(r"'([A-Za-z0-9_]+)'", ex.get("failure_reason") or ""))
        # real controller: collisions name perceived obstacles ('obs_<detection id>'), not simulator bodies
        named_ids = {source_of(n) for n in named} - {None, target_req.object_id}
        ids = _ids(perc)
        cands = []
        for d, did in zip(perc.detections, ids):
            body = self.body_resolver(d)
            if did in named_ids or (body and body in named and body != target_req.expected_sim_body):
                cands.append((d, body))
        if not cands:
            self.log("[MULTISTEP] the blocking object is not among the detections -> cannot relocate")
            return False
        det, body = cands[0]
        tx, ty = target_req.source_xy
        occupied = [o.world_xy for o in perc.detections]
        free = []
        for cell in ALL_CELLS:
            c = self.grid.cell_center(cell)
            if cell in (config.OUTLET_CELL, target_req.source_cell):
                continue
            # free = no detected object centre within 40 mm (the planner still collision-checks the placement)
            if any(np.hypot(c[0] - x, c[1] - y) < 0.04 for x, y in occupied):
                continue
            if not self.controller.check_reachable(cell)[0]:
                continue
            free.append((float(np.hypot(c[0] - tx, c[1] - ty)), cell))
        if not free:
            self.log("[MULTISTEP] no free cell for the blocker")
            return False
        tried = []
        for _dist, temp in sorted(free, reverse=True):      # farthest from the target first
            req = TaskRequest("pick_and_place", f"blocker_{det.color}", det.color, tuple(det.world_xy),
                              det.grid_cell, temp, det.yaw, expected_sim_body=body,
                              obstacles=obstacles_from_detections(perc.detections, ids,
                                                                  perc.detections.index(det)))
            if det.shape is not None or det.xyz is not None:
                from src.vision.pose3d import grasp_params
                g = grasp_params(det)
                req.shape, req.source_z, req.object_half_height = g["shape"], g["centre_z"], g["half_height"]
                req.grasp_height, req.symmetry = g["grasp_height"], g["symmetry"]
            self.log(f"[MULTISTEP] {target_req.object_id} is blocked by {det.color} {det.shape} -> "
                     f"try moving it to {temp} first")
            self.verifier.snapshot()
            resp = self.controller.execute(req)
            if resp.failed_stage == "planning":             # no motion happened: try the next free cell
                tried.append({"cell": temp, "reason": (resp.failure_reason or "")[:200]})
                self.log(f"[MULTISTEP]   {temp}: no safe plan ({(resp.failure_reason or '')[:90]})")
                continue
            break
        else:
            self.relocations.append({"object": body, "color": det.color, "shape": det.shape,
                                     "from_cell": det.grid_cell, "to_cell": None, "success": False,
                                     "failed_stage": "planning", "reason": "no free cell reachable safely",
                                     "cells_tried": tried})
            self.log("[MULTISTEP] no free cell can be reached safely -> stop")
            return False
        self._emit("relocation", {"object": body, "color": det.color, "shape": det.shape, "to_cell": temp})
        self.requests.append(req.to_dict())          # keep requests / responses aligned per attempt
        self.responses.append(resp)
        ok = resp.success
        if ok:
            self.executed = True
            v = self.verifier.verify(body, temp, requested_color=det.color)
            ok = bool(v.checks.get("requested_object_in_outlet")) and bool(v.checks.get("resting_on_table"))
        elif resp.failed_stage not in ("validation", "planning"):
            self.executed = True
        self.relocations.append({"object": body, "color": det.color, "shape": det.shape,
                                 "from_cell": det.grid_cell, "to_cell": temp, "success": bool(ok),
                                 "failed_stage": resp.failed_stage, "reason": resp.failure_reason,
                                 "cells_tried": tried})
        self.log(f"[MULTISTEP] relocation {'ok' if ok else 'FAILED'}: {body} -> {temp}")
        return bool(ok)

    PERCEPTION_RETRIES = 1     # recognition failure -> re-capture the image and try once more

    def _perceive_with_retry(self) -> str | None:
        """Recognition failure = exception (API / format error) or no object detected at all.
        On failure: record it, take a NEW camera image and try once more. Returns an error or None."""
        last = None
        for attempt in range(self.PERCEPTION_RETRIES + 1):
            try:
                out = self.tool_perceive()
                if out["objects"]:
                    return None
                last = "no object detected in the image"
            except Exception as e:  # noqa: BLE001 - API / parsing errors
                last = f"{type(e).__name__}: {e}"
                self.error = classify_exception(e)
            self.sm.record_failure("perception", last)
            if self.error and self.error["type"] == "api_rate_limit":
                # quota exhausted: a new photo cannot help and another call only burns quota
                self.log("[PERCEPTION] AI request limit reached (429); not retrying")
                return last
            self._emit("perception_retry", {"attempt": attempt + 1, "reason": last})
            if attempt < self.PERCEPTION_RETRIES:
                self.log(f"[PERCEPTION] recognition failed ({last[:120]}); re-capturing and retrying once")
        if self.perceptions and not self.perceptions[-1].detections:
            return None              # empty scene twice: let the decision step report "not found"
        return last

    def _finish(self, outcome, message, t0, tool_calls=None) -> PickResult:
        self.timings["total_s"] = round(time.time() - t0, 2)
        if self.camera is not None:
            try:
                self.art.save_image("final", self.camera.capture())
            except Exception:  # noqa: BLE001
                pass
        last = self.responses[-1] if self.responses else None
        final = self.verification["final_position"] if self.verification else (last.final_position if last else None)
        res = PickResult(self.run_id, self.instruction, outcome, outcome == "completed", message, self.executed,
                         len(self.responses), self.sm.path(), [p.to_dict() for p in self.perceptions],
                         self.decision.to_dict() if self.decision else None, self.requests,
                         [r.to_dict() for r in self.responses], self.verification, final,
                         list(self.sm.failures), dict(self.timings), dict(self.art.paths), tool_calls or [],
                         self.error, None, list(self.relocations))
        res.user = build_user_message(res)
        self.log(f"[RESULT] {outcome.upper()}: {message}")
        self._emit("result", {"outcome": outcome, "success": res.success, "message": message,
                              "executed": res.executed, "attempts": res.attempts,
                              "final_position": res.final_position, "timings": res.timings, "user": res.user})
        return res

    # ================================================================== Gemini function calling
    SYSTEM_PROMPT = """You control a goods-dispensing SO-101 robot arm. The user asks for goods by colour
in Korean (e.g. "파란 굿즈 뽑아줘"). The fixed outlet is cell C3. Answer the user in Korean.
Procedure:
1. perceive_scene (camera + your vision). 2. plan_dispense - Python decides; if ok=false do NOT
execute: tell the user the message (for "ambiguous", ask which one and stop).
3. execute_task(task_id). 4. verify_task - the ONLY source of truth.
5. If execution or verification failed: request_replan, then perceive_scene and plan again.
Stop when request_replan returns ok=false. Never claim success unless verify_task said task_success=true.
If execute_task returns dry_run=true the robot did NOT move: tell the user it was a dry run and stop."""

    def _declarations(self):
        from google.genai import types

        def fd(name, desc, props=None, req=None):
            schema = {"type": "object", "properties": props or {}}
            if req:
                schema["required"] = req
            return types.FunctionDeclaration(name=name, description=desc, parameters_json_schema=schema)
        return [types.Tool(function_declarations=[
            fd("perceive_scene", "Capture the top camera image and detect the cubes + read the request."),
            fd("plan_dispense", "Validate the request against the detections and create a task."),
            fd("execute_task", "Execute a planned task on the robot.", {"task_id": {"type": "string"}}, ["task_id"]),
            fd("verify_task", "Measure whether the requested cube is in the outlet and nothing else moved."),
            fd("request_replan", "Enter bounded REPLANNING after a failure.", {"reason": {"type": "string"}},
               ["reason"]),
            fd("get_robot_state", "Robot joints, gripper and agent state."),
        ])]

    def _dispatch(self, name, args):
        table = {"perceive_scene": self.tool_perceive, "plan_dispense": self.tool_plan,
                 "execute_task": lambda: self.tool_execute(str(args.get("task_id", ""))),
                 "verify_task": self.tool_verify,
                 "request_replan": lambda: self.tool_replan(str(args.get("reason", ""))),
                 "get_robot_state": self.tool_robot_state}
        if name not in table:
            return {"ok": False, "error": f"unknown tool '{name}'"}
        try:
            return table[name]()
        except InvalidTransition as e:
            return {"ok": False, "error": f"not allowed now: {e}"}
        except Exception as e:  # noqa: BLE001
            if name == "perceive_scene":
                self.error = classify_exception(e)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def run_function_calling(self, instruction: str, max_turns: int = 14) -> PickResult:
        if self.client is None:
            raise RuntimeError("function calling needs a Gemini client")
        from google.genai import types
        from src.agent.gemini_client import generate
        self._reset_run()
        self.instruction = instruction
        t0 = time.time()
        self.log(f"[USER] {instruction}")
        cfg = dict(system_instruction=self.SYSTEM_PROMPT, tools=self._declarations(), temperature=0.0,
                   automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=instruction)])]
        calls, text = [], ""
        for _ in range(max_turns):
            t = time.time()
            try:
                resp = generate(self.client, contents, config_kwargs=cfg)
            except Exception as e:  # noqa: BLE001 - the agent LLM itself failed (429, network...)
                self.error = classify_exception(e)
                self.sm.record_failure("agent_llm", f"{type(e).__name__}: {e}")
                text = ""
                break
            self._t("llm_s", time.time() - t)
            if resp.candidates:
                contents.append(resp.candidates[0].content)
            fcs = resp.function_calls or []
            if not fcs:
                text = resp.text or ""
                break
            parts = []
            for fc in fcs:
                args = dict(fc.args or {})
                out = self._dispatch(fc.name, args)
                self.log(f"[GEMINI→TOOL] {fc.name}({json.dumps(args, ensure_ascii=False)}) -> ok={out.get('ok')}")
                calls.append({"tool": fc.name, "args": args, "ok": out.get("ok")})
                parts.append(types.Part.from_function_response(name=fc.name, response=_jsonable(out)))
            contents.append(types.Content(role="user", parts=parts))
        else:
            text = "(max turns reached)"
        self.log(f"[GEMINI] {text}")
        if self.sm.state == S.COMPLETED:
            outcome = "completed"
        elif self.decision is not None and self.decision.needs_user and not self.executed:
            outcome = "clarification_needed"
            self._try(S.AWAITING_USER, "ambiguous request")
        elif self.dry_run:
            outcome = "dry_run"
            self._try(S.FAILED, "dry-run: no motion sent")
        elif self.decision is not None and not self.decision.ok and not self.executed:
            outcome = "rejected"
            self._try(S.FAILED, f"rejected: {self.decision.code}")
        else:
            outcome = "failed"
            self._try(S.FAILED, "ended without verified success")
            last = self.responses[-1] if self.responses else None
            if self.executed and not (last and last.failed_stage in NON_RETRYABLE_STAGES):
                self.controller.safe_home()
        return self._finish(outcome, text.strip(), t0, calls)

    def _try(self, state, note):
        if self.sm.state != state:
            try:
                self.sm.transition(state, note)
            except InvalidTransition:
                pass


def _ids(perc: PerceptionResult) -> list[str]:
    from src.agent.dispense import assign_ids
    return assign_ids(perc)


def _jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def _robot_moved(resp: TaskResponse) -> bool:
    """Did the controller actually move the robot for this response?
    week 3: validation / planning failures never move. week 4: dry-run never moves; the real
    controller marks the first motion command with a `motion_started` event, so its pre-motion
    refusals (preflight -> "hardware", static plan check -> "safety") are not counted as executed."""
    if resp.failed_stage in ("validation", "planning", "dry_run") or getattr(resp, "dry_run", False):
        return False
    if getattr(resp, "controller", None) == "real_so101":
        return any(e.get("event") == "motion_started" for e in resp.events)
    return True
