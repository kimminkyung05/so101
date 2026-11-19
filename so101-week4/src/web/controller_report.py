"""Week 4 dashboard data: controller state, preflight, plan summary, runtime safety checks, hardware status.

Pure functions over what the controller already reports (TaskResponse.events, robot_state(),
preflight()). Must be called on the SimWorker thread when the controller drives MuJoCo
(robot_state / preflight read the bus = the simulation). Nothing here sends a motion command.
"""
from __future__ import annotations

import time

from src import config

CHECK_EVENTS = {"gripper_check", "pose_check", "grasp_check", "lift_check", "hold_check", "identity_check",
                "aborted", "hardware_fault", "safety_violation", "robot_table_contact"}


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - a broken reading is shown, never raised into the job
        return {"error": f"{type(e).__name__}: {e}"}


def _limits(ctl) -> dict | None:
    lim = getattr(ctl, "limits", None)
    if lim is None:
        return None
    return {"max_joint_speed_rad_s": lim.max_joint_speed, "max_step_rad": lim.max_step_rad,
            "joint_margin_rad": lim.margin, "min_tool_z_mm": round(lim.min_tool_z * 1000, 1),
            "max_tracking_error_deg": round(lim.max_tracking_error * 57.29578, 1),
            "pose_tolerance_mm": round(lim.pose_tolerance * 1000, 1)}


def check_rows(events: list[dict], ctl=None) -> list[dict]:
    """TaskResponse.events -> rows {stage, check, value, limit, ok} for the safety table."""
    lim = getattr(ctl, "limits", None)
    rows = []
    for e in events or []:
        ev, st = e.get("event"), e.get("stage")
        if ev == "gripper_check":
            rows.append({"stage": st, "check": "그리퍼 피드백 (물체 유지)", "value": f"{e['gripper_rad']:.3f} rad",
                         "limit": f"> {e['empty_threshold_rad']} rad", "ok": e["gripper_rad"] >= e["empty_threshold_rad"]})
        elif ev == "pose_check":
            tol = round(lim.pose_tolerance * 1000, 1) if lim is not None else 10.0
            rows.append({"stage": st, "check": "도착 자세 오차", "value": f"{e['ee_error_mm']} mm",
                         "limit": f"≤ {tol} mm", "ok": e["ee_error_mm"] <= tol})
        elif ev == "grasp_check":
            rows.append({"stage": st, "check": "양쪽 집게 접촉", "value": "접촉" if e.get("is_grasping") else "없음",
                         "limit": "접촉", "ok": bool(e.get("is_grasping"))})
        elif ev == "lift_check":
            dz = e.get("object_dz", 0.0)
            rows.append({"stage": st, "check": "들어 올린 높이", "value": f"{dz * 100:.1f} cm", "limit": "≥ 2.0 cm",
                         "ok": dz >= 0.02 and bool(e.get("is_grasping", True))})
        elif ev == "hold_check":
            rows.append({"stage": st, "check": "운반 중 유지", "value": "유지" if e.get("is_grasping") else "놓침",
                         "limit": "유지", "ok": bool(e.get("is_grasping"))})
        elif ev == "identity_check":
            held = e.get("held") or []
            rows.append({"stage": st, "check": "집은 물체 확인", "value": ", ".join(held) or "없음",
                         "limit": e.get("expected"), "ok": e.get("expected") in held})
        elif ev == "robot_table_contact":
            rows.append({"stage": st, "check": "로봇-테이블 접촉", "value": ", ".join(e.get("links", [])),
                         "limit": "집게만 허용", "ok": all(x in ("gripper", "moving_jaw_so101_v1") for x in e.get("links", []))})
        elif ev == "aborted":
            rows.append({"stage": st, "check": "비상 정지", "value": e.get("detail", ""), "limit": "-", "ok": False})
        elif ev == "hardware_fault":
            rows.append({"stage": st, "check": "하드웨어 / 추종 오차", "value": e.get("detail", ""), "limit": "-", "ok": False})
        elif ev == "safety_violation":
            rows.append({"stage": st, "check": "안전 한계", "value": e.get("detail", ""), "limit": "-", "ok": False})
    return rows


def controller_report(ctl, req=None, resp=None, phase: str = "idle") -> dict:
    name = getattr(ctl, "name", type(ctl).__name__)
    rep = {"phase": phase, "controller": name, "mode": getattr(ctl, "mode", None),
           "stop_supported": hasattr(ctl, "request_stop"), "state": _safe(ctl.robot_state),
           "limits": _limits(ctl), "t": round(time.time(), 2),
           # which bus the real controller talks to: SimSO101Bus (MuJoCo) | FakeSO101Bus | LeRobotSO101Bus | None
           "bus": type(ctl.robot.bus).__name__ if getattr(ctl, "robot", None) is not None else None}
    if hasattr(ctl, "preflight"):
        rep["preflight"] = _safe(ctl.preflight)
    if req is not None:
        rep["request"] = req.to_dict()
    if resp is not None:
        ev = resp.events or []
        plan = next((e for e in ev if e.get("event") == "plan_validated"), None)
        done = next((e for e in ev if e.get("event") == "done"), None)
        rep["response"] = {"success": resp.success, "failed_stage": resp.failed_stage,
                           "failure_reason": resp.failure_reason, "dry_run": getattr(resp, "dry_run", False),
                           "execution_time_s": resp.execution_time_s,
                           "moved": any(e.get("event") == "motion_started" for e in ev) if name == "real_so101"
                           else resp.failed_stage not in ("validation", "planning")}
        if plan:
            rep["plan"] = {k: v for k, v in plan.items() if k not in ("stage", "event")}
        if done:
            rep["motion"] = {k: v for k, v in done.items() if k not in ("stage", "event")}
        rep["checks"] = check_rows(ev, ctl)
    return rep


def hardware_status() -> dict:
    """Read-only environment check for the real arm (no connection is opened, nothing is sent)."""
    from src.robot.real_so101 import DEFAULT_JOINT_MAP, JointMap
    out = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "web_can_drive_hardware": False,
           "how_to_run_hardware": "python real_main.py preflight / jog / run (docs/hardware_integration.md)"}
    try:
        import lerobot  # noqa: F401
        out["lerobot_installed"] = True
    except ImportError:
        out["lerobot_installed"] = False
    try:
        from serial.tools import list_ports
        out["serial_ports"] = [{"device": p.device, "description": p.description} for p in list_ports.comports()]
    except ImportError:
        out["serial_ports"] = None                       # pyserial comes with lerobot[feetech]
    try:
        jm = JointMap.load(DEFAULT_JOINT_MAP)
        out["joint_map"] = {"path": "config/so101_joint_map.json", "verified": jm.verified, "notes": jm.notes}
    except Exception as e:  # noqa: BLE001
        out["joint_map"] = {"path": "config/so101_joint_map.json", "verified": False, "error": str(e)}
    cam = config.PROJECT_ROOT / "config" / "camera_calibration.json"
    if cam.exists():
        try:
            from src.vision.real_camera import CameraCalibration
            out["camera_calibration"] = {"path": "config/camera_calibration.json",
                                         "verified": CameraCalibration.load(cam).verified}
        except Exception as e:  # noqa: BLE001
            out["camera_calibration"] = {"path": "config/camera_calibration.json", "verified": False, "error": str(e)}
    else:
        out["camera_calibration"] = {"path": "config/camera_calibration.json", "exists": False, "verified": False}
    blockers = []
    if not out["lerobot_installed"]:
        blockers.append('LeRobot 미설치 (pip install "lerobot[feetech]")')
    if out["serial_ports"] is None:
        blockers.append("직렬 포트를 확인할 수 없음 (pyserial 없음)")
    if not out["joint_map"].get("verified"):
        blockers.append("관절 맵 미검증 (sim↔real 실측 필요)")
    if not out["camera_calibration"].get("verified"):
        blockers.append("실물 카메라 캘리브레이션 없음")
    blockers.append("SO-101 연결 미확인 (real_main.py preflight로 확인)")
    out["blockers"] = blockers
    out["status"] = "BLOCKED"            # the web never confirms a connection; only real_main.py preflight can
    return out
