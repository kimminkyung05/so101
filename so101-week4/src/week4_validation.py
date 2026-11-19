"""Week-4 evidence runs (offline, no hardware): writes outputs/test_results/week4_*.json.

  python -m src.week4_validation              # coordinates + real-stack-on-MuJoCo + hardware status
Ground truth is read ONLY to score (coordinate error, final cube cell), never to plan.
"""
from __future__ import annotations

import json
import platform
import sys
import time

import numpy as np

from src import config


def _save(name, data) -> str:
    config.OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    p = config.OUTPUT_RESULTS / f"week4_{name}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(p.relative_to(config.PROJECT_ROOT))


def coordinate_errors(env) -> dict:
    """camera image -> detection -> robot_base (x, y): error vs true cube centre, per layout and cube,
    through the SimCamera model AND the real-camera path (CameraCalibration JSON model)."""
    from src.simulation.layouts import LAYOUTS, apply_layout
    from src.vision.camera import SimCamera
    from src.vision.real_camera import CameraCalibration, RealCamera
    from src.vision.request_perception import OfflinePerceiver

    class Frame:
        def __init__(self, img):
            self.img = img

        def read(self):
            return self.img
    rows = []
    for name in LAYOUTS:
        apply_layout(env, name)
        sim = SimCamera(env, "top_cam")
        img = sim.capture()
        real = RealCamera(Frame(img), CameraCalibration.from_pinhole(sim.pinhole()))
        truth = [o for o in env.all_objects() if o.position[2] > 0]
        for path, cam in (("sim_camera", sim), ("real_camera_path", real)):
            dets = OfflinePerceiver(env.grid).perceive(cam.capture(), cam.pinhole(), "").detections
            for o in truth:
                cand = [d for d in dets if d.color == o.color]
                d = min(cand, key=lambda d: np.hypot(*(np.array(d.world_xy) - o.position[:2])), default=None)
                err = None if d is None else float(np.hypot(*(np.array(d.world_xy) - o.position[:2]))) * 1000
                rows.append({"layout": name, "path": path, "object": o.name, "true_cell": o.grid_cell,
                             "detected_cell": d.grid_cell if d else None,
                             "true_xy_m": [round(float(v), 4) for v in o.position[:2]],
                             "detected_xy_m": [round(float(v), 4) for v in d.world_xy] if d else None,
                             "error_mm": None if err is None else round(err, 2)})
    errs = [r["error_mm"] for r in rows if r["error_mm"] is not None]
    return {"rows": rows, "detected": len(errs), "total": len(rows),
            "max_error_mm": round(max(errs), 2), "mean_error_mm": round(float(np.mean(errs)), 2),
            "cell_agreement": all(r["true_cell"] == r["detected_cell"] for r in rows if r["detected_cell"] or r["true_cell"]),
            "detector": "OpenCV HSV (offline perceiver)",
            "note": "Gemini detections use the same projection; they add the model's box error on top."}


def real_stack_on_mujoco(env) -> dict:
    """RealSO101Controller (hardware mode) over SimSO101Bus: every grid cell except the outlet as a source."""
    from src.agent.factory import build_real_controller
    from src.robot.real_so101 import KinematicModel
    from src.robot.sim_bus import SimSO101Bus
    from src.robot.task_interface import TaskRequest
    from src.simulation.grid_mapping import ALL_CELLS
    kin = KinematicModel()
    rows = []
    for cell in [c for c in ALL_CELLS if c != config.OUTLET_CELL]:
        env.reset(placements={"blue_box": cell})
        bus = SimSO101Bus(env)
        ctl = build_real_controller(bus=bus, joint_map=bus.jm, mode="hardware", hardware_enabled=True, kin=kin,
                                    sleep=bus.sleep, log=lambda s: None)
        p = env.object_state("blue_box").position
        t = time.time()
        r = ctl.execute(TaskRequest("pick_and_place", "blue_1", "blue", (float(p[0]), float(p[1])), cell, "C3"))
        o = env.object_state("blue_box")
        done = next((e for e in r.events if e.get("event") == "done"), {})
        grip = [e["gripper_rad"] for e in r.events if e.get("event") == "gripper_check"]
        rows.append({"source": cell, "controller_success": r.success, "failed_stage": r.failed_stage,
                     "reason": r.failure_reason, "final_cell": o.grid_cell,
                     "outlet_error_mm": round(env.grid.distance_to_cell_center("C3", *o.position[:2]) * 1000, 1),
                     "gripper_rad_while_holding": grip, "commands_sent": len(bus.sent),
                     "max_step_rad": done.get("max_step_rad"), "max_tracking_error_deg": done.get("max_tracking_error_deg"),
                     "sim_time_s": round(env.data.time, 1), "wall_time_s": round(time.time() - t, 1),
                     "verified_in_outlet": o.grid_cell == "C3"})
    ok = sum(r["controller_success"] and r["verified_in_outlet"] for r in rows)
    return {"rows": rows, "passed": ok, "total": len(rows),
            "what_this_proves": "TaskRequest -> real controller -> JointMap(deg/0..100) -> bus protocol -> physics, "
                                "with step/speed limits and gripper-feedback checks",
            "what_it_does_not_prove": "real servo behaviour, calibration, cabling, real camera"}


def hardware_status() -> dict:
    ports = []
    try:
        from serial.tools import list_ports
        ports = [{"device": p.device, "description": p.description} for p in list_ports.comports()]
        how = "pyserial"
    except ImportError:
        how = "pyserial not installed"
    try:
        import lerobot  # noqa: F401
        lerobot_ok = True
    except ImportError:
        lerobot_ok = False
    return {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
            "platform": platform.platform(), "lerobot_installed": lerobot_ok, "serial_ports": ports,
            "serial_port_listing": how, "status": "BLOCKED",
            "reason": "no SO-101 follower connected to this PC (no USB-serial bus adapter); lerobot not installed; "
                      "joint map not measured. No motor command was sent."}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    from src.simulation.mujoco_env import MujocoEnv
    env = MujocoEnv()
    out = {}
    c = coordinate_errors(env)
    out["coordinates"] = _save("coordinate_errors", c)
    print(f"coordinates: {c['detected']}/{c['total']} detected, max {c['max_error_mm']} mm, "
          f"mean {c['mean_error_mm']} mm, cells agree={c['cell_agreement']}")
    r = real_stack_on_mujoco(env)
    out["real_stack"] = _save("real_stack_on_mujoco", r)
    print(f"real stack on MuJoCo: {r['passed']}/{r['total']}")
    for row in r["rows"]:
        print(f"  {row['source']}: ok={row['controller_success']} final={row['final_cell']} "
              f"err={row['outlet_error_mm']} mm {row['failed_stage'] or ''} {row['reason'] or ''}")
    h = hardware_status()
    out["hardware"] = _save("hardware_status", h)
    print(f"hardware: {h['status']} - {h['reason']}")
    env.close()
    print(json.dumps(out, indent=2))
    return 0 if r["passed"] == r["total"] and c["cell_agreement"] else 1


if __name__ == "__main__":
    sys.exit(main())
