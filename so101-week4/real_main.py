"""Real SO-101 entry point (week 4). Nothing moves unless BOTH --execute-hardware and
--confirm-workspace-clear are given AND the preflight passes. Ctrl+C = stop (arm holds position).

  python real_main.py ports                                        # list serial ports (no connection)
  python real_main.py dry-run "파란 굿즈 뽑아줘" --sim-layout A --offline   # no hardware at all
  python real_main.py preflight --port COM5 --robot-id so101_a     # connect + read only (torque on, no motion)
  python real_main.py jog --port COM5 --robot-id so101_a --joint wrist_roll --delta 0.05 \\
         --execute-hardware --confirm-workspace-clear              # first small motion (and back)
  python real_main.py home --port COM5 --robot-id so101_a --execute-hardware --confirm-workspace-clear
  python real_main.py run "파란 굿즈 뽑아줘" --port COM5 --robot-id so101_a --camera 0 \\
         --camera-calib config/camera_calibration.json --offline --speed-scale 0.3 \\
         --execute-hardware --confirm-workspace-clear
Hardware procedure and checklist: docs/hardware_integration.md
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time

import numpy as np

from src import config


def _out(name: str, data: dict) -> str:
    config.OUTPUT_RESULTS.mkdir(parents=True, exist_ok=True)
    p = config.OUTPUT_RESULTS / f"real_{name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(p)


def _hardware_allowed(args) -> bool:
    if not (getattr(args, "execute_hardware", False) and getattr(args, "confirm_workspace_clear", False)):
        print("[REFUSED] motion needs --execute-hardware AND --confirm-workspace-clear "
              "(read docs/hardware_integration.md first)")
        return False
    return True


def _connect(args, mode: str, hardware_enabled: bool):
    from src.agent.factory import build_real_controller
    from src.robot.real_so101 import HardwareFault, JointMap, LeRobotSO101Bus
    bus = LeRobotSO101Bus(args.port, args.robot_id, calibration_dir=args.calibration_dir,
                          max_relative_target_deg=args.max_relative_target_deg)
    try:
        bus.connect()
    except HardwareFault as e:
        print(f"[BLOCKED] {e}")
        return None, None
    ctl = build_real_controller(bus=bus, joint_map=JointMap.load(args.joint_map), mode=mode,
                                hardware_enabled=hardware_enabled)
    return bus, ctl


def _with_stop(ctl, fn):
    """Run fn in a worker thread; Ctrl+C in the main thread -> ctl.request_stop()."""
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("r", fn()), daemon=True)
    t.start()
    try:
        while t.is_alive():
            t.join(0.1)
    except KeyboardInterrupt:
        ctl.request_stop()
        t.join(5.0)
    return box.get("r")


def cmd_ports(args) -> int:
    try:
        from serial.tools import list_ports
    except ImportError:
        print("pyserial not installed (comes with lerobot[feetech]); or run: lerobot-find-port")
        return 2
    ports = [{"device": p.device, "description": p.description, "vid": p.vid, "pid": p.pid}
             for p in list_ports.comports()]
    for p in ports:
        print(p)
    print("SO-101 bus adapters are usually CH340/CH343 USB serial (not Bluetooth). Confirm with lerobot-find-port.")
    return 0


def cmd_preflight(args) -> int:
    bus, ctl = _connect(args, "dry_run", False)
    if ctl is None:
        print("saved:", _out("preflight", {"status": "BLOCKED", "reason": "connection failed"}))
        return 3
    try:
        pf, st = ctl.preflight(), ctl.robot_state()
    finally:
        bus.disconnect()
    print(json.dumps({"preflight": pf, "state": st}, indent=2, ensure_ascii=False))
    print("saved:", _out("preflight", {"status": "PASS" if pf["ok"] else "FAIL", "preflight": pf, "state": st}))
    return 0 if pf["ok"] else 1


def cmd_jog(args) -> int:
    from src.robot.real_so101 import ARM_MOTORS, HardwareFault, MotionAborted, SafetyViolation
    if args.joint not in ARM_MOTORS:
        print(f"--joint must be one of {ARM_MOTORS}")
        return 2
    if not _hardware_allowed(args):
        return 4
    bus, ctl = _connect(args, "hardware", True)
    if ctl is None:
        return 3
    rec = {"joint": args.joint, "delta_rad": args.delta}
    try:
        pf = ctl.preflight()
        rec["preflight"] = pf
        if not pf["ok"]:
            print("[REFUSED] preflight failed:", pf["problems"])
            return 1
        if abs(args.delta) > ctl.limits.jog_max_rad:
            print(f"[REFUSED] |delta| > jog limit {ctl.limits.jog_max_rad} rad")
            return 1
        r = ctl.robot
        r.speed_scale = 0.3
        q0, g0 = r.arm_qpos(), r.gripper_qpos()
        q1 = q0.copy()
        q1[ARM_MOTORS.index(args.joint)] += args.delta

        def go():
            try:
                r.move(q1, g0, 1.0)
                q_mid = r.arm_qpos()
                r.move(q0, g0, 1.0)
                return {"ok": True, "reached_rad": q_mid.round(4).tolist(), "back_rad": r.arm_qpos().round(4).tolist(),
                        "max_tracking_error_deg": round(float(np.degrees(r.max_tracking_error)), 2)}
            except (MotionAborted, SafetyViolation, HardwareFault) as e:
                return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        rec["result"] = _with_stop(ctl, go)
        print(rec["result"])
        return 0 if rec["result"] and rec["result"]["ok"] else 1
    finally:
        bus.disconnect()
        print("saved:", _out("jog", rec))


def cmd_home(args) -> int:
    if not _hardware_allowed(args):
        return 4
    bus, ctl = _connect(args, "hardware", True)
    if ctl is None:
        return 3
    try:
        pf = ctl.preflight()
        if not pf["ok"]:
            print("[REFUSED] preflight failed:", pf["problems"])
            return 1
        ctl.robot.speed_scale = 0.3
        _with_stop(ctl, ctl.safe_home)
        print(ctl.robot_state())
        return 0
    finally:
        bus.disconnect()


def _agent_inputs(args, env=None):
    """Camera + perceiver for dry-run / run. --sim-layout uses the MuJoCo top camera as the image source."""
    from src.simulation.grid_mapping import DEFAULT_GRID
    from src.vision.request_perception import GeminiRequestPerceiver, OfflinePerceiver
    client = None
    if not args.offline:
        from src.agent.gemini_client import make_client
        client = make_client()
    perceiver = OfflinePerceiver(DEFAULT_GRID) if client is None else GeminiRequestPerceiver(client, DEFAULT_GRID)
    if env is not None:
        from src.vision.camera import SimCamera
        return SimCamera(env, "top_cam"), perceiver, client
    from src.vision.real_camera import CameraCalibration, LeRobotFrameSource, RealCamera
    src = LeRobotFrameSource(args.camera)
    src.connect()
    return RealCamera(src, CameraCalibration.load(args.camera_calib)), perceiver, client


def cmd_dry_run(args) -> int:
    from src.agent.factory import build_real_agent, build_real_controller
    env = None
    if args.sim_layout:
        from src.simulation.layouts import apply_layout
        from src.simulation.mujoco_env import MujocoEnv
        env = MujocoEnv()
        apply_layout(env, args.sim_layout)
    elif args.camera is None or not args.camera_calib:
        print("dry-run needs --sim-layout, or --camera and --camera-calib")
        return 2
    camera, perceiver, client = _agent_inputs(args, env)
    ctl = build_real_controller(bus=None, mode="dry_run")
    from src.simulation.grid_mapping import DEFAULT_GRID
    agent = build_real_agent(ctl, camera, perceiver, DEFAULT_GRID, client=client,
                             run_id=f"real_dryrun_{time.strftime('%Y%m%d_%H%M%S')}")
    res = agent.run(args.instruction)
    print(f"outcome={res.outcome}  message={res.message}")
    print("plan:", ctl.last_plan_summary)
    print("saved:", _out("dry_run", {"result": res.to_dict(), "plan": ctl.last_plan_summary,
                                     "image_source": f"MuJoCo layout {args.sim_layout}" if env else "real camera"}))
    return 0 if res.outcome in ("dry_run", "rejected", "clarification_needed") else 1


def cmd_run(args) -> int:
    if not _hardware_allowed(args):
        return 4
    from src.agent.factory import build_real_agent
    from src.simulation.grid_mapping import DEFAULT_GRID
    bus, ctl = _connect(args, "hardware", True)
    if ctl is None:
        return 3
    try:
        pf = ctl.preflight()
        if not pf["ok"]:
            print("[REFUSED] preflight failed:", pf["problems"])
            return 1
        camera, perceiver, client = _agent_inputs(args)
        agent = build_real_agent(ctl, camera, perceiver, DEFAULT_GRID, client=client)
        orig = ctl.execute

        def slow_execute(req):            # every hardware task runs at the requested reduced speed
            req.speed_scale = args.speed_scale
            return orig(req)
        ctl.execute = slow_execute
        res = _with_stop(ctl, lambda: agent.run(args.instruction))
        if res is None:
            print("[STOPPED] arm holding position; inspect, then: python real_main.py home ...")
            return 5
        print(f"outcome={res.outcome}  message={res.message}")
        print("saved:", _out("run", res.to_dict()))
        return 0 if res.success else 1
    finally:
        bus.disconnect()


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="Real SO-101 (LeRobot) tools - safe by default")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def hw(p, motion: bool):
        p.add_argument("--port", required=True, help="e.g. COM5 (find with: lerobot-find-port)")
        p.add_argument("--robot-id", required=True, help="LeRobot calibration id (lerobot-calibrate --robot.id)")
        p.add_argument("--calibration-dir", default=None)
        p.add_argument("--joint-map", default=str(config.PROJECT_ROOT / "config" / "so101_joint_map.json"))
        p.add_argument("--max-relative-target-deg", type=float, default=5.0)
        if motion:
            p.add_argument("--execute-hardware", action="store_true")
            p.add_argument("--confirm-workspace-clear", action="store_true")

    sub.add_parser("ports")
    hw(sub.add_parser("preflight"), False)
    p = sub.add_parser("jog")
    hw(p, True)
    p.add_argument("--joint", required=True)
    p.add_argument("--delta", type=float, required=True, help="rad, |delta| <= 0.10")
    hw(sub.add_parser("home"), True)
    for name in ("dry-run", "run"):
        p = sub.add_parser(name)
        p.add_argument("instruction")
        p.add_argument("--offline", action="store_true", help="OpenCV + rule parser instead of Gemini")
        p.add_argument("--camera", default=None, help="OpenCV index or path")
        p.add_argument("--camera-calib", default=None, help="CameraCalibration JSON")
        if name == "dry-run":
            p.add_argument("--sim-layout", default=None, help="use the MuJoCo top camera with this layout as input")
        else:
            hw(p, True)
            p.add_argument("--speed-scale", type=float, default=0.3)
    args = ap.parse_args(argv)
    if getattr(args, "camera", None) is not None and str(args.camera).isdigit():
        args.camera = int(args.camera)
    return {"ports": cmd_ports, "preflight": cmd_preflight, "jog": cmd_jog, "home": cmd_home,
            "dry-run": cmd_dry_run, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
