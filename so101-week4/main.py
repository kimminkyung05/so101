"""PickAgent (week 4) - "파란 굿즈 뽑아줘" -> requested cube to the fixed outlet (C3) in MuJoCo.

Examples (PowerShell, so101-week4 folder, venv active):
  python main.py "파란 굿즈 뽑아줘." --layout A --offline --controller real-sim      # real-arm stack on MuJoCo
  python main.py "파란 굿즈 뽑아줘." --layout A --offline --controller real-dry-run  # plan + safety only
  (real hardware: python real_main.py --help)
  python main.py "파란 굿즈 뽑아줘." --layout A
  python main.py "빨간 굿즈 하나 줘." --layout B --viewer --hold
  python main.py "초록색 상자 가져다줘." --layout B --mode fc
  python main.py "파란 굿즈 뽑아줘." --layout A --offline                    # no Gemini (OpenCV + rules)
  python main.py "파란 굿즈 뽑아줘." --layout A --fault gripper_stuck_open    # recovery demo
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from src import config
from src.simulation.layouts import LAYOUTS, apply_layout
from src.simulation.mujoco_env import MujocoEnv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PickAgent: Gemini Robotics ER 2 + MuJoCo SO-101 goods dispenser")
    ap.add_argument("instruction", nargs="?", default="파란 굿즈 뽑아줘.")
    ap.add_argument("--layout", choices=list(LAYOUTS), default="A")
    ap.add_argument("--mode", choices=["pipeline", "fc"], default="pipeline",
                    help="pipeline: deterministic closed loop / fc: Gemini function calling")
    ap.add_argument("--offline", action="store_true", help="no Gemini: OpenCV detection + rule parser")
    ap.add_argument("--fault", choices=["gripper_stuck_open"], default=None, help="inject a fault (simulation)")
    ap.add_argument("--perception", choices=["json", "function_call"], default="json",
                    help="gemini perception: structured JSON or report_scene function call")
    ap.add_argument("--controller", choices=["mujoco", "real-sim", "real-dry-run"], default="mujoco",
                    help="mujoco: week-2 controller / real-sim: RealSO101Controller over a MuJoCo bus / "
                         "real-dry-run: RealSO101Controller, plan + safety checks only")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer (real time)")
    ap.add_argument("--hold", action="store_true", help="keep the viewer open after the task")
    ap.add_argument("--video", default=None, help="record a video from the front camera (.webm plays inside VS Code, .mp4 in external players)")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    from src.agent.factory import build_sim_agent
    client = None
    if not args.offline:
        from src.agent.gemini_client import GeminiUnavailable, make_client
        try:
            client = make_client()
        except GeminiUnavailable as e:
            print(f"[ERROR] {e}. Use --offline to run without Gemini.")
            return 2
    if args.mode == "fc" and client is None:
        print("[ERROR] --mode fc needs Gemini")
        return 2

    for d in (config.OUTPUT_IMAGES, config.OUTPUT_LOGS, config.OUTPUT_RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    env = MujocoEnv(viewer=args.viewer)
    apply_layout(env, args.layout)
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{args.layout}"
    lines: list[str] = []

    def log(s):
        lines.append(s)
        print(s, flush=True)

    agent = build_sim_agent(env, backend="opencv" if args.offline else "gemini", client=client,
                            fault=args.fault, log=log, run_id=run_id, perception_mode=args.perception,
                            controller=args.controller)
    if args.video:
        env.start_recording("front_cam", every=10)
    try:
        res = agent.run_function_calling(args.instruction) if args.mode == "fc" else agent.run(args.instruction)
    except KeyboardInterrupt:
        print("[ABORT] viewer closed / interrupted")
        return 130
    finally:
        if args.video:
            print(f"[VIDEO] {env.stop_recording(args.video)}")
    (config.OUTPUT_RESULTS / f"{run_id}.json").write_text(
        json.dumps(res.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (config.OUTPUT_LOGS / f"{run_id}.log").write_text("\n".join(lines), encoding="utf-8")
    print("\n================ RESULT ================")
    print(f"outcome     : {res.outcome}  (success={res.success}, executed={res.executed}, attempts={res.attempts})")
    print(f"user msg    : {res.user['icon']} {res.user['message']}" + (f" ({res.user['hint']})" if res.user.get('hint') else ""))
    print(f"dev message : {res.message[:300]}")
    print(f"state path  : {' -> '.join(res.state_path)}")
    print(f"final pos   : {res.final_position}")
    print(f"timings (s) : {res.timings}")
    print(f"saved       : outputs/test_results/{run_id}.json, outputs/logs/{run_id}.log, outputs/images/{run_id}_*")
    if args.viewer and args.hold and env.viewer is not None:
        print("viewer open - close the window to exit")
        try:
            while env.viewer.is_running():
                env.step(10)
        except KeyboardInterrupt:
            pass
    env.close()
    return 0 if res.success or (args.controller == "real-dry-run" and res.outcome == "dry_run") else 1


if __name__ == "__main__":
    sys.exit(main())
