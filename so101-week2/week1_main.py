"""Week-1 entry point (kept for regression): move an object between grid cells with the week-1 agent.

Examples (PowerShell, project root):
  .venv\\Scripts\\python.exe main.py "맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘."
  .venv\\Scripts\\python.exe main.py "A2의 빨간 상자를 C1으로 옮겨줘." --mode fc --viewer
  .venv\\Scripts\\python.exe main.py "파란 상자를 C3으로 이동시켜줘." --offline --video outputs\\run.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import cv2

from src import config
from src.simulation.mujoco_env import MujocoEnv
from src.vision.camera import draw_grid_overlay


def save_view(env, agent, path, highlight=None):
    cam = agent.camera
    img = draw_grid_overlay(cam.capture(), cam.pinhole(), env.grid, highlight=highlight)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Gemini Robotics ER 2 + MuJoCo SO-101 pick & place agent")
    ap.add_argument("instruction", nargs="?", default="맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘.")
    ap.add_argument("--mode", choices=["pipeline", "fc"], default="pipeline",
                    help="pipeline: deterministic closed loop / fc: Gemini function-calling agent")
    ap.add_argument("--offline", action="store_true", help="no Gemini: rule-based parser + simulator perception")
    ap.add_argument("--no-vision", action="store_true", help="use simulator object poses instead of Gemini vision")
    ap.add_argument("--vision-verify", action="store_true", help="also re-detect with Gemini after execution")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer (real-time)")
    ap.add_argument("--video", default=None, help="record an mp4 from the front camera")
    ap.add_argument("--hold", action="store_true", help="keep the viewer open after the task")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

    from src.agent.agent import PickPlaceAgent
    client = None
    if not args.offline:
        from src.agent.gemini_client import GeminiUnavailable, make_client
        try:
            client = make_client()
        except GeminiUnavailable as e:
            print(f"[WARN] {e} -> offline mode")
    if args.mode == "fc" and client is None:
        print("[ERROR] --mode fc needs Gemini (remove --offline / set GEMINI_API_KEY)")
        return 2

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    env = MujocoEnv(viewer=args.viewer)
    agent = PickPlaceAgent(env, client=client, use_vision=not args.no_vision, vision_verify=args.vision_verify)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    save_view(env, agent, config.OUTPUT_DIR / f"{stamp}_before.png")
    if args.video:
        env.start_recording("front_cam", every=10)
    try:
        if args.mode == "fc":
            result = agent.run_function_calling(args.instruction)
        else:
            result = agent.run_pipeline(args.instruction)
    except KeyboardInterrupt:
        print("[ABORT] viewer closed / interrupted")
        return 130
    finally:
        if args.video:
            p = env.stop_recording(args.video)
            print(f"[VIDEO] {p}")
    hl = {result.command["target_grid"]: (0, 200, 0)} if result.command and result.command.get("target_grid") else None
    after = save_view(env, agent, config.OUTPUT_DIR / f"{stamp}_after.png", hl)
    out_json = config.OUTPUT_DIR / f"{stamp}_result.json"
    out_json.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n================ RESULT ================")
    print(f"success      : {result.success}")
    print(f"message      : {result.message}")
    print(f"command      : {result.command}")
    print(f"state path   : {' -> '.join(result.state_path)}")
    print(f"attempts     : {result.attempts}   failures: {result.failures}")
    print(f"timings (s)  : { {k: round(v, 1) for k, v in result.timings.items()} }")
    print(f"images/json  : {after.name}, {out_json.name}  (in outputs/)")
    if args.viewer and args.hold and env.viewer is not None:
        print("viewer open - close the window to exit")
        try:
            while env.viewer.is_running():
                env.step(10)
        except KeyboardInterrupt:
            pass                      # window closed by the user
    env.close()
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
