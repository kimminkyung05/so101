"""Run the PickAgent web dashboard:  python -m src.web  [--port 8765] [--fps 15] [--speed 1.0]"""
import argparse

import uvicorn

from src.web.server import create_app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--fps", type=float, default=15.0, help="target video frame rate")
    ap.add_argument("--speed", type=float, default=1.0, help="simulation speed (1.0 = real time)")
    ap.add_argument("--layout", default="A")
    ap.add_argument("--camera", default="user_cam")
    a = ap.parse_args()
    app = create_app(fps=a.fps, speed=a.speed, layout=a.layout, camera=a.camera)
    print(f"PickAgent web: http://{a.host}:{a.port}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
