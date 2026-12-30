"""Check/render the PDF layout, with an optional privileged oracle rollout.

python scripts/check_real_setup.py
python scripts/check_real_setup.py --oracle

No weights, training, hardware commands, or legacy scene files are used.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["PLUSHBENCH_ENV_CONFIG"] = str(ROOT / "configs/env.real_setup.toml")
sys.path.insert(0, str(ROOT / "src"))

import cv2
import mujoco
import numpy as np

from plushbench.config import CONFIG
from plushbench.scene import build_env, inside
from plushbench.real_layout import corner_points, parts, pdf_to_world, project_corners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/pdf_real_setup_v2/check")
    parser.add_argument("--oracle", action="store_true", help="one physical pick-and-place attempt; not VLA performance")
    parser.add_argument("--policy", help="running VLA model server, host:port; a transfer probe in the PDF layout")
    args = parser.parse_args()
    if args.oracle and args.policy:
        parser.error("choose --oracle or --policy, not both")
    args.out.mkdir(parents=True, exist_ok=True)
    sim = build_env(["brown_bear"])
    try:
        sim.reset()
        target = pdf_to_world(CONFIG, [0.150, -0.045, 0.026])
        sim.object_qpos("brown_bear")[:] = [*target, 1, 0, 0, 0]
        mujoco.mj_forward(sim.model, sim.data)
        sim.step(round(1.5 / sim.model.opt.timestep))
        mujoco.mj_forward(sim.model, sim.data)
        assert inside(CONFIG["tray"], sim.data.body("brown_bear").xpos)
        projected = project_corners(sim.model, sim.data, CONFIG)
        expected = np.asarray(CONFIG["external_camera"]["reference_pixels"])
        error = np.linalg.norm(projected - expected, axis=1)
        assert error.max() < 2, f"PDF corner mismatch: {error}"
        for p in parts(CONFIG):
            g = sim.model.geom(p["name"]).id
            np.testing.assert_allclose(sim.model.geom_size[g] * 2, p["full_size"], atol=1e-10)

        image = sim.render("external")
        cv2.imwrite(str(args.out / "external.png"), image[..., ::-1])
        overlay = image[..., ::-1].copy()
        for i, (point, ref) in enumerate(zip(projected, expected), 1):
            cv2.drawMarker(overlay, tuple(ref.astype(int)), (255, 0, 0), cv2.MARKER_CROSS, 12, 1)
            cv2.circle(overlay, tuple(np.round(point).astype(int)), 4, (0, 0, 255), 1)
            cv2.putText(overlay, str(i), tuple(np.round(point + [6, -6]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
        cv2.imwrite(str(args.out / "external_reference_overlay.png"), overlay)
        # Raised, orthographic-like overview for checking the nine boards.
        scene = {"scene_id": "PDF_check_brown_bear", "level": 1, "seed": 0,
                 "objects": {"brown_bear": sim.object_qpos("brown_bear").tolist()}}
        report = {"profile": CONFIG["profile"], "pdf_corner_error_px": error.tolist(),
                  "projected_corners": projected.tolist(), "camera_fit": CONFIG["external_camera"]["fit_status"],
                  "bin_center_world": CONFIG["bin"]["center"], "floor_z": CONFIG["tray"]["floor_z"],
                  "scene": scene, "oracle": "not requested", "vla": "not run"}
    finally:
        sim.close()

    if args.oracle or args.policy:
        from plushbench.env import PlushEnv
        from plushbench.evaluate import VideoWriter, make_policy, rollout
        env = PlushEnv()
        policy_name = args.policy or "oracle_v2"
        label = "vla_transfer_probe" if args.policy else "oracle"
        video = VideoWriter(args.out / label)
        try:
            result, trajectory = rollout(env, make_policy(policy_name, env), scene, "brown_bear", video)
            report["vla" if args.policy else "oracle"] = result
            np.savez_compressed(args.out / f"{label}.npz", **trajectory)
        finally:
            video.close()
            env.close()
    (args.out / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("PDF geometry and camera check complete. No real-camera calibration or VLA transfer is implied.")


if __name__ == "__main__":
    main()
