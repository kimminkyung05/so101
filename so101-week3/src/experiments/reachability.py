"""Top-down (vertical tool) IK reachability map of the SO-101 over the table.

Run: python -m src.experiments.reachability  -> outputs/week3/kinematics/reachability.{json,png}
For each (x, y) and tool height z we solve the 6D IK (position + vertical tool + natural yaw) with the
same tolerances the planner uses for grasp (STRICT) and travel (RELAXED) poses.
"""
from __future__ import annotations

import json

import cv2
import mujoco
import numpy as np

from src import config
from src.robot.inverse_kinematics import ARM_JOINTS, SO101IK, top_down_rotation
from src.robot.motion_planner import RELAXED, STRICT

OUT = config.OUTPUT_DIR / "week3" / "kinematics"
XS = np.round(np.arange(0.08, 0.341, 0.02), 3)
YS = np.round(np.arange(-0.14, 0.141, 0.02), 3)
HEIGHTS = {"grasp_on_table (z=0.012)": (0.012, STRICT), "grasp_on_a_cube (z=0.042)": (0.042, STRICT),
           "travel (z=0.075)": (0.075, RELAXED)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(config.SCENE_XML))
    ik = SO101IK(m)
    res = {"joint_limits_rad": {n: [round(float(lo), 4), round(float(hi), 4)]
                                for n, lo, hi in zip(ARM_JOINTS, ik.lower, ik.upper)},
           "xs": XS.tolist(), "ys": YS.tolist(), "maps": {}}
    tiles = []
    for label, (z, prof) in HEIGHTS.items():
        grid = np.zeros((len(XS), len(YS)), int)
        for i, x in enumerate(XS):
            for j, y in enumerate(YS):
                yaw = np.arctan2(y, x) + np.pi / 2
                grid[i, j] = int(ik.solve([x, y, z], top_down_rotation(yaw), restarts=2, **prof).success)
        res["maps"][label] = grid.tolist()
        print(f"{label}: {grid.sum()}/{grid.size} reachable")
        img = np.full((len(XS) * 22 + 30, len(YS) * 22, 3), 255, np.uint8)
        for i in range(len(XS)):
            for j in range(len(YS)):
                col = (90, 190, 90) if grid[len(XS) - 1 - i, len(YS) - 1 - j] else (200, 200, 230)
                cv2.rectangle(img, (j * 22 + 1, 30 + i * 22 + 1), (j * 22 + 21, 30 + i * 22 + 21), col, -1)
        cv2.putText(img, label[:26], (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(img)
    (OUT / "reachability.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cv2.imwrite(str(OUT / "reachability.png"), np.hstack([np.pad(t, ((0, 0), (0, 8), (0, 0)), constant_values=255)
                                                           for t in tiles]))


if __name__ == "__main__":
    main()
