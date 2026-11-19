"""Build every week-3 scene, check physical stability, save images + a registry JSON.

Run:  python -m src.experiments.scene_check            -> outputs/week3/scenes/<scene>_{top,user,front}.png
                                                         outputs/week3/scenes/scene_check.json
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from src import config
from src.simulation.goods import make_env, registry_table, stability_report
from src.simulation.goods_scenes import SCENES

OUT = config.OUTPUT_DIR / "week3" / "scenes"


def run(names=None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, sc in SCENES.items():
        if names and name not in names:
            continue
        env = make_env(list(sc.goods))
        st = stability_report(env)
        imgs = {cam: env.render(cam) for cam in ("top_cam", "user_cam", "front_cam")}
        for cam, img in imgs.items():
            cv2.imwrite(str(OUT / f"{name}_{cam.replace('_cam', '')}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        report[name] = {"description": sc.description, "n_objects": len(sc.goods), "extension": sc.extension,
                        "stability": st, "registry": registry_table(env)}
        bad = [k for k, v in st["objects"].items() if v["shift_mm"] > 5 or v["tilt_change_deg"] > 5]
        print(f"{name:10s} objects={len(sc.goods):2d} stable={st['stable']} max_pen={st['max_penetration_mm']} mm "
              f"max_shift={max(v['shift_mm'] for v in st['objects'].values()):.2f} mm unstable={bad}", flush=True)
        env.close()
    (OUT / "scene_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet = [np.hstack([cv2.resize(cv2.imread(str(OUT / f"{n}_{c}.png")), (320, 240)) for c in ("top", "user")])
             for n in report]
    cv2.imwrite(str(OUT / "overview.png"), np.vstack(sheet))
    return report


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    r = run(sys.argv[1:] or None)
    sys.exit(0 if all(v["stability"]["stable"] for v in r.values()) else 1)
