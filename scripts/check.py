"""Check this machine before anything else: simulator, rendering, files, then which VLA work is possible.

Runs one short scripted episode with physics, control, both cameras, video and result files. No GPU is needed for that.
The report is also compared with the reference recorded on the development PC: platforms need not agree exactly.
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.config import ROOT
from plushbench.runtime import runtime_info

REFERENCE = ROOT / "tests" / "platform_reference.json"


def simulator(out: Path) -> dict:
    from plushbench.env import PlushEnv
    from plushbench.evaluate import VideoWriter, load_manifest, make_policy, rollout
    m = load_manifest("val")
    e = m["episodes"][1]                                # the oracle cannot grasp the doll of the first one in the common environment
    env, video = PlushEnv(), VideoWriter(out / "check")
    brightness = []

    def on_images(images):
        brightness.append([float(i.std()) for i in images.values()])
        video(images)

    try:
        result, traj = rollout(env, make_policy("oracle_v2", env), m["scenes"][e["scene_id"]], e["target"], on_images)
    finally:
        video.close()
        env.close()
    if np.min(brightness) < 1:
        raise RuntimeError("a camera returned an empty image: try another MUJOCO_GL (egl, osmesa)")
    return {"result": result, "steps": len(traj["qpos"]), "final_qpos": traj["qpos"][-1].tolist()}


def vla_report(gpus: list[dict]) -> None:
    vram = max((g["vram_gb"] for g in gpus), default=0)
    for name, need in tomllib.loads((ROOT / "models" / "hardware.toml").read_text(encoding="utf-8")).items():
        line = []
        for what, key in (("inference", "infer_gb"), ("fine-tuning", "train_gb")):
            gb = need.get(key)
            if not vram:
                line.append(f"{what}: no NVIDIA GPU")
            elif gb is None:
                line.append(f"{what}: no official figure")
            else:
                line.append(f"{what}: {'enough VRAM' if vram >= gb else 'NOT ENOUGH VRAM'} ({vram} of {gb}+ GB)")
        system = "OS support not stated" if not need["os"] else "OS supported" if sys.platform in need["os"] else "OS NOT SUPPORTED"
        connected = (ROOT / "models" / name / "model.toml").exists()
        print(f"  {name:12} {system}; {'; '.join(line)}{'' if connected else '; not connected yet'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "check")
    ap.add_argument("--write-reference", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    info = runtime_info()
    print(json.dumps(info, indent=1))
    sim = simulator(a.out)
    (a.out / "check.json").write_text(json.dumps({"note": "Environment check with a scripted oracle, not a VLA result.",
                                                  "runtime": info, **sim}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSimulator OK: {sim['steps']} steps, ended with {sim['result']['termination']}. Video and result: {a.out}")
    if a.write_reference:
        REFERENCE.write_text(json.dumps({"os": info["os"], "packages": info["packages"], "termination": sim["result"]["termination"],
                                         "steps": sim["steps"], "final_qpos": sim["final_qpos"]}), encoding="utf-8")
    elif REFERENCE.exists():
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        diff = float(np.abs(np.subtract(sim["final_qpos"], ref["final_qpos"])).max())
        print(f"Against {ref['os']}: outcome {'same' if sim['result']['termination'] == ref['termination'] else 'DIFFERENT'}, "
              f"steps {sim['steps']} vs {ref['steps']}, largest final state difference {diff:.2e} (rad or m)")
    print("\nVLA on this machine (memory and system only; proves nothing about a model):")
    vla_report(info["nvidia_gpus"])
