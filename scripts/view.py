"""Local interactive viewer (needs a display).

python scripts/view.py                      move the joints with the sliders in the viewer's Control panel
python scripts/view.py --policy oracle      watch a policy; also hold, or host:port of a model server
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mujoco.viewer

from plushbench.env import PlushEnv
from plushbench.evaluate import load_manifest, make_policy

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--policy")
    a = ap.parse_args()
    m = load_manifest(a.split)
    e = m["episodes"][a.episode]
    env = PlushEnv(render=bool(a.policy) and ":" in a.policy)
    obs, meta = env.reset(m["scenes"][e["scene_id"]], e["target"])
    print(e["scene_id"], meta["instruction"]["ko"])
    if not a.policy:
        mujoco.viewer.launch(env.sim.model, env.sim.data)
        sys.exit()
    policy, done = make_policy(a.policy, env), None
    policy.reset()
    with mujoco.viewer.launch_passive(env.sim.model, env.sim.data) as v:
        while v.is_running() and done is None:
            t = time.perf_counter()
            obs, done, info = env.step(policy.predict(obs, meta["instruction"]["en"]))
            v.sync()
            time.sleep(max(0, env.dt - (time.perf_counter() - t)))
        print(done or "viewer closed")
        while v.is_running():
            time.sleep(0.1)
