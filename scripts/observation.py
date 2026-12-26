"""Save the first observation of a val episode for a single-inference check: python scripts/observation.py <file.npz>"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plushbench.env import PlushEnv
from plushbench.evaluate import load_manifest

if __name__ == "__main__":
    m, env = load_manifest("val"), PlushEnv()
    e = m["episodes"][0]
    obs, meta = env.reset(m["scenes"][e["scene_id"]], e["target"])
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sys.argv[1], **obs["images"], state=obs["state"], instruction=meta["instruction"]["en"])
    env.close()
