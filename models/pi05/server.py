"""pi0.5 model server (openpi). Runs in the pi0.5 environment; options: src/plushbench/modelside.py."""
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu" if "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cpu" else "cuda"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")          # so nvidia-smi shows what is really used

import jax
import numpy as np
from plush_config import CFG, resize, train_config  # before openpi: it sets how openpi downloads

from openpi.policies import policy_config

from plushbench.modelside import BASE, run, versions


class Pi05:
    name = "pi05"

    def __init__(self, checkpoint: str, device: str, execute: int):
        self.checkpoint, self.execute = checkpoint, execute
        if not 1 <= execute <= CFG["action"]["chunk"]:
            raise SystemExit(f"--execute must be 1..{CFG['action']['chunk']}")
        folder = Path(checkpoint)
        if checkpoint == BASE:
            import dataclasses
            from openpi.models import pi0_config
            from openpi.shared.normalize import NormStats
            # no statistics for this robot exist in the base checkpoint: with -1..1 as limits, values pass unchanged
            one = np.ones(32)
            unit = NormStats(mean=0 * one, std=one, q01=-one, q99=one)
            config = train_config(Path("base"))
            config = dataclasses.replace(config, model=pi0_config.Pi0Config(pi05=True, action_horizon=CFG["action"]["chunk"]))
            self.policy = policy_config.create_trained_policy(config, CFG["weights"]["checkpoint"], norm_stats={"state": unit, "actions": unit})
        else:
            from plushbench.checkpoints import info
            self.policy = policy_config.create_trained_policy(train_config(Path("server"), tiny=info(checkpoint)["weights"] == "tiny_random"), folder.resolve())
        self.settings = {"chunk_size": CFG["action"]["chunk"], "denoising_steps": 10, "seed": 0, "images": ["external", "wrist"],
                         "versions": versions("openpi", "jax", "flax", "transformers", "numpy"), "gpu": jax.devices()[0].device_kind if device == "cuda" else None}

    def reset(self):
        self.policy._rng = jax.random.key(0)                             # same noise in every episode

    def native(self, images, state, instruction):
        return self.policy.infer({"image": resize(images["external"]), "wrist_image": resize(images["wrist"]), "state": np.array(state, np.float32),
                                  "prompt": instruction})["actions"]

    def predict(self, images, state, instruction):
        return self.native(images, state, instruction)[:self.execute]    # the output transforms already restore absolute targets


if __name__ == "__main__":
    run(Pi05, CFG["server"]["execute"])
