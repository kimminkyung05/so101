"""SmolVLA model server. Runs in the SmolVLA environment; options: src/plushbench/modelside.py."""
import sys
import tomllib
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from plushbench.modelside import BASE, run, versions

CFG = tomllib.loads((HERE / "model.toml").read_text(encoding="utf-8"))
RENAME = {"observation.images.external": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}


class SmolVLA:
    name = "smolvla"

    def __init__(self, checkpoint: str, device: str, execute: int):
        self.checkpoint, self.execute = checkpoint, execute
        overrides = {"device_processor": {"device": device}}
        if checkpoint == BASE:                     # a fine-tuned checkpoint already stores the camera renaming
            checkpoint = snapshot_download(CFG["weights"]["repo"], revision=CFG["weights"]["revision"])
            overrides["rename_observations_processor"] = {"rename_map": RENAME}
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
        if not 1 <= execute <= self.policy.config.chunk_size:
            raise SystemExit(f"--execute must be 1..{self.policy.config.chunk_size}")
        self.pre, self.post = make_pre_post_processors(self.policy.config, checkpoint, preprocessor_overrides=overrides)
        self.settings = {"chunk_size": self.policy.config.chunk_size, "denoising_steps": self.policy.config.num_steps, "seed": 0,
                         "versions": versions("lerobot", "torch", "transformers", "numpy"),
                         "gpu": torch.cuda.get_device_name() if device == "cuda" else None}

    def reset(self):
        self.policy.reset()
        torch.manual_seed(0)                       # flow matching starts from noise: same noise in every episode

    @torch.inference_mode()
    def native(self, images, state, instruction):
        batch = {"observation.state": torch.tensor(np.array(state), dtype=torch.float32), "task": instruction}
        for cam, img in images.items():
            batch[f"observation.images.{cam}"] = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255
        return self.post(self.policy.predict_action_chunk(self.pre(batch)))[0].float().cpu().numpy()

    def predict(self, images, state, instruction):
        return self.native(images, state, instruction)[:self.execute]


if __name__ == "__main__":
    run(SmolVLA, CFG["server"]["execute"])
