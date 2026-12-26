"""OpenVLA-OFT model server. Runs in the OpenVLA-OFT environment; options: src/plushbench/modelside.py."""
import json
import os
import types
from pathlib import Path

import numpy as np
from official import CFG, HERE, base_weights, constants

import torch
from experiments.robot import openvla_utils
from peft import PeftModel

from plushbench.modelside import BASE, run, versions
from plushbench.rlds import NAME, square


class OpenVLAOFT:
    name = "openvla_oft"

    def __init__(self, checkpoint: str, device: str, execute: int):
        if not 1 <= execute <= constants.NUM_ACTIONS_CHUNK:
            raise SystemExit(f"--execute must be 1..{constants.NUM_ACTIONS_CHUNK}")
        self.checkpoint, self.execute, folder = checkpoint, execute, Path(checkpoint).resolve()
        openvla_utils.DEVICE = torch.device(device)
        tiny = folder / "base.txt"
        base = tiny.read_text(encoding="utf-8") if tiny.exists() else base_weights()
        # base weights alone have no trained action head: only the discrete-token path with one camera can run
        trained = checkpoint != BASE
        self.cfg = types.SimpleNamespace(pretrained_checkpoint=base, load_in_8bit=False, load_in_4bit=False, use_film=False, use_l1_regression=True,
                                         use_diffusion=False, num_images_in_input=2 if trained else 1, use_proprio=trained, center_crop=True,
                                         unnorm_key=NAME if trained else "normalized")
        start = os.getcwd()
        os.chdir(HERE / ".repo")                           # the official code copies its model files from ./prismatic
        self.vla = openvla_utils.get_vla(self.cfg)
        os.chdir(start)
        self.processor, self.head, self.projector = openvla_utils.get_processor(self.cfg), None, None
        if not trained:                                    # no statistics for this robot: the output stays in the normalized range -1..1
            self.vla.norm_stats["normalized"] = {"action": {"min": [-1.0] * constants.ACTION_DIM, "max": [1.0] * constants.ACTION_DIM}}
        else:
            self.vla = PeftModel.from_pretrained(self.vla, folder / "lora_adapter").merge_and_unload().eval()
            self.vla.norm_stats = json.loads((folder / "dataset_statistics.json").read_text(encoding="utf-8"))
            self.cfg.pretrained_checkpoint = str(folder)
            self.head = openvla_utils.get_action_head(self.cfg, self.vla.llm_dim)
            self.projector = openvla_utils.get_proprio_projector(self.cfg, self.vla.llm_dim, constants.PROPRIO_DIM)
        self.settings = {"unnorm_key": self.cfg.unnorm_key, "images": ["external", "wrist"][:self.cfg.num_images_in_input], "robot_state_input": trained,
                         "center_crop": True, "chunk_size": constants.NUM_ACTIONS_CHUNK, "action_head": "l1_regression" if trained else None,
                         "versions": versions("torch", "transformers", "peft", "timm", "tensorflow", "numpy"),
                         "gpu": torch.cuda.get_device_name() if device == "cuda" else None}

    def reset(self):
        pass                                               # no history and no sampling noise

    def native(self, images, state, instruction):
        obs = {"full_image": square(images["external"]), "wrist_image": square(images["wrist"]), "state": np.array(state)}
        return np.stack(openvla_utils.get_vla_action(self.cfg, self.vla, self.processor, obs, instruction, self.head, self.projector))

    def predict(self, images, state, instruction):
        return self.native(images, state, instruction)[:self.execute]      # already absolute joint targets in rad


if __name__ == "__main__":
    run(OpenVLAOFT, CFG["server"]["execute"])
