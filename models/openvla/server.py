"""OpenVLA model server. Runs in the OpenVLA environment; options: src/plushbench/modelside.py."""
import json
from pathlib import Path

import numpy as np
from official import CFG, base_weights, register_classes

import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor

from adapter import STRIDE, decode
from experiments.robot import openvla_utils
from plushbench.modelside import BASE, run, versions
from plushbench.rlds import NAME, square


class OpenVLA:
    name = "openvla"

    def __init__(self, checkpoint: str, device: str, execute: int):
        if execute != STRIDE:
            raise SystemExit(f"--execute must be {STRIDE}: one OpenVLA action covers exactly {STRIDE} control steps")
        self.checkpoint, folder = checkpoint, Path(checkpoint)
        tiny = folder / "base.txt"
        base = tiny.read_text(encoding="utf-8") if tiny.exists() else base_weights()
        register_classes()
        self.processor = AutoProcessor.from_pretrained(base, trust_remote_code=True)
        vla = AutoModelForVision2Seq.from_pretrained(base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
        self.key = "bridge_orig"
        if checkpoint != BASE:

            vla = PeftModel.from_pretrained(vla.to(device), folder / "lora_adapter").merge_and_unload()
            vla.norm_stats, self.key = json.loads((folder / "dataset_statistics.json").read_text(encoding="utf-8")), NAME
        self.vla = vla.to(device).eval()
        openvla_utils.DEVICE = torch.device(device)
        self.settings = {"unnorm_key": self.key, "images": ["external"], "robot_state_input": False, "center_crop": True, "native_hz": 20 / STRIDE,
                         "versions": versions("torch", "transformers", "peft", "timm", "tensorflow", "numpy"),
                         "gpu": torch.cuda.get_device_name() if device == "cuda" else None}

    def reset(self):
        self.command = None

    def native(self, images, state, instruction):
        image = official_resize(square(images["external"]))
        with torch.inference_mode():
            return openvla_utils.get_vla_action(self.vla, self.processor, CFG["weights"]["repo"], {"full_image": image}, instruction, self.key, center_crop=True)

    def predict(self, images, state, instruction):
        command = np.array(state, float) if self.command is None else self.command      # at reset the arm rests on its command
        targets = decode(command, self.native(images, state, instruction))
        self.command = targets[-1]
        return targets


def official_resize(image: np.ndarray) -> np.ndarray:
    """JPEG round trip and lanczos3 to 224, as the training loader does (experiments/robot/libero/libero_utils.py, resize_image)."""
    import tensorflow as tf
    image = tf.io.decode_image(tf.image.encode_jpeg(image), expand_animations=False, dtype=tf.uint8)
    image = tf.image.resize(image, (224, 224), method="lanczos3", antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()


if __name__ == "__main__":
    run(OpenVLA, CFG["server"]["execute"])
