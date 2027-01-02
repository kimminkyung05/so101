"""openpi training configuration for our robot, following openpi's own LIBERO (LeRobot) and ALOHA (joint delta) examples."""
import dataclasses
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
# openpi downloads weights and the tokenizer into this folder
os.environ.setdefault("OPENPI_DATA_HOME", str(Path(os.environ.get("PLUSHBENCH_WEIGHTS", ROOT / "weights")) / "pi05"))

os.environ.setdefault("FSSPEC_GS_TOKEN", "anon")            # public bucket: Colab's own Google credentials are refused (401). Read when fsspec is imported

import numpy as np
from openpi import transforms
from openpi.models import pi0_config
from openpi.shared import download as _download
from openpi.training import config as _config
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders
from openpi_client import image_tools

if os.name == "nt":                                         # openpi supports Linux only and reads "C:/..." as a URL
    _remote = _download.maybe_download

    def _local_first(url, **k):
        path = Path(url)
        if not path.drive:
            return _remote(url, **k)
        if not path.exists():
            raise FileNotFoundError(url)
        return path.resolve()

    _download.maybe_download = _local_first

CFG = tomllib.loads((HERE / "model.toml").read_text(encoding="utf-8"))
REPO_ID = "plushbench"
JOINT_DELTA = transforms.make_bool_mask(5, -1)              # five joints relative to the current state, gripper absolute


def resize(image: np.ndarray) -> np.ndarray:
    """Same function for training data and inference: 224x224 with padding, as openpi does itself."""
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(image, 224, 224))


def _hwc(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).round().astype(np.uint8)
    return np.moveaxis(image, 0, -1) if image.shape[0] == 3 else image


@dataclasses.dataclass(frozen=True)
class PlushInputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        base = _hwc(data["image"])
        out = {"state": np.asarray(data["state"], np.float32),
               "image": {"base_0_rgb": base, "left_wrist_0_rgb": _hwc(data["wrist_image"]), "right_wrist_0_rgb": np.zeros_like(base)},
               "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_}}
        return {**out, **{k: data[k] for k in ("actions", "prompt") if k in data}}


@dataclasses.dataclass(frozen=True)
class PlushOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :6])}


@dataclasses.dataclass(frozen=True)
class PlushData(_config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[transforms.RepackTransform({k: k for k in ("image", "wrist_image", "state", "actions", "prompt")})]),
            data_transforms=transforms.Group(inputs=[PlushInputs()], outputs=[PlushOutputs()]).push(
                inputs=[transforms.DeltaActions(JOINT_DELTA)], outputs=[transforms.AbsoluteActions(JOINT_DELTA)]),
            model_transforms=_config.ModelTransformFactory()(model_config), prompt_from_task=True)


def train_config(run: Path, *, smoke: bool = False, tiny: bool = False, **changes) -> _config.TrainConfig:
    t = {**CFG["train"], **(CFG["smoke"] if smoke else {})}
    kind = ("dummy", "dummy") if tiny else ("gemma_2b_lora", "gemma_300m_lora")      # LoRA as in openpi's *_low_mem_finetune
    model = pi0_config.Pi0Config(pi05=True, action_horizon=CFG["action"]["chunk"], paligemma_variant=kind[0], action_expert_variant=kind[1])
    return _config.TrainConfig(
        name=run.name, exp_name="checkpoints", checkpoint_base_dir=str(run.parent), assets_base_dir=str(run / "assets"),
        model=model, data=PlushData(repo_id=REPO_ID), freeze_filter=model.get_freeze_filter(), ema_decay=None,
        weight_loader=weight_loaders.NoOpWeightLoader() if tiny else weight_loaders.CheckpointWeightLoader(CFG["weights"]["checkpoint"] + "/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(1000, t["steps"] // 2), peak_lr=t["learning_rate"], decay_steps=t["steps"], decay_lr=t["learning_rate"] / 10),
        num_train_steps=t["steps"], batch_size=t["batch_size"], save_interval=t["save_every"], keep_period=None, log_interval=min(100, max(1, t["steps"] // 2)),
        num_workers=t["num_workers"], seed=t["seed"], wandb_enabled=False, **changes)
