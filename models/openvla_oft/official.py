"""Our dataset and paths plugged into the unmodified official OpenVLA-OFT repository (.repo, commit in model.toml)."""
import importlib.util
import json
import os
import shutil
import sys
import types
from pathlib import Path

try:
    import tomllib
except ImportError:                                        # Python 3.10
    import tomli as tomllib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("WANDB_MODE", "disabled")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE / ".repo")]
WEIGHTS = Path(os.environ.get("PLUSHBENCH_WEIGHTS", HERE.parents[1] / "weights")) / HERE.name       # never shared between models
os.environ["HF_MODULES_CACHE"] = str(WEIGHTS / "hf_modules")       # both OpenVLA variants copy model code to <cache>/base: keep them apart

CFG = tomllib.loads((HERE / "model.toml").read_text(encoding="utf-8"))

# The official constants know only LIBERO, ALOHA and Bridge, chosen from the command line. Load that one file first with our values:
# every other official module imports them from here.
_spec = importlib.util.spec_from_file_location("prismatic.vla.constants", HERE / ".repo" / "prismatic" / "vla" / "constants.py")
constants = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(constants)
constants.NUM_ACTIONS_CHUNK, constants.ACTION_DIM, constants.PROPRIO_DIM = CFG["action"]["chunk"], 6, 6
constants.ACTION_PROPRIO_NORMALIZATION_TYPE = constants.NormalizationType.BOUNDS       # as in the official ALOHA setup
sys.modules[_spec.name] = constants
print(f"plushbench constants: chunk {constants.NUM_ACTIONS_CHUNK}, action 6, proprio 6, BOUNDS normalization")

import torch
from huggingface_hub import snapshot_download
from prismatic.vla.datasets.rlds.oxe import materialize
from prismatic.vla.datasets.rlds.oxe.configs import OXE_DATASET_CONFIGS, ActionEncoding, StateEncoding
from prismatic.vla.datasets.rlds.oxe.transforms import OXE_STANDARDIZATION_TRANSFORMS

from plushbench.rlds import NAME


OXE_DATASET_CONFIGS[NAME] = {
    "image_obs_keys": {"primary": "image", "secondary": None, "wrist": "wrist_image"},
    "depth_obs_keys": {"primary": None, "secondary": None, "wrist": None},
    "state_obs_keys": ["state"], "state_encoding": StateEncoding.JOINT, "action_encoding": ActionEncoding.JOINT_POS_BIMANUAL}
OXE_STANDARDIZATION_TRANSFORMS[NAME] = lambda trajectory: trajectory      # convert.py already wrote the final values
_make_kwargs = materialize.make_oxe_dataset_kwargs


def _six_joints(name, *a, **k):
    out = _make_kwargs(name, *a, **k)                      # the official joint encoding assumes 14 values (two arms)
    out["absolute_action_mask"], out["action_normalization_mask"] = [True] * 6, [True] * 6
    return out


materialize.make_oxe_dataset_kwargs = _six_joints


def base_weights(small_files_only: bool = False) -> str:
    w = CFG["weights"]
    return snapshot_download(w["repo"], revision=w["revision"], local_dir=WEIGHTS / "base",
                             allow_patterns=["*.json", "*.py", "*.model"] if small_files_only else None)


def tiny_base(folder: Path) -> str:
    """Same classes, tokenizer and image size as openvla-7b with a random 2-layer network: checks code, never quality."""
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from transformers import AutoTokenizer
    if not (folder / "model.safetensors").exists():
        small = base_weights(small_files_only=True)
        c = json.loads((Path(small) / "config.json").read_text(encoding="utf-8"))
        c["timm_model_ids"] = ["vit_small_patch14_reg4_dinov2.lvd142m", "vit_small_patch14_dinov2.lvd142m"]
        c["timm_override_act_layers"] = [None, None]
        c["text_config"].update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4)
        for k in ("auto_map", "architectures", "model_type"):
            c.pop(k, None)
        torch.manual_seed(0)
        OpenVLAForActionPrediction(OpenVLAConfig(**c)).to(torch.bfloat16).save_pretrained(folder)
        PrismaticProcessor(PrismaticImageProcessor.from_pretrained(small), AutoTokenizer.from_pretrained(small)).save_pretrained(folder)
        for f in Path(small).glob("*.py"):                 # the model code that belongs to the weights, as in a real download
            shutil.copy(f, folder)
    return str(folder)


def register_classes() -> None:
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)


def training_batch(dataset: Path, batch_size: int):
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
    from prismatic.models.backbones.llm.prompting import PurePromptBuilder
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.action_tokenizer import ActionTokenizer
    from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset
    from transformers import AutoTokenizer
    small = base_weights(small_files_only=True)
    tokenizer, images = AutoTokenizer.from_pretrained(small), PrismaticImageProcessor.from_pretrained(small)
    ds = RLDSDataset(dataset, NAME, RLDSBatchTransform(ActionTokenizer(tokenizer), tokenizer, images.apply_transform, PurePromptBuilder,
                                                     use_wrist_image=True, use_proprio=True),
                     resize_resolution=(224, 224), shuffle_buffer_size=50, image_aug=True)
    rows = iter(ds)
    collate = PaddedCollatorForActionPrediction(tokenizer.model_max_length, tokenizer.pad_token_id, padding_side="right")
    stats = {k: ({n: getattr(x, "tolist", lambda x=x: x)() for n, x in v.items()} if isinstance(v, dict) else int(v)) for k, v in ds.dataset_statistics[NAME].items()}
    return collate([next(rows) for _ in range(batch_size)]), stats


def load_finetune(device: str):
    """The official vla-scripts/finetune.py as a module. Metrics are printed instead of sent to Weights & Biases."""
    spec = importlib.util.spec_from_file_location("official_finetune", HERE / ".repo" / "vla-scripts" / "finetune.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    if device == "cpu":
        _cuda_calls_to_cpu()
    spec.loader.exec_module(module)
    module.wandb = types.SimpleNamespace(init=lambda **k: None, log=lambda d, step=None: print(json.dumps({"step": step, **d}), flush=True))
    if device == "cpu":
        module.PartialState = lambda: types.SimpleNamespace(local_process_index="cpu", is_main_process=True)
        module.dist = types.SimpleNamespace(barrier=lambda: None)
        module.DDP = _NoDDP
    else:
        for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29533"}.items():
            os.environ.setdefault(k, v)                    # what torchrun sets for one GPU
    return module


class _NoDDP(torch.nn.Module):
    def __init__(self, module, **_):
        super().__init__()
        self.module = module

    def forward(self, *a, **k):
        return self.module(*a, **k)


def _cuda_calls_to_cpu() -> None:
    """The official script only knows CUDA. For the CPU connection check its device calls are redirected, its logic is not changed."""
    autocast = torch.autocast
    torch.autocast = lambda device_type, **k: autocast("cpu", **k)
    torch.cuda.is_available = lambda: True
    torch.cuda.set_device = lambda d: None
    torch.cuda.empty_cache = lambda: None

