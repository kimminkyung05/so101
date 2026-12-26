"""Full training state for the official OpenVLA and OpenVLA-OFT scripts, which save model weights only. Needs torch.

The scripts stay unmodified: this puts its own optimizer, scheduler and `enumerate` into the loaded script module.
Restored exactly: every trained tensor, optimizer, learning-rate schedule, number of updates, random states.
Not restored: the position in the data. The official TensorFlow loader shuffles without a seed and cannot continue
where it stopped, so a resumed run sees the demonstrations in a new random order.
"""
from __future__ import annotations

import builtins
import hashlib
import itertools
import random
from pathlib import Path

import numpy as np
import torch

FILE = "training_state.pt"


def digest(x) -> str:
    """sha256 over nested values and the raw bytes of tensors."""
    h = hashlib.sha256()

    def add(v):
        if isinstance(v, torch.Tensor):
            h.update(str(v.dtype).encode() + v.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(v, dict):
            for k in v:
                h.update(str(k).encode())
                add(v[k])
        elif isinstance(v, (list, tuple)):
            for i in v:
                add(i)
        else:
            h.update(v.tobytes() if isinstance(v, np.ndarray) else repr(v).encode())

    add(x)
    return h.hexdigest()


class TrainingState:
    def __init__(self, module, settings: dict, cuda: bool, resume_from: Path | None, fixed_batch: Path | None = None):
        """`settings`: the training values; only `steps` may change on resuming. `fixed_batch`: train on one stored batch (resume check)."""
        self.settings, self.cuda, self.resume_from, self.fixed_batch = settings, cuda, resume_from, fixed_batch
        self.optimizer = self.scheduler = None
        self.started, self.last_saved = False, 0
        if fixed_batch:
            torch.manual_seed(0)                           # the scripts start LoRA from unseeded noise: two runs could not be compared

        def keep(name, make):
            def made(*a, **k):
                setattr(self, name, make(*a, **k))
                return getattr(self, name)
            return made

        module.AdamW = keep("optimizer", module.AdamW)
        if hasattr(module, "MultiStepLR"):
            module.MultiStepLR = keep("scheduler", module.MultiStepLR)
        module.enumerate = self._enumerate                 # the training loop is the only place that uses it, after everything is built

    def updates(self) -> int:
        return max((int(s["step"]) for s in self.optimizer.state.values()), default=0)

    def due(self) -> bool:
        """The scripts ask to save at every micro-batch of a saving step, and right after resuming: once is enough."""
        return self.updates() >= self.last_saved + self.settings["save_every"]

    def capture(self) -> dict:
        return {"updates": self.updates(), "trained": [p.detach() for g in self.optimizer.param_groups for p in g["params"]],
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler and self.scheduler.state_dict(),
                "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if self.cuda else None,
                        "numpy": np.random.get_state(), "python": random.getstate()}}

    def save(self, checkpoint: Path) -> None:
        state = self.capture()
        state |= {"sha256": digest(state), "settings": self.settings}
        torch.save(state, checkpoint / FILE)
        self.last_saved = state["updates"]
        print(f"training state saved: updates {state['updates']}, sha256 {state['sha256']}", flush=True)

    def _load(self) -> None:
        file = self.resume_from / FILE
        if not file.exists():
            raise SystemExit(f"{self.resume_from} has no {FILE} (made by an older version): it can be evaluated, not resumed. Use --run <new name>.")
        state = torch.load(file, map_location="cpu", weights_only=False)      # our own file
        changed = {k: (v, self.settings.get(k)) for k, v in state["settings"].items() if k != "steps" and v != self.settings.get(k)}
        if changed:
            raise SystemExit(f"training settings changed since {self.resume_from} (saved, now): {changed}. Use --run <new name>.")
        now = [p for g in self.optimizer.param_groups for p in g["params"]]
        if [(p.shape, p.dtype) for p in now] != [(p.shape, p.dtype) for p in state["trained"]]:
            raise SystemExit(f"{file} belongs to another model")
        with torch.no_grad():
            for p, saved in zip(now, state["trained"]):
                p.copy_(saved)
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler:
            self.scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"]["torch"])
        if self.cuda and len(state["rng"]["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        np.random.set_state(state["rng"]["numpy"])
        random.setstate(state["rng"]["python"])
        found = digest(self.capture())
        if found != state["sha256"]:
            raise SystemExit(f"the restored training state differs from the saved one: {found} != {state['sha256']}")
        self.last_saved = self.updates()
        print(f"training state restored: updates {self.last_saved}, sha256 {found}", flush=True)

    def _enumerate(self, loader):
        if self.resume_from:
            self._load()
        if self.fixed_batch:
            if not self.fixed_batch.exists():
                torch.save(next(iter(loader)), self.fixed_batch)
            loader = itertools.repeat(torch.load(self.fixed_batch, weights_only=False))
        self.started = True
        return builtins.enumerate(loader, self.updates() * self.settings["grad_accumulation"])
