import importlib.util
import json

import numpy as np

from plushbench.config import ROOT

spec = importlib.util.spec_from_file_location("openvla_adapter", ROOT / "models" / "openvla" / "adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_openvla_actions_rebuild_the_recorded_commands():
    t = np.linspace(0, 1, 41)[:, None]
    action = np.hstack([np.sin(t * k) * 0.8 for k in range(1, 6)] + [0.7 * (t < 0.5) - 0.1 * (t >= 0.5)])
    state = np.vstack([np.zeros(6), action[:-1]])
    state[0] = 0
    for offset in range(adapter.STRIDE):
        index, native = adapter.encode(state, action, offset)
        assert native.shape == (len(index), 7) and (native[:, 5] == 0).all() and native[:, 6].min() >= 0 and native[:, 6].max() <= 1
        command = np.vstack([state[:1], action])[offset]
        for k, a in zip(index, native):
            targets = adapter.decode(command, a)
            assert targets.shape == (adapter.STRIDE, 6)
            command = targets[-1]
            np.testing.assert_allclose(command, action[min(k + adapter.STRIDE - 1, len(action) - 1)], atol=1e-5)


def test_the_two_openvla_models_never_share_a_weights_folder():
    """The official OFT code overwrites model files inside its weights folder."""
    for m in ("openvla", "openvla_oft"):
        assert "/ HERE.name" in (ROOT / "models" / m / "official.py").read_text(encoding="utf-8")


def test_every_model_has_the_same_entry_points():
    for m in ("smolvla", "pi05", "openvla", "openvla_oft"):
        folder = ROOT / "models" / m
        assert all((folder / f).exists() for f in ("model.toml", "requirements.txt", "convert.py", "train.py", "server.py", "README.md"))
    nb = json.loads((ROOT / "colab.ipynb").read_text(encoding="utf-8"))
    assert not any(c.get("outputs") for c in nb["cells"])
