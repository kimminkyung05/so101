"""The model side runs in a real second process, as a model environment would."""
import re
import subprocess
import sys

import numpy as np
import pytest

from plushbench.config import CONFIG, ROOT
from plushbench.env import PlushEnv
from plushbench.evaluate import evaluate, load_manifest, rollout
from plushbench.metrics import rejudge
from plushbench.protocol import InfrastructureError, ModelError, RemotePolicy

SERVER = """
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from plushbench.protocol import serve
assert "mujoco" not in sys.modules and "tomllib" not in sys.modules      # model environments have neither
class Fake:
    name, checkpoint, settings = "fake", "none", {"chunk": 4}
    def reset(self): self.calls = 0
    def predict(self, images, state, instruction):
        self.calls += 1
        if instruction == "crash": raise RuntimeError("out of memory")
        if instruction == "bad": return np.zeros((2, 7))
        assert images["external"].dtype == np.uint8 and images["external"].shape[2] == 3 and "bin" in instruction
        return state + 0.01 * np.arange(1, 5)[:, None] * np.eye(6)[0]
serve(Fake(), 0)
"""


@pytest.fixture
def address():
    p = subprocess.Popen([sys.executable, "-c", SERVER, str(ROOT / "src")], stdout=subprocess.PIPE, text=True)
    yield "127.0.0.1:" + re.search(r":(\d+)$", p.stdout.readline().strip())[1]
    p.kill()


def obs():
    return {"images": {"external": np.zeros((8, 8, 3), np.uint8)}, "state": np.arange(6.0)}


def test_chunk_is_executed_before_the_next_request(address):
    policy = RemotePolicy(address)
    policy.reset()
    actions = [policy.predict(obs(), "to the bin") for _ in range(4)]
    np.testing.assert_allclose([a[0] for a in actions], [0.01, 0.02, 0.03, 0.04])
    assert not policy._queue
    policy.close()


def test_errors_are_reported_and_the_server_survives(address):
    policy = RemotePolicy(address)
    policy.reset()
    with pytest.raises(ModelError, match="out of memory"):
        policy.predict(obs(), "crash")
    with pytest.raises(ModelError, match="shape"):
        policy.predict(obs(), "bad")
    assert policy.predict(obs(), "to the bin").shape == (6,)
    policy.close()
    with pytest.raises(InfrastructureError):
        RemotePolicy("127.0.0.1:9")


def test_remote_policy_drives_the_simulator(address, monkeypatch):
    monkeypatch.setitem(CONFIG, "time_limit", 1.0)
    m = load_manifest("val")
    env, policy = PlushEnv(), RemotePolicy(address)
    e = m["episodes"][0]
    result, traj = rollout(env, policy, m["scenes"][e["scene_id"]], e["target"])
    env.close(), policy.close()
    assert (result["policy"], result["termination"], result["privileged_input"]) == ("fake", "timeout", False)
    assert traj["state"][-1][0] > traj["state"][0][0] + 0.03          # the arm followed the remote commands
    assert [c["step"] for c in result["inference"]] == [0, 4, 8, 12, 16]       # 20 steps, chunks of 4: 5 requests, not 20
    assert all(0 <= c["model_s"] <= c["round_trip_s"] for c in result["inference"])


def test_server_loss_is_not_scored(tmp_path):
    with pytest.raises(InfrastructureError):
        evaluate("127.0.0.1:9", "val", tmp_path, limit=1)
    text = (tmp_path / "results.json").read_text(encoding="utf-8")
    assert '"complete": false' in text and '"results": []' in text


def test_a_stopped_model_evaluation_goes_on_with_the_same_checkpoint(address, tmp_path, monkeypatch):
    monkeypatch.setitem(CONFIG, "time_limit", 0.5)

    def run():
        return [r["recording"] for r in evaluate(address, "val", tmp_path, video="all", limit=2, reuse=(tmp_path,))]

    assert run() == ["generated"] * 2
    first, second = sorted(f for f in tmp_path.glob("L*.json"))
    second.unlink()                                          # stopped during the second episode
    assert run() == ["reused", "generated"]
    first.write_text(first.read_text(encoding="utf-8").replace('"checkpoint": "none"', '"checkpoint": "other"'), encoding="utf-8")
    assert run() == ["generated", "reused"] and not list(tmp_path.glob("replaced_*"))


def test_model_error_is_a_scored_failure(address):
    m = load_manifest("val")
    env, policy, e = PlushEnv(), RemotePolicy(address), m["episodes"][0]
    policy.predict, real = lambda o, i: real(o, "crash"), policy.predict
    result, traj = rollout(env, policy, m["scenes"][e["scene_id"]], e["target"])
    env.close(), policy.close()
    assert result["termination"] == "model_error" and not result["success"] and "out of memory" in result["model_error"]
    assert rejudge(traj, e["target"], CONFIG)["termination"] == "model_error"
