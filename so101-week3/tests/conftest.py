import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def env():
    from src.simulation.mujoco_env import MujocoEnv
    e = MujocoEnv()
    yield e
    e.close()
