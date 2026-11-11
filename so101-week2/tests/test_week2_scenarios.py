"""Week 2: the 10 required scenarios end-to-end in MuJoCo with the OFFLINE backend
(OpenCV image detection + rule parser). The Gemini run of the same scenarios is
`python -m src.scenarios --backend gemini` (needs the API; not part of pytest)."""
import pytest

from src.scenarios import SCENARIOS, run


@pytest.fixture(scope="module")
def results():
    return {s["id"]: s for s in run("opencv", tag="pytest_opencv")}


@pytest.mark.parametrize("sid", [s.id for s in SCENARIOS])
def test_scenario(results, sid):
    s = results[sid]
    assert s["pass"], s
