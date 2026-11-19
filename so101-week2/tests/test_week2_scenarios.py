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


EXPECTED_USER = {"N1": ("success", "파란 굿즈를 배출구로 옮겼습니다."),
                 "N5": ("success", "빨간 굿즈를 배출구로 옮겼습니다."),
                 "E1": ("rejected", "요청하신 노란 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요."),
                 "E2": ("clarify", "파란 굿즈가 2개 발견되었습니다. A1과 C1 중 어떤 굿즈를 원하시나요?"),
                 "E3": ("rejected", "요청하신 굿즈가 로봇의 작업 범위 밖에 있어 이동할 수 없습니다."),
                 "E4": ("failed", "굿즈를 집는 데 실패했습니다. 로봇을 안전 위치로 복귀시켰습니다.")}


@pytest.mark.parametrize("sid", list(EXPECTED_USER))
def test_scenario_user_message(results, sid):
    s = results[sid]
    assert (s["user_kind"], s["user_message"]) == EXPECTED_USER[sid]
