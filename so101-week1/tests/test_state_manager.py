import pytest

from src.agent.state_manager import AgentState as S
from src.agent.state_manager import InvalidTransition, RetryLimitExceeded, StateManager


def test_happy_path():
    sm = StateManager()
    for s in (S.PERCEPTION, S.PLANNING, S.EXECUTING, S.VERIFYING, S.COMPLETED):
        sm.transition(s)
    assert sm.path() == ["IDLE", "PERCEPTION", "PLANNING", "EXECUTING", "VERIFYING", "COMPLETED"]


@pytest.mark.parametrize("seq", [[S.EXECUTING], [S.PERCEPTION, S.EXECUTING], [S.PERCEPTION, S.VERIFYING],
                                 [S.COMPLETED]])
def test_invalid_transitions(seq):
    sm = StateManager()
    with pytest.raises(InvalidTransition):
        for s in seq:
            sm.transition(s)


def test_retry_limit():
    sm = StateManager(max_retries=2)
    sm.transition(S.PERCEPTION)
    sm.transition(S.PLANNING)
    sm.transition(S.EXECUTING)
    for _ in range(2):
        sm.transition(S.REPLANNING, "fail")
        sm.transition(S.PLANNING)
        sm.transition(S.EXECUTING)
    with pytest.raises(RetryLimitExceeded):
        sm.transition(S.REPLANNING, "fail again")
    assert sm.state == S.FAILED
