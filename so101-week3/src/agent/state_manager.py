"""Agent task state machine.

IDLE -> PERCEPTION -> PLANNING -> EXECUTING -> VERIFYING -> COMPLETED
errors: any active state -> REPLANNING (bounded retries) -> PERCEPTION ...  or -> FAILED
week 2: PLANNING -> AWAITING_USER (ambiguous request: ask and stop) -> IDLE
"""
from __future__ import annotations

import time
from enum import Enum


class AgentState(str, Enum):
    IDLE = "IDLE"
    PERCEPTION = "PERCEPTION"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    REPLANNING = "REPLANNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    AWAITING_USER = "AWAITING_USER"


S = AgentState
TRANSITIONS: dict[AgentState, set[AgentState]] = {
    S.IDLE: {S.PERCEPTION},
    S.PERCEPTION: {S.PLANNING, S.PERCEPTION, S.REPLANNING, S.FAILED},
    S.PLANNING: {S.EXECUTING, S.PERCEPTION, S.PLANNING, S.REPLANNING, S.FAILED, S.AWAITING_USER},
    S.EXECUTING: {S.VERIFYING, S.REPLANNING, S.FAILED},
    S.VERIFYING: {S.COMPLETED, S.REPLANNING, S.FAILED},
    S.REPLANNING: {S.PERCEPTION, S.PLANNING, S.FAILED},
    S.COMPLETED: {S.IDLE},
    S.FAILED: {S.IDLE},
    S.AWAITING_USER: {S.IDLE},
}


class InvalidTransition(RuntimeError):
    pass


class RetryLimitExceeded(RuntimeError):
    pass


class StateManager:
    def __init__(self, max_retries: int = 2, on_change=None):
        self.state = S.IDLE
        self.max_retries = max_retries
        self.retries = 0
        self.history: list[dict] = []
        self.failures: list[dict] = []
        self.on_change = on_change

    def transition(self, new: AgentState, note: str = "") -> None:
        if new not in TRANSITIONS[self.state]:
            raise InvalidTransition(f"{self.state.value} -> {new.value} is not allowed")
        if new == S.REPLANNING:
            if self.retries >= self.max_retries:
                self.history.append({"from": self.state.value, "to": S.FAILED.value, "note": "retry limit", "t": time.time()})
                self.state = S.FAILED
                raise RetryLimitExceeded(f"retry limit ({self.max_retries}) reached: {note}")
            self.retries += 1
        self.history.append({"from": self.state.value, "to": new.value, "note": note, "t": time.time()})
        self.state = new
        if self.on_change:
            self.on_change(new, note)

    def record_failure(self, stage: str, reason: str) -> None:
        self.failures.append({"stage": stage, "reason": reason, "attempt": self.retries + 1})

    def reset(self) -> None:
        if self.state not in (S.IDLE,):
            self.history.append({"from": self.state.value, "to": S.IDLE.value, "note": "reset", "t": time.time()})
        self.state = S.IDLE
        self.retries = 0
        self.failures = []

    def path(self) -> list[str]:
        return [self.history[0]["from"]] + [h["to"] for h in self.history] if self.history else [self.state.value]
