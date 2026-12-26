"""SO-101 joint commands <-> the 7 action values of OpenVLA. numpy only; tested in tests/test_adapters.py.

OpenVLA was pretrained on 5-10 Hz relative actions of 7 values whose last one is a gripper in 0..1, without robot state.
Ours: [d_pan, d_lift, d_elbow, d_wrist_flex, d_wrist_roll, 0, gripper]. One action covers STRIDE steps of the common
20 Hz controller. Deltas are taken between COMMANDED targets, so servo lag does not accumulate.
"""
import numpy as np

STRIDE = 4                                  # 20 Hz -> 5 Hz
GRIPPER = (-0.1, 0.7)                       # rad, closed .. open command -> 0 .. 1


def encode(state: np.ndarray, action: np.ndarray, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(T, 6) recorded states and commands -> frame indices and (n, 7) actions, starting at step `offset`."""
    index = np.arange(offset, len(action), STRIDE)
    before = np.vstack([state[:1], action])[index]                      # command in force when the frame was taken
    after = action[np.minimum(index + STRIDE - 1, len(action) - 1)]
    out = np.zeros((len(index), 7), np.float32)
    out[:, :5] = after[:, :5] - before[:, :5]
    out[:, 6] = np.clip((after[:, 5] - GRIPPER[0]) / (GRIPPER[1] - GRIPPER[0]), 0, 1)
    return index, out


def decode(command: np.ndarray, native: np.ndarray) -> np.ndarray:
    """Command in force (6,) + one model action (7,) -> (STRIDE, 6) joint targets."""
    goal = np.append(command[:5] + native[:5], GRIPPER[0] + np.clip(native[6], 0, 1) * (GRIPPER[1] - GRIPPER[0]))
    return command + (goal - command) * np.arange(1, STRIDE + 1)[:, None] / STRIDE
