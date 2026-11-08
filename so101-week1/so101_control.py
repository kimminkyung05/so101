import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

# 1. SO-101 모델 불러오기
MODEL_PATH = (
    Path(__file__).resolve().parent
    / "mujoco_menagerie"
    / "robotstudio_so101"
    / "scene.xml"
)

model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

# 2. 관절 이름과 제어 ID 확인
print("=== SO-101 Actuators ===")
actuators = {}

for i in range(model.nu):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
    )
    actuators[name] = i
    print(i, name)

assert "shoulder_pan" in actuators
assert "gripper" in actuators

# 초기 위치를 유지하도록 목표값 설정
for name, i in actuators.items():
    joint_id = model.actuator_trnid[i, 0]
    qpos_id = model.jnt_qposadr[joint_id]
    data.ctrl[i] = data.qpos[qpos_id]

mujoco.mj_forward(model, data)


# 3. 관절을 부드럽게 움직이는 함수
def move_joint(viewer, name, target, duration=2.0):
    i = actuators[name]

    low, high = model.actuator_ctrlrange[i]
    target = float(np.clip(target, low, high))
    start = float(data.ctrl[i])

    steps = max(1, int(duration / model.opt.timestep))

    print(f"Moving {name}: {start:.2f} -> {target:.2f}")

    for step in range(steps):
        if not viewer.is_running():
            return False

        tick = time.perf_counter()

        t = (step + 1) / steps
        smooth = t * t * (3 - 2 * t)

        data.ctrl[i] = start + (target - start) * smooth

        mujoco.mj_step(model, data)

        if step % 4 == 0 or step == steps - 1:
            viewer.sync()

        elapsed = time.perf_counter() - tick
        time.sleep(max(0, model.opt.timestep - elapsed))

    return True


# 4. 자동 동작 시퀀스
with mujoco.viewer.launch_passive(model, data) as viewer:

    movements = [
        ("shoulder_pan", 0.5),
        ("shoulder_pan", -0.5),
        ("shoulder_pan", 0.0),
        ("gripper", 0.8),
        ("gripper", 0.0),
    ]

    for name, target in movements:
        if not move_joint(viewer, name, target):
            break

        time.sleep(0.5)

    print("=== Motion Sequence Finished ===")

    # 화면 확인을 위해 Viewer 유지
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
