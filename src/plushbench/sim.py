"""MuJoCo model + data of one scene: robot state, objects, contacts, rendering."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from plushbench.ik import ARM_JOINTS

HOME = np.array([0.0, -0.2, -1.4, 0.0, 1.57, 0.0])      # arm folded back, gripper closed: keeps the camera view clear
ROBOT_BODIES = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")


@dataclass
class GraspState:
    fixed_jaw_contact: bool
    moving_jaw_contact: bool

    @property
    def is_grasping(self) -> bool:
        return self.fixed_jaw_contact and self.moving_jaw_contact


class Sim:
    def __init__(self, model: mujoco.MjModel, object_names: list[str]):
        self.model, self.data, self.object_names = model, mujoco.MjData(model), object_names
        joints = [*ARM_JOINTS, "gripper"]
        self.act = np.array([model.actuator(n).id for n in joints])
        self.qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in joints])
        self.gripper_act = self.act[-1]
        self._renderer = None

    def object_qpos(self, name: str) -> np.ndarray:
        """Writable view: position (3) + quaternion (4)."""
        adr = self.model.jnt_qposadr[self.model.body(name).jntadr[0]]
        return self.data.qpos[adr:adr + 7]

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = HOME
        self.data.ctrl[self.act] = HOME
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def grasp_state(self, name: str, data: mujoco.MjData | None = None) -> GraspState:
        """A grasp needs physical contact with BOTH jaws."""
        bid, touching, data = self.model.body(name).id, set(), data or self.data
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if bid in (b1, b2):
                touching.add(self.model.body(b2 if b1 == bid else b1).name)
        return GraspState("gripper" in touching, "moving_jaw_so101_v1" in touching)

    def render(self, camera: str, height: int = 480, width: int = 640) -> np.ndarray:
        if self._renderer is None or (self._renderer.height, self._renderer.width) != (height, width):
            self.close()
            self._renderer = mujoco.Renderer(self.model, height, width)
        r = self._renderer
        r.update_scene(self.data, camera=camera)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0       # without both: 3.4x faster on an integrated GPU
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return r.render().copy()

    def _mask(self, camera: str, body: str, data: mujoco.MjData) -> np.ndarray:
        """Pixels showing `body`. Ground truth: scene metadata only."""
        self._renderer.enable_segmentation_rendering()
        try:
            self._renderer.update_scene(data, camera=camera)
            seg = self._renderer.render()
            ids, geom = seg[..., 0], seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            return geom & (self.model.geom_bodyid[np.where(geom, ids, 0)] == self.model.body(body).id)
        finally:
            self._renderer.disable_segmentation_rendering()

    def visibility(self, camera: str, name: str) -> dict:
        """visible pixels / pixels when only this object is drawn, same camera and pose (docs/metrics.md).

        Works on a copy of the state, so physics is untouched. Never give the result to a policy."""
        try:
            self.render(camera)                                     # creates the renderer
            alone = copy.copy(self.data)
            alone.geom_xpos[self.model.geom_bodyid != self.model.body(name).id] = [0, 0, -1000]
            seen, full = self._mask(camera, name, self.data), self._mask(camera, name, alone)
        except (RuntimeError, mujoco.FatalError) as e:
            return {"visible_px": None, "alone_px": None, "visibility": None, "status": "render_failed", "error": str(e)}
        n, total = int(seen.sum()), int(full.sum())
        if total == 0:
            status = "not_in_view"                                  # outside the image, or smaller than a pixel
        elif full[[0, -1]].any() or full[:, [0, -1]].any():
            status = "cut_by_image_border"                          # ratio covers only the part inside the image
        else:
            status = "ok"
        return {"visible_px": n, "alone_px": total, "visibility": round(n / total, 4) if total else None, "status": status}

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
