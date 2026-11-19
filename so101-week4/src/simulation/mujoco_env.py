"""MuJoCo environment wrapper for the SO-101 grid workspace."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from src import config
from src.simulation.grid_mapping import DEFAULT_GRID, GridMap

# Colour names used for the objects in scene.xml (object body name -> metadata)
OBJECT_INFO = {
    "red_box": {"color": "red", "shape": "box", "label_ko": "빨간 상자"},
    "blue_box": {"color": "blue", "shape": "box", "label_ko": "파란 상자"},
    "green_box": {"color": "green", "shape": "box", "label_ko": "초록 상자"},
    "blue_box_2": {"color": "blue", "shape": "box", "label_ko": "파란 상자 2"},
}
# Week-1 default scene: only these two cubes are on the workspace.
DEFAULT_ACTIVE = ("red_box", "blue_box")
# Parking spots for inactive cubes: on the floor behind the table and behind every camera
# (the table top is z = 0, the floor plane z = -0.75), so no camera shows them.
PARK_XYZ = {"red_box": (-0.55, 0.10, -0.7349), "blue_box": (-0.55, -0.10, -0.7349),
            "green_box": (-0.55, 0.20, -0.7349), "blue_box_2": (-0.55, -0.20, -0.7349)}


@dataclass
class ObjectState:
    name: str
    color: str
    shape: str
    position: np.ndarray       # world xyz of the body centre
    yaw: float                 # rotation about world z (rad)
    grid_cell: str | None
    speed: float

    def to_dict(self) -> dict:
        return {
            "name": self.name, "color": self.color, "shape": self.shape,
            "position": [round(float(v), 4) for v in self.position],
            "yaw_deg": round(float(np.degrees(self.yaw)), 1),
            "grid_cell": self.grid_cell,
        }


class MujocoEnv:
    """Owns the MjModel/MjData. All physics stepping goes through `step()`."""

    def __init__(self, scene_path: Path | str = config.SCENE_XML, grid: GridMap = DEFAULT_GRID,
                 viewer: bool = False, realtime: bool | None = None, *, model: mujoco.MjModel | None = None,
                 object_info: dict | None = None, default_active: tuple | None = None):
        """Week 3: `model` + `object_info` let a scene built at runtime (src/simulation/goods.py) use the same
        environment. object_info[name] = {"color", "shape", "half_height", ...}. Without them: week-2 cube scene."""
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(scene_path))
        # week 4: no-slip friction pass (see config.NOSLIP_ITERATIONS)
        self.model.opt.noslip_iterations = config.NOSLIP_ITERATIONS
        self.object_info = dict(object_info) if object_info is not None else dict(OBJECT_INFO)
        self.default_active = tuple(default_active) if default_active is not None else DEFAULT_ACTIVE
        self.data = mujoco.MjData(self.model)
        self.grid = grid
        self.viewer = None
        self.realtime = viewer if realtime is None else realtime
        self._frames: list[np.ndarray] | None = None
        self._step_count = 0
        # optional hooks called after every physics step (web streaming / pacing); empty by default
        self.step_callbacks: list = []
        self._frame_every = 10
        self._frame_camera = "front_cam"
        self._renderer: mujoco.Renderer | None = None
        self._video_renderer: mujoco.Renderer | None = None

        self.actuator_ids = {self.model.actuator(i).name: i for i in range(self.model.nu)}
        self.arm_qadr = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in config.ARM_JOINTS])
        self.gripper_qadr = self.model.jnt_qposadr[self.model.joint(config.GRIPPER_JOINT).id]
        self.arm_act = np.array([self.actuator_ids[n] for n in config.ARM_JOINTS])
        self.gripper_act = self.actuator_ids[config.GRIPPER_JOINT]
        self.ctrl_range = self.model.actuator_ctrlrange.copy()
        self.object_names = [n for n in self.object_info if self._has_body(n)]
        self._initial_object_qpos = {n: self._obj_qpos(n).copy() for n in self.object_names}
        self.reset()
        if viewer:
            self.open_viewer()

    # ------------------------------------------------------------------ setup
    def _has_body(self, name: str) -> bool:
        try:
            self.model.body(name)
            return True
        except KeyError:
            return False

    def _obj_qpos(self, name: str) -> np.ndarray:
        jid = self.model.body(name).jntadr[0]
        adr = self.model.jnt_qposadr[jid]
        return self.data.qpos[adr:adr + 7]

    def reset(self, object_cells: dict[str, str] | None = None, settle_time: float = 0.5,
              placements: dict[str, object] | None = None) -> None:
        """Reset robot to HOME and set up the objects.

        * default: week-1 scene (red A2, blue B3; other cubes parked behind the robot)
        * object_cells: move some of the default active cubes to other cells (week-1 API)
        * placements: {object: cell | (x, y) | (x, y, yaw)} -> exactly these cubes are active,
          all others are parked. Used by the week-2 layouts.
        Placing objects at reset is scenario setup only; it is never used to fake a pick & place.
        """
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qadr] = config.HOME_ARM_QPOS
        self.data.qpos[self.gripper_qadr] = 0.0
        self.data.ctrl[self.arm_act] = config.HOME_ARM_QPOS
        self.data.ctrl[self.gripper_act] = 0.0
        self.set_target_marker(None)
        for n in self.object_names:
            self._obj_qpos(n)[:] = self._initial_object_qpos[n]
        if placements is not None:
            unknown = set(placements) - set(self.object_names)
            if unknown:
                raise KeyError(f"unknown objects in placements: {sorted(unknown)}")
            self.active_objects = [n for n in self.object_names if n in placements]
        else:
            self.active_objects = [n for n in self.default_active if n in self.object_names]
            placements = dict(object_cells or {})
        for n in self.object_names:
            if n not in self.active_objects:
                q = self._obj_qpos(n)
                q[:3] = PARK_XYZ.get(n, (-0.55, 0.30 - 0.05 * self.object_names.index(n), -0.70))
                q[3:] = [1, 0, 0, 0]
        for n, where in placements.items():
            self._place(n, where)
        mujoco.mj_forward(self.model, self.data)
        self.step(int(settle_time / self.model.opt.timestep))

    def _place(self, name: str, where) -> None:
        if isinstance(where, str):
            x, y = self.grid.cell_center(where)[:2]
            yaw = 0.0
        else:
            x, y = where[0], where[1]
            yaw = where[2] if len(where) > 2 else 0.0
        q = self._obj_qpos(name)
        q[0], q[1], q[2] = x, y, self._initial_object_qpos[name][2]
        q[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    # ------------------------------------------------------------------ stepping
    def step(self, n: int = 1) -> None:
        dt = self.model.opt.timestep
        for _ in range(n):
            t0 = time.perf_counter()
            mujoco.mj_step(self.model, self.data)
            self._step_count += 1
            for cb in self.step_callbacks:
                cb(self)
            if self._frames is not None and self._step_count % self._frame_every == 0:
                self._frames.append(self.render(self._frame_camera, 480, 640, video=True))
            if self.viewer is not None:
                if not self.viewer.is_running():
                    raise KeyboardInterrupt("viewer closed")
                if self._step_count % 4 == 0:
                    self.viewer.sync()
                if self.realtime:
                    time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

    def open_viewer(self):
        import mujoco.viewer
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.cam.lookat[:] = [0.18, 0.0, 0.05]
        self.viewer.cam.distance = 0.75
        self.viewer.cam.azimuth = 200
        self.viewer.cam.elevation = -35
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            # let the viewer thread release its GL context before the model/data are freed
            # (without this, interpreter exit segfaulted on Windows)
            time.sleep(1.0)
            self.viewer = None
        for r in (self._renderer, self._video_renderer):
            if r is not None:
                r.close()

    # ------------------------------------------------------------------ robot state
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    def gripper_qpos(self) -> float:
        return float(self.data.qpos[self.gripper_qadr])

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        sid = self.model.site("gripperframe").id
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    def set_arm_ctrl(self, q: np.ndarray) -> None:
        lo, hi = self.ctrl_range[self.arm_act, 0], self.ctrl_range[self.arm_act, 1]
        if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
            raise ValueError(f"arm command outside actuator range: {np.round(q, 3)}")
        self.data.ctrl[self.arm_act] = q

    def set_gripper_ctrl(self, g: float) -> None:
        lo, hi = self.ctrl_range[self.gripper_act]
        self.data.ctrl[self.gripper_act] = float(np.clip(g, lo, hi))

    def arm_ctrl(self) -> np.ndarray:
        return self.data.ctrl[self.arm_act].copy()

    # ------------------------------------------------------------------ objects
    def object_state(self, name: str) -> ObjectState:
        body = self.data.body(name)
        pos = body.xpos.copy()
        rot = body.xmat.reshape(3, 3)
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        info = self.object_info[name]
        speed = float(np.linalg.norm(body.cvel[3:]))
        return ObjectState(name, info["color"], info["shape"], pos, yaw,
                           self.grid.world_to_cell(pos[0], pos[1]), speed)

    def all_objects(self) -> list[ObjectState]:
        """States of the cubes that are on the workspace (parked cubes are excluded)."""
        return [self.object_state(n) for n in self.active_objects]

    def object_half_height(self, name: str) -> float:
        """Half of the object's height when resting upright (registry value; box geom size for week-2 cubes)."""
        hh = self.object_info.get(name, {}).get("half_height")
        return float(hh) if hh is not None else float(self.model.geom(name).size[2])

    def contact_bodies(self, name: str) -> set[str]:
        """Names of bodies touching object `name` (a body with one or more collision geoms;
        a plain geom name also works)."""
        try:
            bid = self.model.body(name).id
        except KeyError:
            bid = int(self.model.geom_bodyid[self.model.geom(name).id])
        out = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1, b2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if b1 == bid and b2 != bid:
                out.add(self.model.body(b2).name)
            elif b2 == bid and b1 != bid:
                out.add(self.model.body(b1).name)
        return out

    def robot_contacts_with(self, body_prefixes=("table", "world")) -> list[tuple[str, str]]:
        """(robot body, other) pairs for robot links touching the table (collision safety check)."""
        robot_bodies = {"shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1", "camera_mount"}
        hits = []
        table_id = self.model.geom("table").id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if b == table_id:
                    name = self.model.body(self.model.geom_bodyid[a]).name
                    if name in robot_bodies:
                        hits.append((name, "table"))
        return hits

    def set_target_marker(self, cell: str | None) -> None:
        mid = self.model.body("target_marker").mocapid[0]
        if cell is None:
            self.data.mocap_pos[mid] = [0, 0, -1]
        else:
            p = self.grid.cell_center(cell)
            self.data.mocap_pos[mid] = [p[0], p[1], 0.0006]

    # ------------------------------------------------------------------ rendering
    def render(self, camera: str = "top_cam", height: int = 480, width: int = 640, video: bool = False,
               fast: bool = False) -> np.ndarray:
        """fast=True skips the reflection and shadow passes (cheaper on integrated GPUs).
        Used for the live web stream only; perception / test images keep the default rendering."""
        attr = "_video_renderer" if video else "_renderer"
        r = getattr(self, attr)
        if r is None or r.height != height or r.width != width:
            if r is not None:
                r.close()
            r = mujoco.Renderer(self.model, height, width)
            setattr(self, attr, r)
        r.update_scene(self.data, camera=camera)
        if fast:
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        else:
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        return r.render().copy()

    def render_depth(self, camera: str = "top_cam", height: int = 480, width: int = 640) -> np.ndarray:
        """Depth image (metres along the camera axis) from the shared renderer - an RGB-D camera model."""
        r = self._renderer
        if r is None or r.height != height or r.width != width:
            self.render(camera, height, width)
            r = self._renderer
        r.enable_depth_rendering()
        try:
            r.update_scene(self.data, camera=camera)
            return r.render().copy()
        finally:
            r.disable_depth_rendering()

    def render_segmentation(self, camera: str = "top_cam", height: int = 480, width: int = 640) -> np.ndarray:
        """Per-pixel BODY id (-1 = background). Evaluation only (visible fraction / occlusion analysis)."""
        r = self._renderer
        if r is None or r.height != height or r.width != width:
            self.render(camera, height, width)
            r = self._renderer
        r.enable_segmentation_rendering()
        try:
            r.update_scene(self.data, camera=camera)
            seg = r.render().copy()
        finally:
            r.disable_segmentation_rendering()
        geom_ids, types = seg[..., 0], seg[..., 1]
        body = np.full(geom_ids.shape, -1, np.int32)
        is_geom = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0)
        body[is_geom] = self.model.geom_bodyid[geom_ids[is_geom]]
        return body

    def start_recording(self, camera: str = "front_cam", every: int = 10) -> None:
        self._frames, self._frame_camera, self._frame_every = [], camera, every

    def stop_recording(self, path: Path | str | None = None, fps: int = 20) -> Path | None:
        frames, self._frames = self._frames, None
        if not frames or path is None:
            return None
        import cv2
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        # .webm -> VP8: plays in VS Code's built-in media preview (Chromium). .mp4 -> mp4v (external players).
        # OpenCV may print "tag ... is not supported" for VP8; the file is still written and decodes fine.
        fourcc = "VP80" if path.suffix.lower() == ".webm" else "mp4v"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"could not open video writer for {path} ({fourcc})")
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        return path
