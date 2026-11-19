"""Real camera input (week 4): same `capture()` / `pinhole()` API as `SimCamera`.

The perception pipeline only needs an RGB image and a `PinholeCamera` that maps pixels to the
table plane in robot_base. For the real setup those come from:
  * a frame source  - anything with `read() -> HxWx3 RGB uint8` (LeRobot `OpenCVCamera.async_read`,
    `cv2.VideoCapture`, or a test stub);
  * a calibration   - OpenCV intrinsics K + distortion (cv2.calibrateCamera) and the camera pose in
    robot_base T_base_camera (hand-eye / solvePnP on the printed grid), stored as JSON.

Images are undistorted before perception, so the pinhole model (with principal point) is exact.
Non-square pixels are not supported by PinholeCamera: fx and fy must agree within 2 %.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from src.robot.frames import Transform, mujoco_cam_to_opencv, opencv_cam_to_mujoco
from src.vision.camera import PinholeCamera


class FrameSource(Protocol):
    def read(self) -> np.ndarray: ...


@dataclass
class CameraCalibration:
    width: int
    height: int
    K: np.ndarray                         # 3x3 intrinsics (pixels)
    dist: np.ndarray                      # OpenCV distortion coefficients
    t_base_camera: Transform              # camera pose in robot_base (OpenCV camera axes)
    verified: bool = False                # set true only after a measured reprojection check
    notes: dict = field(default_factory=dict)

    def validate(self) -> None:
        K = np.asarray(self.K, float)
        if K.shape != (3, 3) or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("K must be a 3x3 intrinsics matrix with positive focal lengths")
        if abs(K[0, 0] - K[1, 1]) / K[0, 0] > 0.02:
            raise ValueError("fx and fy differ by more than 2 %: PinholeCamera assumes square pixels")
        self.t_base_camera.validate()
        if self.t_base_camera.translation[2] <= 0:
            raise ValueError("camera must be above the table (z > 0 in robot_base)")

    # ---------------------------------------------------------------- conversions
    def pinhole(self) -> PinholeCamera:
        self.validate()
        K = np.asarray(self.K, float)
        f = float((K[0, 0] + K[1, 1]) / 2)
        r_mj = opencv_cam_to_mujoco(self.t_base_camera.rotation)
        return PinholeCamera(self.width, self.height, f, np.asarray(self.t_base_camera.translation, float).copy(),
                             r_mj, cx=float(K[0, 2]), cy=float(K[1, 2]))

    @staticmethod
    def from_pinhole(cam: PinholeCamera) -> "CameraCalibration":
        """Exact calibration of a simulated camera (used to test the real-camera path in MuJoCo)."""
        cx = cam.width / 2 if cam.cx is None else cam.cx
        cy = cam.height / 2 if cam.cy is None else cam.cy
        K = np.array([[cam.f, 0, cx], [0, cam.f, cy], [0, 0, 1.0]])
        return CameraCalibration(cam.width, cam.height, K, np.zeros(5),
                                 Transform(mujoco_cam_to_opencv(cam.rotation), np.asarray(cam.position, float)),
                                 verified=True, notes={"source": "simulation camera (exact)"})

    # ---------------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "K": np.asarray(self.K).tolist(),
                "dist": np.asarray(self.dist).ravel().tolist(), "T_base_camera": self.t_base_camera.matrix().tolist(),
                "frame_convention": "OpenCV camera (x right, y down, z forward); T maps camera -> robot_base; metres",
                "verified": self.verified, "notes": self.notes}

    @staticmethod
    def from_dict(d: dict) -> "CameraCalibration":
        c = CameraCalibration(int(d["width"]), int(d["height"]), np.array(d["K"], float),
                              np.array(d.get("dist", [0, 0, 0, 0, 0]), float),
                              Transform.from_matrix(d["T_base_camera"]), bool(d.get("verified", False)),
                              d.get("notes", {}))
        c.validate()
        return c

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path | str) -> "CameraCalibration":
        return CameraCalibration.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RealCamera:
    """Drop-in for SimCamera: capture() -> undistorted RGB, pinhole() -> table projection model."""

    def __init__(self, source: FrameSource, calibration: CameraCalibration):
        calibration.validate()
        self.source, self.calib = source, calibration
        self.width, self.height = calibration.width, calibration.height
        self._maps = None

    def capture(self) -> np.ndarray:
        img = np.asarray(self.source.read())
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"camera frame must be HxWx3 RGB, got {img.shape}")
        if img.shape[:2] != (self.height, self.width):
            raise ValueError(f"camera frame {img.shape[1]}x{img.shape[0]} does not match the calibration "
                             f"{self.width}x{self.height}")
        if np.any(np.asarray(self.calib.dist) != 0):
            import cv2
            if self._maps is None:
                self._maps = cv2.initUndistortRectifyMap(np.asarray(self.calib.K, float), np.asarray(self.calib.dist, float),
                                                         None, np.asarray(self.calib.K, float),
                                                         (self.width, self.height), cv2.CV_32FC1)
            img = cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        return img

    def pinhole(self) -> PinholeCamera:
        return self.calib.pinhole()


class LeRobotFrameSource:  # pragma: no cover - needs a physical camera
    """Frame source backed by LeRobot's OpenCVCamera (lerobot>=0.7: lerobot.cameras.opencv)."""

    def __init__(self, index_or_path, width: int = 640, height: int = 480, fps: int = 30):
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        self.cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=index_or_path, fps=fps, width=width, height=height))

    def connect(self):
        self.cam.connect()

    def read(self) -> np.ndarray:
        return self.cam.read_latest()

    def disconnect(self):
        self.cam.disconnect()
