"""Common demonstrations -> LeRobotDataset v3. Runs in the SmolVLA environment.

python convert.py <demos folder> <new dataset folder>
python convert.py --check <dataset folder>          read one training item back
Camera names, units (rad) and rate stay as recorded; nothing is resampled.
"""
import sys
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from plushbench.demos import CAMERAS, FPS, read_demos

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main(src: Path, dst: Path) -> None:
    vector = {"dtype": "float32", "shape": (6,), "names": JOINTS}
    ds = LeRobotDataset.create(
        repo_id="local/plushbench", root=dst, fps=FPS, robot_type="so101_sim", image_writer_threads=4,
        features={"observation.state": vector, "action": vector,
                  **{f"observation.images.{c}": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]} for c in CAMERAS}})
    for e in read_demos(src):
        for state, action, images in zip(e["state"], e["action"], e["frames"](), strict=True):
            ds.add_frame({"observation.state": state, "action": action, "task": e["instruction"], **{f"observation.images.{c}": images[c] for c in CAMERAS}})
        ds.save_episode()
    ds.finalize()
    print(f"{ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames -> {dst}")


def check(folder: Path) -> None:
    ds = LeRobotDataset("local/plushbench", root=folder, delta_timestamps={"action": [i / FPS for i in range(50)]})
    item = ds[len(ds) // 2]
    print({k: tuple(v.shape) if hasattr(v, "shape") else v for k, v in item.items()})
    assert item["action"].shape == (50, 6) and item["observation.state"].shape == (6,) and "bin" in item["task"]
    assert all(item[f"observation.images.{c}"].shape == (3, 480, 640) and item[f"observation.images.{c}"].std() > 0.01 for c in CAMERAS)
    print(f"format OK: {ds.meta.total_episodes} episodes, {len(ds)} frames")


if __name__ == "__main__":
    check(Path(sys.argv[2])) if sys.argv[1] == "--check" else main(Path(sys.argv[1]), Path(sys.argv[2]))
