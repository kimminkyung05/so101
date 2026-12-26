"""Common demonstrations -> LeRobotDataset v2.1 (the LeRobot version pinned by openpi). Runs in the pi0.5 environment.

python convert.py <demos folder> <new dataset folder>
python convert.py --check <dataset folder>          read one batch through the official openpi loader and transforms
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]


def main(src: Path, dst: Path) -> None:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from plush_config import REPO_ID, resize

    from plushbench.demos import FPS, read_demos
    image = {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]}
    vector = {"dtype": "float32", "shape": (6,)}
    ds = LeRobotDataset.create(repo_id=REPO_ID, root=dst / REPO_ID, fps=FPS, robot_type="so101_sim", image_writer_threads=4,
                               features={"image": image, "wrist_image": image, "state": {**vector, "names": ["state"]}, "actions": {**vector, "names": ["actions"]}})
    for e in read_demos(src):
        for state, action, f in zip(e["state"], e["action"], e["frames"](), strict=True):
            ds.add_frame({"image": resize(f["external"]), "wrist_image": resize(f["wrist"]), "state": state, "actions": action, "task": e["instruction"]})
        ds.save_episode()
    print(f"{ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames -> {dst}")


def check(folder: Path) -> None:
    os.environ["HF_LEROBOT_HOME"] = str(folder.resolve())             # before importing lerobot
    import numpy as np
    from openpi.training import data_loader
    from plush_config import train_config
    config = train_config(folder / "check", smoke=True)
    data = config.data.create(config.assets_dirs, config.model)
    raw = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
    ds = data_loader.transform_dataset(raw, data, skip_norm_stats=True)
    item, first = ds[len(ds) // 2], raw[len(raw) // 2]
    print({k: getattr(v, "shape", v) for k, v in item.items() if not isinstance(v, dict)}, {k: v.shape for k, v in item["image"].items()})
    assert item["actions"].shape == (config.model.action_horizon, 32) and item["image"]["base_0_rgb"].shape == (224, 224, 3)
    delta = np.asarray(first["actions"])[:, :5] - np.asarray(first["state"])[:5]
    np.testing.assert_allclose(np.asarray(item["actions"])[:, :5], delta, atol=1e-5)
    np.testing.assert_allclose(np.asarray(item["actions"])[:, 5], np.asarray(first["actions"])[:, 5], atol=1e-5)
    print(f"format OK: {len(ds)} frames")


if __name__ == "__main__":
    check(Path(sys.argv[2])) if sys.argv[1] == "--check" else main(Path(sys.argv[1]), Path(sys.argv[2]))
