"""Common demonstrations -> RLDS for OpenVLA-OFT. Runs in the OpenVLA-OFT environment.

python convert.py <demos folder> <new dataset folder>
python convert.py --check <dataset folder>          read one batch through the official training loader
Actions stay absolute joint targets in rad at 20 Hz, like the official ALOHA setup (absolute joint angles, 25 Hz).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from plushbench import rlds
from plushbench.demos import read_demos


def main(src: Path, dst: Path) -> None:
    def episodes():
        for e in read_demos(src):
            yield e["id"], e["instruction"], [{"image": rlds.square(f["external"]), "wrist_image": rlds.square(f["wrist"]), "state": s, "action": a}
                                              for f, s, a in zip(e["frames"](), e["state"], e["action"], strict=True)]

    rlds.write(dst, episodes, action_dim=6)


def check(folder: Path) -> None:
    from official import CFG, training_batch
    batch, stats = training_batch(folder, batch_size=2)
    print({k: tuple(v.shape) for k, v in batch.items() if hasattr(v, "shape")})
    print("action min", stats["action"]["min"], "max", stats["action"]["max"], "mask", stats["action"]["mask"])
    assert batch["pixel_values"].shape == (2, 12, 224, 224)           # two cameras, 6 channels each
    assert batch["actions"].shape == (2, CFG["action"]["chunk"], 6) and batch["proprio"].reshape(2, -1).shape == (2, 6)
    print(f"format OK: {stats['num_trajectories']} trajectories, {stats['num_transitions']} transitions")


if __name__ == "__main__":
    check(Path(sys.argv[2])) if sys.argv[1] == "--check" else main(Path(sys.argv[1]), Path(sys.argv[2]))
