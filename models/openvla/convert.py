"""Common demonstrations -> RLDS for OpenVLA. Runs in the OpenVLA environment.

python convert.py <demos folder> <new dataset folder>
python convert.py --check <dataset folder>          read one batch through the official training loader
Each demonstration becomes STRIDE trajectories at 5 Hz, one per starting step, so no recorded frame is lost.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from adapter import STRIDE, encode
from plushbench import rlds
from plushbench.demos import read_demos


def main(src: Path, dst: Path) -> None:
    def episodes():
        for e in read_demos(src):
            images = [{"image": rlds.square(f["external"]), "wrist_image": rlds.square(f["wrist"])} for f in e["frames"]()]
            for offset in range(STRIDE):
                index, native = encode(e["state"], e["action"], offset)
                yield f"{e['id']}_{offset}", e["instruction"], [{**images[k], "state": e["state"][k], "action": a} for k, a in zip(index, native)]

    rlds.write(dst, episodes, action_dim=7)


def check(folder: Path) -> None:
    from official import training_batch
    batch, stats = training_batch(folder, batch_size=2)
    print({k: tuple(v.shape) for k, v in batch.items() if hasattr(v, "shape")})
    print("action q01", stats["action"]["q01"], "q99", stats["action"]["q99"], "mask", stats["action"]["mask"])
    assert batch["pixel_values"].shape == (2, 6, 224, 224) and len(stats["action"]["q01"]) == 7
    assert ((batch["labels"] != -100).sum(dim=1) == 8).all()          # 7 action tokens + stop
    print(f"format OK: {stats['num_trajectories']} trajectories, {stats['num_transitions']} transitions")


if __name__ == "__main__":
    check(Path(sys.argv[2])) if sys.argv[1] == "--check" else main(Path(sys.argv[1]), Path(sys.argv[2]))
