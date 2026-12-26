"""Demonstrations -> RLDS (TFDS), the format the official OpenVLA and OpenVLA-OFT code trains on.
Runs in a model environment that has tensorflow_datasets; Python >= 3.10."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

NAME, SIZE = "plushbench", 256


def square(image: np.ndarray) -> np.ndarray:
    """640x480 -> 256x256 without cropping (the aspect ratio changes). The servers use the same function."""
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def write(dst: Path, episodes, action_dim: int) -> None:
    """`episodes`: callable that yields (id, instruction, [{image, wrist_image, state, action}, ...])."""
    import tensorflow_datasets as tfds

    image = lambda: tfds.features.Image(shape=(SIZE, SIZE, 3), dtype=np.uint8, encoding_format="jpeg")

    class Plushbench(tfds.core.GeneratorBasedBuilder):
        VERSION = tfds.core.Version("1.0.0")

        def _info(self):
            return tfds.core.DatasetInfo(builder=self, features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({"image": image(), "wrist_image": image(),
                                                               "state": tfds.features.Tensor(shape=(6,), dtype=np.float32)}),
                    "action": tfds.features.Tensor(shape=(action_dim,), dtype=np.float32),
                    "discount": tfds.features.Scalar(np.float32), "reward": tfds.features.Scalar(np.float32),
                    "is_first": tfds.features.Scalar(np.bool_), "is_last": tfds.features.Scalar(np.bool_),
                    "is_terminal": tfds.features.Scalar(np.bool_), "language_instruction": tfds.features.Text()}),
                "episode_metadata": tfds.features.FeaturesDict({"file_path": tfds.features.Text()})}))

        def _split_generators(self, dl_manager):
            return {"train": self._generate_examples()}

        def _generate_examples(self):
            for key, instruction, steps in episodes():
                last = len(steps) - 1
                yield key, {"episode_metadata": {"file_path": key}, "steps": [
                    {"observation": {"image": s["image"], "wrist_image": s["wrist_image"], "state": s["state"]}, "action": s["action"],
                     "discount": 1.0, "reward": float(i == last), "is_first": i == 0, "is_last": i == last, "is_terminal": i == last,
                     "language_instruction": instruction} for i, s in enumerate(steps)]}

    builder = Plushbench(data_dir=str(dst))
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(try_download_gcs=False))
    print(f"{builder.info.splits['train'].num_examples} trajectories -> {dst}")
