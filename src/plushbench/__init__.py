"""Common benchmark package. Standard library only here: model servers (Python 3.10+, numpy) import plushbench.protocol."""
import os
import sys

# MuJoCo reads MUJOCO_GL when it is imported, and this file runs before any plushbench module imports it.
# Without a display (Colab, SSH) only an off-screen backend works. Set MUJOCO_GL yourself to override, e.g. osmesa.
if sys.platform == "linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
