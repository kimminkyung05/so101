"""The behaviour tests use the frozen legacy scenes; tests/test_real_layout.py covers the common environment."""
import os

os.environ["PLUSHBENCH_ENV_CONFIG"] = "configs/env.toml"      # before plushbench is imported; subprocesses inherit it
