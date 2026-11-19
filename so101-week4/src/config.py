"""Project-wide configuration (paths, model name, workspace constants)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENE_XML = PROJECT_ROOT / "src" / "simulation" / "scene.xml"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Gemini -------------------------------------------------------------------
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-robotics-er-2-preview")
GEMINI_API_VERSION = "v1beta"          # v1 returned 404 for the robotics model; keep v1beta.

# Robot --------------------------------------------------------------------
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
# Arm folded upright behind the grid: keeps the top camera view clear.
HOME_ARM_QPOS = (0.0, -0.2, -1.4, 0.0, 1.57)
GRIPPER_OPEN = 0.7      # rad  (~6.5 cm fingertip gap: enough for a 3 cm cube, does not hit neighbours)
GRIPPER_CLOSED = -0.1   # rad  (commanded below contact so the servo squeezes)
# MuJoCo soft contacts let a held object creep under static friction (no-slip pass off). A capsule held
# for ~6 s (the real stack's 0.5 rad/s speed limit) slid out of the jaws; with 10 no-slip iterations the
# grip angle stays constant. Physics fidelity only - the models/ files are not edited.
NOSLIP_ITERATIONS = 10

# Pick & place heights (gripperframe site z, metres above table top) --------
GRASP_Z = 0.012
TRAVEL_Z = 0.075
# Fallback travel heights for cells close to the robot (wrist_flex limit). Boxes are 3 cm tall,
# a held box hangs GRASP_Z below the site, so 0.055 still leaves ~1.3 cm clearance over other boxes.
TRAVEL_Z_CANDIDATES = (0.075, 0.065, 0.055)
PLACE_CLEARANCE = 0.003   # release the box this far above the table
# Only the moving jaw closes, so the cube is pushed towards the fixed jaw while grasping.
# Shifting the grasp point 4 mm along the closing axis compensates (measured: 3.9 mm -> 1.1 mm error).
GRASP_OFFSET = 0.004

# Week 2: fixed outlet (배출구) ----------------------------------------------
OUTLET_CELL = "C3"
OUTPUT_IMAGES = OUTPUT_DIR / "images"
OUTPUT_LOGS = OUTPUT_DIR / "logs"
OUTPUT_RESULTS = OUTPUT_DIR / "test_results"

# Task verification --------------------------------------------------------
MAX_RETRIES = 2
