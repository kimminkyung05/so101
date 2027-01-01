"""PDF geometry, camera projection, and legacy-profile isolation."""
import json
import os
import subprocess
import sys
import tomllib

import mujoco
import numpy as np
import pytest

from plushbench.config import ROOT
from plushbench.real_layout import parts, pdf_to_world, project_corners
from plushbench.scene import inside


def config():
    return tomllib.loads((ROOT / "configs/env.real_setup.toml").read_text(encoding="utf-8"))


def test_pdf_nine_boards_match_cut_list_and_share_one_floor():
    cfg = config()
    boards = {p["name"]: p for p in parts(cfg)}
    expected_mm = {
        "board_A": (220, 220, 5), "basket_B": (5, 220, 65), "basket_C": (215, 5, 65),
        "basket_D_back": (5, 109, 65), "basket_D_right": (109, 5, 65),
        "bin_E_front": (5, 106, 108), "bin_E_back": (5, 106, 108),
        "bin_F_left": (96, 5, 108), "bin_F_right": (96, 5, 108),
    }
    assert set(boards) == set(expected_mm)
    for name, dimensions in expected_mm.items():
        np.testing.assert_allclose(boards[name]["full_size"] * 1000, dimensions, atol=1e-9)
    assert boards["board_A"]["pos"][2] + boards["board_A"]["full_size"][2] / 2 == pytest.approx(.005)
    for name in boards.keys() - {"board_A"}:
        assert boards[name]["pos"][2] - boards[name]["full_size"][2] / 2 == pytest.approx(.005)


def test_pdf_right_becomes_negative_y_and_bin_is_not_part_of_basket():
    cfg = config()
    np.testing.assert_allclose(pdf_to_world(cfg, [.2482, .057, 0])[:2], cfg["bin"]["center"])
    assert inside(cfg["tray"], pdf_to_world(cfg, [.150, -.045, .018]))
    assert inside(cfg["bin"], cfg["bin"]["center"])
    assert not inside(cfg["tray"], cfg["bin"]["center"])
    assert not inside(cfg["safe_area"], [0, 0])


def test_pdf_camera_and_compiled_physics_match_specification(monkeypatch):
    import plushbench.scene as scene
    cfg = config()
    monkeypatch.setattr(scene, "CONFIG", cfg)
    sim = scene.build_env([])
    try:
        sim.reset()
        shoulder = sim.data.body("shoulder").xpos
        np.testing.assert_allclose([shoulder[0], shoulder[1], 0], cfg["layout"]["pan_axis_table_world"])
        np.testing.assert_allclose(sim.model.cam_pos[sim.model.camera("external").id],
                                   pdf_to_world(cfg, [.0037, .1872, .650]))
        actual = project_corners(sim.model, sim.data, cfg)
        errors = np.linalg.norm(actual - np.asarray(cfg["external_camera"]["reference_pixels"]), axis=1)
        assert errors.max() < 1.2
        axis = sim.data.cam_xmat[sim.model.camera("external").id].reshape(3, 3)[:, 2]
        assert np.rad2deg(np.arccos(axis[2])) == pytest.approx(20, abs=1e-8)
        for p in parts(cfg):
            np.testing.assert_allclose(sim.model.geom_size[sim.model.geom(p["name"]).id] * 2, p["full_size"])
    finally:
        sim.close()


def test_pdf_profile_rejects_legacy_scene_manifest(tmp_path, monkeypatch):
    import plushbench.evaluate as evaluation
    monkeypatch.setattr(evaluation, "PROFILE", config()["profile"])
    monkeypatch.setattr(evaluation, "SCENES_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="No scenes for profile"):
        evaluation.load_manifest("train")
    (tmp_path / "train.json").write_text(json.dumps({"scenes": {}, "episodes": []}))
    with pytest.raises(ValueError, match="profile mismatch"):
        evaluation.load_manifest("train")


def test_common_environment_is_the_default_with_complete_disjoint_scene_lists():
    code = "from plushbench.config import *; from plushbench.evaluate import load_manifest as m; p = load_paths(ROOT / 'configs/paths/local.toml'); " \
           "print(json.dumps([PROFILE, p['data'].name, p['runs'].name, p['weights'].name, *[[len(m(s)['episodes']), list(m(s)['scenes'])] for s in ('train', 'val', 'test')]]))"
    env = {k: v for k, v in os.environ.items() if k != "PLUSHBENCH_ENV_CONFIG"} | {"PYTHONPATH": str(ROOT / "src")}
    out = subprocess.run([sys.executable, "-c", "import json; " + code], env=env, capture_output=True, text=True, check=True).stdout
    profile, data, runs, weights, *lists = json.loads(out)
    assert profile == data == runs == "pdf_real_setup_v2" and weights == "weights"
    assert [n for n, _ in lists] == [300, 46, 170]
    ids = [i for _, scenes in lists for i in scenes]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("split, scene, target, kinds", [("val", "L1_s11000", "orange_fox", ["retrieve"]), ("train", "L4_s4001", "green_dinosaur", ["clear", "retrieve"]), ("train", "L4_s4002", "purple_octopus", ["clear", "retrieve"]), ("train", "L3_s3006", "beige_bear", ["push", "retrieve"])])
def test_oracle_passes_the_high_walls(split, scene, target, kinds):
    code = "from plushbench.env import PlushEnv; from plushbench.evaluate import *; e = PlushEnv(render=False); " \
           f"r = rollout(e, make_policy('oracle_v2', e), load_manifest('{split}')['scenes']['{scene}'], '{target}')[0]; " \
           "print(r['termination'], *[s['kind'] for s in r['segments']])"
    env = {k: v for k, v in os.environ.items() if k != "PLUSHBENCH_ENV_CONFIG"} | {"PYTHONPATH": str(ROOT / "src")}
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split() == ["success", *kinds]


@pytest.mark.parametrize("name, content", [("L1_s11000_red_bear.json", {"policy": "x"}), ("results.json", {"config": {}})])
def test_results_of_the_legacy_environment_are_not_continued(tmp_path, monkeypatch, name, content):
    import plushbench.evaluate as evaluation
    monkeypatch.setattr(evaluation, "PROFILE", "pdf_real_setup_v2")
    monkeypatch.setattr(evaluation, "load_manifest", lambda split: {"scenes": {}, "episodes": []})
    (tmp_path / name).write_text(json.dumps(content))
    with pytest.raises(ValueError, match="profile mismatch"):
        evaluation.evaluate("hold", "val", tmp_path, reuse=(tmp_path,))
