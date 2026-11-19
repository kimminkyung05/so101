import numpy as np
import pytest

from src.simulation.grid_mapping import ALL_CELLS, DEFAULT_GRID as G, InvalidGridCell, normalize_cell


def test_a2_and_c1_coordinates():
    np.testing.assert_allclose(G.cell_center("A2")[:2], [0.20, 0.07], atol=1e-9)
    np.testing.assert_allclose(G.cell_center("C1")[:2], [0.27, -0.07], atol=1e-9)


def test_orientation_matches_robot_frame():
    # robot faces +x; column A = user's left = +y, row 1 = far = +x
    assert G.cell_center("A2")[1] > G.cell_center("B2")[1] > G.cell_center("C2")[1]
    assert G.cell_center("B1")[0] > G.cell_center("B2")[0] > G.cell_center("B3")[0]


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_round_trip(cell):
    c = G.cell_center(cell)
    assert G.world_to_cell(c[0], c[1]) == cell
    # still the same cell 3 cm off-centre
    assert G.world_to_cell(c[0] + 0.03, c[1] - 0.03) == cell


def test_outside_grid_is_none():
    assert G.world_to_cell(0.40, 0.0) is None
    assert G.world_to_cell(0.20, 0.2) is None


@pytest.mark.parametrize("bad", ["D4", "A4", "Z1", "", "AA", "C0", None, 12])
def test_invalid_cells(bad):
    with pytest.raises(InvalidGridCell):
        normalize_cell(bad)


def test_normalize():
    assert normalize_cell(" a-2 ") == "A2"
    assert normalize_cell("c1") == "C1"


def test_top_camera_projection_matches_grid(env):
    from src.vision.camera import SimCamera
    cam = SimCamera(env).pinhole()
    a2, c1 = cam.world_to_pixel(G.cell_center("A2")), cam.world_to_pixel(G.cell_center("C1"))
    assert a2[0] < c1[0]          # A (left) appears left of C in the image
    assert c1[1] < a2[1]          # row 1 appears above row 2
    for cell in ("A2", "C1", "B3"):
        p = G.cell_center(cell)
        back = cam.pixel_to_table(*cam.world_to_pixel(p))
        np.testing.assert_allclose(back[:2], p[:2], atol=1e-6)
