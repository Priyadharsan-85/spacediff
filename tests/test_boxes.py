"""boxes.py: boxes for drawing stand upright and fit, whatever angle the scan is at."""
import numpy as np
from scipy.spatial.transform import Rotation

from boxes import upright_box


def test_the_box_fits_a_turned_object_in_a_tilted_scan():
    rng = np.random.default_rng(0)
    size = np.array([0.6, 1.0, 0.3])  # width, height, depth
    P = rng.uniform(-0.5, 0.5, (4000, 3)) * size
    P = P @ Rotation.from_euler("y", 36, degrees=True).as_matrix().T  # turned on the floor
    tilt = Rotation.from_euler("xyz", [40, 10, -25], degrees=True).as_matrix()  # and the scan is tilted
    centre = np.array([1.0, -2.0, 0.5])
    b = upright_box(P @ tilt.T + centre, tilt @ np.array([0.0, 1.0, 0.0]))
    assert np.allclose(b["center"], centre, atol=0.03)
    got = 2 * np.array(b["half"])
    assert abs(got[1] - size[1]) < 0.06
    assert np.allclose(sorted(got[[0, 2]]), [0.3, 0.6], atol=0.06)


def test_stray_splats_do_not_stretch_it():
    rng = np.random.default_rng(1)
    P = np.vstack([rng.uniform(-0.5, 0.5, (2000, 3)), [[30.0, 0, 0], [0, 20.0, 0]]])
    assert max(upright_box(P, np.array([0.0, 1.0, 0.0]))["half"]) < 0.65
