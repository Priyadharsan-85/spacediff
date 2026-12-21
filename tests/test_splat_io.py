import numpy as np

from splat_io import solid_splats


def splats(opacity, size):
    """Vertices with logit opacity and log scale, like a trained .ply."""
    opacity, size = np.asarray(opacity, float), np.asarray(size, float)
    v = np.zeros(len(opacity), dtype=[("x", "f4"), ("opacity", "f4"),
                                       ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4")])
    v["opacity"] = np.log(opacity / (1 - opacity))
    for i in range(3):
        v[f"scale_{i}"] = np.log(size if i == 0 else size / 4)
    return v


def test_haze_is_left_out():
    v = splats([0.9, 0.8, 0.05, 0.9, 0.7, 0.9], [0.05, 0.04, 0.05, 1.0, 0.06, 0.05])
    # the nearly transparent one and the one 20x the usual size are haze
    assert solid_splats(v).tolist() == [True, True, False, False, True, True]


def test_splats_without_opacity_or_scale_are_solid():
    v = np.zeros(3, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    assert solid_splats(v).all()
