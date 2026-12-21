"""The reconstruction-noise simulator does what its flags say."""

import numpy as np

from noise_scan import add_noise

FIELDS = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]


def splats(n: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = np.zeros(n, dtype=[(f, "<f4") for f in FIELDS])
    for k in "xyz":
        v[k] = rng.uniform(-1, 1, n)
    return v


def xyz(v):
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def test_clean_is_a_copy():
    v = splats()
    assert np.array_equal(add_noise(v, 1.0), v)


def test_jitter_scales_with_units():
    v = splats()
    for upm in (1.0, 0.5):
        d = xyz(add_noise(v, upm, jitter=0.01)) - xyz(v)
        assert abs(d.std() / (0.01 * upm) - 1) < 0.05


def test_floaters_and_holes_change_the_count():
    v = splats()
    assert len(add_noise(v, 1.0, floaters=0.1)) == len(v) + 2000
    kept = len(add_noise(v, 1.0, drop=0.3))
    assert 0.55 * len(v) < kept < 0.85 * len(v)  # whole 15 cm patches go, so it varies


def test_colour_noise():
    v = splats()
    d = add_noise(v, 1.0, colour=0.05)["f_dc_0"] - v["f_dc_0"]
    assert abs(d.std() * 0.28209479 / 0.05 - 1) < 0.05  # SH_C0 turns f_dc into colour
