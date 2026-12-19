"""Lighting changes and the gain / gamma colour fix."""

import numpy as np
import pytest

from colour_match import ColourMap, overlap_map, spread_map
from relight_scan import Lighting


def room_colours(n: int = 20000, seed: int = 0) -> np.ndarray:
    """A room-like colour mix: two floor greys, a few saturated objects, some noise."""
    rng = np.random.default_rng(seed)
    palette = np.array([[0.42, 0.42, 0.42], [0.55, 0.55, 0.55], [0.85, 0.2, 0.2], [0.2, 0.3, 0.85],
                        [0.2, 0.75, 0.3], [0.7, 0.65, 0.5]])
    idx = rng.choice(len(palette), size=n, p=[0.35, 0.35, 0.08, 0.1, 0.05, 0.07])
    return np.clip(palette[idx] + rng.normal(scale=0.04, size=(n, 3)), 0, 1)


def test_lighting_undo_inverts_apply():
    rgb = room_colours(1000) * 0.6  # stay away from clipping
    light = Lighting(0.8, (1.1, 1.0, 0.9), 1.15)
    np.testing.assert_allclose(light.undo(light.apply(rgb)), rgb, atol=1e-9)


def test_same_light_gives_almost_identity():
    a, b = room_colours(seed=1), room_colours(seed=2)
    m = spread_map(b, a)
    assert m.residual(b) < 0.02


@pytest.mark.parametrize("seed", range(6))
def test_spread_map_undoes_random_lighting(seed):
    truth = room_colours(seed=seed)
    reference = room_colours(seed=seed + 100)  # the other scan: same room, other splats
    light = Lighting.random(np.random.default_rng(seed))
    relit = light.apply(truth)
    before = np.abs(relit - truth).max(1).mean()
    after = np.abs(spread_map(relit, reference)(relit) - truth).max(1).mean()
    assert after < 0.05
    assert after < before or before < 0.05


def test_overlap_map_ignores_parts_only_one_scan_has():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(0, 1, size=(20000, 3))
    rgb = room_colours(20000)
    light = Lighting(0.6, (1.1, 1.0, 0.8), 1.0)
    # B also saw a big bright area A never saw (x > 1): it must not skew the fit
    extra_xyz = rng.uniform(0, 1, size=(8000, 3)) + [1.5, 0, 0]
    b_xyz = np.vstack([xyz, extra_xyz])
    b_rgb = np.vstack([light.apply(rgb), np.full((8000, 3), 0.95)])
    m = overlap_map(xyz, rgb, b_xyz, b_rgb, radius=0.02)
    assert np.abs(m(light.apply(rgb)) - rgb).max(1).mean() < 0.03


def test_colour_map_then_and_json():
    a = ColourMap(np.array([1.2, 0.9, 1.0]), np.array([1.1, 0.9, 1.0]))
    b = ColourMap(np.array([0.8, 1.1, 1.05]), np.array([0.95, 1.05, 1.2]))
    rgb = room_colours(500) * 0.5 + 0.1
    np.testing.assert_allclose(a.then(b)(rgb), b(a(rgb)), atol=1e-6)
    c = ColourMap.from_json(a.to_json())
    np.testing.assert_allclose(c(rgb), a(rgb), atol=1e-3)
    assert ColourMap.from_json(None).residual(rgb) == 0
