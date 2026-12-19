"""Alignment on a small toy room (no Open3D: sweep + colour-aware ICP only)."""

import numpy as np
import pytest

import align as al
from relight_scan import Lighting
from scramble_scan import random_sim3
from sim3 import rotation_error_deg


def toy_room(seed: int, n_floor: int = 6000) -> al.Cloud:
    """Checkerboard floor + three coloured boxes in an asymmetric layout (y is up)."""
    rng = np.random.default_rng(seed)
    xz = rng.uniform(-1.2, 1.2, size=(n_floor, 2))
    tile = (np.floor(xz[:, 0] / 0.4) + np.floor(xz[:, 1] / 0.4)) % 2
    pts = [np.c_[xz[:, 0], np.zeros(n_floor), xz[:, 1]]]
    cols = [np.where(tile[:, None] == 0, [0.42, 0.42, 0.42], [0.62, 0.62, 0.62])]
    for centre, size, colour in [((-0.5, 0.2), 0.3, (0.85, 0.2, 0.2)), ((0.6, -0.3), 0.5, (0.2, 0.3, 0.85)),
                                 ((0.1, 0.6), 0.2, (0.2, 0.75, 0.3))]:
        m = 1500
        u = rng.uniform(-0.5, 0.5, size=(m, 3))
        face = rng.integers(0, 3, size=m)
        u[np.arange(m), face] = np.sign(u[np.arange(m), face]) * 0.5  # points on the surface
        p = u * size + [centre[0], size / 2, centre[1]]
        pts.append(p)
        cols.append(np.tile(colour, (m, 1)))
    rgb = np.clip(np.vstack(cols) + rng.normal(scale=0.02, size=(len(np.vstack(cols)), 3)), 0, 1)
    return al.Cloud(np.vstack(pts), rgb)


@pytest.mark.parametrize("seed,relight", [(10, False), (11, False), (12, True)])
def test_align_recovers_a_random_frame(seed, relight):
    A = toy_room(0)
    B0 = toy_room(1)  # the same room sampled again: no point is shared exactly
    S = random_sim3(np.random.default_rng(seed), 10.0, (0.5, 2.0), 2.0)
    light = Lighting.random(np.random.default_rng(seed)) if relight else Lighting()
    B = al.Cloud(S.apply(B0.xyz), light.apply(B0.rgb))
    T, stats = al.align(A, B, seeds=0, log=lambda *_: None)
    truth = S.inverse()
    assert rotation_error_deg(T.R, truth.R) < 1.0
    assert abs(T.s / truth.s - 1) < 0.01
    assert np.linalg.norm(T.t - truth.t) < 0.02 * stats["room_size"]
