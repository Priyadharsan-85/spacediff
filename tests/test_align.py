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


def gravity_of(S, height: float = 1.2, floor: float = 0.0):
    """What the cameras would say about a room after S: up, floor, phone height above it."""
    up = S.R @ np.array([0.0, 1.0, 0.0])
    on_floor = S.apply(np.array([[0.0, floor, 0.0]]))[0]
    return al.Gravity(up, float(on_floor @ up), height * S.s)


@pytest.mark.parametrize("seed,swap", [(20, False), (21, False), (22, True)])
def test_align_a_partial_rescan(seed, swap):
    """Only one corner (red and green boxes, no blue) is scanned again, in a random frame."""
    A = toy_room(0)
    B0 = toy_room(1)
    corner = (B0.xyz[:, 0] < 0.25) & (B0.xyz[:, 2] > -0.1)
    B0 = al.Cloud(B0.xyz[corner], B0.rgb[corner])
    S = random_sim3(np.random.default_rng(seed), 10.0, (0.5, 2.0), 2.0)
    B = al.Cloud(S.apply(B0.xyz), B0.rgb)
    gA, gB = gravity_of(al.Sim3()), gravity_of(S)
    if swap:  # the FIRST scan is the partial one
        T, stats = al.align(B, A, seeds=0, log=lambda *_: None, gravity=(gB, gA))
        truth = S
        assert stats["overlap"] == "before is part of after"
    else:
        T, stats = al.align(A, B, seeds=0, log=lambda *_: None, gravity=(gA, gB))
        truth = S.inverse()
        assert stats["overlap"] == "after is part of before"
    assert rotation_error_deg(T.R, truth.R) < 1.0
    assert abs(T.s / truth.s - 1) < 0.01
    assert np.linalg.norm(T.t - truth.t) < 0.02 * stats["room_size"]
    assert stats["fitness"] > 0.9


def test_up_from_cameras_on_one_side_of_a_room():
    """Cameras on a 90 deg arc, all pitched down at the floor: averaging their 'down' axes leans
    far off vertical, the level right-vectors do not."""
    import math
    from colmap_io import Image, rotmat2qvec
    from render_test_views import look_at
    target = np.array([-0.3, -0.15, 0.4])
    images = []
    for i in range(12):
        a = math.radians(225 + 90 * i / 11)
        c = target + np.array([0.8 * math.cos(a), 0.15 - 0.9, 0.8 * math.sin(a)])
        R = look_at(c, target)
        images.append(Image(i + 1, rotmat2qvec(R), -R @ c, 1, "x"))
    up = al.up_from_cameras(images)
    assert np.degrees(np.arccos(abs(up @ np.array([0.0, -1.0, 0.0])))) < 0.5  # y is down
    assert up[1] < 0
