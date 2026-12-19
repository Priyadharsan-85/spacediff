"""Similarity transforms, Umeyama and splat files."""

import numpy as np
import pytest

from colmap_io import rotmat2qvec
from scramble_scan import random_sim3
from sim3 import Sim3, axis_angle, quat_multiply, rotation_error_deg, transform_box, umeyama
from splat_io import read_ply_vertices, splat_colors, transform_splats, write_ply_vertices


def random_T(seed: int) -> Sim3:
    return random_sim3(np.random.default_rng(seed), 10.0, (0.5, 2.0), 2.0)


@pytest.mark.parametrize("seed", range(5))
def test_umeyama_recovers_a_similarity(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(200, 3))
    T = random_T(seed)
    est = umeyama(X, T.apply(X))
    assert est.s == pytest.approx(T.s, rel=1e-9)
    assert rotation_error_deg(est.R, T.R) < 1e-4  # arccos near 1 is noisy at ~1e-6 deg
    np.testing.assert_allclose(est.t, T.t, atol=1e-9)


def test_compose_inverse_and_json():
    A, B = random_T(1), random_T(2)
    X = np.random.default_rng(0).normal(size=(10, 3))
    np.testing.assert_allclose(A.compose(B).apply(X), A.apply(B.apply(X)), atol=1e-12)
    np.testing.assert_allclose(A.inverse().apply(A.apply(X)), X, atol=1e-12)
    C = Sim3.from_json(A.to_json())
    np.testing.assert_allclose(C.apply(X), A.apply(X), atol=1e-12)
    np.testing.assert_allclose(np.asarray(A.to_json()["matrix"]) @ np.r_[X[0], 1], np.r_[A.apply(X[:1])[0], 1],
                               atol=1e-12)


def test_transform_box_contains_the_moved_corners():
    T = random_T(3)
    lo, hi = np.zeros(3), np.array([1.0, 2.0, 0.5])
    corners = np.array([[x, y, z] for x in (0, 1.0) for y in (0, 2.0) for z in (0, 0.5)])
    tlo, thi = transform_box(T, lo, hi)
    moved = T.apply(corners)
    assert np.all(moved >= tlo - 1e-9) and np.all(moved <= thi + 1e-9)


def test_quaternion_product_matches_rotation_product():
    Ra, Rb = axis_angle("y", 30), axis_angle("x", -50)
    q = quat_multiply(rotmat2qvec(Ra), rotmat2qvec(Rb))
    np.testing.assert_allclose(np.abs(q), np.abs(rotmat2qvec(Ra @ Rb)), atol=1e-9)


def make_splats(n: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    v = np.zeros(n, dtype=[(k, "<f4") for k in names])
    for k in names:
        v[k] = rng.normal(size=n)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(4):
        v[f"rot_{i}"] = q[:, i]
    return v


def test_ply_round_trip(tmp_path):
    v = make_splats()
    write_ply_vertices(tmp_path / "s.ply", v)
    w = read_ply_vertices(tmp_path / "s.ply")
    assert w.dtype.names == v.dtype.names
    for k in v.dtype.names:
        np.testing.assert_array_equal(w[k], v[k])


def test_transform_splats_moves_centres_and_scales():
    v = make_splats()
    T = random_T(4)
    w = transform_splats(v, T.s, T.R, T.t)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    np.testing.assert_allclose(np.stack([w["x"], w["y"], w["z"]], 1), T.apply(xyz), atol=1e-4)
    np.testing.assert_allclose(w["scale_0"] - v["scale_0"], np.log(T.s), atol=1e-5)
    np.testing.assert_allclose(splat_colors(w), splat_colors(v))  # colours untouched
