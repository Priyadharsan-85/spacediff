"""boxes.py: boxes for drawing stand upright and fit, whatever angle the scan is at."""
import numpy as np
from scipy.spatial.transform import Rotation

from boxes import upright_box
from report import snug_corners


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


def test_the_report_draws_the_same_box():
    corners = snug_corners({"center": [1, 2, 3], "half": [0.5, 1, 2], "axes": np.eye(3).tolist()})
    assert corners.shape == (8, 3) and len({tuple(c) for c in corners}) == 8
    assert np.allclose(corners.min(0), [0.5, 1, 1]) and np.allclose(corners.max(0), [1.5, 3, 5])


def test_the_map_is_not_a_mirror_image(tmp_path, monkeypatch):
    """Looking down at a floor with y up: with east (red) to the right, north (green) is on top.
    The map may be turned, never flipped."""
    from PIL import Image

    import diff_scans as ds
    from splat_io import write_ply_vertices

    monkeypatch.setattr(ds, "SCANS_DIR", tmp_path)
    monkeypatch.setattr(ds, "up_axis", lambda snap: np.array([0.0, 1.0, 0.0]))
    g = np.linspace(-1, 1, 41)
    X, Z = (a.ravel() for a in np.meshgrid(g, g))
    v = np.zeros(X.size, dtype=[(n, "f4") for n in ("x", "y", "z", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")])
    v["x"], v["z"], v["opacity"], v["rot_0"] = X, Z, 4, 1
    for k in range(3):
        v[f"scale_{k}"] = np.log(0.03)
    (tmp_path / "floor").mkdir()
    write_ply_vertices(tmp_path / "floor" / "scene.ply", v)
    rgb = np.full((X.size, 3), 0.5)
    rgb[(X > 0.6) & (abs(Z) < 0.2)] = [1, 0, 0]  # east is +x
    rgb[(Z < -0.6) & (abs(X) < 0.2)] = [0, 1, 0]  # with y up and x to the right, north is -z
    snap = ds.Snapshot("floor", [], np.zeros((0, 8)), np.stack([X, 0 * X, Z], 1), rgb, np.full(X.size, -1), None, None)
    ds.plan_view(tmp_path / "map.png", snap, [], size=200)
    im = np.asarray(Image.open(tmp_path / "map.png")).astype(int)
    middle = lambda a, b: np.argwhere((im[..., a] - im[..., b]) > 100).mean(axis=0)[::-1] - 100  # x right, y down
    east, north = middle(0, 1), middle(1, 0)
    assert east[0] * north[1] - east[1] * north[0] < -1000  # north is a quarter turn to the left of east


def test_a_small_thing_with_splats_of_its_own_gets_a_box(tmp_path, monkeypatch):
    """A mug that counts as part of the desk (0) in the splats, but has a list of its own (1)."""
    import json

    import align as al
    from boxes import boxes
    from colmap_io import Camera, Image, rotmat2qvec, write_model
    from render_test_views import look_at
    from splat_io import write_ply_vertices

    monkeypatch.setattr(al, "SCANS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    desk, mug = rng.uniform([-1, -0.7, -1], [1, 0, 1], (500, 3)), rng.uniform([0.4, -0.8, 0.4], [0.5, -0.7, 0.5], (40, 3))
    v = np.zeros(540, dtype=[(k, "f4") for k in "xyz"])
    v["x"], v["y"], v["z"] = np.vstack([desk, mug]).T
    (tmp_path / "a" / "semantic").mkdir(parents=True)
    write_ply_vertices(tmp_path / "a" / "scene.ply", v)
    np.save(tmp_path / "a" / "semantic" / "splat_object_ids.npy", np.zeros(540, np.int32))
    (tmp_path / "a" / "semantic" / "objects.json").write_text(json.dumps(
        {"objects": [{"id": 0}, {"id": 1, "splats": list(range(500, 540))}]}))
    images = {}
    for i, a in enumerate(np.linspace(0, 6, 8), 1):
        at = np.array([2 * np.cos(a), -1.4, 2 * np.sin(a)])
        R = look_at(at, np.array([0, -0.5, 0]))
        images[i] = Image(i, rotmat2qvec(R), -R @ at, 1, f"{i}.jpg")
    write_model(tmp_path / "a" / "colmap" / "sparse" / "0", {1: Camera(1, "PINHOLE", 80, 60, np.array([70.0, 70, 40, 30]))}, images)
    found = boxes("a")
    assert np.allclose(found[1]["center"], [0.45, -0.75, 0.45], atol=0.02) and max(found[1]["half"]) < 0.08
    assert max(found[0]["half"]) > 0.9
