"""The viewer starts at a real camera of the scan, looking at what it filmed."""
import numpy as np

from colmap_io import Camera, Image, rotmat2qvec, write_model
from scan import start_view
from splat_io import write_ply_vertices


def look_from(centre, forward):
    """A COLMAP image at `centre` looking along `forward` (camera z axis), y down."""
    z = np.asarray(forward, float) / np.linalg.norm(forward)
    x = np.cross([0.0, -1.0, 0.0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])  # rows: camera axes in world coordinates
    return rotmat2qvec(R), -R @ np.asarray(centre, float)


def test_starts_at_the_middle_camera_looking_at_the_room(tmp_path):
    rng = np.random.default_rng(0)
    # a room of solid splats around the origin, plus haze far away that must not count
    room = rng.uniform(-0.5, 0.5, (2000, 3))
    haze = rng.uniform(-30, 30, (300, 3))
    xyz = np.vstack([room, haze])
    v = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("opacity", "f4")])
    v["x"], v["y"], v["z"] = xyz.T
    v["opacity"] = np.r_[np.full(len(room), 3.0), np.full(len(haze), -4.0)]  # logits: ~0.95 / ~0.02
    write_ply_vertices(tmp_path / "scene.ply", v)

    # cameras on a circle of radius 2, all looking at the origin
    images = {}
    for k, a in enumerate(np.linspace(0, 2 * np.pi, 12, endpoint=False), start=1):
        c = np.array([2 * np.cos(a), 0.0, 2 * np.sin(a)])
        q, t = look_from(c, -c)
        images[k] = Image(k, q, t, 1, f"frame_{k:04d}.jpg")
    cams = {1: Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))}
    write_model(tmp_path / "colmap" / "sparse" / "0", cams, images)

    # up in the picture is minus the camera's y axis
    look_up = -np.array([im.R[1] for im in images.values()]).mean(axis=0)
    look_up /= np.linalg.norm(look_up)
    view = start_view(tmp_path)
    position, target = np.array(view["position"]), np.array(view["target"])
    assert abs(np.linalg.norm(position) - 2.0) < 1e-3  # a real camera
    assert np.linalg.norm(target) < 0.3  # looking at the room, at about its distance
    assert np.allclose(view["up"], look_up, atol=1e-3)  # the way the phones were held


def test_no_camera_poses_means_no_start_view(tmp_path):
    assert start_view(tmp_path) is None
