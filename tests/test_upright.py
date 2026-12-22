"""upright.py: a video on its side is noticed from the camera path, and turned exactly."""
import math

import numpy as np
import pytest
from PIL import Image as PILImage

from colmap_io import Camera, Image, project, read_model, read_points, rotmat2qvec, write_model
from render_test_views import look_at
from upright import quarter_turn, stand_up, turned_camera, turned_image

CAM = Camera(1, "PINHOLE", 80, 60, np.array([70.0, 72.0, 41.0, 28.0]))
FLOOR = np.random.default_rng(0).uniform([-2, -0.1, -2], [2, 0.0, 2], (300, 3))  # y is down
CEILING_AND_FLOOR = np.vstack([FLOOR, FLOOR[:200] - [0, 2.5, 0]])


def lap(degrees=360, n=24, target_y=-0.6):
    out = []
    for i in range(n):
        a = math.radians(degrees * i / n)
        c = np.array([1.3 * math.cos(a), -1.4, 1.1 * math.sin(a)])
        R = look_at(c, np.array([0, target_y, 0.0]))
        out.append(Image(i + 1, rotmat2qvec(R), -R @ c, 1, f"frame_{i + 1:04d}.png"))
    return out


@pytest.mark.parametrize("points", [FLOOR, CEILING_AND_FLOOR, np.zeros((0, 3))])
def test_a_lap_around_the_room(points):
    images = lap()
    assert quarter_turn(images, points) == 0
    for lying, turn_back in ((1, -1), (-1, 1)):
        assert quarter_turn([turned_image(i, lying) for i in images], points) == turn_back


def test_filming_from_one_side_is_never_turned_by_mistake():
    for degrees in (20, 60, 120, 200):
        assert quarter_turn(lap(degrees), FLOOR) == 0
    assert quarter_turn(lap(target_y=0.0), FLOOR) == 0  # looking down steeply


@pytest.mark.parametrize("turn", [1, -1])
def test_a_point_stays_on_the_same_part_of_the_turned_picture(turn):
    im = lap()[3]
    u, v, _ = project(FLOOR[:20], im, CAM)
    x, y, _ = project(FLOOR[:20], turned_image(im, turn), turned_camera(CAM, turn))
    want = (CAM.height - v, u) if turn == 1 else (v, CAM.width - u)
    np.testing.assert_allclose([x, y], want, atol=1e-9)


@pytest.mark.parametrize("lying", [1, -1])
def test_a_whole_scan_is_stood_up(tmp_path, lying):
    images = [turned_image(i, lying) for i in lap()]
    cam = turned_camera(CAM, lying)
    write_model(tmp_path / "0", {1: cam}, {i.id: i for i in images})
    before = PILImage.new("RGB", (80, 60))
    before.putpixel((79, 0), (255, 255, 255))  # top right
    for i in images:
        before.transpose(PILImage.Transpose.ROTATE_270 if lying == 1 else PILImage.Transpose.ROTATE_90).save(tmp_path / i.name)
    assert stand_up(tmp_path, tmp_path / "0") == -lying
    cameras, back = read_model(tmp_path / "0")
    np.testing.assert_allclose(cameras[1].params, CAM.params)
    np.testing.assert_allclose(back[4].R, lap()[3].R, atol=1e-9)
    np.testing.assert_allclose(back[4].center, lap()[3].center, atol=1e-9)
    with PILImage.open(tmp_path / images[3].name) as im:
        assert im.size == (80, 60) and im.getpixel((79, 0)) == (255, 255, 255)
    assert stand_up(tmp_path, tmp_path / "0") == 0  # once is enough
    assert read_points(tmp_path / "0" / "points3D.bin").shape == (0, 3)
