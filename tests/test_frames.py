"""scan.py: how many pictures a video gives, and which ones (no ffmpeg or COLMAP needed)."""
import shutil

import numpy as np
import pytest
from PIL import Image, ImageFilter

import colmap_io as ci
import scan
from render_test_views import look_at
from upright import turned_image


@pytest.mark.parametrize("seconds, fps", [(40, 2), (30, 2), (15, 4), (10, 6), (3, 6), (120, 2), (240, 1), (0, 2)])
def test_a_short_video_gives_as_many_pictures_as_a_normal_one(seconds, fps):
    assert scan.pick_fps(seconds) == pytest.approx(fps)


def test_the_sharpest_of_every_group_is_kept():
    assert scan.sharpest([1, 5, 2, 9, 3, 3, 4], 3) == [1, 3, 6]  # the last group is a short one
    assert scan.sharpest([], 3) == []


def test_blurred_pictures_are_left_out(tmp_path):
    rng = np.random.default_rng(0)
    clear = Image.fromarray(rng.integers(0, 255, (60, 80), np.uint8)).resize((800, 600), 0).convert("RGB")
    for n in range(1, 7):  # of every three, only the second is clear, and it is marked with a red corner
        im = clear.copy() if n % 3 == 2 else clear.filter(ImageFilter.GaussianBlur(6))
        if n % 3 == 2:
            im.paste((255, 0, 0), (0, 0, 50, 50))
        im.save(tmp_path / f"raw_{n:05d}.jpg")
    assert scan.keep_sharpest(tmp_path, 3) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frame_0001.jpg", "frame_0002.jpg"]
    for p in tmp_path.iterdir():
        with Image.open(p) as im:
            r, g, b = im.getpixel((20, 20))
        assert r > 200 and g < 60


def lap(n: int, lying: bool) -> dict[int, ci.Image]:
    """The first n of 10 cameras on a round through a room, filmed upright or on its side."""
    out = {}
    for i in range(1, n + 1):
        a = 2 * np.pi * i / 10
        at = np.array([np.cos(a), -1.4, np.sin(a)])
        R = look_at(at, np.array([0, -0.6, 0]))
        im = ci.Image(i, ci.rotmat2qvec(R), -R @ at, 1, f"frame_{i:04d}.jpg")
        out[i] = turned_image(im, 1) if lying else im
    return out


def fake_colmap(monkeypatch, tmp_path, first: int, second: int, total: int = 10, lying: bool = False):
    """COLMAP that places `first` cameras after matching neighbours and `second` after matching all."""
    calls = []

    def run(cmd, dry_run, cwd=None, fatal=True):
        step = cmd[1]
        calls.append(step)
        if step == "mapper":
            placed = second if "exhaustive_matcher" in calls else first
            if placed:
                camera = ci.Camera(1, "PINHOLE", 80, 60, np.array([70.0, 70, 40, 30]))
                ci.write_model(cmd[cmd.index("--output_path") + 1] / "0", {1: camera}, lap(placed, lying))
        if step == "image_undistorter":
            out, model = cmd[cmd.index("--output_path") + 1], cmd[cmd.index("--input_path") + 1]
            shutil.copytree(model, out / "sparse")
            (out / "images").mkdir()
            for im in ci.read_model(model)[1].values():
                Image.new("RGB", (80, 60)).save(out / "images" / im.name)

    monkeypatch.setattr(scan, "run", run)
    monkeypatch.setattr(scan, "trusted_cameras", scan.count_registered_images)
    monkeypatch.setattr(scan, "require_tool", lambda name, dry_run: name)
    (tmp_path / "input").mkdir()
    for n in range(total):
        (tmp_path / "input" / f"frame_{n:04d}.jpg").touch()
    return calls


@pytest.mark.parametrize("first, second, kept, tries", [
    (10, 10, 10, 1),  # all placed: no second try
    (4, 9, 9, 2),     # the path broke: every frame against every other finds the rest
    (0, 8, 8, 2),     # nothing at all the first time
    (6, 5, 6, 2),     # the second try is no better: keep the first
])
def test_a_broken_camera_path_gets_a_second_try(monkeypatch, tmp_path, first, second, kept, tries):
    calls = fake_colmap(monkeypatch, tmp_path, first, second)
    meta = {"frames": 10}
    scan.stage_colmap(tmp_path, False, meta)
    assert meta["registered_frames"] == kept
    assert calls.count("mapper") == tries
    assert "turned" not in meta


def test_a_video_on_its_side_is_stood_up(monkeypatch, tmp_path):
    fake_colmap(monkeypatch, tmp_path, 10, 10, lying=True)
    meta = {"frames": 10}
    scan.stage_colmap(tmp_path, False, meta)
    cameras, images = ci.read_model(tmp_path / "colmap" / "sparse" / "0")
    assert meta["turned"] and meta["registered_frames"] == 10
    assert (cameras[1].width, cameras[1].height) == (60, 80)
    np.testing.assert_allclose(images[3].R, lap(10, False)[3].R, atol=1e-9)
    with Image.open(tmp_path / "colmap" / "images" / "frame_0003.jpg") as im:
        assert im.size == (60, 80)


def test_no_cameras_at_all_says_what_to_do(monkeypatch, tmp_path):
    fake_colmap(monkeypatch, tmp_path, 0, 0)
    with pytest.raises(SystemExit, match="Record again"):
        scan.stage_colmap(tmp_path, False, {})


@pytest.mark.parametrize("tags, mm", [
    ({"com.oplus.lens.focal_length": "24.0mm"}, 24.0),
    ({"com.apple.quicktime.camera.focal_length.35mm_equivalent": "26"}, 26.0),
    ({"camera.focal_length": "5.96", "camera.focal_length.35mm_equivalent": "24"}, 24.0),
    ({"camera.focal_length": "5.96"}, None),  # its real length says nothing without the sensor's size
    ({"encoder": "Lavf"}, None),
])
def test_the_lens_is_read_from_the_video(tags, mm):
    from check_video import lens_mm

    assert lens_mm(tags) == mm


def test_colmap_is_told_about_the_lens(tmp_path):
    Image.new("RGB", (480, 640)).save(tmp_path / "frame_0001.jpg")
    flag, values = scan.lens_args(tmp_path, 24.0)
    assert flag == "--ImageReader.camera_params"
    fx, fy, cx, cy = map(float, values.split(",")[:4])
    assert fx == fy == pytest.approx(444, abs=1) and (cx, cy) == (240, 320)
    assert scan.lens_args(tmp_path, None) == ["--ImageReader.default_focal_length_factor", "0.75"]
