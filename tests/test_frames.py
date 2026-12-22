"""scan.py: how many pictures a video gives, and which ones (no ffmpeg or COLMAP needed)."""
import numpy as np
import pytest
from PIL import Image, ImageFilter

import scan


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


def fake_colmap(monkeypatch, tmp_path, first: int, second: int, total: int = 10):
    """COLMAP that places `first` cameras after matching neighbours and `second` after matching all."""
    calls = []

    def run(cmd, dry_run, cwd=None, fatal=True):
        step = cmd[1]
        calls.append(step)
        if step == "mapper":
            placed = second if "exhaustive_matcher" in calls else first
            if placed:
                model = cmd[cmd.index("--output_path") + 1] / "0"
                model.mkdir(parents=True)
                (model / "images.bin").write_bytes(int(placed).to_bytes(8, "little"))
        if step == "image_undistorter":
            sparse = cmd[cmd.index("--output_path") + 1] / "sparse"
            sparse.mkdir(parents=True)
            (sparse / "images.bin").write_bytes((cmd[cmd.index("--input_path") + 1] / "images.bin").read_bytes())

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


def test_no_cameras_at_all_says_what_to_do(monkeypatch, tmp_path):
    fake_colmap(monkeypatch, tmp_path, 0, 0)
    with pytest.raises(SystemExit, match="Record again"):
        scan.stage_colmap(tmp_path, False, {})
