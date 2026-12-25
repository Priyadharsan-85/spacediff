"""compare.py plans only the steps still to do, so a failed run resumes where it stopped."""

from pathlib import Path

import pytest

from compare import SCANS_DIR, Side, plan, resolve


def disk(*present):
    """A fake filesystem: these paths (relative to the scans folder, or absolute) exist."""
    have = {SCANS_DIR / p for p in present} | {Path(p) for p in present if p.endswith(".mp4")}
    return lambda p: Path(p) in have


def scripts(steps):
    return [s.script for s in steps]


def test_two_new_videos_run_everything():
    steps = plan(Side("a", Path("mon.mp4")), Side("b", Path("fri.mp4")), exists=disk(), calibrate=("door", 2.0))
    assert scripts(steps) == ["check_video.py", "scan.py", "index_scan.py", "check_video.py", "scan.py",
                              "index_scan.py", "check_scan.py", "check_scan.py", "calibrate.py", "diff_scans.py",
                              "calibrate.py", "report.py"]
    assert steps[0].args == ["mon.mp4"] and steps[1].args[:3] == ["mon.mp4", "--name", "a"]
    assert steps[-2].args == ["--name", "b", "--from", "a"]


def test_finished_steps_are_skipped():
    done = disk("a/scene.ply", "a/semantic/objects.json", "b/scene.ply")
    assert scripts(plan(Side("a", Path("mon.mp4")), Side("b", Path("fri.mp4")), exists=done)) == \
        ["index_scan.py", "check_scan.py", "check_scan.py", "diff_scans.py", "report.py"]


@pytest.mark.parametrize("present, resume", [
    (["b/input/frame_0001.jpg"], ["--from-step", "colmap"]),        # frames done, COLMAP failed
    (["b/input/frame_0001.jpg", "b/colmap/sparse/0"], ["--from-step", "train"]),  # COLMAP done, training failed
])
def test_a_failed_scan_resumes(present, resume):
    done = disk("a/scene.ply", "a/semantic/objects.json", *present)
    first = plan(Side("a"), Side("b", Path("fri.mp4")), exists=done)[1]
    assert first.script == "scan.py" and first.args == ["--name", "b", *resume]


def test_an_empty_frames_folder_starts_again_from_the_video():
    first = plan(Side("a"), Side("b", Path("fri.mp4")), exists=disk("a/scene.ply", "a/semantic/objects.json", "b/input"))[1]
    assert first.args == ["fri.mp4", "--name", "b"]


def test_resolve_tells_videos_from_snapshots():
    assert resolve("mon.mp4", "room_before", exists=disk("mon.mp4")) == Side("room_before", Path("mon.mp4"))
    assert resolve("scan_001", "room_before", exists=disk("scan_001/scene.ply")) == Side("scan_001")
    with pytest.raises(SystemExit):
        resolve("missing.mp4", "x", exists=disk())
    with pytest.raises(SystemExit):
        resolve("no_such_scan", "x", exists=disk())


def test_a_photo_of_a_bare_wall_has_no_cut_outs():
    import numpy as np

    from index_scan import full_size

    for nothing in (None, np.zeros((0, 0, 0), bool), np.zeros((0, 48, 64), bool)):
        masks = full_size(nothing, 64, 48)
        assert masks.shape == (0, 48, 64) and masks.mean(axis=(1, 2)).shape == (0,)
    half = np.zeros((2, 24, 32), bool)
    half[1, :12] = True
    assert full_size(half, 64, 48).mean(axis=(1, 2)).tolist() == [0, 0.5]
