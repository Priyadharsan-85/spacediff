"""The video check's measurements, on synthetic frames (no ffmpeg needed)."""

import numpy as np

from check_video import analyse, sharpness, shift


def texture(h=96, w=512, seed=0):
    """A wide random scene to pan across (smoothed noise, like a photo)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 255, (h, w))
    for _ in range(2):
        a = (a + np.roll(a, 1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 0) + np.roll(a, -1, 1)) / 5
    return a.astype(np.float32)


def pan(step, n=20, w=128):
    t = texture()
    return np.stack([t[:, (i * step) % (t.shape[1] - w):][:, :w] for i in range(n)])


def test_shift_finds_how_far_the_picture_slid():
    t = texture()
    d, peak = shift(t[:, 10:138], t[:, 16:144])
    assert abs(d - 6) < 0.5 and peak > 0.3


def test_unrelated_frames_have_a_weak_peak():
    _, peak = shift(texture(seed=1)[:, :128], texture(seed=2)[:, :128])
    assert peak < 0.06


def test_blur_lowers_sharpness():
    t = texture()
    blurred = t.copy()
    for _ in range(6):
        blurred = (blurred + np.roll(blurred, 1, 0) + np.roll(blurred, 1, 1)) / 3
    assert sharpness(blurred) < 0.3 * sharpness(t)


def test_analyse_tells_slow_fast_and_still_apart():
    slow, fast, still = analyse(pan(3)), analyse(pan(40)), analyse(pan(0))
    assert slow["too_fast"] == 0 and slow["still"] == 0
    assert fast["too_fast"] > 0.5
    assert still["still"] == 1.0


def fake_ffprobe(monkeypatch, stream):
    """Make probe() read this stream description instead of running ffprobe."""
    import json
    import subprocess
    import check_video

    out = json.dumps({"streams": [stream], "format": {"duration": "31.5"}})
    monkeypatch.setattr(check_video, "ffmpeg_tools", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))


def test_portrait_video_stored_sideways_is_measured_upright(monkeypatch):
    from check_video import probe
    fake_ffprobe(monkeypatch, {"width": 3840, "height": 2160, "side_data_list": [{"rotation": -90}]})
    info = probe("phone.mov")
    assert (info["width"], info["height"], info["rotation"]) == (2160, 3840, -90)


def test_hdr_video_is_converted_and_standard_video_is_not(monkeypatch):
    from check_video import probe, sdr_filter
    fake_ffprobe(monkeypatch, {"width": 1920, "height": 1080, "color_transfer": "arib-std-b67"})
    assert "tonemap" in sdr_filter(probe("hlg.mov")["transfer"])
    assert sdr_filter("bt709") == "" and sdr_filter(None) == ""
