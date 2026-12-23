"""Is this video worth 20 minutes of COLMAP and training? A few-second check before the long part.

  uv run pipeline/check_video.py room.mp4
  uv run pipeline/check_video.py room.mp4 --json

Samples 8 frames a second at low resolution with ffmpeg, then checks:

  length       30-60 s is right; under 10 s rarely shows a whole room
  resolution   at least 720 pixels on the short side
  light        a dark video gives noisy, blurry frames
  blur         frames much blurrier than the video's own typical frame (motion blur)
  speed        how far the picture slides between samples: turning too fast loses COLMAP's track,
               and a camera that never moves gives it nothing to triangulate
  colour       HDR video (HLG or PQ, which many phones film by default) is noted; it is converted
               to standard colours before anything is built (see TO_SDR)

Each check is ok / warn / bad with advice, like check_scan.py does for finished snapshots.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import find_tool  # noqa: E402

SAMPLE_FPS = 8  # close together: a quarter of a second apart, plain hand shake already looks like being lost
WIDTH = 256  # analysis width in pixels

# HDR video read as is comes out grey and washed out: on a test video, HLG lost 40 % of its colour
# saturation and PQ 64 %, which hurts COLMAP, the object labels and the colour matching. Such video
# is tone-mapped to standard range first. Mobius stays almost exact up to a knee and only squeezes
# the highlights (lamps, windows) above the brightness of white paper.
HDR = {"arib-std-b67": "HLG", "smpte2084": "PQ"}
TO_SDR = ("zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,"
          "tonemap=tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def sdr_filter(transfer: str | None) -> str:
    """The ffmpeg filters that turn this video's frames into standard colours ("" if they are)."""
    return TO_SDR if transfer in HDR else ""


@dataclass
class Check:
    name: str
    status: str  # ok | warn | bad
    value: str
    advice: str = ""


def grade(value: float, warn: float, bad: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "ok" if value >= warn else "warn" if value >= bad else "bad"
    return "ok" if value <= warn else "warn" if value <= bad else "bad"


def ffmpeg_tools() -> tuple[str, str]:
    """ffmpeg (as scan.py finds it) and the ffprobe that ships next to it."""
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg not found: install it (winget install Gyan.FFmpeg) or set SPACEDIFF_FFMPEG")
    p = Path(ffmpeg)
    probe = p.with_name(p.name.replace("ffmpeg", "ffprobe"))
    return ffmpeg, str(probe) if probe.exists() else (shutil.which("ffprobe") or "ffprobe")


def probe(video: Path) -> dict:
    ffprobe = ffmpeg_tools()[1]
    out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,color_transfer:stream_side_data=rotation:stream_tags:format=duration:format_tags",
                          "-of", "json", str(video)], capture_output=True, text=True)
    if out.returncode != 0:
        raise ValueError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "ffprobe failed")
    info = json.loads(out.stdout)
    if not info.get("streams"):
        raise ValueError("no video stream in the file")
    s = info["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    # phones store portrait video sideways, with a rotation flag that ffmpeg applies when decoding
    rotation = next((int(float(d["rotation"])) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    if rotation % 180:
        w, h = h, w
    return {"width": w, "height": h, "duration": float(info["format"]["duration"]),
            "rotation": rotation, "transfer": s.get("color_transfer"),
            "lens_mm": lens_mm({**info["format"].get("tags", {}), **s.get("tags", {})})}


def lens_mm(tags: dict) -> float | None:
    """The lens, as its 35 mm equivalent, if the phone wrote it into the video. iPhones do
    (com.apple.quicktime.camera.focal_length.35mm_equivalent), and so do some Android phones
    (com.oplus.lens.focal_length: 24.0mm)."""
    for key, value in sorted(tags.items(), key=lambda kv: "35mm" not in kv[0].lower()):
        if "focal_length" in key.lower():
            number = re.search(r"\d+(\.\d+)?", str(value))
            if number and 10 <= float(number[0]) <= 200:  # a phone's real focal length is 2 to 9 mm
                return float(number[0])
    return None


def sample_frames(video: Path, width: int, height: int, transfer: str | None = None) -> np.ndarray:
    """Grey frames, SAMPLE_FPS per second, WIDTH pixels wide: (n, h, w) float32 in 0..255.
    `width` x `height` is the picture as shown (after rotation), `transfer` its colour transfer."""
    ffmpeg = ffmpeg_tools()[0]
    h = max(2, int(round(WIDTH * height / width / 2)) * 2)
    vf = ",".join(f for f in (f"fps={SAMPLE_FPS}", sdr_filter(transfer), f"scale={WIDTH}:{h}", "format=gray") if f)
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", str(video), "-vf", vf, "-f", "rawvideo", "-"],
                         capture_output=True).stdout
    n = len(raw) // (WIDTH * h)
    return np.frombuffer(raw[: n * WIDTH * h], np.uint8).reshape(n, h, WIDTH).astype(np.float32)


def sharpness(f: np.ndarray) -> float:
    """Variance of the Laplacian: high for crisp edges, low for blur."""
    lap = -4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]
    return float(lap.var())


def picture_sharpness(path: Path) -> float:
    """The same for a picture file, made smaller first: shake shows, sensor noise does not."""
    from PIL import Image

    with Image.open(path) as im:
        im.draft("L", (640, 640))  # lets the JPEG decoder do most of the shrinking: much faster
        grey = im.convert("L")
    grey.thumbnail((640, 640))
    return sharpness(np.asarray(grey, np.float32))


def shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """How far the picture slid from a to b (pixels), by phase correlation, and how sure that is
    (the correlation peak: near 0 when the two frames share almost nothing)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    r = A * np.conj(B)
    corr = np.fft.ifft2(r / np.maximum(np.abs(r), 1e-9)).real
    y, x = np.unravel_index(np.argmax(corr), corr.shape)
    y = y - a.shape[0] if y > a.shape[0] // 2 else y
    x = x - a.shape[1] if x > a.shape[1] // 2 else x
    return float(np.hypot(x, y)), float(corr.max())


def analyse(frames: np.ndarray) -> dict:
    """Numbers for the light, blur and speed checks, from sampled grey frames."""
    sharp = np.array([sharpness(f) for f in frames])
    moves = [shift(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    dist = np.array([m[0] for m in moves]) / frames.shape[2]    # share of the width per sample
    # standing still shows over a longer time: from one sample to the next a slow walk is under a pixel
    slow = np.array([shift(frames[i], frames[i + 2])[0] for i in range(0, len(frames) - 2, 2)]) / frames.shape[2]
    peak = np.array([m[1] for m in moves])
    lost = (peak < 0.06) | (dist > 0.8 / SAMPLE_FPS)             # no overlap, or > 80 % of the frame a second
    return {
        "brightness": float(np.median(frames.mean(axis=(1, 2)))),
        "blurry": float((sharp < 0.35 * np.median(sharp)).mean()),
        "too_fast": float(lost.mean()) if len(moves) else 0.0,
        "still": float((slow < 0.003).mean()) if len(slow) else 0.0,
        "pan_per_second": float(np.median(slow) * SAMPLE_FPS / 2) if len(slow) else 0.0,
    }


def check(video: Path) -> list[Check]:
    try:
        info = probe(video)
    except (ValueError, json.JSONDecodeError) as e:
        return [Check("readable", "bad", f"not a video ffmpeg can read: {e}",
                      "Send the video file itself (MP4 or MOV), not a link or a screenshot.")]
    out = []
    d = info["duration"]
    out.append(Check("length", grade(d, 25, 10), f"{d:.0f} s",
                     "" if d >= 25 else "Film for 30-60 seconds, walking slowly all the way around the room."))
    short = min(info["width"], info["height"])
    out.append(Check("resolution", grade(short, 720, 480), f"{info['width']}x{info['height']}",
                     "" if short >= 720 else "Record at 1080p or 4K in the camera settings."))
    if info.get("transfer") in HDR:
        out.append(Check("colour", "ok", f"HDR ({HDR[info['transfer']]}), converted to standard colours"))
    frames = sample_frames(video, info["width"], info["height"], info.get("transfer"))
    if len(frames) < 4:
        return out + [Check("frames", "bad", f"only {len(frames)} frames could be decoded",
                            "The file may be damaged: try exporting it again from the phone.")]
    a = analyse(frames)
    out.append(Check("light", grade(a["brightness"], 70, 40), f"median brightness {a['brightness']:.0f} / 255",
                     "" if a["brightness"] >= 70 else "Turn the lights on: dark frames come out noisy and blurred."))
    out.append(Check("blur", grade(a["blurry"], 0.1, 0.3, higher_is_better=False),
                     f"{a['blurry']:.0%} of frames much blurrier than the rest",
                     "" if a["blurry"] <= 0.1 else "Move more slowly and steadily, and use more light."))
    out.append(Check("speed", grade(a["too_fast"], 0.05, 0.2, higher_is_better=False),
                     f"{a['too_fast']:.0%} of moments too fast to follow (typical pan {a['pan_per_second']:.0%} "
                     "of the frame per second)",
                     "" if a["too_fast"] <= 0.05 else "Turn more slowly: each part of the room should stay in "
                     "view for a second or two."))
    out.append(Check("movement", "bad" if a["still"] > 0.8 else "warn" if a["still"] > 0.5 else "ok",
                     f"{a['still']:.0%} of the time the camera stands still",
                     "" if a["still"] <= 0.5 else "Walk around the room: 3D needs the same things seen from "
                     "different places, not one spot."))
    return out


def worst(checks: list[Check]) -> str:
    return "bad" if any(c.status == "bad" for c in checks) else "warn" if any(c.status == "warn" for c in checks) else "ok"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("video", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if not args.video.exists():
        p.error(f"no such file: {args.video}")
    checks = check(args.video)
    if args.json:
        print(json.dumps({"worst": worst(checks), "checks": [asdict(c) for c in checks]}, indent=2))
        return 0
    mark = {"ok": "ok  ", "warn": "WARN", "bad": "BAD "}
    print(f"[video] {args.video.name}")
    for c in checks:
        print(f"  {mark[c.status]}  {c.name:<11} {c.value}")
        if c.advice:
            print(f"        {'':<11} -> {c.advice}")
    print({"ok": "  good to go", "warn": "  usable, but see the warnings",
           "bad": "  film again before spending 20 minutes on this one"}[worst(checks)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
