"""Is this scan good enough to diff? A quick health check with advice, before you trust a diff.

  uv run pipeline/check_scan.py --name scan_001
  uv run pipeline/check_scan.py --name scan_001 --json

Checks what the rest of the pipeline relies on:

  registration   COLMAP placed most of the video's frames (else parts of the room are missing)
  camera path    no leaps: a repeating pattern can fold one half of the room onto the other
  level phone    the cameras' x axes are level: the gravity prior used by alignment
  phone height   held at a steady height: the scale prior for partial rescans
  floaters       few lone splats in mid-air (they become fake objects and fake "added")
  sharpness      no keyframe far blurrier than the rest (SAM's masks get worse with blur)
  indexed        objects found; calibrated: distances in metres

Each check is ok / warn / bad. Nothing is changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
from campath import split  # noqa: E402
from colmap_io import read_model  # noqa: E402

FRAME_EXT = {".jpg", ".jpeg", ".png"}


@dataclass
class Check:
    name: str
    status: str  # ok | warn | bad | skip
    value: str
    advice: str = ""


def grade(value: float, warn: float, bad: float, higher_is_better: bool = True) -> str:
    if higher_is_better:
        return "ok" if value >= warn else "warn" if value >= bad else "bad"
    return "ok" if value <= warn else "warn" if value <= bad else "bad"


def floater_share(xyz: np.ndarray, k: int = 8, factor: float = 2.5, sample: int = 20000,
                  seed: int = 0) -> float:
    """Share of splats far from their neighbours: the k-th neighbour is > factor x the typical
    k-th neighbour distance away. Surfaces are dense; junk in mid-air is not."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(xyz), min(sample, len(xyz)), replace=False)
    d, _ = cKDTree(xyz).query(xyz[idx], k=k + 1)
    dk = d[:, -1]
    return float((dk > factor * np.median(dk)).mean())


def check(name: str) -> list[Check]:
    d = al.SCANS_DIR / name
    if not (d / "scene.ply").exists():
        raise SystemExit(f"no snapshot '{name}' ({d / 'scene.ply'} missing)")
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    out: list[Check] = []

    model = d / "colmap" / "sparse" / "0"
    images = {}
    if (model / "images.bin").exists():
        _, images = read_model(model)
    frames = [p for p in (d / "input").glob("*") if p.suffix.lower() in FRAME_EXT] if (d / "input").exists() else []
    if images and frames:
        share = len(images) / len(frames)
        out.append(Check("registration", grade(share, 0.9, 0.6), f"{len(images)} of {len(frames)} frames placed",
                         "" if share >= 0.9 else "COLMAP lost track of part of the video: walk slower, avoid "
                         "blank walls and mirrors, or extract more frames (--fps)."))
    elif images:
        out.append(Check("registration", "ok", f"{len(images)} camera poses (no source frames to compare)"))
    else:
        out.append(Check("registration", "bad", "no camera poses",
                         "Run COLMAP (scan.py --from-step colmap): alignment, coverage and gravity need the poses."))

    if images:
        stray = len(images) - len(split(images.values())[0])
        out.append(Check("camera path", grade(stray / len(images), 0.02, 0.1, higher_is_better=False),
                         "one walk without a leap" if not stray else f"{stray} of {len(images)} cameras leap away from it",
                         "" if stray / len(images) <= 0.02 else "Part of the room is in the wrong place, usually "
                         "because a pattern repeats (tiles, equal chairs). Film again more slowly, with furniture "
                         "or pictures in view as well as the floor."))

    cloud = al.Cloud.from_scan(name)
    if images:
        imgs = list(images.values())
        up = al.up_from_cameras(imgs)
        roll = np.degrees(np.arcsin(np.clip(np.abs(np.array([img.R[0] for img in imgs]) @ up), 0, 1)))
        out.append(Check("level phone", grade(float(np.median(roll)), 5, 15, higher_is_better=False),
                         f"median roll {np.median(roll):.1f} deg (90 % under {np.percentile(roll, 90):.1f})",
                         "" if np.median(roll) <= 5 else "Hold the phone upright and level: alignment uses the "
                         "cameras' level x axes to find which way is up."))
        g = al.Gravity.estimate(up, cloud, np.array([-img.R.T @ img.tvec for img in imgs]))
        if g:
            heights = np.array([-img.R.T @ img.tvec for img in imgs]) @ up - g.floor
            spread = float(np.std(heights) / np.median(heights))
            out.append(Check("phone height", grade(spread, 0.25, 0.45, higher_is_better=False),
                             f"{np.median(heights):.2f} units above the floor, varies ±{spread:.0%}",
                             "" if spread <= 0.25 else "Keep the phone at about chest height: partial rescans "
                             "use the phone's height to find the scale."))
        else:
            out.append(Check("phone height", "warn", "no floor found below the cameras",
                             "Film some of the floor: it fixes up, height and scale."))
    else:
        out += [Check("level phone", "skip", "no camera poses"), Check("phone height", "skip", "no camera poses")]

    fl = floater_share(cloud.xyz)
    # eval_noise.py: diffs stay exact up to 20 % injected floaters, which measures as ~14 % here.
    # Good scans from Brush measure 8-10 % (and diffed exactly), so the warning starts above that.
    out.append(Check("floaters", grade(fl, 0.12, 0.2, higher_is_better=False), f"{fl:.1%} of splats are lone",
                     "" if fl <= 0.12 else "Lone splats in mid-air can become fake objects (diffs were tested "
                     "up to ~14 % here). Train longer, or film with more overlap between frames."))

    kf = d / "semantic" / "keyframes.json"
    if kf.exists():
        # sharpness depends on what's in the picture, so compare keyframes with each other:
        # a frame far blurrier than the scan's own median is motion blur
        sharp = np.array([k["sharpness"] for k in json.loads(kf.read_text())])
        blurry = float((sharp < 0.4 * np.median(sharp)).mean())
        out.append(Check("sharpness", grade(blurry, 0.1, 0.3, higher_is_better=False),
                         f"{blurry:.0%} of keyframes much blurrier than the rest",
                         "" if blurry <= 0.1 else "Some keyframes are motion-blurred: move slower or use more light."))
    else:
        out.append(Check("sharpness", "skip", "not indexed yet"))

    objs = d / "semantic" / "objects.json"
    if objs.exists():
        o = json.loads(objs.read_text())["objects"]
        things = [x for x in o if not x.get("structure")]
        room = [x for x in o if x.get("structure") and not x.get("unsure")]
        out.append(Check("indexed", "ok" if things else "warn", f"{len(things)} objects, {len(room)} walls/floors",
                         "" if things else "No objects found: check semantic/debug/*_masks.jpg."))
    else:
        out.append(Check("indexed", "warn", "not indexed", f"uv run pipeline/index_scan.py --name {name}"))
    mpu = meta.get("metres_per_unit")
    out.append(Check("calibrated", "ok" if mpu else "warn",
                     f"1 unit = {mpu:.4f} m" if mpu else "distances in scan units",
                     "" if mpu else f"uv run pipeline/calibrate.py --name {name} --object \"<thing>\" "
                     "--edge longest --metres <its length>"))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    checks = check(args.name)
    if args.json:
        print(json.dumps([asdict(c) for c in checks], indent=2))
        return 0
    mark = {"ok": "ok  ", "warn": "WARN", "bad": "BAD ", "skip": "--  "}
    print(f"[check] {args.name}")
    for c in checks:
        print(f"  {mark[c.status]}  {c.name:<13} {c.value}")
        if c.advice:
            print(f"        {'':<13} -> {c.advice}")
    worst = "bad" if any(c.status == "bad" for c in checks) else "warn" if any(c.status == "warn" for c in checks) else "ok"
    print({"ok": "  ready to diff", "warn": "  usable, but see the warnings",
           "bad": "  fix the BAD items before trusting a diff"}[worst])
    return 0


if __name__ == "__main__":
    sys.exit(main())
