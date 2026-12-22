# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Generate a tiny synthetic "room" as a 3D Gaussian splat .ply and publish it as a snapshot.

Why: test the viewer (and, later, change detection) without recording a video or
installing COLMAP/Brush. Two variants give you a before/after pair with KNOWN changes:

  before: grey floor, red cube, blue box, green ball
  after : red cube MOVED, green ball REMOVED, yellow cube ADDED (blue box unchanged)

A second, different room tests telling rooms apart (locate.py):

  study      : longer room, warm wooden floor in planks, purple box, orange ball, and a red cube
               just like the one in the first room (so no single object gives the room away)
  study_after: orange ball MOVED, red cube REMOVED, white ball ADDED (purple box unchanged)

A third one is lived in, with walls and 18 things, for the hard cases (small things on furniture,
identical twins, several changes at once):

  home       : bed, two pillows, desk with laptop, mug, lamp and book, shelf with a vase, two stools, ...
  home_after : mug, stool and bucket MOVED, pillow, vase and book REMOVED, suitcase, bowl and toy ADDED

A fourth one was made after the rules that decide what counts as a change, to see if they hold in a
room they were not made for:

  living       : sofa, armchair, coffee table with a cup and a remote, TV on a cabinet, plant, ...
                 in greys and browns
  living_after : armchair, cup and basket MOVED, cushion, remote and candle REMOVED,
                 backpack, bottle and box ADDED

  uv run pipeline/make_test_scene.py --variant before --name test_before
  uv run pipeline/make_test_scene.py --variant after  --name test_after
  uv run pipeline/make_test_scene.py --variant study  --name test_study

The splat uses the standard 3DGS .ply layout and COLMAP's "y points down" convention,
so it behaves exactly like a real scan in the viewer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402  (reuse the publish step)

SH_C0 = 0.28209479177387814  # converts RGB to the splat's 0th spherical-harmonic colour

# (kind, centre xyz in metres with y-up, size, rgb)
BEFORE = {
    "red_cube": ("cube", (-0.5, 0.15, 0.2), 0.3, (0.85, 0.15, 0.15)),
    "blue_box": ("cube", (0.6, 0.25, -0.3), 0.5, (0.15, 0.3, 0.85)),
    "green_ball": ("ball", (0.1, 0.2, 0.6), 0.2, (0.2, 0.75, 0.25)),
}
AFTER = {
    "red_cube": ("cube", (0.3, 0.15, 0.6), 0.3, (0.85, 0.15, 0.15)),   # moved
    "blue_box": BEFORE["blue_box"],                                    # unchanged
    "yellow_cube": ("cube", (-0.6, 0.1, -0.5), 0.2, (0.95, 0.8, 0.1)),  # added
}                                                                      # green_ball removed
STUDY = {
    "purple_box": ("cube", (-0.5, 0.3, -0.7), 0.6, (0.55, 0.25, 0.7)),
    "orange_ball": ("ball", (0.45, 0.15, 0.8), 0.3, (0.95, 0.5, 0.1)),
    "red_cube": ("cube", (0.5, 0.15, -0.5), 0.3, (0.85, 0.15, 0.15)),
}
STUDY_AFTER = {
    "purple_box": STUDY["purple_box"],                                   # unchanged
    "orange_ball": ("ball", (-0.45, 0.15, 0.6), 0.3, (0.95, 0.5, 0.1)),  # moved
    "white_ball": ("ball", (0.5, 0.125, 0.2), 0.25, (0.93, 0.93, 0.9)),   # added
}                                                                        # red_cube removed
# A lived-in room, 4.4 x 3.6 m with walls: 18 things, small ones on top of big ones, and two pairs
# that look exactly alike. Sizes are (x, y, z) in metres.
WHITE, STOOL = (0.92, 0.91, 0.88), (0.93, 0.5, 0.12)
HOME = {
    "bed": ("box", (-1.45, 0.225, -0.8), (1.4, 0.45, 1.9), (0.45, 0.56, 0.74)),
    "pillow_left": ("box", (-1.8, 0.51, -1.5), (0.5, 0.12, 0.35), WHITE),
    "pillow_right": ("box", (-1.15, 0.51, -1.5), (0.5, 0.12, 0.35), WHITE),
    "desk": ("box", (1.2, 0.36, -1.45), (1.2, 0.72, 0.6), (0.5, 0.33, 0.2)),
    "laptop": ("box", (1.05, 0.735, -1.4), (0.34, 0.03, 0.24), (0.16, 0.16, 0.18)),
    "mug": ("can", (1.45, 0.77, -1.3), (0.09, 0.1, 0.09), (0.85, 0.15, 0.12)),
    "lamp": ("can", (1.68, 0.92, -1.6), (0.16, 0.4, 0.16), (0.96, 0.82, 0.25)),
    "book": ("box", (0.72, 0.74, -1.35), (0.16, 0.04, 0.24), (0.12, 0.45, 0.25)),
    "shelf": ("box", (2.03, 0.5, 0.5), (0.3, 1.0, 0.9), (0.33, 0.22, 0.15)),
    "vase": ("can", (2.03, 1.14, 0.25), (0.13, 0.28, 0.13), (0.15, 0.35, 0.85)),
    "stool_middle": ("can", (0.3, 0.225, -0.35), (0.35, 0.45, 0.35), STOOL),
    "stool_shelf": ("can", (1.3, 0.225, 0.45), (0.35, 0.45, 0.35), STOOL),
    "bag": ("box", (-0.4, 0.2, 1.5), (0.35, 0.4, 0.2), (0.12, 0.12, 0.13)),
    "ball": ("ball", (-1.3, 0.11, 1.2), 0.22, (0.2, 0.75, 0.25)),
    "carton": ("box", (1.3, 0.15, 1.45), (0.4, 0.3, 0.3), (0.76, 0.6, 0.4)),
    "shoes": ("box", (0.3, 0.05, 1.55), (0.28, 0.1, 0.22), WHITE),
    "bucket": ("can", (-1.95, 0.15, 0.75), (0.28, 0.3, 0.28), (0.1, 0.65, 0.65)),
    "rug": ("box", (0.0, 0.006, 0.45), (1.2, 0.012, 0.9), (0.5, 0.2, 0.42)),
}
HOME_AFTER = {
    **{k: v for k, v in HOME.items() if k not in ("pillow_right", "vase", "book")},  # three removed
    "mug": ("can", (2.03, 1.05, 0.7), *HOME["mug"][2:]),                 # moved from desk to shelf
    "stool_middle": ("can", (-0.45, 0.225, 0.35), *HOME["stool_middle"][2:]),  # moved; its twin is not
    "bucket": ("can", (-1.95, 0.15, 1.45), *HOME["bucket"][2:]),          # moved along the wall
    "suitcase": ("box", (0.75, 0.3, 1.6), (0.45, 0.6, 0.22), (0.72, 0.1, 0.16)),  # three added
    "bowl": ("can", (0.75, 0.755, -1.4), (0.18, 0.07, 0.18), WHITE),
    "toy": ("box", (0.35, 0.05, 0.5), (0.17, 0.08, 0.09), (0.98, 0.85, 0.1)),
}
# Another furnished room, 4.6 x 3.8 m, in the colours real rooms have more often.
OAK, LINEN = (0.62, 0.48, 0.34), (0.74, 0.7, 0.62)
LIVING = {
    "sofa": ("box", (-0.3, 0.3, -1.5), (1.9, 0.6, 0.75), (0.42, 0.44, 0.47)),
    "cushion_left": ("box", (-0.95, 0.72, -1.55), (0.42, 0.24, 0.3), LINEN),
    "cushion_right": ("box", (0.35, 0.72, -1.55), (0.42, 0.24, 0.3), LINEN),
    "armchair": ("box", (1.65, 0.3, -1.1), (0.7, 0.6, 0.7), (0.4, 0.45, 0.33)),
    "table": ("box", (-0.2, 0.2, -0.35), (0.95, 0.4, 0.55), OAK),
    "cup": ("can", (0.1, 0.45, -0.25), (0.08, 0.1, 0.08), (0.2, 0.28, 0.4)),
    "remote": ("box", (-0.35, 0.413, -0.3), (0.17, 0.025, 0.05), (0.1, 0.1, 0.11)),
    "magazine": ("box", (-0.5, 0.408, -0.45), (0.21, 0.015, 0.28), (0.78, 0.36, 0.3)),
    "cabinet": ("box", (-0.1, 0.25, 1.65), (1.7, 0.5, 0.42), (0.3, 0.24, 0.2)),
    "television": ("box", (-0.2, 0.8, 1.7), (1.0, 0.58, 0.05), (0.07, 0.07, 0.08)),
    "candle": ("can", (0.6, 0.57, 1.6), (0.08, 0.14, 0.08), (0.88, 0.83, 0.7)),
    "plant_pot": ("can", (2.0, 0.17, 1.55), (0.32, 0.34, 0.32), (0.7, 0.42, 0.3)),
    "plant": ("ball", (2.0, 0.62, 1.55), 0.6, (0.25, 0.42, 0.2)),
    "picture": ("box", (2.28, 1.4, 0.1), (0.03, 0.6, 0.8), (0.5, 0.58, 0.62)),
    "bookcase": ("box", (-2.1, 0.75, 0.3), (0.32, 1.5, 0.9), OAK),
    "basket": ("can", (-1.9, 0.18, -1.45), (0.4, 0.36, 0.4), (0.66, 0.54, 0.36)),
    "shoes": ("box", (-1.75, 0.05, 1.5), (0.28, 0.1, 0.24), (0.34, 0.24, 0.18)),
    "rug": ("box", (-0.1, 0.006, -0.1), (1.9, 0.012, 1.3), (0.55, 0.5, 0.46)),
}
LIVING_AFTER = {
    **{k: v for k, v in LIVING.items() if k not in ("cushion_right", "remote", "candle")},  # removed
    "armchair": ("box", (1.7, 0.3, 0.55), *LIVING["armchair"][2:]),     # moved along the wall
    "cup": ("can", (-0.85, 0.55, 1.6), *LIVING["cup"][2:]),              # moved from table to cabinet
    "basket": ("can", (-1.0, 0.18, 1.55), *LIVING["basket"][2:]),       # moved across the room
    "backpack": ("box", (-1.75, 0.24, -0.75), (0.34, 0.48, 0.22), (0.18, 0.24, 0.36)),  # added
    "bottle": ("can", (-0.45, 0.52, -0.3), (0.07, 0.24, 0.07), (0.3, 0.5, 0.52)),
    "parcel": ("box", (0.75, 0.13, 0.75), (0.4, 0.26, 0.28), (0.74, 0.58, 0.4)),
}
VARIANTS = {"living": LIVING, "living_after": LIVING_AFTER, "home": HOME, "home_after": HOME_AFTER, "before": BEFORE, "after": AFTER, "study": STUDY, "study_after": STUDY_AFTER}
ROOM = {"living": "living", "living_after": "living", "home": "home", "home_after": "home", "before": "room", "after": "room", "study": "study", "study_after": "study"}


def sides(size) -> tuple[float, float, float]:
    """A size is one number (cubes and balls) or three."""
    return (size, size, size) if isinstance(size, (int, float)) else tuple(size)


def sample_object(kind: str, centre, size, n: int, rng: random.Random):
    """Yield (x, y, z, shade) points on the object's surface (y-up). Shade fakes lighting."""
    cx, cy, cz = centre
    sx, sy, sz = sides(size)
    if kind in ("box", "can"):
        a, b, c = sy * sz, (sx * sz if kind == "box" else math.pi / 4 * sx * sz), sx * sy
        around = 2 * (a + c) if kind == "box" else math.pi * sx * sy
        for _ in range(n):
            top = rng.random() * (around + 2 * b) > around
            u, v = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
            if kind == "box":
                if top:
                    yield cx + u * sx, cy + rng.choice((0.5, -0.5)) * sy, cz + v * sz, 1.0
                elif rng.random() * (a + c) < a:
                    s = rng.choice((1, -1))
                    yield cx + 0.5 * s * sx, cy + u * sy, cz + v * sz, 0.8 if s > 0 else 0.62
                else:
                    s = rng.choice((1, -1))
                    yield cx + u * sx, cy + v * sy, cz + 0.5 * s * sz, 0.72 if s > 0 else 0.86
            else:
                t = rng.uniform(0, 2 * math.pi)
                r = 0.5 * math.sqrt(rng.random()) if top else 0.5
                y = rng.choice((0.5, -0.5)) if top else u
                yield (cx + r * math.cos(t) * sx, cy + y * sy, cz + r * math.sin(t) * sz,
                       1.0 if top else 0.72 + 0.14 * math.cos(t - 0.8))
        return
    face_shade = {(1, 1): 1.0, (1, -1): 0.45, (0, 1): 0.8, (0, -1): 0.7, (2, 1): 0.62, (2, -1): 0.75}
    for _ in range(n):
        if kind == "cube":  # points on the cube's surface
            p = [rng.uniform(-0.5, 0.5) for _ in range(3)]
            axis = rng.randrange(3)
            sign = 1 if rng.random() < 0.5 else -1
            p[axis] = 0.5 * sign
            yield cx + p[0] * size, cy + p[1] * size, cz + p[2] * size, face_shade[(axis, sign)]
        else:  # points on a sphere, brighter on top
            u, v = rng.uniform(-1, 1), rng.uniform(0, 2 * math.pi)
            r = math.sqrt(1 - u * u)
            yield (cx + r * math.cos(v) * size / 2, cy + u * size / 2,
                   cz + r * math.sin(v) * size / 2, 0.55 + 0.45 * max(0.0, u))


def surface_area(kind: str, size) -> float:
    if kind in ("box", "can"):
        x, y, z = sides(size)
        return 2 * (x * y + y * z + x * z) if kind == "box" else math.pi * x * (y + x / 2)
    return 6 * size * size if kind == "cube" else math.pi * size * size


def build_splats(variant: str, seed: int = 7):
    rng = random.Random(seed)
    splats = []  # (x, y, z, r, g, b, radius)
    if ROOM[variant] == "room":
        # floor: 2.4 m x 2.4 m grey checkerboard
        for _ in range(25000):
            x, z = rng.uniform(-1.2, 1.2), rng.uniform(-1.2, 1.2)
            shade = 0.55 if (math.floor(x * 2.5) + math.floor(z * 2.5)) % 2 else 0.42
            splats.append((x, 0.0, z, shade, shade, shade, 0.012))
    elif ROOM[variant] == "home":
        # 4.4 x 3.6 m of light parquet, and pale walls with a skirting board, 2.2 m high
        for _ in range(65000):
            x, z = rng.uniform(-2.2, 2.2), rng.uniform(-1.8, 1.8)
            plank = math.floor(z / 0.12)
            t = 0.88 + 0.12 * ((plank * 7 + math.floor((x + 0.41 * plank) / 1.1) * 3) % 5) / 4
            seam = 0.8 if abs((z / 0.12) - round(z / 0.12)) < 0.06 else 1.0
            splats.append((x, 0.0, z, 0.72 * t * seam, 0.58 * t * seam, 0.42 * t * seam, 0.014))
        for _ in range(90000):
            along, y = rng.uniform(0, 16.0), rng.uniform(0, 2.2)
            x, z, shade = ((along - 2.2, -1.8, 1.0) if along < 4.4 else (along - 6.6, 1.8, 0.88) if along < 8.8 else
                           (-2.2, along - 10.6, 0.94) if along < 12.4 else (2.2, along - 14.2, 0.91))
            colour = (0.95, 0.95, 0.94) if y < 0.08 else (0.8, 0.79, 0.72)
            splats.append((x, y, z, *(c * shade + rng.uniform(-0.01, 0.01) for c in colour), 0.02))
    elif ROOM[variant] == "living":
        # 4.6 x 3.8 m of stone tiles, and grey-blue walls 2.3 m high
        for _ in range(70000):
            x, z = rng.uniform(-2.3, 2.3), rng.uniform(-1.9, 1.9)
            a, b = x / 0.45, z / 0.45
            t = 0.9 + 0.1 * ((math.floor(a) * 5 + math.floor(b) * 3) % 7) / 6
            grout = 0.78 if min(abs(a - round(a)), abs(b - round(b))) < 0.02 else 1.0
            splats.append((x, 0.0, z, *(c * t * grout + rng.uniform(-0.02, 0.02) for c in (0.66, 0.63, 0.58)), 0.014))
        for _ in range(95000):
            along, y = rng.uniform(0, 16.8), rng.uniform(0, 2.3)
            x, z, shade = ((along - 2.3, -1.9, 1.0) if along < 4.6 else (along - 6.9, 1.9, 0.88) if along < 9.2 else
                           (-2.3, along - 11.1, 0.94) if along < 13.0 else (2.3, along - 14.9, 0.91))
            colour = (0.9, 0.9, 0.9) if y < 0.1 else (0.66, 0.71, 0.75)
            splats.append((x, y, z, *(c * shade + rng.uniform(-0.01, 0.01) for c in colour), 0.02))
    else:
        # floor: 2.0 m x 3.0 m wooden planks (15 cm wide, staggered joints), warm brown
        for _ in range(27000):
            x, z = rng.uniform(-1.0, 1.0), rng.uniform(-1.5, 1.5)
            plank = math.floor(x / 0.15)
            joint = math.floor((z + 0.37 * plank) / 0.9)
            t = 0.85 + 0.15 * ((plank * 7 + joint * 3) % 4) / 3   # each plank its own tone
            seam = 0.75 if abs((x / 0.15) - round(x / 0.15)) < 0.06 else 1.0
            splats.append((x, 0.0, z, 0.55 * t * seam, 0.38 * t * seam, 0.22 * t * seam, 0.012))
    objects = VARIANTS[variant]
    for kind, centre, size, rgb in objects.values():
        n = max(800 if ROOM[variant] in ("home", "living") else 3000, int(12000 * surface_area(kind, size)))  # ~12k splats per square metre
        for x, y, z, shade in sample_object(kind, centre, size, n, rng):
            jitter = rng.uniform(-0.03, 0.03)
            splats.append((x, y, z, *(min(1, max(0, c * shade + jitter)) for c in rgb), 0.01))
    return splats, objects


def write_ply(path: Path, splats) -> None:
    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(splats)}"]
    header += [f"property float {p}" for p in props] + ["end_header"]
    pack = struct.Struct("<17f").pack
    opacity_logit = math.log(0.95 / 0.05)
    with path.open("wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        for x, y, z, r, g, b, radius in splats:
            s = math.log(radius)
            # y is negated: COLMAP/3DGS scenes are "y down", like a real scan
            f.write(pack(x, -y, z, 0, 0, 0,
                         (r - 0.5) / SH_C0, (g - 0.5) / SH_C0, (b - 0.5) / SH_C0,
                         opacity_logit, s, s, s, 1, 0, 0, 0))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variant", choices=list(VARIANTS), default="before")
    p.add_argument("--name", help="snapshot name (default: test_<variant>)")
    args = p.parse_args()

    name = args.name or f"test_{args.variant}"
    scan_dir = scan.SCANS_DIR / name
    (scan_dir / "exports").mkdir(parents=True, exist_ok=True)

    splats, objects = build_splats(args.variant)
    write_ply(scan_dir / "exports" / "synthetic.ply", splats)

    meta = {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "synthetic": True,
        "variant": args.variant,
        "room": ROOM[args.variant],  # which synthetic room: ground truth for locate.py
        "splats": len(splats),
        # ground truth, so change detection can be scored later
        "objects": {k: {"kind": v[0], "centre_y_up": v[1], "size": v[2]} for k, v in objects.items()},
    }
    scan.stage_publish(scan_dir, name, dry_run=False, meta=meta)
    (scan_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    scan.update_viewer_manifest(dry_run=False)  # refresh now that meta.json exists
    scan.log(f"synthetic '{args.variant}' scene ready: {len(splats)} splats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
