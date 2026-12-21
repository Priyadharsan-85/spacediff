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
VARIANTS = {"before": BEFORE, "after": AFTER, "study": STUDY, "study_after": STUDY_AFTER}
ROOM = {"before": "room", "after": "room", "study": "study", "study_after": "study"}


def sample_object(kind: str, centre, size: float, n: int, rng: random.Random):
    """Yield (x, y, z, shade) points on the object's surface (y-up). Shade fakes lighting."""
    cx, cy, cz = centre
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


def surface_area(kind: str, size: float) -> float:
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
        n = max(3000, int(12000 * surface_area(kind, size)))  # ~12k splats per square metre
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
