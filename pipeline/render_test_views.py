"""Render photos of a synthetic scene from known cameras, saved exactly like a COLMAP result.

After this, a synthetic snapshot looks like a real scan to the rest of the pipeline:

  data/scans/<name>/colmap/images/frame_0001.png ...   "photos"
  data/scans/<name>/colmap/sparse/0/*.bin              camera poses + intrinsics (PINHOLE)

So Week 2's indexing (segment -> embed -> lift -> group) can be tested end to end
without a phone, COLMAP or Brush:

  uv run pipeline/make_test_scene.py --variant before
  uv run pipeline/render_test_views.py --name test_before

A PARTIAL scan (someone only filmed one corner) circles a spot instead of the whole room and
keeps only the splats a camera saw, like a real reconstruction would:

  uv run pipeline/render_test_views.py --name test_partial --target -0.6 0 --orbit 0.7 \
      --elevation 1.0 --arc -60 60 --keep-seen

A furnished room is filmed from the inside, looking across it at the furniture along the walls:

  uv run pipeline/render_test_views.py --name home --orbit 1.25 --elevation 1.4 --look 1.0 --views 40

The renderer is a tiny "splat painter": every splat becomes a disc whose pixel size
shrinks with distance, and a depth buffer keeps the nearest one per pixel.
"""

from __future__ import annotations

import argparse
import os
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan  # noqa: E402
from colmap_io import Camera, Image, project, rotmat2qvec, write_model  # noqa: E402
from splat_io import read_ply_vertices, splat_colors, write_ply_vertices  # noqa: E402

SCANS_DIR = Path(os.environ.get("SPACEDIFF_DATA", Path(__file__).resolve().parent.parent / "data")) / "scans"


def look_at(center: np.ndarray, target: np.ndarray) -> np.ndarray:
    """World->camera rotation for a camera at `center` looking at `target`.

    The scene is "y down" (COLMAP style), so world-down is +y. Camera axes:
    x right, y down, z forward, and x = y cross z keeps it right-handed.
    """
    forward = target - center
    forward /= np.linalg.norm(forward)
    down = np.array([0.0, 1.0, 0.0])
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    cam_down = np.cross(forward, right)
    return np.stack([right, cam_down, forward])  # rows = camera axes in world coords


def render(xyz, rgb, radius, image: Image, camera: Camera, background: np.ndarray) -> np.ndarray:
    W, H = camera.width, camera.height
    fx, _, _, _ = camera.intrinsics()
    u, v, z = project(xyz, image, camera)
    ok = (z > 0.05) & (u > -50) & (u < W + 50) & (v > -50) & (v < H + 50)
    u, v, z, col, rad = u[ok], v[ok], z[ok], rgb[ok], radius[ok]
    pix_r = np.clip(np.round(fx * 1.6 * rad / z), 1, 25).astype(int)

    # Per pixel the nearest splat wins. Depth (in micrometres) and the splat's number share one
    # integer, depth first, so the smallest integer is the nearest splat: no sorting needed.
    code = (z * 1e6).astype(np.int64) << 24 | np.arange(len(z))
    empty = np.iinfo(np.int64).max
    nearest = np.full(W * H, empty)
    for r in np.unique(pix_r):
        idx = np.nonzero(pix_r == r)[0]
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = dx * dx + dy * dy <= r * r
        dx, dy = dx[disc], dy[disc]
        px = np.round(u[idx, None] + dx[None, :]).astype(int)
        py = np.round(v[idx, None] + dy[None, :]).astype(int)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        np.minimum.at(nearest, (py * W + px)[inside], np.broadcast_to(code[idx, None], px.shape)[inside])

    img = background.reshape(-1, 3).copy()
    hit = nearest < empty
    img[hit] = col[nearest[hit] & (1 << 24) - 1]
    return img.reshape(H, W, 3)


def make_background(W: int, H: int) -> np.ndarray:
    t = np.linspace(0, 1, H)[:, None, None]
    top, bottom = np.array([0.80, 0.82, 0.86]), np.array([0.62, 0.63, 0.66])  # pale wall
    return np.broadcast_to(top * (1 - t) + bottom * t, (H, W, 3)).astype(np.float64)


def main() -> int:
    p = argparse.ArgumentParser(description="Render COLMAP-style views of a synthetic scene")
    p.add_argument("--name", required=True, help="synthetic snapshot (from make_test_scene.py)")
    p.add_argument("--views", type=int, default=24)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--orbit", type=float, default=2.0, help="orbit radius in metres")
    p.add_argument("--elevation", type=float, default=1.1, help="camera height in metres")
    p.add_argument("--look", type=float, default=0.15, metavar="HEIGHT",
                   help="height in metres the cameras look at (default 0.15: things on the floor)")
    p.add_argument("--target", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Z"),
                   help="floor point the cameras circle and look at (metres)")
    p.add_argument("--arc", type=float, nargs=2, default=None, metavar=("FROM", "TO"),
                   help="only this part of the circle, in degrees (default: all of it)")
    p.add_argument("--keep-seen", action="store_true",
                   help="drop splats no camera saw (rewrites scene.ply): a partial scan")
    args = p.parse_args()

    scan_dir = SCANS_DIR / args.name
    ply = scan_dir / "scene.ply"
    if not ply.exists():
        sys.exit(f"no scene.ply in {scan_dir}. Run make_test_scene.py first.")

    v = read_ply_vertices(ply)
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    rgb = splat_colors(v)
    radius = np.exp(v["scale_0"]).astype(np.float64)

    W, H = args.width, args.height
    f = 0.85 * W  # ~61 degree horizontal field of view
    camera = Camera(1, "PINHOLE", W, H, np.array([f, f, W / 2, H / 2]))
    target = np.array([args.target[0], -args.look, args.target[1]])  # y is down
    background = make_background(W, H)
    seen = np.zeros(len(xyz), bool)

    out = scan_dir / "colmap"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)

    if args.arc:
        a0, a1 = np.radians(args.arc)
        angles = [a0 + (a1 - a0) * i / (args.views - 1) for i in range(args.views)]
    else:
        angles = [2 * math.pi * i / args.views for i in range(args.views)]

    images = {}
    for i, a in enumerate(angles):
        height = args.elevation + 0.25 * math.sin(3 * a)  # vary height a little, like a hand-held phone
        center = target + np.array([args.orbit * math.cos(a), args.look - height, args.orbit * math.sin(a)])
        R = look_at(center, target)
        name = f"frame_{i + 1:04d}.png"
        img = Image(i + 1, rotmat2qvec(R), -R @ center, 1, name)
        if args.keep_seen:  # in front of this camera and inside its picture
            pu, pv, pz = project(xyz, img, camera)
            seen |= (pz > 0.05) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
        pixels = render(xyz, rgb, radius, img, camera, background)
        PILImage.fromarray((pixels * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(0.7)).save(out / "images" / name)
        images[img.id] = img
        print(f"\rrendered {i + 1}/{args.views}", end="", flush=True)

    write_model(out / "sparse" / "0", {1: camera}, images)
    if args.keep_seen:
        write_ply_vertices(ply, v[seen])
        print(f"\nkept {seen.sum()} of {len(seen)} splats (the rest no camera saw)", end="")
    scan.update_viewer_manifest(dry_run=False)  # it has cameras now: the viewer starts at one, inside the room
    print(f"\n{args.views} views + COLMAP model written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
