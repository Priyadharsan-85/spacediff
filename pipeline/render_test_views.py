"""Render photos of a synthetic scene from known cameras, saved exactly like a COLMAP result.

After this, a synthetic snapshot looks like a real scan to the rest of the pipeline:

  data/scans/<name>/colmap/images/frame_0001.png ...   "photos"
  data/scans/<name>/colmap/sparse/0/*.bin              camera poses + intrinsics (PINHOLE)

So Week 2's indexing (segment -> embed -> lift -> group) can be tested end to end
without a phone, COLMAP or Brush:

  uv run pipeline/make_test_scene.py --variant before
  uv run pipeline/render_test_views.py --name test_before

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
from colmap_io import Camera, Image, project, rotmat2qvec, write_model  # noqa: E402
from splat_io import read_ply_vertices, splat_colors  # noqa: E402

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

    frag_lin, frag_z, frag_src = [], [], []
    for r in np.unique(pix_r):
        idx = np.nonzero(pix_r == r)[0]
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = dx * dx + dy * dy <= r * r
        dx, dy = dx[disc], dy[disc]
        px = np.round(u[idx, None] + dx[None, :]).astype(int)
        py = np.round(v[idx, None] + dy[None, :]).astype(int)
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        src = np.broadcast_to(idx[:, None], px.shape)
        frag_lin.append((py * W + px)[inside])
        frag_z.append(np.broadcast_to(z[idx, None], px.shape)[inside])
        frag_src.append(src[inside])
    lin, zz, src = (np.concatenate(a) for a in (frag_lin, frag_z, frag_src))

    order = np.lexsort((zz, lin))               # by pixel, then nearest first
    lin, src = lin[order], src[order]
    first = np.unique(lin, return_index=True)[1]  # nearest fragment per pixel

    img = background.reshape(-1, 3).copy()
    img[lin[first]] = col[src[first]]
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
    target = np.array([0.0, -0.15, 0.0])  # slightly above the floor (y is down)
    background = make_background(W, H)

    out = scan_dir / "colmap"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)

    images = {}
    for i in range(args.views):
        a = 2 * math.pi * i / args.views
        height = args.elevation + 0.25 * math.sin(3 * a)  # vary height a little, like a hand-held phone
        center = np.array([args.orbit * math.cos(a), -height, args.orbit * math.sin(a)])
        R = look_at(center, target)
        name = f"frame_{i + 1:04d}.png"
        img = Image(i + 1, rotmat2qvec(R), -R @ center, 1, name)
        pixels = render(xyz, rgb, radius, img, camera, background)
        PILImage.fromarray((pixels * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(0.7)).save(out / "images" / name)
        images[img.id] = img
        print(f"\rrendered {i + 1}/{args.views}", end="", flush=True)

    write_model(out / "sparse" / "0", {1: camera}, images)
    print(f"\n{args.views} views + COLMAP model written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
