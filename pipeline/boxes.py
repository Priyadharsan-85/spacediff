"""Snug, upright boxes around a scan's objects, for drawing.

  uv run pipeline/boxes.py --name scan_001     # print them

objects.json has boxes along the scan's own axes. Camera solvers choose those at any angle to the
room, so on screen such a box is tilted and up to twice as big as the object. Here each object's
splats get a box that stands upright (gravity from the cameras) and is turned to fit them best.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
from colmap_io import read_model  # noqa: E402
from splat_io import read_ply_vertices  # noqa: E402

TURNS = np.radians(np.arange(0, 90, 3))  # a box looks the same after a quarter turn


def upright_box(P: np.ndarray, up: np.ndarray) -> dict:
    """The upright box with the smallest footprint around the middle 94 % of the points on each axis
    (a few stray splats must not stretch it). Rows of `axes` are the box's directions, up second."""
    up = up / np.linalg.norm(up)
    x = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    z = np.cross(x, up)
    best = None
    for a in TURNS:
        axes = np.stack([np.cos(a) * x + np.sin(a) * z, up, np.cos(a) * z - np.sin(a) * x])
        lo, hi = np.percentile(P @ axes.T, [3, 97], axis=0)
        area = (hi - lo)[0] * (hi - lo)[2]
        if best is None or area < best[0]:
            best = area, axes, lo, hi
    _, axes, lo, hi = best
    half = (hi - lo) / 2 * 1.08  # just outside the surface, so the lines are not inside the object
    return {"center": ((lo + hi) / 2 @ axes).round(4).tolist(), "half": half.round(4).tolist(),
            "axes": axes.round(5).tolist()}


@lru_cache(maxsize=32)
def _boxes(folder: Path, stamp: float) -> dict[int, dict]:
    ids = np.load(folder / "semantic" / "splat_object_ids.npy")
    v = read_ply_vertices(folder / "scene.ply")
    X = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    up = al.up_from_cameras(read_model(folder / "colmap" / "sparse" / "0")[1].values())
    found = {int(i): upright_box(X[ids == i], up) for i in np.unique(ids[ids >= 0])}
    # small things that single photos show have a list of splats of their own (index_scan.py)
    for o in json.loads((folder / "semantic" / "objects.json").read_text())["objects"]:
        if "splats" in o:
            found[o["id"]] = upright_box(X[o["splats"]], up)
    return found


def boxes(name: str) -> dict[int, dict]:
    """Boxes by object id, in the scan's coordinates."""
    folder = al.SCANS_DIR / name
    return _boxes(folder, (folder / "semantic" / "splat_object_ids.npy").stat().st_mtime)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    for i, b in boxes(p.parse_args().name).items():
        print(f"  #{i:<3} centre {b['center']}  size {(2 * np.array(b['half'])).round(3).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
