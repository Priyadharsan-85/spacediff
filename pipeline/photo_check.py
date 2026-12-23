"""Do the other scan's photos still show this thing in its place?

A plain surface (a switched-off TV, a sofa, a cupboard door) gives a 3D scan little to hold on to:
the same TV came out as 41 splats one time and 349 the next, so by the splats alone it looked new.
The photos do not have that problem. For every cut-out of the thing, this takes the photo of the
other scan that was made from nearly the same spot and compares the thing's own pixels.

The measure is how much those pixels differ, as a share of how much the thing differs from what is
around it: 0 is the same picture, and about 1 is what it takes to be gone. In seven pairs of filmed
rooms every real change is at 0.47 or more, and things that only looked changed are at 0.11 or less.
It is only used to take a change back, never to make one.
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from scipy.ndimage import binary_dilation, binary_erosion

from colmap_io import project

STILL_THERE = 0.25   # differs less than this: the same thing is still there
MIN_PHOTOS = 2       # one photo is no proof
MAX_ANGLE = 15       # degrees between the two directions of view: from elsewhere it looks different
GRID = 24            # pixels compared, per side
AROUND = 1.4         # the patch is this many times as big as the thing
SHIFTS = (-0.17, -0.08, 0.0, 0.08, 0.17)  # the two scans are never lined up perfectly
FAINT = 0.02         # less contrast than this is noise

_g = np.linspace(-1, 1, GRID)
_X, _Y = np.meshgrid(_g, _g)


def patch(image: np.ndarray, u: float, v: float, half: float) -> np.ndarray:
    """GRID x GRID pixels around (u, v), up to `half` away; NaN outside the photo."""
    x, y = np.round(_X * half + u).astype(int), np.round(_Y * half + v).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < image.shape[1]) & (y < image.shape[0])
    out = np.full((GRID, GRID) + image.shape[2:], np.nan)
    out[ok] = image[y[ok], x[ok]]
    return out


def differs(own: np.ndarray, other: np.ndarray, thing: np.ndarray) -> float | None:
    """How different `other` is where the thing is (`thing`, a mask) in `own`. None: can't tell."""
    inside = binary_erosion(thing) if thing.sum() > 60 else thing
    ring = binary_dilation(thing, iterations=4) & ~binary_dilation(thing) & ~np.isnan(own[..., 0])
    ok = inside & ~np.isnan(own[..., 0]) & ~np.isnan(other[..., 0])
    if ring.sum() < 5 or inside.sum() < 5 or ok.sum() < 0.6 * inside.sum():
        return None
    contrast = np.abs(own[ok] - np.median(own[ring], axis=0)).mean()
    return float(np.abs(own[ok] - other[ok]).mean() / max(contrast, FAINT))


class Photos:
    """The photos and cut-outs of a snapshot (diff_scans.Snapshot) and where they were taken."""

    def __init__(self, folder: Path, snap, relight=None):
        self.images_dir, self.sem = folder / "colmap" / "images", folder / "semantic"
        self.snap, self.relight = snap, relight
        self.table = json.loads((self.sem / "masks.json").read_text())
        self.keyframes = json.loads((self.sem / "keyframes.json").read_text())
        self.masks_of = {o["id"]: o.get("masks", []) for o in json.loads((self.sem / "objects.json").read_text())["objects"]}
        self._photos: dict[int, np.ndarray] = {}
        self._labels: dict[int, np.ndarray] = {}

    def patch(self, i: int, u: float, v: float, half: float) -> np.ndarray:
        """patch() of photo i, relit. Photos are kept as they are, one byte per colour: relighting
        them whole made each one eight times as big, and a comparison ran out of memory."""
        if i not in self._photos:
            with PILImage.open(self.images_dir / self.snap.images[i].name) as im:
                self._photos[i] = np.asarray(im.convert("RGB"))
        out = patch(self._photos[i], u, v, half) / 255
        ok = ~np.isnan(out[..., 0])
        if self.relight and ok.any():
            out[ok] = self.relight(out[ok])
        return out

    def cut_outs(self, obj_id: int):
        """(image id, mask) for every cut-out of the object."""
        for m in self.masks_of.get(obj_id, []):
            yield self.keyframes[self.table[m]["keyframe"]]["image_id"], self.mask(m)

    def mask(self, m: int, longest: int | None = None) -> np.ndarray:
        """The cut-out at this place in masks.json; with `longest`, thinned to about that many pixels."""
        entry = self.table[m]
        k = entry["keyframe"]
        if k not in self._labels:
            with np.load(self.sem / "masks" / f"{Path(self.keyframes[k]['name']).stem}.npz") as z:
                self._labels[k] = z["label"]
        step = max(1, round(max(self._labels[k].shape) / longest)) if longest else 1
        return self._labels[k][::step, ::step] == entry["label"]

    @cached_property
    def embeddings(self) -> np.ndarray:
        """What each cut-out looks like (SigLIP), unit length."""
        e = np.load(self.sem / "mask_embeddings.npy").astype(np.float32)
        return e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-6)


def compare_photos(own: Photos, other: Photos, obj_id: int, depth_of: np.ndarray) -> list[float]:
    """differs() for each cut-out of the object that has a photo from nearly the same spot in the
    other scan. `depth_of`: a point on the thing, which says how far away it is."""
    found = []
    for i, mask in own.cut_outs(obj_id):
        if mask.sum() < 20:
            continue
        im = own.snap.images[i]
        cam = own.snap.cameras[im.camera_id]
        fx, fy, cx, cy = cam.intrinsics()
        ys, xs = np.nonzero(mask)
        s = cam.width / mask.shape[1]
        u, v = (xs.min() + xs.max() + 1) / 2 * s, (ys.min() + ys.max() + 1) / 2 * s
        half = max(np.ptp(xs), np.ptp(ys), 1) / 2 * s * AROUND
        z = project(depth_of[None], im, cam)[2][0]
        if z <= 0:
            continue
        C = im.R.T @ (np.array([(u - cx) / fx * z, (v - cy) / fy * z, z]) - im.tvec)  # its middle, in the room
        look = (C - im.center) / np.linalg.norm(C - im.center)
        best = None
        for j, jm in other.snap.images.items():
            d = C - jm.center
            cos = float(look @ d / np.linalg.norm(d))
            if cos < np.cos(np.radians(MAX_ANGLE)) or (best and cos <= best[0]):
                continue
            jc = other.snap.cameras[jm.camera_id]
            a, b, w = (float(k[0]) for k in project(C[None], jm, jc))
            if w > 0 and 0 <= a < jc.width and 0 <= b < jc.height:
                best = cos, j, a, b, half * z / fx * jc.intrinsics()[0] / w
        if best is None:
            continue
        _, j, a, b, half2 = best
        mine = own.patch(i, u, v, half)
        thing = np.nan_to_num(patch(mask.astype(np.float32), u / s, v / s, half / s)) > 0.5
        scores = [differs(mine, other.patch(j, a + dx * half2, b + dy * half2, half2), thing)
                  for dx in SHIFTS for dy in SHIFTS]
        scores = [x for x in scores if x is not None]
        if scores:
            found.append(min(scores))
    return found


def still_there(scores: list[float]) -> bool:
    return len(scores) >= MIN_PHOTOS and float(np.median(scores)) < STILL_THERE
