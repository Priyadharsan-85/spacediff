"""Is this thing still in its place in the other scan's photos, seen from a somewhat other side?

photo_check.py compares pixels, which needs two photos from nearly the same spot. Two handheld films
of a cluttered room rarely have them: in the first real pair a laptop, a wardrobe and a bag that
nobody had touched were all reported as removed. Two things survive another point of view:

- its details: SIFT points on the thing found again in the other photo, where the thing should be,
  and lying the same way to each other. Works for anything with print, keys or a pattern.
- its cut-out: a piece of the other photo at that place that is as big, looks alike to SigLIP and
  has the same colour. Works for plain things.

Like photo_check.py this only ever takes a change back. In that first pair (38 reported changes,
checked by eye) neither of the two took back a real one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image as PILImage

from colmap_io import project
from photo_check import Photos
from photos import ratio_matches

SAME_POINTS = 5       # details that agree: a real change had at most 3, a thing known by them alone 6 or more
LOOKS_ALIKE = 0.90    # SigLIP likeness of two cut-outs...
SAME_COLOUR = 0.10    # ...and how far their median colours may be apart
RIVAL = 0.80          # likeness of a neighbour of its own scan that could be mistaken for it
AS_BIG = 1.67         # ...and one is at most this many times as big as expected
PLACE = 0.02          # how far off it may be, as a share of the room (the two scans' line-up)...
PLACE_OWN = 0.25      # ...plus this share of its own size (its middle looks different from elsewhere)
MAX_ANGLE = 45        # degrees between the two directions of view; beyond it nothing is recognised
SAME_SIDE = 35        # seen from further round than this, the other scan can't tell if it is there
PHOTOS_EACH = 3       # the best photos of the other scan, for every cut-out
MAX_TILT = 30         # degrees a phone is held differently
MAX_MATCHES = 60
THIN = 640            # pixels, the longer side of the masks used here: their full size adds only time
CLEARLY_OTHER = 0.5   # the other photos differ at least this much there (photo_check.differs), or it is doubtful
A_TRACE = 3           # this many details found again: too few to say it is there, too many to say it is gone
SHARP = 960           # pixels, the longer side of the copy that details are looked for in


@dataclass
class Sighting:
    """Where a cut-out should be in a photo of the other scan."""
    image: int
    u: float
    v: float
    scale: float      # pixels there per pixel in its own photo
    per_unit: float   # pixels there per unit of length in the room
    angle: float


@dataclass
class CutOut:
    index: int        # in masks.json
    image: int
    mask: np.ndarray
    u: float          # its middle, in photo pixels
    v: float
    half: float
    side: float       # square root of its area


def cut_out(photos: Photos, index: int) -> CutOut | None:
    image = photos.keyframes[photos.table[index]["keyframe"]]["image_id"]
    mask = photos.mask(index, THIN)
    if image not in photos.snap.images or mask.sum() < 20:
        return None
    cam = photos.snap.cameras[photos.snap.images[image].camera_id]
    ys, xs = np.nonzero(mask)
    s = cam.width / mask.shape[1]
    return CutOut(index, image, mask, (xs.min() + xs.max() + 1) / 2 * s, (ys.min() + ys.max() + 1) / 2 * s,
                  max(np.ptp(xs), np.ptp(ys), 1) / 2 * s, float(np.sqrt(mask.sum())) * s)


def cut_outs(photos: Photos, obj_id: int) -> list[CutOut]:
    return [c for m in photos.masks_of.get(obj_id, []) if (c := cut_out(photos, m))]


def sightings(own: Photos, other: Photos, c: CutOut, on_it: np.ndarray, max_angle: float = MAX_ANGLE) -> list[Sighting]:
    """The other scan's photos that have the cut-out's place in view, the most similar view first.
    `on_it`: a point on the thing, which says how far away it is."""
    im = own.snap.images[c.image]
    fx, fy, cx, cy = own.snap.cameras[im.camera_id].intrinsics()
    z = project(on_it[None], im, own.snap.cameras[im.camera_id])[2][0]
    if z <= 0:
        return []
    middle = im.R.T @ (np.array([(c.u - cx) / fx * z, (c.v - cy) / fy * z, z]) - im.tvec)
    look, found = middle - im.center, []
    for j, jm in other.snap.images.items():
        cam = other.snap.cameras[jm.camera_id]
        u, v, w = (float(k[0]) for k in project(middle[None], jm, cam))
        if not (w > 0 and 0 <= u < cam.width and 0 <= v < cam.height):
            continue
        d = middle - jm.center
        angle = float(np.degrees(np.arccos(np.clip(look @ d / np.linalg.norm(look) / np.linalg.norm(d), -1, 1))))
        if angle <= max_angle:
            per_unit = cam.intrinsics()[0] / w
            found.append(Sighting(j, u, v, z / fx * per_unit, per_unit, angle))
    return sorted(found, key=lambda s: s.angle + 40 * abs(np.log(s.scale)))


def agreeing(src: np.ndarray, dst: np.ndarray, middle, place, scale: float, tolerance: float, slack: float) -> int:
    """The most matched points that one shift, turn and zoom explains, if it takes the thing's `middle`
    to within `tolerance` of its `place` at about the expected `scale`."""
    a, b = src @ [1, 1j], dst @ [1, 1j]
    i, j = np.triu_indices(len(a), 1)
    apart = np.abs(a[i] - a[j]) > 2
    i, j = i[apart], j[apart]
    if not len(i):
        return 0
    zoom = (b[j] - b[i]) / (a[j] - a[i])
    shift = b[i] - zoom * a[i]
    ok = ((np.abs(np.log(np.maximum(np.abs(zoom), 1e-6) / scale)) < np.log(2))
          & (np.abs(np.angle(zoom, deg=True)) < MAX_TILT)
          & (np.abs(zoom * complex(*middle) + shift - complex(*place)) < tolerance))
    if not ok.any():
        return 0
    fits = np.abs(zoom[ok, None] * a + shift[ok, None] - b) < slack
    return max(len({(round(p.real / 2), round(p.imag / 2)) for p in a[f]}) for f in np.unique(fits, axis=0))


def points(photos: Photos, i: int):
    """SIFT points of a photo and their descriptions (kept: many things share a photo). Made from a
    copy of SHARP pixels at most, which is enough and takes a fraction of the time and memory."""
    import cv2

    kept = photos.__dict__.setdefault("_points", {})
    if i not in kept:
        with PILImage.open(photos.images_dir / photos.snap.images[i].name) as im:
            size = max(im.size)
            grey = im.convert("L")
        grey.thumbnail((SHARP, SHARP))
        cv2.setNumThreads(4)  # each has working memory of its own
        at, what = cv2.SIFT_create(contrastThreshold=0.02).detectAndCompute(np.asarray(grey), None)
        if what is None:
            kept[i] = np.zeros((0, 2)), np.zeros((0, 128), np.float32)
        else:
            what = np.sqrt(what / np.maximum(what.sum(1, keepdims=True), 1e-9))
            kept[i] = np.array([p.pt for p in at]) * max(1.0, size / SHARP), what
    return kept[i]


def same_details(own: Photos, other: Photos, c: CutOut, s: Sighting, room: float) -> int:
    at, what = points(own, c.image)
    k = c.mask.shape[1] / own.snap.cameras[own.snap.images[c.image].camera_id].width
    px = np.clip((at * k).astype(int), 0, [c.mask.shape[1] - 1, c.mask.shape[0] - 1])
    inside = c.mask[px[:, 1], px[:, 0]]
    at, what = at[inside], what[inside]
    at2, what2 = points(other, s.image)
    half, tolerance = c.half * s.scale, PLACE * 1.5 * room * s.per_unit + 0.3 * c.half * s.scale
    near = (np.abs(at2 - [s.u, s.v]) < tolerance + 1.2 * half).all(1)
    if len(at) < SAME_POINTS or near.sum() < SAME_POINTS:
        return 0
    a, b = ratio_matches(what @ what2[near].T, 0.8)
    a, b = a[:MAX_MATCHES], b[:MAX_MATCHES]
    return agreeing(at[a], at2[near][b], (c.u, c.v), (s.u, s.v), s.scale, tolerance, max(3.0, 0.1 * half))


def everything(photos: Photos) -> list[CutOut]:
    """Every cut-out of the scan, whatever object it belongs to."""
    if "_everything" not in photos.__dict__:
        photos._everything = [c for m in range(len(photos.table)) if (c := cut_out(photos, m))]
    return photos._everything


def colour(photos: Photos, c: CutOut) -> np.ndarray:
    """The cut-out's median colour, from a copy of the photo as small as the mask."""
    kept = photos.__dict__.setdefault("_colours", {})
    if c.index not in kept:
        h, w = c.mask.shape
        with PILImage.open(photos.images_dir / photos.snap.images[c.image].name) as im:
            im.draft("RGB", (w, h))
            pixels = np.asarray(im.convert("RGB").resize((w, h)), np.float32)[c.mask] / 255
        kept[c.index] = np.median(photos.relight(pixels) if photos.relight else pixels, axis=0)
    return kept[c.index]


def neighbours(own: Photos, obj_id: int) -> list[np.ndarray]:
    """Where the scan has other things that look like this one. Of two pillows on a bed one was taken
    away: that the other one is still there proves nothing."""
    snap = own.snap
    things = list(zip(snap.objects, snap.emb)) + list(snap.unsure)
    this = next((e for o, e in things if o["id"] == obj_id), None)
    if this is None:
        return []
    return [np.array(o["center"]) for o, e in things if o["id"] != obj_id and this @ e >= RIVAL]


def another(other: Photos, o: CutOut, on_it: np.ndarray, rivals: list[np.ndarray]) -> bool:
    """Is this cut-out of the other scan closer to a neighbour's place than to the thing's own?"""
    if not rivals:
        return False
    im = other.snap.images[o.image]
    u, v, w = project(np.array([on_it, *rivals]), im, other.snap.cameras[im.camera_id])
    off = np.where(w > 0, np.hypot(u - o.u, v - o.v), np.inf)
    return bool(off[1:].min() < off[0])


def looks_alike(own: Photos, other: Photos, c: CutOut, seen: list[Sighting], room: float,
                on_it: np.ndarray, rivals: list[np.ndarray] = ()) -> bool:
    places = {s.image: s for s in seen}
    for o in everything(other):
        s = places.get(o.image)
        if s is None:
            continue
        size = c.side * s.scale
        if (np.hypot(o.u - s.u, o.v - s.v) < PLACE * room * s.per_unit + PLACE_OWN * size
                and 1 / AS_BIG < o.side / size < AS_BIG
                and own.embeddings[c.index] @ other.embeddings[o.index] >= LOOKS_ALIKE
                and np.abs(colour(own, c) - colour(other, o)).mean() <= SAME_COLOUR
                and not another(other, o, on_it, rivals)):
            return True
    return False


def recognised(own: Photos, other: Photos, obj_id: int, on_it: np.ndarray, room: float) -> str | None:
    """How the other scan's photos show the thing still in its place: "details", "cut-out" or None."""
    rivals = neighbours(own, obj_id)
    for c in cut_outs(own, obj_id):
        seen = sightings(own, other, c, on_it)
        if looks_alike(own, other, c, seen, room, on_it, rivals):
            return "cut-out"
        if any(same_details(own, other, c, s, room) >= SAME_POINTS for s in seen[:PHOTOS_EACH]):
            return "details"
    return None


def seen_from_there(own: Photos, other: Photos, obj_id: int, on_it: np.ndarray) -> int:
    """How many photos of the other scan look at the thing's place from about the same side."""
    return len({s.image for c in cut_outs(own, obj_id) for s in sightings(own, other, c, on_it, SAME_SIDE)})


def whole(c: CutOut) -> bool:
    """Is all of it in the picture, not cut off at the edge?"""
    m = c.mask
    return not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def doubt(own: Photos, other: Photos, obj_id: int, on_it: np.ndarray, room: float, scores: list[float]) -> str | None:
    """Why this thing's change is not certain, in words for the person who reads the list; None if the
    photos of both scans back it. `scores` are photo_check.compare_photos()'s.

    Two builds of the first real room gave 51 entries, checked by eye: 30 real, 12 false, 9 that can't
    be told. This doubts 10 of the false ones, and 8 of the real ones."""
    cuts = cut_outs(own, obj_id)
    if len(cuts) < 2:
        return "seen clearly in only one photo"
    if not any(whole(c) for c in cuts):
        return "always cut off at the edge of the photo"
    if len(scores) < 2:
        return "the other video hardly shows this spot from the same side"
    if np.median(scores) < CLEARLY_OTHER:
        return "the spot looks much the same in both videos"
    if any(same_details(own, other, c, s, room) >= A_TRACE
           for c in cuts for s in sightings(own, other, c, on_it)[:PHOTOS_EACH]):
        return "something like it still shows in the other video"
    return None
