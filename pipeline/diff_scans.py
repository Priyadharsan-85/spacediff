"""Diff two indexed snapshots of the same room: what moved, what was added, what was removed.

  1. align     B onto A (align.py), unless diff/<before>/align.json already exists
  2. match     objects of A and B by meaning (SigLIP) with place as a tie-breaker (Hungarian)
  3. classify  matched + far apart -> moved candidate; unmatched -> removed / added candidate
  4. verify    ask the space itself: is the old spot really empty now, was the new spot empty
               before (same-colour splats nearby?), and did the other scan's cameras even look
               there? Segmentation misses and mismatched floor tiles die here.
  5. look      at what indexing was unsure of (a vase that two photos show): it counts if it is
     again     clearly gone or new, and no other change explains that

  uv run pipeline/diff_scans.py --before test_before --after test_after_scrambled --debug

Writes data/scans/<after>/diff/<before>/diff.json (everything in A's coordinates).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Every thread for matrix maths reserves memory, whether it is used or not.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
from colmap_io import Camera, Image, project, read_model  # noqa: E402
from scramble_scan import transform_cameras  # noqa: E402
from sim3 import Sim3, box_corners, transform_box  # noqa: E402
from colour_match import ColourMap  # noqa: E402
from grouping import reach  # noqa: E402
from labels import STRUCTURE_LABELS  # noqa: E402
from photo_check import Photos, compare_photos, still_there  # noqa: E402
from recognise import doubt, recognised, seen_from_there  # noqa: E402
from splat_io import read_ply_vertices, splat_colors  # noqa: E402

SCANS_DIR = al.SCANS_DIR
NO = 1e3  # cost of a forbidden pairing
SAME_PLACE_SIM = 0.75  # enough likeness for something of about the same size and colour at the same spot
# ... where size and colour may differ more: the few splats of a small thing come out differently
# every time a room is trained (a carton that nobody touched: 1.9 times the size, colour 0.30 off)
SAME_PLACE_SIZE, SAME_PLACE_COLOUR = 3.0, 0.35
MOVED_SIZE = 1.6  # the same thing somewhere else is at most this many times as big
UNSURE_EMPTY = 0.7  # something that may be no object has to be gone or new more clearly than others
TWIN, TWIN_SIZE = 0.95, 1.35  # as alike as this and at most this many times as big: just like it
A_PATTERN = 4     # with this many things just like it in the room it may be printed on something


@dataclass
class Snapshot:
    name: str
    objects: list[dict]           # non-structure objects, coordinates in A's frame
    emb: np.ndarray               # (K, D) object embeddings, unit length
    splat_xyz: np.ndarray         # all splats (A's frame), same order as scene.ply
    splat_rgb: np.ndarray
    splat_obj: np.ndarray         # object id per splat (-1 none)
    cameras: dict[int, Camera] | None
    images: dict[int, Image] | None
    unsure: list[tuple[dict, np.ndarray]] = field(default_factory=list)  # may be objects: (object, embedding)
    specks: dict[int, list[int]] = field(default_factory=dict)  # splats of those that only single photos show

    @classmethod
    def load(cls, name: str, T: Sim3 | None = None, min_views: int = 3) -> "Snapshot":
        d = SCANS_DIR / name
        sem = d / "semantic"
        if not (sem / "objects.json").exists():
            raise SystemExit(f"'{name}' is not indexed: uv run pipeline/index_scan.py --name {name}")
        T = T or Sim3()
        objs = json.loads((sem / "objects.json").read_text())["objects"]
        E = np.load(sem / "object_embeddings.npy")
        keep, unsure_of = sort_out(objs, min_views)

        def placed(o: dict) -> dict:
            o = dict(o)
            lo, hi = transform_box(T, o["bbox_min"], o["bbox_max"])
            o.update(center=T.apply(np.array(o["center"])).tolist(), bbox_min=lo.tolist(), bbox_max=hi.tolist())
            o.pop("masks", None)
            o.pop("splats", None)
            return o

        objects = [placed(objs[i]) for i in keep]
        unsure = [(placed(objs[i]), E[i]) for i in unsure_of]
        v = read_ply_vertices(d / "scene.ply")
        xyz = T.apply(np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64))
        cams = imgs = None
        if (d / "colmap" / "sparse" / "0" / "images.bin").exists():
            cams, imgs = read_model(d / "colmap" / "sparse" / "0")
            imgs = transform_cameras(imgs, T)
        return cls(name, objects, E[keep], xyz, splat_colors(v), np.load(sem / "splat_object_ids.npy"), cams, imgs,
                   unsure, {o["id"]: o["splats"] for o in objs if "splats" in o})

    def object_splats(self, obj_id: int) -> tuple[np.ndarray, np.ndarray]:
        m = self.specks.get(obj_id)
        if m is None:
            m = self.splat_obj == obj_id
        return self.splat_xyz[m], self.splat_rgb[m]

    def colours(self) -> np.ndarray:
        """Median splat colour per object: plain geometry-side truth, unlike a crop embedding."""
        return np.array([np.median(self.object_splats(o["id"])[1], axis=0) for o in self.objects])

    def views_of(self, point: np.ndarray) -> int:
        """How many of this snapshot's cameras had `point` in front of them and inside the image."""
        if self.images is None:
            return -1  # unknown (no camera poses)
        n = 0
        for img in self.images.values():
            cam = self.cameras[img.camera_id]
            u, v, z = project(point[None, :], img, cam)
            n += bool(z[0] > 0 and 0 <= u[0] < cam.width and 0 <= v[0] < cam.height)
        return n


def sort_out(objs: list[dict], min_views: int) -> tuple[list[int], list[int]]:
    """Which objects are compared one by one, and which only get a second look: those that indexing was
    unsure of, and those that fewer than `min_views` photos show. (Between the two a pillow of 1,857
    splats that two photos show was not looked at at all, and nobody was told that it was gone.)"""
    things = [i for i, o in enumerate(objs)  # labels too: scans indexed before the label rule
              if not o["structure"] and o["label"] not in STRUCTURE_LABELS]
    sure = [i for i in things if objs[i]["num_views"] >= min_views]
    rest = set(things) - set(sure) | {i for i, o in enumerate(objs) if o.get("unsure")}
    return sure, sorted(rest - set(sure))


def presence(xyz: np.ndarray, rgb: np.ndarray, tree: cKDTree, other_rgb: np.ndarray,
             radius: float, max_rgb: float = 0.2) -> float:
    """Share of these splats that still have a same-coloured splat within `radius` in the other scan."""
    if len(xyz) == 0:
        return 0.0
    d, idx = tree.query(xyz, distance_upper_bound=radius)
    ok = np.isfinite(d)
    same = np.zeros(len(xyz), bool)
    same[ok] = np.abs(other_rgb[idx[ok]] - rgb[ok]).max(axis=1) <= max_rgb
    return float(same.mean())


def pair_up(sim: np.ndarray, dist: np.ndarray, allowed: np.ndarray, still: np.ndarray, room: float,
            min_sim: float, place_weight: float, unlike: np.ndarray | float = 0.0) -> list[tuple[int, int]]:
    """Which object of the first scan is which of the second.

    What stayed in its place is settled first: something alike at the same spot is the same thing.
    Pairing everything at once goes wrong with several plain white things in a room: a pillow that is
    gone was paired with a shoe that never moved, and the shoe with a new bowl. The best fit goes
    first: with the lowest sum a rug was no longer itself but the stool beside it, and the stool the
    rug, because that made two pairs and not one. Then the rest is
    paired by meaning, with `unlike` (size and colour) and the distance to break ties.

      sim      likeness (cosine), first scan x second scan     dist   distance between the centres
      allowed  size and colour agree
      still    close enough to not have moved, with a size and colour that agree roughly"""
    pairs: list[tuple[int, int]] = []
    left = np.ones_like(allowed)
    stayed = np.where(still & (sim >= min(SAME_PLACE_SIM, min_sim)), dist / room + (1 - sim), NO)
    meant = np.where(allowed & (sim >= min_sim), (1 - sim) + unlike + place_weight * np.minimum(dist / room, 1), NO)
    for i, j in zip(*np.unravel_index(np.argsort(stayed, axis=None, kind="stable"), stayed.shape)):
        if left[i, j] and stayed[i, j] < NO:
            pairs.append((int(i), int(j)))
            left[i, :] = left[:, j] = False
    meant = np.where(left, meant, NO)
    pairs += [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(meant)) if meant[i, j] < NO]
    return sorted(pairs)


def unlikeness(ratio: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """What a difference in size and colour costs when pairing. Without it a cup was paired with a
    new bottle nearby instead of with itself across the room, which fits better in every way."""
    return 0.2 * (np.log(ratio) + colour)


def explained(o: dict, own: list, covering: np.ndarray) -> bool:
    """Is this piece gone (or new) only because of another change? A new box covers the floor it
    stands on, and a stool that went may have left a loose piece of itself.

      own       boxes of the changed things in the piece's own scan
      covering  for each of its splats: is what is there in the other scan a changed thing?"""
    return bool(np.mean(covering) >= 0.5) or any(box_gap([o["center"], o["center"]], b) == 0 for b in own)


def twins(S: Snapshot, obj_id: int) -> int:
    """How many other things of the scan look just like this one and are as big. The circles printed on
    a bed sheet came out as balls: where a pillow had covered some, they were new, with six more of the
    same around them (likeness 0.96 to 0.99). A remote control on that bed had none (0.88)."""
    things = list(zip(S.objects, S.emb)) + S.unsure
    this = next((e for o, e in things if o["id"] == obj_id), None)
    if this is None:
        return 0
    big = reach(S.object_splats(obj_id)[0])
    return sum(o["id"] != obj_id and float(this @ e) >= TWIN
               and 1 / TWIN_SIZE <= reach(S.object_splats(o["id"])[0]) / max(big, 1e-9) <= TWIN_SIZE for o, e in things)


def uncovered(c: dict, changes: list[dict]) -> bool:
    """Is this new just where something was taken away (or gone where something was put)? Then it may
    have been there all along, hidden: the bed sheet under a pillow."""
    here, there = ("after", "before") if c["type"] == "added" else ("before", "after")
    if c["type"] not in ("added", "removed"):
        return False
    at = c["center"]
    return any(o is not c and f"bbox_{there}" in o and o["type"] != "not_scanned"
               and box_gap([at, at], o[f"bbox_{there}"]) == 0 for o in changes)


def size_of(o: dict) -> float:
    return float(np.linalg.norm(np.array(o["bbox_max"]) - np.array(o["bbox_min"])))


def box(o: dict) -> list[list[float]]:
    return [np.round(o["bbox_min"], 4).tolist(), np.round(o["bbox_max"], 4).tolist()]


def box_gap(a: list, b: list) -> float:
    """Largest per-axis gap between two boxes (0 if they touch or overlap)."""
    (alo, ahi), (blo, bhi) = np.array(a), np.array(b)
    return float(np.max(np.maximum(0, np.maximum(blo - ahi, alo - bhi))))


def merge_fragments(changes: list[dict], room: float, gap: float = 0.05) -> list[dict]:
    """A noisy reconstruction splits one object into pieces (a ball plus a patch of floor under
    it that caught the ball's label), and each piece is then 'removed' on its own. Same type,
    same label and boxes within `gap` x room of each other: one change, reported with the
    biggest piece's box (most splats; box volume if unknown) and the highest confidence."""
    out, merged = [], set()
    for i, c in enumerate(changes):
        if i in merged or c["type"] == "moved":
            if i not in merged:
                out.append(c)
            continue
        key = "bbox_before" if "bbox_before" in c else "bbox_after"
        group, frontier = [i], [i]
        while frontier:  # everything chained to c through nearby boxes
            k = frontier.pop()
            for j, d in enumerate(changes):
                if j in group or j in merged or d["type"] != c["type"] or d["label"] != c["label"]:
                    continue
                if box_gap(changes[k][key], d[key]) <= gap * room:
                    group.append(j)
                    frontier.append(j)
        merged.update(group)
        vol = lambda b: float(np.prod(np.subtract(b[1], b[0])))
        main = dict(max((changes[j] for j in group), key=lambda d: (d.get("splats", 0), vol(d[key]))))
        if len(group) > 1:
            main["confidence"] = max(changes[j]["confidence"] for j in group)
            main["fragments"] = len(group)
        out.append(main)
    return out


def metres_per_unit(before: str, after: str, T: Sim3) -> float | None:
    """Real-world scale of the before frame (where diff.json's numbers live). If only the after
    scan is calibrated, carry it over: a length L in A units is L / s in B units."""
    def meta(n):
        p = SCANS_DIR / n / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {}
    if meta(before).get("metres_per_unit"):
        return meta(before)["metres_per_unit"]
    mpu_b = meta(after).get("metres_per_unit")
    return mpu_b / T.s if mpu_b else None


def second_look(A: Snapshot, B: Snapshot, changes: list[dict], treeA: cKDTree, treeB: cKDTree, gone, new, seen,
                args, room: float) -> list[dict]:
    """Add the changes of things that indexing was unsure of. One that is gone here and one that is
    new there may be the same thing, moved; so may one of them and a change already found. What was
    paired before is up for discussion again: a cup went with a new bottle, because the cup itself, on
    a cabinet across the room, was one of the unsure ones."""
    ids = {side: [c[f"id_{side}"] for c in changes if f"id_{side}" in c] for side in ("before", "after")}
    sides = []
    for S, other, tree, empty, views, side, away, kind in (
            (A, B, treeB, gone, lambda o: seen("A", "B", o), "before", "after", "removed"),
            (B, A, treeA, new, lambda o: seen("B", "A", o), "after", "before", "added")):
        known = {o["id"]: (o, e) for o, e in zip(S.objects, S.emb)}
        found = [(c, *known[c[f"id_{side}"]]) for c in changes if c["type"] == kind]
        for c in changes:
            if c["type"] == "moved":  # each end of it, as if it were a change of its own
                o, e = known[c[f"id_{side}"]]
                n = views(o)
                found.append(({"type": "not_scanned" if 0 <= n < args.min_seen else kind, "label": o["label"],
                               f"id_{side}": o["id"], f"bbox_{side}": c[f"bbox_{side}"],
                               "center": np.round(o["center"], 4).tolist(), f"seen_by_{away}": n,
                               "splats": int((S.splat_obj == o["id"]).sum()), "confidence": round(empty(o), 3)}, o, e))
        own = [c[f"bbox_{side}"] for c in changes if f"bbox_{side}" in c]
        for o, e in S.unsure:
            conf = empty(o)
            if conf < UNSURE_EMPTY:
                continue
            n = views(o)
            covering = np.isin(other.splat_obj[tree.query(S.object_splats(o["id"])[0])[1]], ids[away])
            if 0 <= n < args.min_seen or explained(o, own, covering):
                continue
            found.append(({"type": kind, "label": o["label"], f"id_{side}": o["id"], f"bbox_{side}": box(o),
                           "center": np.round(o["center"], 4).tolist(), f"seen_by_{away}": n,
                           "splats": o["num_splats"], "confidence": round(conf, 3), "unsure": True}, o, e))
        sides.append(found)
    went, came = sides
    out = [c for c in changes if c["type"] not in ("removed", "added", "moved")]
    before_now = {(c["id_before"], c["id_after"]): c for c in changes if c["type"] == "moved"}
    taken_a, taken_b = set(), set()
    if went and came:
        sim = np.array([[float(a[2] @ b[2]) for b in came] for a in went])
        size, colour = ([[f(S.object_splats(o["id"])) for _, o, _ in side] for S, side in ((A, went), (B, came))]
                        for f in (lambda s: reach(s[0]), lambda s: np.median(s[1], axis=0)))
        ratio = np.array([[max(a / b, b / a) for b in size[1]] for a in size[0]])
        differ = np.array([[np.abs(a - b).max() for b in colour[1]] for a in colour[0]])
        unsure = np.array([["unsure" in a[0] or "unsure" in b[0] for b in came] for a in went])
        dist = cdist([a[1]["center"] for a in went], [b[1]["center"] for b in came])
        paired = np.array([[(a[1]["id"], b[1]["id"]) in before_now for b in came] for a in went])
        allowed = paired | unsure & (ratio <= MOVED_SIZE) & (differ <= args.max_colour)
        for i, j in pair_up(sim, dist, allowed, np.zeros_like(allowed), room, args.min_sim, args.place_weight,
                            unlikeness(ratio, differ)):
            (a, oa, _), (b, ob, _) = went[i], came[j]
            taken_a.add(i), taken_b.add(j)
            if (oa["id"], ob["id"]) in before_now:
                out.append(before_now[oa["id"], ob["id"]])
                continue
            out.append({"type": "moved", "label": (b if "unsure" in a else a)["label"],
                        "id_before": oa["id"], "id_after": ob["id"], "from": a["center"], "to": b["center"],
                        "distance": round(float(dist[i, j]), 4), "bbox_before": a["bbox_before"],
                        "bbox_after": b["bbox_after"], "similarity": round(float(sim[i, j]), 3),
                        "confidence": round(float(sim[i, j]) * min(a["confidence"], b["confidence"]), 3),
                        "unsure": True})
    return (out + [c for i, (c, _, _) in enumerate(went) if i not in taken_a]
            + [c for j, (c, _, _) in enumerate(came) if j not in taken_b])


def diff(before: str, after: str, args, log=print) -> dict:
    out = al.diff_dir(before, after)
    if args.realign or not (out / "align.json").exists():
        al.run(before, after, debug=args.debug, log=log)
    align_info = json.loads((out / "align.json").read_text())
    T = Sim3.from_json(align_info["after_to_before"])
    relight = ColourMap.from_json(align_info.get("colour_map"))  # identity for old align.json
    room = align_info["room_size"]

    A = Snapshot.load(before, min_views=args.min_views)
    B = Snapshot.load(after, T, min_views=args.min_views)
    B.splat_rgb = relight(B.splat_rgb)  # B's colours as if lit like A, before any colour test
    treeA, treeB = cKDTree(A.splat_xyz), cKDTree(B.splat_xyz)
    radius = args.radius * room

    # ---- match: meaning first, place breaks ties; never pair different sizes or colours.
    # Whole-object SigLIP embeddings of small things on a plain floor are all alike (0.83-0.95
    # between DIFFERENT objects in the synthetic room, 0.997 for the same one), so the splats'
    # own colour is the second gate.
    cA = np.array([o["center"] for o in A.objects])
    cB = np.array([o["center"] for o in B.objects])
    sim = A.emb @ B.emb.T
    sA = np.array([size_of(o) for o in A.objects])
    sB = np.array([size_of(o) for o in B.objects])
    rA, rB = (np.array([reach(s.object_splats(o["id"])[0]) for o in s.objects]) for s in (A, B))
    ratio = np.maximum(rA[:, None] / rB[None, :], rB[None, :] / rA[:, None])
    colour_diff = np.abs(A.colours()[:, None, :] - B.colours()[None, :, :]).max(axis=2)
    dist = cdist(cA, cB)
    still = dist <= np.maximum(args.move_size * np.maximum(sA[:, None], sB[None, :]) / 2, args.move_room * room)
    alike = (ratio <= SAME_PLACE_SIZE) & (colour_diff <= SAME_PLACE_COLOUR)
    pairs = pair_up(sim, dist, (ratio <= MOVED_SIZE) & (colour_diff <= args.max_colour), still & alike, room,
                    args.min_sim, args.place_weight, unlikeness(ratio, colour_diff))

    try:
        photos = {"A": Photos(SCANS_DIR / before, A), "B": Photos(SCANS_DIR / after, B, relight)} if A.images and B.images else None
    except OSError:
        photos = None  # the splats have to do

    compared: dict[tuple[str, int], list[float]] = {}

    def pixels(side: str, other: str, obj_id: int, on_it: np.ndarray) -> list[float]:
        if (side, obj_id) not in compared:
            compared[side, obj_id] = compare_photos(photos[side], photos[other], obj_id, on_it)
        return compared[side, obj_id]

    def in_photos(side: str, other: str, o: dict, xyz: np.ndarray) -> bool:
        """Do the other scan's photos still show it there?"""
        if photos is None or not len(xyz):
            return False
        own, others, on_it = photos[side], photos[other], np.median(xyz, axis=0)
        try:
            return (still_there(pixels(side, other, o["id"], on_it))
                    or recognised(own, others, o["id"], on_it, room) is not None)
        except OSError:  # photos deleted to save space
            return False

    def seen(side: str, other: str, o: dict) -> int:
        """How many of the other scan's cameras could tell if it is there; -1: unknown."""
        S, away = (A, B) if side == "A" else (B, A)
        n, xyz = away.views_of(np.array(o["center"])), S.object_splats(o["id"])[0]
        if n <= 0 or photos is None or not len(xyz) or not photos[side].masks_of.get(o["id"]):
            return n
        try:
            return min(n, seen_from_there(photos[side], photos[other], o["id"], np.median(xyz, axis=0)))
        except OSError:
            return n

    def doubt_about(c: dict) -> str | None:
        """Why a change is only a maybe. What moved was seen twice: one side with good photos will do."""
        found = []
        if any(key in c and twins(S, c[key]) >= A_PATTERN for S, key in ((A, "id_before"), (B, "id_after"))):
            return "there are many just like it around it, as in a printed pattern"
        if uncovered(c, changes) and any(key in c and twins(S, c[key]) for S, key in ((A, "id_before"), (B, "id_after"))):
            return ("it lies where something was " + ("taken away" if c["type"] == "added" else "put")
                    + " and looks just like a piece beside it")
        for side, other, S, key in (("A", "B", A, "id_before"), ("B", "A", B, "id_after")):
            if photos is None or key not in c or not photos[side].masks_of.get(c[key]):
                continue
            xyz = S.object_splats(c[key])[0]
            if not len(xyz):
                continue
            on_it = np.median(xyz, axis=0)
            try:
                found.append(doubt(photos[side], photos[other], c[key], on_it, room, pixels(side, other, c[key], on_it)))
            except OSError:  # photos deleted to save space
                continue
        return None if None in found or not found else found[0]

    def gone_from_B(o):   # 1 = nothing like it at that spot in B any more
        xyz, rgb = A.object_splats(o["id"])
        empty = 1 - presence(xyz, rgb, treeB, B.splat_rgb, radius)
        return 0.0 if empty >= args.empty and in_photos("A", "B", o, xyz) else empty

    def new_in_B(o):      # 1 = nothing like it was at that spot in A
        xyz, rgb = B.object_splats(o["id"])
        empty = 1 - presence(xyz, rgb, treeA, A.splat_rgb, radius)
        return 0.0 if empty >= args.empty and in_photos("B", "A", o, xyz) else empty

    changes, unchanged, rejected, same = [], 0, [], []
    for i, j in pairs:
        a, b = A.objects[i], B.objects[j]
        if still[i, j]:
            unchanged += 1
            same.append((i, j))
            continue
        old_empty, new_empty = gone_from_B(a), new_in_B(b)
        conf = float(sim[i, j]) * min(old_empty, new_empty)
        if min(old_empty, new_empty) < args.empty:
            rejected.append(f"moved? {a['label']} #{a['id']}->#{b['id']} (old spot empty {old_empty:.2f}, "
                            f"new spot empty {new_empty:.2f})")
            continue  # two different things after all: each is judged by itself below
        same.append((i, j))
        changes.append({"type": "moved", "label": a["label"], "id_before": a["id"], "id_after": b["id"],
                        "from": np.round(cA[i], 4).tolist(), "to": np.round(cB[j], 4).tolist(),
                        "distance": round(float(dist[i, j]), 4), "bbox_before": box(a), "bbox_after": box(b),
                        "similarity": round(float(sim[i, j]), 3), "confidence": round(conf, 3)})

    matched_A, matched_B = {i for i, _ in same}, {j for _, j in same}
    for i, a in enumerate(A.objects):
        if i in matched_A:
            continue
        empty = gone_from_B(a)
        if empty < args.empty:
            rejected.append(f"removed? {a['label']} #{a['id']} (spot empty {empty:.2f}: still there, SAM missed it)")
            continue
        views = seen("A", "B", a)
        kind = "not_scanned" if 0 <= views < args.min_seen else "removed"
        changes.append({"type": kind, "label": a["label"], "id_before": a["id"], "bbox_before": box(a),
                        "center": np.round(cA[i], 4).tolist(), "seen_by_after": views,
                        "splats": int((A.splat_obj == a["id"]).sum()),
                        "confidence": round(empty, 3)})

    for j, b in enumerate(B.objects):
        if j in matched_B:
            continue
        empty = new_in_B(b)
        if empty < args.empty:
            rejected.append(f"added? {b['label']} #{b['id']} (spot empty before {1 - empty:.2f}: was already there)")
            continue
        views = seen("B", "A", b)
        kind = "not_scanned" if 0 <= views < args.min_seen else "added"
        changes.append({"type": kind, "label": b["label"], "id_after": b["id"], "bbox_after": box(b),
                        "center": np.round(cB[j], 4).tolist(), "seen_by_before": views,
                        "splats": int((B.splat_obj == b["id"]).sum()),
                        "confidence": round(empty, 3)})

    changes = second_look(A, B, changes, treeA, treeB, gone_from_B, new_in_B, seen, args, room)
    changes = merge_fragments(changes, room)
    order = {"moved": 0, "removed": 1, "added": 2, "not_scanned": 3}
    for c in changes:
        why = doubt_about(c) if c["type"] != "not_scanned" else None
        if why:
            c["doubt"] = why
    changes.sort(key=lambda c: (c["type"] == "not_scanned", "doubt" in c, order[c["type"]], -c["confidence"]))
    result = {
        "before": before, "after": after,
        "align": {k: align_info.get(k) for k in ("method", "fitness", "colour_agreement", "room_size",
                                                  "colour_shift", "colour_map", "overlap", "ambiguous",
                                                  "object_agreement")}
                 | {"after_to_before": align_info["after_to_before"]},
        "metres_per_unit": metres_per_unit(before, after, T),
        "objects": {"before": len(A.objects), "after": len(B.objects), "matched": len(same), "unchanged": unchanged},
        "changes": changes,
        # every object pair judged to be the same thing (moved or not): history.py chains these
        "matches": [[A.objects[i]["id"], B.objects[j]["id"]] for i, j in same]
                   + [[c["id_before"], c["id_after"]] for c in changes if c["type"] == "moved" and "unsure" in c],
        "rejected": rejected,
    }
    (out / "diff.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.debug:
        plan_view(out / "debug" / "changes.png", A, changes)
    return result


# ---------------------------------------------------------------- top-down debug map

def up_axis(snap: Snapshot) -> np.ndarray:
    """Gravity guess: phones are held upright, so the cameras' 'image down' axes average to down."""
    if snap.images:
        down = np.mean([img.R.T @ np.array([0.0, 1.0, 0.0]) for img in snap.images.values()], axis=0)
        return -down / np.linalg.norm(down)
    x = snap.splat_xyz - snap.splat_xyz.mean(0)
    return np.linalg.eigh(x.T @ x)[1][:, 0]


def footprints(name: str, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every splat's shadow on the plane of `axes` (2 x 3): a 2 x 2 matrix that turns the unit circle
    into its outline (1.5 sigma), and its opacity. Trained scans have few but large splats, so drawing
    them as dots would leave the floor empty."""
    v = read_ply_vertices(SCANS_DIR / name / "scene.ply")
    q = np.stack([v[f"rot_{k}"] for k in range(4)], axis=1).astype(float)
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-9)).T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)
    sigma = np.exp(np.stack([v[f"scale_{k}"] for k in range(3)], axis=1).astype(float))
    M = axes @ (R * sigma[:, None, :])  # 2 x 3 per splat
    values, vectors = np.linalg.eigh(M @ M.transpose(0, 2, 1))
    return vectors * (1.5 * np.sqrt(values.clip(0)))[:, None, :], 1 / (1 + np.exp(-v["opacity"].astype(float)))


def plan_view(path: Path, A: Snapshot, changes: list[dict], size: int = 720, corners=None) -> None:
    """The room from above in its own colours, with the changes marked. `corners(change, side)` may
    give better boxes than the diff's (report.py has ones that fit)."""
    from PIL import Image as PILImage, ImageDraw, ImageFont
    from scipy.spatial import ConvexHull

    up = up_axis(A)
    keep = np.ones(len(A.splat_xyz), bool)
    if A.images:  # nothing above the phone: a ceiling would hide the room
        keep = A.splat_xyz @ up <= max(im.center @ up for im in A.images.values())
    xyz, rgb = A.splat_xyz[keep], A.splat_rgb[keep]
    x = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, up)  # down in the picture: the other way round, the map would be a mirror image
    best = None
    for a in np.radians(range(0, 90, 3)):  # turned so that the walls run along the picture's edges
        axes = np.stack([np.cos(a) * x + np.sin(a) * y, np.cos(a) * y - np.sin(a) * x])
        lo, hi = np.percentile(xyz @ axes.T, [1, 99], axis=0)
        if best is None or np.prod(hi - lo) < best[0]:
            best = np.prod(hi - lo), axes, lo, hi
    _, axes, lo, hi = best
    span, mid = (hi - lo).max() * 1.12, (lo + hi) / 2

    def px(points):
        return ((np.asarray(points) @ axes.T - mid) / span + 0.5) * size

    im = PILImage.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im)
    shape, opacity = (a[keep] for a in footprints(A.name, axes))
    flat = xyz @ axes.T
    inside = np.all((flat > lo - 0.01 * span) & (flat < hi + 0.01 * span), axis=1)
    solid = np.flatnonzero(inside & (opacity > 0.15) & (np.abs(shape).max(axis=(1, 2)) < span / 3))  # no haze
    sub = np.random.default_rng(0).choice(solid, min(len(solid), 60000), replace=False)
    big = np.abs(shape[sub]).max(axis=(1, 2)) > span / 14  # walls and haze: never on top of the room
    sub = sub[np.lexsort((xyz[sub] @ up, ~big))]  # what is higher covers what is lower
    turn = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    ring = np.stack([np.cos(turn), np.sin(turn)])
    outlines = px(xyz[sub])[:, :, None] + (shape[sub] @ ring) / span * size + 0.6 * ring  # at least a pixel wide
    pale = ((np.clip(rgb[sub], 0, 1) * 0.72 + 0.28) * 255).astype(int)
    for o, c in zip(outlines, pale):
        d.polygon([tuple(k) for k in o.T], fill=tuple(int(k) for k in c))
    # as in the viewer's list of changes (viewer/src/tokens.css)
    colours = {"moved": (143, 86, 0), "removed": (189, 49, 40), "added": (23, 119, 74), "not_scanned": (81, 96, 91)}
    font = ImageFont.load_default(size=size / 26)

    def outline(c, side, col):
        p3 = corners(c, side) if corners else None
        if p3 is None and f"bbox_{side}" in c:
            p3 = box_corners(*c[f"bbox_{side}"])
        if p3 is not None:
            q = px(p3)
            ring = [tuple(q[k]) for k in ConvexHull(q).vertices]
            d.line(ring + ring[:2], fill=(255, 255, 255), width=9, joint="curve")
            d.line(ring + ring[:2], fill=col, width=5, joint="curve")
            return q[:, 1].max()

    bottoms = []
    for c in changes:
        bottoms.append([outline(c, side, colours[c["type"]]) for side in ("before", "after")])
        if c["type"] == "moved":
            a, b = px(c["from"]), px(c["to"])
            d.line([tuple(a), tuple(b)], fill=colours["moved"], width=5)
            d.ellipse([*(b - 9), *(b + 9)], fill=colours["moved"])
    taken = []
    for c, (b0, b1) in zip(changes, bottoms):  # names on top of all boxes, under the object's own
        u, v = px(c.get("to") or c.get("center"))
        v = b1 or b0 or v
        text = c["label"] + ("?" if c["type"] == "not_scanned" else "")
        w = d.textlength(text, font=font)
        u, v = min(max(6, u - w / 2), size - w - 6), min(max(6, v + size / 60), size - size / 18)
        while any(abs(v - v2) < size / 24 and u < u2 + w2 and u2 < u + w for u2, v2, w2 in taken):
            v += size / 24  # below a name that is already there
        taken.append((u, v, w))
        d.text((u, v), text,
               fill=colours[c["type"]], font=font, stroke_width=4, stroke_fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def describe(c: dict, mpu: float | None) -> str:
    unit = (lambda x: f"{x * mpu:.2f} m") if mpu else (lambda x: f"{x:.2f} units")
    maybe = f"  maybe: {c['doubt']}" if "doubt" in c else ""
    if c["type"] == "moved":
        return f"↗ {c['label']} moved {unit(c['distance'])}  (confidence {c['confidence']:.2f}){maybe}"
    sign = {"removed": "−", "added": "+", "not_scanned": "?"}[c["type"]]
    word = {"removed": "removed", "added": "added", "not_scanned": "not scanned in the other snapshot"}[c["type"]]
    return f"{sign} {c['label']} {word}  (confidence {c['confidence']:.2f}){maybe}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--realign", action="store_true", help="recompute the alignment")
    p.add_argument("--debug", action="store_true", help="aligned.ply + top-down changes.png")
    g = p.add_argument_group("matching / verification")
    g.add_argument("--min-views", type=int, default=3, help="ignore objects seen in fewer keyframes")
    g.add_argument("--min-sim", type=float, default=0.9, help="never pair objects less similar than this")
    g.add_argument("--max-colour", type=float, default=0.25, help="never pair objects whose median colours differ more")
    g.add_argument("--place-weight", type=float, default=0.2, help="how much distance matters when pairing")
    g.add_argument("--move-size", type=float, default=1.0, help="moved if centres differ by > this x half the object size")
    g.add_argument("--move-room", type=float, default=0.03, help="...and by > this share of the room size")
    g.add_argument("--radius", type=float, default=0.015, help="'still there' search radius, share of room size")
    g.add_argument("--empty", type=float, default=0.6, help="a spot counts as empty above this share")
    g.add_argument("--min-seen", type=int, default=2, help="cameras that must have seen a spot")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # "↗" is not in the alphabet of a Windows log file

    r = diff(args.before, args.after, args)
    o = r["objects"]
    print(f"[diff] {r['before']} -> {r['after']}: {o['before']} vs {o['after']} objects, "
          f"{o['matched']} matched, {o['unchanged']} unchanged")
    for c in r["changes"]:
        print("   ", describe(c, r["metres_per_unit"]))
    if not r["changes"]:
        print("    no changes")
    if r["align"].get("ambiguous"):
        print("[diff] WARNING: the alignment is uncertain (another pose fits almost as well); "
              "treat these changes with care and rescan more of the room")
    print(f"[diff] {len(r['rejected'])} candidates rejected by the geometry check"
          f" -> {al.diff_dir(args.before, args.after) / 'diff.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
