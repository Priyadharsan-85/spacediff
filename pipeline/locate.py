"""Which room is this? Find the snapshot a new scan should be compared with, or say it is a new room.

  uv run pipeline/locate.py --scan friday_scan
  uv run pipeline/locate.py --scan friday_scan --among scan_kitchen scan_study
  uv run pipeline/locate.py --scan friday_scan --json

Three steps:

  1. shortlist  compare the objects' SigLIP embeddings: a room with a purple box and an orange
                ball is a poor candidate for a scan full of chairs (milliseconds per snapshot)
  2. photos     match points between the two scans' photos (photos.py). Many points that agree on
                one camera motion mean the same place, whatever furniture moved: that settles it
  3. layout     only if no photos match (say, a scan of one corner from another side): the objects
                must be alike, and the scan must align with the snapshot (as in diff_scans.py)

Objects and layout alone can't tell similar rooms apart on scans made from video: two different
rooms with a red cube each passed both. Alignment is built to forgive lighting, so its colour fix
will turn one room's grey floor into another's brown one. A scan that passes nothing is a new room.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
from labels import STRUCTURE_LABELS  # noqa: E402
from photos import matching_points  # noqa: E402

# Measured on two rooms, as synthetic scans and as scans trained from video. Two rooms are few:
# re-check on real ones.
MIN_POINTS = 40      # matching photo points: other room at most 25, same room mostly 60-360
PHOTO_SHORTLIST = 8  # snapshots whose photos are compared (about a second each)
MIN_ALIKE = 0.915    # object similarity to be aligned at all: other room up to 0.94, so not proof
MIN_FIT = 0.83       # share of the smaller scan within 1 % of room size of the other, once
                     # aligned: other room up to 0.81, a partial scan of the same room 0.86-1.00
SHORTLIST = 3        # snapshots that are aligned


@dataclass
class Candidate:
    name: str
    shortlist: float              # object-embedding similarity, 0..1
    fit: float | None = None      # alignment fitness (None: not verified)
    colour: float | None = None   # colour agreement after the lighting fix
    objects: float | None = None  # share of the furniture that lines up
    ambiguous: bool | None = None
    room: str | None = None       # the candidate's meta["room"], when known
    points: int | None = None     # matching photo points (None: not compared)

    def why(self) -> str:
        parts = [f"{self.points} matching photo points"] if self.points is not None else []
        parts.append(f"objects alike {self.shortlist:.3f}")
        return ", ".join(parts + ([f"layout fit {self.fit:.3f}"] if self.fit is not None else []))


def snapshots(exclude: str) -> list[str]:
    return sorted(p.name for p in al.SCANS_DIR.iterdir()
                  if p.name != exclude and (p / "scene.ply").exists() and (p / "semantic" / "objects.json").exists())


def embeddings(name: str) -> np.ndarray:
    d = al.SCANS_DIR / name / "semantic"
    objs = json.loads((d / "objects.json").read_text())["objects"]
    e = np.load(d / "object_embeddings.npy")
    keep = [i for i, o in enumerate(objs) if not o.get("structure") and o["label"] not in STRUCTURE_LABELS]
    e = e[keep] if keep else e
    return e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-9)


def object_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric best-match similarity of two sets of object embeddings: for every object, how
    close is the most similar object in the other scan, averaged both ways."""
    if not len(a) or not len(b):
        return 0.0
    c = a @ b.T
    return float(0.5 * (c.max(1).mean() + c.max(0).mean()))


def meta(name: str) -> dict:
    p = al.SCANS_DIR / name / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def remember(name: str, room: str) -> None:
    """Note in the snapshot's meta.json which room it shows (a name for the room: its first snapshot)."""
    p = al.SCANS_DIR / name / "meta.json"
    m = meta(name)
    if m.get("room") != room:
        m["room"] = room
        p.write_text(json.dumps(m, indent=2) + "\n")


def same_room(before: str, after: str) -> str:
    """Tag two snapshots the user compared as one room, and return its name. A room only one
    snapshot has joins the other's; two rooms that both have several snapshots are left alone
    (comparing two different rooms once, by mistake, should not merge them)."""
    a, b = meta(before).get("room"), meta(after).get("room")
    if a and b and a != b:
        everyone = [p.name for p in al.SCANS_DIR.iterdir() if p.is_dir()]
        size = {r: sum(meta(n).get("room") == r for n in everyone) for r in (a, b)}
        if min(size.values()) > 1:
            return a
        room = a if size[a] >= size[b] else b
    else:
        room = a or b or before
    remember(before, room)
    remember(after, room)
    return room


def verify(scan: str, cand: Candidate, cloud: al.Cloud) -> Candidate:
    C = al.Cloud.from_scan(cand.name)
    gravity = (al.Gravity.from_scan(cand.name, C), al.Gravity.from_scan(scan, cloud))
    _, st = al.align(C, cloud, seeds=2, log=lambda *a: None, gravity=gravity)
    cand.fit = st["fitness"]
    cand.colour = st["colour_agreement"]
    cand.objects = st.get("object_agreement")
    cand.ambiguous = bool(st.get("ambiguous"))
    return cand


def locate(scan: str, among: list[str] | None = None, shortlist: int = SHORTLIST,
           log=print) -> tuple[Candidate | None, list[Candidate]]:
    """Best matching snapshot (None: a new room) and every candidate, best first."""
    names = among or snapshots(scan)
    if not names:
        return None, []
    q = embeddings(scan)
    cands = sorted((Candidate(n, round(object_similarity(q, embeddings(n)), 4), room=meta(n).get("room"))
                    for n in names), key=lambda c: -c.shortlist)
    for c in cands[:PHOTO_SHORTLIST]:
        c.points = matching_points(scan, c.name)
        if c.points is not None:
            log(f"[locate]   {c.name:<32} {c.why()}")
    seen = sorted((c for c in cands if (c.points or 0) >= MIN_POINTS), key=lambda c: -c.points)
    if seen:
        return seen[0], seen + [c for c in cands if c not in seen]
    alike = [c for c in cands[:shortlist] if c.shortlist >= MIN_ALIKE]
    for c in cands[:shortlist]:
        if c not in alike:
            log(f"[locate]   {c.name:<32} objects alike {c.shortlist:.3f}   (too different, not aligned)")
    if alike:
        cloud = al.Cloud.from_scan(scan)
        for c in alike:
            verify(scan, c, cloud)
            log(f"[locate]   {c.name:<32} objects alike {c.shortlist:.3f}   layout fit {c.fit:.3f}"
                + ("  (alignment uncertain)" if c.ambiguous else ""))
    fits = sorted((c for c in alike if c.fit >= MIN_FIT), key=lambda c: (-c.fit, -c.shortlist))
    rest = [c for c in cands if c not in fits]
    return (fits[0] if fits else None), fits + rest


def previous(scan: str, match: Candidate) -> str:
    """The snapshot to diff against: the latest one of the matched room taken before this scan
    ("what changed since last time"), not just whichever fitted best."""
    room = match.room or match.name
    mine = meta(scan).get("created", "9999")
    same = [n for n in snapshots(scan) if (meta(n).get("room") or n) == room and meta(n).get("created", "") <= mine]
    return max(same, key=lambda n: meta(n).get("created", ""), default=match.name)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scan", required=True, help="the new snapshot (indexed)")
    p.add_argument("--among", nargs="+", help="only these snapshots (default: every indexed snapshot)")
    p.add_argument("--shortlist", type=int, default=SHORTLIST, help="how many to verify by alignment")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    best, cands = locate(args.scan, args.among, args.shortlist, log=(lambda *a: None) if args.json else print)
    if args.json:
        print(json.dumps({"scan": args.scan, "match": best.name if best else None,
                          "candidates": [asdict(c) for c in cands]}, indent=2))
        return 0
    if not cands:
        print(f"[locate] {args.scan}: no other indexed snapshots to compare with")
    elif best is None:
        print(f"[locate] {args.scan}: a new room (closest: {cands[0].name}, {cands[0].why()})")
    else:
        print(f"[locate] {args.scan} is the room of {best.name} ({best.why()})"
              + ("; the alignment is uncertain" if best.ambiguous else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
