"""Follow every object through many snapshots of one room.

A diff compares two scans. A history chains them: scan 1 -> 2 -> 3 -> ..., all expressed in the
first scan's coordinates, with each object followed as a *track* from scan to scan:

  uv run pipeline/history.py --name my_room --scans room_mon room_tue room_fri

Writes data/histories/<name>.json:

  scans   each snapshot, its date and the transform into the first one's frame
  steps   what changed between each consecutive pair (moved / removed / added)
  tracks  one per physical object: where it was in every scan (or absent), and its events

How tracks are built: each consecutive diff says which objects are the same thing (its
`matches`). Joining those links gives chains. A chain that ends with "removed" and a later one
that starts with "added" are joined too when they look like the same object (same label, very
similar meaning vector, similar size): the green ball that went away on Tuesday and came back on
Friday is one track with a gap, not two objects.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as al  # noqa: E402
import answers  # noqa: E402
import diff_scans as ds  # noqa: E402
from scan import SCANS_DIR, log  # noqa: E402
from sim3 import Sim3, transform_box  # noqa: E402

HISTORY_DIR = SCANS_DIR.parent / "histories"
MADE_BY = 2  # one more whenever build() gives something else: older timelines are then built again


def history_path(name: str) -> Path:
    return HISTORY_DIR / f"{name}.json"


def _marks(before: str, after: str) -> int:
    """When somebody last said which changes are right (0: never, or all of it was taken back)."""
    p = al.diff_dir(before, after) / "answers.json"
    return p.stat().st_mtime_ns if p.exists() else 0


def one_name(labels: list[str]) -> str:
    """What to call a thing that its snapshots call by different names: the most common one, and of
    two that are as common the later one."""
    return max(reversed(labels), key=labels.count)


def load_objects(scan: str, min_views: int, changed: set[int]) -> tuple[dict[int, dict], dict[int, np.ndarray]]:
    """Objects diff_scans.py considers (not structure, seen in enough views), by id. Of the ones
    that indexing was unsure of, those that a comparison found to have changed."""
    sem = SCANS_DIR / scan / "semantic"
    objs = json.loads((sem / "objects.json").read_text())["objects"]
    E = np.load(sem / "object_embeddings.npy")
    keep = {o["id"]: o for o in objs if not o["structure"] and o["num_views"] >= min_views or o["id"] in changed}
    emb = {o["id"]: E[i] for i, o in enumerate(objs) if o["id"] in keep}
    return keep, emb


def meta_of(scan: str) -> dict:
    p = SCANS_DIR / scan / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


class UnionFind:
    def __init__(self):
        self.parent: dict = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def build(name: str, scans: list[str], min_views: int = 3, rejoin_sim: float = 0.9,
          recompute: bool = False, log=log) -> dict:
    if len(scans) < 2:
        raise SystemExit("a history needs at least two snapshots")

    # 1) consecutive diffs, and every scan's transform into the first scan's frame
    to_ref = [Sim3()]
    diffs = []
    marks = [_marks(a, b) for a, b in zip(scans, scans[1:])]  # before reading them: a later one counts as new
    denied: dict[tuple[int, int], int] = {}  # reported as removed, and somebody said that is wrong
    for k in range(len(scans) - 1):
        before, after = scans[k], scans[k + 1]
        path = al.diff_dir(before, after) / "diff.json"
        d = json.loads(path.read_text()) if path.exists() else {}
        if recompute or "matches" not in d:  # older diff.json files have no matches
            args = ds.build_parser().parse_args(["--before", before, "--after", after])
            d = ds.diff(before, after, args, log=lambda *_: None)
        # as the person who checked it sees it: wrong changes are not in, a confirmed maybe is certain
        d = answers.on_diff({"before": before, "after": after, **d})
        denied |= {(k, c["id_before"]): k + 1 for c in d["changes"] if c["type"] == "removed" and c.get("answer") == "wrong"}
        d = answers.settle(d)
        diffs.append(d)
        to_ref.append(to_ref[k].compose(Sim3.from_json(d["align"]["after_to_before"])))
        log(f"[history] {before} -> {after}: {len(d['changes'])} changes, {len(d['matches'])} matches")

    # real-world scale of the first frame: its own calibration, or any calibrated scan's
    mpu = None
    for k, s in enumerate(scans):
        m = meta_of(s).get("metres_per_unit")
        if m:
            mpu = m / to_ref[k].s  # a length L in ref units is L / s in scan-k units
            break

    changed: list[set[int]] = [set() for _ in scans]
    for k, d in enumerate(diffs):
        for c in d["changes"]:
            if "id_before" in c:
                changed[k].add(c["id_before"])
            if "id_after" in c:
                changed[k + 1].add(c["id_after"])
    objects, embs = zip(*(load_objects(s, min_views, ids) for s, ids in zip(scans, changed)))

    # 2) chains of matched objects
    uf = UnionFind()
    for k, s in enumerate(scans):
        for oid in objects[k]:
            uf.find((k, oid))
    for k, d in enumerate(diffs):
        for a, b in d["matches"]:
            if a in objects[k] and b in objects[k + 1]:
                uf.union((k, a), (k + 1, b))

    events: dict[tuple[int, int], list[dict]] = {}
    for k, d in enumerate(diffs):
        T = to_ref[k]  # diff k speaks in scan k's frame
        for c in d["changes"]:
            ev = {"step": k + 1, "type": c["type"], "label": c["label"], "confidence": c["confidence"]}
            if "doubt" in c:
                ev["doubt"] = c["doubt"]
            if c["type"] == "moved":
                ev.update(distance=round(c["distance"] * T.s, 4),
                          **{"from": T.apply(np.array(c["from"])).round(4).tolist(),
                             "to": T.apply(np.array(c["to"])).round(4).tolist()})
                node = (k, c["id_before"])
            elif "id_before" in c:   # removed / not_scanned (was in before)
                node = (k, c["id_before"])
            else:                    # added / not_scanned (new in after)
                node = (k + 1, c["id_after"])
            events.setdefault(uf.find(node), []).append(ev)

    def chains() -> dict:
        out: dict = {}
        for node in list(uf.parent):
            out.setdefault(uf.find(node), []).append(node)
        return out

    # 3) rejoin: removed earlier, added later, looks the same -> same object came back
    groups = chains()

    def summary(root):
        nodes = sorted(groups[root])
        k0, o0 = nodes[0]
        k1, o1 = nodes[-1]
        return nodes, objects[k0][o0], objects[k1][o1]

    ended = [r for r, evs in events.items() if any(e["type"] == "removed" for e in evs)]
    started = [r for r, evs in events.items() if any(e["type"] == "added" for e in evs)]
    for r_new in started:
        nodes_new, first_new, _ = summary(r_new)
        k_new = nodes_new[0][0]
        best, best_sim = None, rejoin_sim
        for r_old in ended:
            nodes_old, _, last_old = summary(r_old)
            if nodes_old[-1][0] >= k_new or uf.find(r_old) == uf.find(r_new):
                continue
            if last_old["label"] != first_new["label"]:
                continue
            sim = float(embs[nodes_old[-1][0]][nodes_old[-1][1]] @ embs[k_new][nodes_new[0][1]])
            ratio = ds.size_of(last_old) / max(ds.size_of(first_new), 1e-9)
            if sim > best_sim and 1 / 1.5 < ratio < 1.5:
                best, best_sim = r_old, sim
        if best is not None:
            ra, rb = uf.find(best), uf.find(r_new)
            uf.union(r_new, best)
            merged = events.pop(ra, []) + events.pop(rb, [])
            events[uf.find(r_new)] = merged
            log(f"[history] '{first_new['label']}' came back in {scans[k_new]} (similarity {best_sim:.3f})")

    # 4) tracks in the first scan's frame
    tracks = []
    for root, nodes in chains().items():
        nodes = sorted(nodes)
        per_scan: list[dict | None] = [None] * len(scans)
        labels = []
        for k, oid in nodes:
            o = objects[k][oid]
            lo, hi = transform_box(to_ref[k], o["bbox_min"], o["bbox_max"])
            per_scan[k] = {"id": oid, "label": o["label"],
                           "center": to_ref[k].apply(np.array(o["center"])).round(4).tolist(),
                           "bbox": [lo.round(4).tolist(), hi.round(4).tolist()]}
            labels.append(o["label"])
        evs = sorted(events.get(uf.find(root), []), key=lambda e: e["step"])
        labels += [e["label"] for e in evs if e["type"] != "not_scanned"]  # called the same as in the comparison
        tracks.append({"label": one_name(labels), "present": [p is not None for p in per_scan],
                       "scans": per_scan, "events": evs, "not_removed": sorted(denied[n] for n in nodes if n in denied)})
    # objects that changed first, then the ones seen most often
    tracks.sort(key=lambda t: (-len(t["events"]), -sum(t["present"])))
    for i, t in enumerate(tracks):
        t["track"] = i

    result = {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "metres_per_unit": mpu,
        "scans": [{"name": s, "date": meta_of(s).get("created"), "to_ref": to_ref[k].to_json(),
                   "objects": len(objects[k])} for k, s in enumerate(scans)],
        "steps": [{"before": scans[k], "after": scans[k + 1],
                   "changes": [c["type"] for c in d["changes"]]} for k, d in enumerate(diffs)],
        "tracks": tracks,
        "marks": marks,
        "made_by": MADE_BY,
    }
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    history_path(name).write_text(json.dumps(result, indent=2) + "\n")
    return result


# ---------------------------------------------------------------- timelines that keep themselves up to date

def rooms() -> dict[str, list[str]]:
    """Every room with at least two snapshots, oldest first (compare.py notes the room of each)."""
    found: dict[str, list[tuple[str, str]]] = {}
    for d in SCANS_DIR.iterdir() if SCANS_DIR.exists() else []:
        m = meta_of(d.name)
        if m.get("room") and (d / "semantic" / "objects.json").exists():
            found.setdefault(m["room"], []).append((m.get("created") or "", d.name))
    return {room: [n for _, n in sorted(s)] for room, s in sorted(found.items()) if len(s) > 1}


def saved(name: str) -> dict | None:
    p = history_path(name)
    return json.loads(p.read_text()) if p.exists() else None


def members(name: str) -> list[str]:
    """The snapshots a timeline should have now: its room's, or for one made by hand (main() below),
    those of its snapshots that still exist."""
    h = saved(name)
    if h and not h.get("auto"):
        return [s["name"] for s in h["scans"] if (SCANS_DIR / s["name"] / "semantic" / "objects.json").exists()]
    return rooms().get(name, [])


def listing() -> list[dict]:
    names = {p.stem for p in HISTORY_DIR.glob("*.json")} if HISTORY_DIR.exists() else set()
    found = [{"name": n, "snapshots": len(members(n))} for n in sorted(names | set(rooms()))]
    return [f for f in found if f["snapshots"] > 1]


def current(name: str, log=log) -> dict | None:
    """The timeline, built again if snapshots came or went, or were compared, calibrated or checked
    (answers.py) since."""
    scans, h = members(name), saved(name)
    if len(scans) < 2:
        return None
    if h and [s["name"] for s in h["scans"]] == scans:
        used = [al.diff_dir(a, b) / "diff.json" for a, b in zip(scans, scans[1:])]
        built = history_path(name).stat().st_mtime
        checked = [_marks(a, b) for a, b in zip(scans, scans[1:])]
        if h.get("made_by") == MADE_BY and h.get("marks") == checked and all(p.exists() and p.stat().st_mtime <= built for p in used):
            return h
    auto = h is None or bool(h.get("auto"))
    h = build(name, scans, log=log) | {"auto": auto}
    history_path(name).write_text(json.dumps(h, indent=2) + "\n")
    return h


def describe(h: dict) -> list[str]:
    unit = (lambda x: f"{x * h['metres_per_unit']:.2f} m") if h["metres_per_unit"] else (lambda x: f"{x:.2f} units")
    lines = []
    for t in h["tracks"]:
        if not t["events"]:
            continue
        seen = "".join("#" if p else "." for p in t["present"])
        evs = ", ".join(f"{e['type']}{' ' + unit(e['distance']) if 'distance' in e else ''} @ {h['scans'][e['step']]['name']}"
                        for e in t["events"])
        lines.append(f"  track {t['track']:>3}  [{seen}]  {t['label']:<14} {evs}")
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True, help="name for this history (one per room)")
    p.add_argument("--scans", nargs="+", required=True, help="snapshots, oldest first")
    p.add_argument("--min-views", type=int, default=3)
    p.add_argument("--rejoin-sim", type=float, default=0.9,
                   help="removed-then-added objects this alike are joined into one track")
    p.add_argument("--recompute", action="store_true", help="redo every diff")
    args = p.parse_args()
    h = build(args.name, args.scans, args.min_views, args.rejoin_sim, args.recompute)
    log(f"[history] {len(h['scans'])} snapshots, {len(h['tracks'])} tracks; objects that changed "
        f"(# = present, . = absent):")
    for line in describe(h):
        print(line)
    log(f"[history] -> {history_path(args.name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
