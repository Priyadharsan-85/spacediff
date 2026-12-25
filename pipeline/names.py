"""Names people give to objects, in place of the ones SpaceDiff guessed.

A name is kept in data/scans/<scan>/names.json with the place of the object, not its number: finding
the objects again numbers them anew. It counts for the same object in every other snapshot too,
followed through the matches in the comparisons (diff.json). The measured files keep the guessed
names; the given ones are put over them when something is shown, so taking a name back is easy.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import SCANS_DIR  # noqa: E402

NAME_MAX = 40
Thing = tuple[str, int]  # snapshot, object id


def _objects(scan: str) -> list[dict]:
    path = SCANS_DIR / scan / "semantic" / "objects.json"
    return json.loads(path.read_text(encoding="utf-8"))["objects"] if path.exists() else []


def _load(scan: str) -> list[dict]:
    path = SCANS_DIR / scan / "names.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save(scan: str, given: list[dict]) -> None:
    path = SCANS_DIR / scan / "names.json"
    if not given:
        path.unlink(missing_ok=True)
        return
    part = path.with_suffix(".part")
    part.write_text(json.dumps(given, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(part, path)


def _size(o: dict) -> float:
    return float(np.linalg.norm(np.subtract(o["bbox_max"], o["bbox_min"])))


def _which(entry: dict, objects: list[dict]) -> int | None:
    """The object at the place a name was given to: about there, and about as big."""
    best, best_far = None, 0.5 * entry["size"]
    for o in objects:
        far = float(np.linalg.norm(np.subtract(o["center"], entry["center"])))
        if far < best_far and 0.5 < _size(o) / max(entry["size"], 1e-9) < 2:
            best, best_far = o["id"], far
    return best


def _links() -> dict[Thing, list[Thing]]:
    """Which object of one snapshot is which of another, from every comparison made so far."""
    links: dict[Thing, list[Thing]] = {}
    for path in sorted(SCANS_DIR.glob("*/diff/*/diff.json")):
        after, before = path.parts[-4], path.parts[-2]
        for a, b in json.loads(path.read_text(encoding="utf-8")).get("matches", []):
            links.setdefault((before, a), []).append((after, b))
            links.setdefault((after, b), []).append((before, a))
    return links


def _spread(given: dict[Thing, str], links: dict[Thing, list[Thing]]) -> dict[Thing, str]:
    """Every object gets the name given closest to it, counted in comparisons."""
    names, todo = dict(given), deque(given)
    while todo:
        thing = todo.popleft()
        for other in links.get(thing, []):
            if other not in names:
                names[other] = names[thing]
                todo.append(other)
    return names


def all_names() -> dict[Thing, str]:
    given: dict[Thing, str] = {}
    for path in sorted(SCANS_DIR.glob("*/names.json")):
        scan = path.parent.name
        objects = _objects(scan)
        for entry in _load(scan):
            if (oid := _which(entry, objects)) is not None:
                given[(scan, oid)] = entry["name"]
    return _spread(given, _links()) if given else {}


def rename(scan: str, oid: int, name: str) -> str:
    """Name an object, here and wherever the same one is in other snapshots. An empty name brings
    back the guessed one. Returns the name now shown; KeyError if there is no such object."""
    target = next((o for o in _objects(scan) if o["id"] == oid), None)
    if target is None:
        raise KeyError(oid)
    name = " ".join(name.split())[:NAME_MAX].strip()
    same = _spread({(scan, oid): ""}, _links())
    for s in {s for s, _ in same}:  # one thing has one name: earlier ones are replaced
        old = _load(s)
        objects = _objects(s) if old else []
        kept = [e for e in old if (s, _which(e, objects)) not in same]
        if len(kept) != len(old):
            _save(s, kept)
    if name:
        _save(scan, _load(scan) + [{"name": name, "center": target["center"], "size": round(_size(target), 4)}])
    return name or target["label"]


def says(query: str, name: str) -> bool:
    """Is this given name what somebody is looking for? "vase" and "my vase" find "my blue vase"."""
    words = _words(query)
    return bool(words) and words <= _words(name)


def _words(text: str) -> set[str]:
    """One or many is the same word: "shoes" and "shoe". ("glass" and "glasses" stay two.)"""
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in re.findall(r"\w+", text.casefold())}


def on_diff(diff: dict) -> dict:
    """Put the given names into a diff.json (in place)."""
    names = all_names()
    for c in diff["changes"] if names else []:
        for side in ("before", "after"):
            if name := names.get((diff[side], c.get(f"id_{side}"))):
                c["label"] = name
                break
    return diff


def on_history(h: dict) -> dict:
    """Put the given names into a timeline (in place)."""
    names = all_names()
    for t in h["tracks"] if names else []:
        for scan, o in zip(h["scans"], t["scans"]):
            if o and (name := names.get((scan["name"], o["id"]))):
                o["label"] = t["label"] = t["given"] = name
    return h
