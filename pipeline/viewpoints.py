"""Where to stand to see a thing: where the camera was when it filmed it.

A splat is only good from there. From any other side a small thing is lost in the blur of what was
never filmed, so the 3D view goes to these places when it shows a search result, a change or the
answer to a question.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import read_model  # noqa: E402
from scan import SCANS_DIR  # noqa: E402
from sim3 import Sim3  # noqa: E402


def seen_from(scan_dir: Path, objects: list[dict]) -> dict[int, list[float]]:
    """Object id -> where the camera stood when it saw that object biggest."""
    try:
        table = json.loads((scan_dir / "semantic" / "masks.json").read_text())
        _, images = read_model(scan_dir / "colmap" / "sparse" / "0")
    except FileNotFoundError:  # imported splat: nobody knows
        return {}
    stood = {im.name: im.center for im in images.values()}
    found = {}
    for o in objects:
        photos = [table[m] for m in o.get("masks", []) if table[m]["image"] in stood]
        if photos:
            best = max(photos, key=lambda e: e["area"])
            found[o["id"]] = [round(float(x), 4) for x in stood[best["image"]]]
    return found


def _of_scan(scan: str) -> dict[int, list[float]]:
    path = SCANS_DIR / scan / "semantic" / "objects.json"
    return seen_from(SCANS_DIR / scan, json.loads(path.read_text())["objects"]) if path.exists() else {}


def _moved_by(T: Sim3, place: list[float]) -> list[float]:
    return T.apply(np.array(place)).round(4).tolist()


def on_diff(diff: dict) -> dict:
    """Put `seen_from_before` and `seen_from_after` into the changes of a diff.json (in place), both
    in the coordinates of the snapshot before, like everything else in there."""
    before, after = _of_scan(diff["before"]), _of_scan(diff["after"])
    T = Sim3.from_json(diff["align"]["after_to_before"])
    for c in diff["changes"]:
        if place := before.get(c.get("id_before")):
            c["seen_from_before"] = place
        if place := after.get(c.get("id_after")):
            c["seen_from_after"] = _moved_by(T, place)
    return diff


def of_answer(history: dict, track: int | None, scan: str | None) -> list[float] | None:
    """The same for the thing an answer (ask.py) is about, in the first snapshot's coordinates. If it
    is gone in that snapshot, from where it was last filmed."""
    if track is None or scan is None:
        return None
    k = next(i for i, s in enumerate(history["scans"]) if s["name"] == scan)
    there = history["tracks"][track]["scans"]
    k = next((i for i in range(k, -1, -1) if there[i]), None)
    if k is None:
        return None
    place = _of_scan(history["scans"][k]["name"]).get(there[k]["id"])
    return _moved_by(Sim3.from_json(history["scans"][k]["to_ref"]), place) if place else None
