"""Search the 3D objects of an indexed snapshot with words (used by server.py and eval_search.py)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import STRUCTURE_LABELS  # noqa: E402
from names import says  # noqa: E402
from viewpoints import seen_from  # noqa: E402

if TYPE_CHECKING:  # it loads PyTorch
    from semantic import Siglip

SCANS_DIR = Path(os.environ.get("SPACEDIFF_DATA", Path(__file__).resolve().parent.parent / "data")) / "scans"


@dataclass
class SceneIndex:
    name: str
    objects: list[dict]
    embeddings: np.ndarray
    mask_embeddings: np.ndarray | None = None
    seen_from: dict[int, list[float]] = field(default_factory=dict)  # object id -> where its best photo was taken

    @classmethod
    def load(cls, name: str) -> "SceneIndex":
        sem = SCANS_DIR / name / "semantic"
        if not (sem / "objects.json").exists():
            raise FileNotFoundError(f"'{name}' is not indexed yet: uv run pipeline/index_scan.py --name {name}")
        objects = json.loads((sem / "objects.json").read_text())["objects"]
        masks = np.load(sem / "mask_embeddings.npy") if (sem / "mask_embeddings.npy").exists() else None
        return cls(name, objects, np.load(sem / "object_embeddings.npy"), masks, seen_from(SCANS_DIR / name, objects))

    def scores(self, q: np.ndarray, top_views: int = 3) -> np.ndarray:
        """Cosine score per object.

        Averaging every view of an object blurs its meaning (odd angles, partial crops),
        so each object is scored by its best few views instead -- like OpenMask3D's top-k views.
        """
        if self.mask_embeddings is None or not all("masks" in o for o in self.objects):
            return self.embeddings @ q
        per_mask = self.mask_embeddings @ q
        out = np.empty(len(self.objects))
        for i, obj in enumerate(self.objects):
            sims = np.sort(per_mask[obj["masks"]])[::-1]
            out[i] = sims[:top_views].mean()
        return out


def indexed_scans() -> list[str]:
    if not SCANS_DIR.exists():
        return []
    return sorted(d.name for d in SCANS_DIR.iterdir() if (d / "semantic" / "objects.json").exists())


CLEAR = 0.1  # below this a hit is only the closest thing: what isn't there scores under 0.03


def last_seen(scans: list[dict], find, here: str) -> list[dict]:
    """Where else is it? For every room, the newest snapshot that clearly shows it, newest first.

    `scans`: {name, room, created} each; `find(name)`: the best hit in that snapshot, or None;
    `here`: the snapshot on screen. If it is in there, its earlier snapshots add nothing; if it is
    not, they say when it was last seen in this room."""
    room_here = next((s["room"] for s in scans if s["name"] == here), None)
    hit = find(here) if room_here else None
    done = {room_here} if hit and hit["probability"] >= CLEAR else set()
    found = []
    for s in sorted(scans, key=lambda s: s["created"], reverse=True):
        if s["name"] == here or s["room"] in done:
            continue
        hit = find(s["name"])
        if hit and hit["probability"] >= CLEAR:
            done.add(s["room"])
            found.append({"scan": s["name"], "same_room": s["room"] == room_here, "created": s["created"],
                          "label": hit["label"], "probability": hit["probability"]})
    return found[:5]


def is_room(obj: dict) -> bool:
    """Floor, wall and the like. Not what indexing was only unsure of: a comparison may list it, and
    then it has to be found as well (9 of 16 new or moved things of a real room were not)."""
    return bool(obj["structure"]) and not (obj.get("unsure") and obj["label"] not in STRUCTURE_LABELS)


def search(index: SceneIndex, siglip: Siglip, query: str, k: int = 3,
           include_structure: bool = False, given: dict[int, str] | None = None) -> list[dict]:
    """The best objects for some words. `given`: names people gave, by object id. An object whose
    name says it is what was asked for, whatever the picture looks like.

    A name SpaceDiff guessed counts for less, because guesses can be wrong: such an object comes after
    everything that clearly looks like the words, before everything that does not, and is marked
    `named`. (A name is chosen from more than search looks at: the photo around the thing as well.)"""
    if not index.objects:
        return []
    given = given or {}
    q = siglip.embed_query(query)
    cos = index.scores(q)
    prob = siglip.probability(cos)
    for i, obj in enumerate(index.objects):
        if says(query, given.get(obj["id"], "")):
            cos[i], prob[i] = 1.0, 1.0
    named = [obj["id"] not in given and says(query, obj["label"]) for obj in index.objects]
    order = sorted(range(len(cos)), key=lambda i: (not (prob[i] >= CLEAR or named[i]), prob[i] < CLEAR, -cos[i]))
    results = []
    for i in order:
        obj = index.objects[i]
        if is_room(obj) and not include_structure:
            continue
        public = {k: v for k, v in obj.items() if k not in ("masks", "splats")}
        public["label"] = given.get(obj["id"], obj["label"])
        results.append({**public, "score": round(float(cos[i]), 4), "probability": round(float(prob[i]), 4),
                        "named": named[i], "seen_from": index.seen_from.get(obj["id"])})
        if len(results) == k:
            break
    return results
