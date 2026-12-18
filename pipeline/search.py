"""Search the 3D objects of an indexed snapshot with words (used by server.py and eval_search.py)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from semantic import Siglip

SCANS_DIR = Path(os.environ.get("SPACEDIFF_DATA", Path(__file__).resolve().parent.parent / "data")) / "scans"


@dataclass
class SceneIndex:
    name: str
    objects: list[dict]
    embeddings: np.ndarray
    mask_embeddings: np.ndarray | None = None

    @classmethod
    def load(cls, name: str) -> "SceneIndex":
        sem = SCANS_DIR / name / "semantic"
        if not (sem / "objects.json").exists():
            raise FileNotFoundError(f"'{name}' is not indexed yet: uv run pipeline/index_scan.py --name {name}")
        objects = json.loads((sem / "objects.json").read_text())["objects"]
        masks = np.load(sem / "mask_embeddings.npy") if (sem / "mask_embeddings.npy").exists() else None
        return cls(name, objects, np.load(sem / "object_embeddings.npy"), masks)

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


def search(index: SceneIndex, siglip: Siglip, query: str, k: int = 3,
           include_structure: bool = False) -> list[dict]:
    if not index.objects:
        return []
    q = siglip.embed_query(query)
    cos = index.scores(q)
    prob = siglip.probability(cos)
    order = np.argsort(-cos)
    results = []
    for i in order:
        obj = index.objects[int(i)]
        if obj["structure"] and not include_structure:
            continue
        public = {k: v for k, v in obj.items() if k != "masks"}
        results.append({**public, "score": round(float(cos[i]), 4), "probability": round(float(prob[i]), 4)})
        if len(results) == k:
            break
    return results
