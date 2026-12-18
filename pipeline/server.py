"""SpaceDiff search API. The viewer calls it through Vite's /api proxy.

Run:
  uv run uvicorn server:app --app-dir pipeline --port 8000

Endpoints:
  GET /api/health
  GET /api/scans                                  snapshots that have a semantic index
  GET /api/search?scan=scan_001&q=charger&k=3     best matching 3D objects
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import SceneIndex, indexed_scans, search  # noqa: E402
from semantic import Siglip  # noqa: E402

app = FastAPI(title="SpaceDiff search")


@lru_cache(maxsize=1)
def get_siglip() -> Siglip:
    return Siglip()


@lru_cache(maxsize=16)
def get_index(name: str) -> SceneIndex:
    return SceneIndex.load(name)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/scans")
def scans():
    return {"scans": indexed_scans()}


@app.get("/api/search")
def search_endpoint(
    scan: str = Query(..., description="snapshot name"),
    q: str = Query(..., min_length=1, max_length=200),
    k: int = Query(3, ge=1, le=20),
    structure: bool = Query(False, description="include floor/wall-sized objects"),
):
    if scan not in indexed_scans():
        raise HTTPException(404, f"'{scan}' has no semantic index. Run: "
                                 f"uv run pipeline/index_scan.py --name {scan}")
    results = search(get_index(scan), get_siglip(), q, k=k, include_structure=structure)
    return {"scan": scan, "query": q, "results": results}
