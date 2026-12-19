"""SpaceDiff search API. The viewer calls it through Vite's /api proxy.

Run:
  uv run uvicorn server:app --app-dir pipeline --port 8000

Endpoints:
  GET /api/health
  GET /api/scans                                  snapshots that have a semantic index
  GET /api/search?scan=scan_001&q=charger&k=3     best matching 3D objects
  GET /api/diff?before=scan_001&after=scan_002    what moved / was added / was removed
                                                  (computed and saved on first request)
  GET /api/report?before=scan_001&after=scan_002  shareable HTML change report with photos
  GET /api/histories                              saved histories (history.py)
  GET /api/history?name=my_room                   snapshots, steps and object tracks
  GET /api/ask?history=my_room&q=when did the mug move   plain-English answer + where to look
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import json
import threading

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diff_scans  # noqa: E402
import report  # noqa: E402
from ask import Asker  # noqa: E402
from history import HISTORY_DIR, history_path  # noqa: E402
from align import diff_dir  # noqa: E402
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


_diff_lock = threading.Lock()  # one diff at a time: each one uses a lot of memory


@app.get("/api/diff")
def diff_endpoint(
    before: str = Query(..., description="reference snapshot"),
    after: str = Query(..., description="snapshot to compare with it"),
    recompute: bool = Query(False),
):
    if before == after:
        raise HTTPException(400, "pick two different snapshots")
    missing = [n for n in (before, after) if n not in indexed_scans()]
    if missing:
        raise HTTPException(404, f"'{missing[0]}' has no semantic index. Run: "
                                 f"uv run pipeline/index_scan.py --name {missing[0]}")
    path = diff_dir(before, after) / "diff.json"
    with _diff_lock:
        if recompute or not path.exists():
            args = diff_scans.build_parser().parse_args(["--before", before, "--after", after]
                                                        + (["--realign"] if recompute else []))
            diff_scans.diff(before, after, args, log=lambda *_: None)
    result = json.loads(path.read_text())
    result.pop("rejected", None)
    return result


@app.get("/api/report", response_class=HTMLResponse)
def report_endpoint(before: str = Query(...), after: str = Query(...)):
    if before == after:
        raise HTTPException(400, "pick two different snapshots")
    missing = [n for n in (before, after) if n not in indexed_scans()]
    if missing:
        raise HTTPException(404, f"'{missing[0]}' has no semantic index")
    with _diff_lock:
        path = report.build(before, after)
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.get("/api/histories")
def histories():
    names = sorted(p.stem for p in HISTORY_DIR.glob("*.json")) if HISTORY_DIR.exists() else []
    return {"histories": names}


def _history(name: str) -> dict:
    p = history_path(name)
    if not p.exists():
        raise HTTPException(404, f"no history '{name}'. Run: uv run pipeline/history.py --name {name} --scans ...")
    return json.loads(p.read_text())


@app.get("/api/history")
def history_endpoint(name: str = Query(..., description="history name")):
    return _history(name)


@app.get("/api/ask")
def ask_endpoint(
    history: str = Query(..., description="history name"),
    q: str = Query(..., min_length=2, max_length=300),
):
    asker = Asker(_history(history), get_siglip())
    asker._indexes = {s["name"]: get_index(s["name"]) for s in asker.h["scans"]}  # reuse cached indexes
    return {"history": history, "question": q, **asker.ask(q).to_json()}
