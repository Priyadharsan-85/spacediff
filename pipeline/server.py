"""SpaceDiff search API. The viewer calls it through Vite's /api proxy.

Run:
  uv run uvicorn server:app --app-dir pipeline --port 8000

Endpoints:
  GET /api/health
  GET /api/scans                                  snapshots that have a semantic index
  GET /api/scans/{name}                           its title and size on disk
  POST /api/scans/{name}/rename?title=Kitchen     give it a title     (only from this computer)
  DELETE /api/scans/{name}                        delete it for good  (only from this computer)
  GET /api/search?scan=scan_001&q=charger&k=3     best matching 3D objects
  GET /api/last-seen?scan=scan_001&q=charger     which other rooms have it, or when this one last did
  GET /api/diff?before=scan_001&after=scan_002    what moved / was added / was removed
                                                  (computed and saved on first request)
  POST /api/diff/answer?before=..&after=..&type=moved&id_before=3&id_after=5&said=right
                                                  was that change right or wrong?  (only from this computer)
  POST, DELETE /api/diff/missed?before=..&after=..&what=clothes
                                                  a change it did not report      (only from this computer)
  GET /api/report?before=scan_001&after=scan_002  shareable HTML change report with photos
  GET /api/histories                              timelines: one per room, and saved ones (history.py)
  GET /api/history?name=my_room                   snapshots, steps and object tracks
  GET /api/ask?history=my_room&q=when did the mug move   plain-English answer + where to look
  POST /api/upload/{key}?name=scan_x&size=N       begin or continue sending a video: says how much is
                                                  here (uploads.py); before= and quality= are optional
  PUT /api/upload/{key}?offset=N                  the next piece of it
  POST /api/upload/{key}/done                     builds it, finds its room (or uses `before`), diffs
                                                  and reports, as a background job
  POST /api/jobs?before=scan_001&after=scan_002   the same for two snapshots you already have
  GET /api/jobs, GET /api/jobs/{id}               progress, log tail and result
  POST /api/jobs/{id}/cancel                      stop a job (finished steps are kept)
  POST /api/jobs/{id}/retry                       continue a cancelled or failed job
  GET /api/boxes?scan=scan_001                    upright boxes around its objects, for drawing
  GET /api/phone                                  the capture page's address for a phone, with a QR code
  GET /api/tools                                  which of ffmpeg / COLMAP / Brush this computer has,
                                                  and how much disk space is left

The capture page (viewer/capture.html) uses the last five from a phone. Jobs survive a restart of
the server: an unfinished one continues when it is back.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import json
import os
import shutil
import threading

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answers  # noqa: E402
import diff_scans  # noqa: E402
import history  # noqa: E402
import library  # noqa: E402
import names  # noqa: E402
import report  # noqa: E402
from ask import Asker  # noqa: E402
from boxes import boxes  # noqa: E402
from align import diff_dir  # noqa: E402
from search import SceneIndex, indexed_scans, last_seen, search  # noqa: E402
from semantic import Siglip  # noqa: E402
from compare import VIDEO_EXT  # noqa: E402
from jobs import Runner, safe_name  # noqa: E402
from scan import SCANS_DIR, TOOLS, VIEWER_SCANS_DIR, find_tool, update_viewer_manifest  # noqa: E402
from start import lan_ip  # noqa: E402
import viewpoints  # noqa: E402
from uploads import PIECE_MAX, Uploads, WrongPlace  # noqa: E402

app = FastAPI(title="SpaceDiff search")
VIEWER_SCANS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/scans", StaticFiles(directory=VIEWER_SCANS_DIR))  # the built viewer loads snapshots from here
DATA = SCANS_DIR.parent
MAX_UPLOAD = 4 * 1024**3  # 4 GB: a few minutes of 4K phone video
BUILD_SPACE = 2 * 1024**3  # free space a build may need besides the video: frames, COLMAP, training
uploads = Uploads(DATA / "uploads")
sent: dict[str, str] = {}  # finished uploads -> their job
library.empty_trash()  # in case a deletion was cut off


def free_space() -> int:
    return shutil.disk_usage(DATA).free


@lru_cache(maxsize=1)
def get_siglip() -> Siglip:
    """For search words only. On the processor (0.2 s a search), so that a search during a build
    doesn't take graphics memory away from it: the two together made a build fail on a 4 GB card."""
    siglip = Siglip(device="cpu")
    siglip.model.vision_model = None  # words don't need it
    siglip.embed_query = lru_cache(maxsize=64)(siglip.embed_query)  # one search asks it for every room
    return siglip


# a build can use the 1.5 GB of the search words' model better; the next search loads it again
runner = Runner(DATA / "jobs", make_room=get_siglip.cache_clear)


@lru_cache(maxsize=64)
def get_index(name: str) -> SceneIndex:
    return SceneIndex.load(name)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/scans")
def scans():
    names = indexed_scans()
    return {"scans": names, "titles": {n: library.title_of(n) for n in names}}


def _from_this_computer(request: Request) -> bool:
    """The API only listens on this computer; the viewer, which passes the phone's requests on, says
    who asked. Anyone on the network may look, but not delete."""
    forwarded = request.headers.get("x-forwarded-for")
    if not forwarded:
        return True
    who = forwarded.split(",")[-1].strip().removeprefix("::ffff:")
    return who in ("127.0.0.1", "::1", lan_ip())


@app.get("/api/scans/{name}")
def scan_details(name: str, request: Request):
    return {"name": _snapshot(name), "title": library.title_of(name), "bytes": library.size_of(name),
            "editable": _from_this_computer(request)}


def _editable(name: str, request: Request) -> None:
    if not _from_this_computer(request):
        raise HTTPException(403, "only possible on the computer SpaceDiff runs on")
    _snapshot(name)


@app.post("/api/scans/{name}/rename")
def scan_rename(name: str, request: Request, title: str = Query("", max_length=200)):
    _editable(name, request)
    shown = library.rename(name, title)
    update_viewer_manifest(False)
    return {"name": name, "title": shown}


@app.delete("/api/scans/{name}")
def scan_delete(name: str, request: Request):
    """Delete a snapshot, its video and its comparisons, for good."""
    _editable(name, request)
    if runner.busy():
        raise HTTPException(409, "a room is being built right now and may be compared with this one: delete it afterwards")
    with _diff_lock:
        try:
            library.delete(name)
        except OSError:
            raise HTTPException(409, "a file of this snapshot is in use: try again in a moment")
        get_index.cache_clear()
        runner.forget(name)
        update_viewer_manifest(False)
    return {"ok": True}


@app.post("/api/scans/{name}/objects/{oid}/rename")
def object_rename(name: str, oid: int, request: Request, label: str = Query("", max_length=200)):
    """Give an object the right name, in this snapshot and wherever else it was recognised."""
    _editable(name, request)
    with _diff_lock:
        try:
            return {"id": oid, "label": names.rename(name, oid, label)}
        except KeyError:
            raise HTTPException(404, f"there is no object {oid} in '{name}'")


def _given():
    """A function: snapshot -> the names people gave to its objects, by id."""
    known = names.all_names()
    return lambda scan: {oid: name for (s, oid), name in known.items() if s == scan}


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
    results = search(get_index(scan), get_siglip(), q, k=k, include_structure=structure, given=_given()(scan))
    return {"scan": scan, "query": q, "results": results}


@app.get("/api/last-seen")
def last_seen_endpoint(scan: str = Query(..., description="the snapshot on screen"),
                       q: str = Query(..., min_length=1, max_length=200)):
    """Which other rooms have it, or when this room last had it."""
    known = []
    for n in indexed_scans():
        m = library.meta_of(n)
        known.append({"name": n, "room": m.get("room") or n, "created": m.get("created") or ""})

    given = _given()

    def find(name: str) -> dict | None:
        return next(iter(search(get_index(name), get_siglip(), q, k=1, given=given(name))), None)

    return {"query": q, "found": last_seen(known, find, scan)}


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
    return viewpoints.on_diff(answers.on_diff(names.on_diff(result)))


def _compared(before: str, after: str, request: Request) -> dict:
    """The saved comparison somebody wants to write an answer to."""
    _editable(before, request)
    _editable(after, request)
    path = diff_dir(before, after) / "diff.json"
    if not path.exists():
        raise HTTPException(404, "these two snapshots have not been compared yet")
    return names.on_diff(json.loads(path.read_text()))


@app.post("/api/diff/answer")
def diff_answer(request: Request, before: str = Query(...), after: str = Query(...),
                type: str = Query(..., description="moved, added or removed"),
                id_before: int | None = Query(None), id_after: int | None = Query(None),
                said: str = Query("", description="right, wrong, or nothing to take the answer back")):
    """Is a change right? The answers make the score of a real room."""
    with _diff_lock:
        diff = _compared(before, after, request)
        try:
            diff = answers.answer(diff, type, id_before, id_after, said)
        except KeyError:
            raise HTTPException(404, "that change is not in this comparison any more: open it again")
        except ValueError:
            raise HTTPException(400, "the answer has to be right or wrong")
    return {"score": diff["score"], "missed": diff["missed"]}


@app.api_route("/api/diff/missed", methods=["POST", "DELETE"])
def diff_missed(request: Request, before: str = Query(...), after: str = Query(...),
                what: str = Query(..., min_length=1, max_length=200)):
    """Write down a change that was not reported, or take it off the list."""
    with _diff_lock:
        diff = _compared(before, after, request)
        answers.missed(before, after, what, there=request.method == "POST")
        diff = answers.on_diff(diff)
    return {"score": diff["score"], "missed": diff["missed"]}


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
    """Every room with two or more snapshots, and the histories made by hand with history.py."""
    return {"histories": history.listing()}


def _history(name: str) -> dict:
    try:
        safe_name(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    with _diff_lock:  # it may have to compare two snapshots first
        h = history.current(name, log=lambda *_: None)
    if h is None:
        raise HTTPException(404, f"no timeline '{name}': it needs two snapshots of the same room")
    for s in h["scans"]:
        s["title"] = library.title_of(s["name"])
    return names.on_history(h)


@app.get("/api/history")
def history_endpoint(name: str = Query(..., description="history name")):
    return _history(name)


@app.get("/api/ask")
def ask_endpoint(
    name: str = Query(..., alias="history", description="history name"),
    q: str = Query(..., min_length=2, max_length=300),
):
    asker = Asker(_history(name), get_siglip())
    asker._indexes = {s["name"]: get_index(s["name"]) for s in asker.h["scans"]}  # reuse cached indexes
    a = asker.ask(q)
    return {"history": name, "question": q, **a.to_json(), "seen_from": viewpoints.of_answer(asker.h, a.track, a.scan)}


def _snapshot(name: str) -> str:
    try:
        safe_name(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not (SCANS_DIR / name / "scene.ply").exists():
        raise HTTPException(404, f"no snapshot '{name}'")
    return name


# How long to train a phone video. On a laptop RTX 3050 (4 GB), "quick" takes about 7 minutes of
# training per video and found every change in the end-to-end test; "best" is Brush's default
# (about 30 minutes) at a higher frame width, for sharper snapshots to look at.
QUALITY = {
    "quick": ["--steps", "7000", "--max-width", "1280"],
    "best": ["--steps", "30000"],
}


@app.post("/api/upload/{key}")
def upload_start(key: str, name: str = Query(..., description="name for the new snapshot"),
                 size: int = Query(..., gt=0, description="the video's size in bytes"),
                 ext: str = Query("mp4", description="the video's file extension"),
                 before: str | None = Query(None, description="compare with this snapshot (default: find the room)"),
                 quality: str = Query("quick", description="quick or best: how long to train")):
    """Begin sending a video, or continue where the connection was lost: says how much is here."""
    if quality not in QUALITY:
        raise HTTPException(400, f"quality must be one of: {', '.join(QUALITY)}")
    try:
        safe_name(name)
        have = uploads.received(key)
    except ValueError as e:
        raise HTTPException(400, str(e))
    ext = "." + ext.lower().lstrip(".")
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"not a video type: {ext} (use {', '.join(sorted(VIDEO_EXT))})")
    if size > MAX_UPLOAD:
        raise HTTPException(413, "video larger than 4 GB")
    if (SCANS_DIR / name / "scene.ply").exists():
        raise HTTPException(409, f"a snapshot named '{name}' already exists")
    # an unfinished snapshot of that name (an earlier upload that failed) is resumed by compare.py
    if before:
        _snapshot(before)
    need = size - have + BUILD_SPACE
    if free_space() < need:
        raise HTTPException(507, f"not enough disk space on the computer: this video needs {need / 1024**3:.1f} GB "
                                 f"free, and {free_space() / 1024**3:.1f} GB is")
    sent.pop(key, None)
    have = uploads.start(key, size, name=name, ext=ext, before=before, quality=quality)
    print(f"[server] receiving a video: {name}{ext}" + (f", continuing at {100 * have // size}%" if have else ""), flush=True)
    return {"received": have}


@app.put("/api/upload/{key}")
async def upload_piece(key: str, request: Request, offset: int = Query(..., ge=0)):
    """One piece of the video. Nothing is kept of a piece that was cut off on the way."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > PIECE_MAX:
            raise HTTPException(413, "send smaller pieces")
    try:
        return {"received": uploads.add(key, offset, bytes(data))}
    except WrongPlace as e:
        raise HTTPException(416, f"the video is here up to byte {e}")
    except (KeyError, ValueError):
        raise HTTPException(404, "no such upload")


@app.post("/api/upload/{key}/done")
def upload_done(key: str, dry_run: bool = Query(False, description="plan only, run nothing")):
    """The whole video is here: queue compare.py on it. Asking twice gives the same job, because the
    answer to the first time may not have reached the phone."""
    if key in sent and (job := runner.get(sent[key])):
        return job.public()
    try:
        path, info = uploads.finish(key)
    except WrongPlace as e:
        raise HTTPException(416, f"the video is here up to byte {e}")
    except (KeyError, ValueError):
        raise HTTPException(404, "no such upload")
    args = (([info["before"]] if info["before"] else []) + [str(path), "--name", info["name"]]
            + QUALITY[info["quality"]] + (["--dry-run"] if dry_run else []))
    mb = f"{info['size'] / 1024**2:.0f} MB"
    print(f"[server] got {path.name} ({mb}): building it now", flush=True)
    job = runner.submit(args, label=f"{info['name']} ({mb})")
    sent[key] = job.id
    return job.public()


@app.delete("/api/upload/{key}")
def upload_drop(key: str):
    """The phone changed its mind."""
    try:
        uploads.drop(key)
    except ValueError:
        raise HTTPException(404, "no such upload")
    return {"ok": True}


@app.get("/api/tools")
def tools_endpoint():
    """Can this computer turn a video into a snapshot? (The capture page warns before an upload.)"""
    found = {name: bool(find_tool(name)) for name in TOOLS}
    return {"tools": found, "missing": [n for n, ok in found.items() if not ok],
            "free_bytes": free_space(), "build_bytes": BUILD_SPACE}


@app.get("/api/boxes")
def boxes_endpoint(scan: str = Query(...)):
    """Snug, upright boxes around the objects of a snapshot, by object id (for drawing)."""
    try:
        return {"boxes": boxes(_snapshot(scan))}
    except OSError:
        raise HTTPException(404, f"the objects in '{scan}' have not been found yet")


@app.get("/api/phone")
def phone_endpoint(port: int = Query(5173, description="the viewer's port")):
    """The capture page's address for a phone on the same network, and a QR code of it (SVG)."""
    ip = lan_ip()
    if ip is None:
        raise HTTPException(503, "this computer is not connected to a network")
    if os.environ.get("SPACEDIFF_LOCAL"):
        raise HTTPException(503, "SpaceDiff was started with --local, so phones can't reach it. Start it without --local.")
    url = f"http://{ip}:{port}/capture.html"
    import segno
    return {"url": url, "qr": segno.make(url).svg_inline(omitsize=True, border=2, dark="#15201e", light="#ffffff")}


@app.post("/api/jobs")
def jobs_create(before: str = Query(...), after: str = Query(...), dry_run: bool = Query(False)):
    """Diff two snapshots you already have, as a job (checks, diff, report)."""
    args = [_snapshot(before), _snapshot(after)] + (["--dry-run"] if dry_run else [])
    return runner.submit(args, label=f"{before} -> {after}").public()


@app.get("/api/jobs")
def jobs_list():
    return {"jobs": [j.public(tail=0) for j in runner.recent()]}


@app.get("/api/jobs/{job_id}")
def jobs_get(job_id: str):
    job = runner.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job.public()


@app.post("/api/jobs/{job_id}/cancel")
def jobs_cancel(job_id: str):
    """Stop a waiting or running job. Finished steps stay on disk."""
    job = runner.cancel(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job.public()


@app.post("/api/jobs/{job_id}/retry")
def jobs_retry(job_id: str):
    """Continue a cancelled or failed job after the steps it finished; the video is still here."""
    job = runner.retry(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job.public()
