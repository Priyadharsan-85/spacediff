"""The snapshots as a person sees them: their titles, their size on disk, renaming and deleting.

A snapshot's name is its folder, and diffs, timelines and rooms refer to it, so it never changes.
Renaming sets a title in meta.json instead.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scan import SCANS_DIR, VIEWER_SCANS_DIR  # noqa: E402

TRASH = SCANS_DIR.parent / "trash"
TITLE_MAX = 60
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def meta_of(name: str) -> dict:
    p = SCANS_DIR / name / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def title_of(name: str) -> str:
    """The title someone gave it, else its name in words (as in viewer/src/names.ts):
    "scan_20261222_0834" -> "22 Dec 2026, 08:34", "living_room" -> "living room"."""
    if given := meta_of(name).get("title"):
        return given
    m = re.fullmatch(r"scan_(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)?", name)
    if m:
        try:
            d = datetime(*map(int, m.groups()[:5]))
            return f"{d.day} {MONTHS[d.month - 1]} {d.year}, {d:%H:%M}"
        except ValueError:
            pass
    return re.sub(r"[_-]+", " ", name)


def rename(name: str, title: str) -> str:
    """Set the title; an empty one brings back the name. Returns the title now shown."""
    title = " ".join(title.split())[:TITLE_MAX].strip()
    meta = meta_of(name)
    meta.pop("title", None)
    if title:
        meta["title"] = title
    path = SCANS_DIR / name / "meta.json"
    part = path.with_suffix(".part")
    part.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(part, path)
    return title_of(name)


def _files(name: str) -> list[Path]:
    """Everything that is only there because of this snapshot."""
    videos = SCANS_DIR.parent / "uploads"
    found = [SCANS_DIR / name, VIEWER_SCANS_DIR / f"{name}.ply"]
    if videos.exists():
        found += [p for p in videos.iterdir() if p.is_file() and p.stem == name]
    found += SCANS_DIR.glob(f"*/diff/{name}")  # other snapshots compared with it
    return [p for p in found if p.exists()]


def size_of(name: str) -> int:
    return sum(f.stat().st_size for p in _files(name) for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())


def delete(name: str) -> None:
    """Delete a snapshot with its video and its comparisons. The folder is moved away first, in one
    step: if Windows refuses (a file is open), nothing has been deleted yet."""
    files = _files(name)
    TRASH.mkdir(parents=True, exist_ok=True)
    os.replace(files[0], TRASH / f"{name}.{time.time_ns()}")
    for p in files[1:]:
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    empty_trash()


def empty_trash() -> None:
    shutil.rmtree(TRASH, ignore_errors=True)
