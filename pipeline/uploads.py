"""Videos arriving from the phone in pieces, so that a lost connection costs one piece, not the video.

The phone names an upload with a key made from the file itself (name, size, date). Choosing the same
video again, even after the page was closed, therefore continues it. A piece is only written once all
of it has arrived, so the size of the .part file is always the number of good bytes.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

PIECE_MAX = 32 * 1024**2  # the page sends 8 MB at a time
KEEP_DAYS = 3  # an upload nobody came back to


class WrongPlace(Exception):
    """The piece doesn't start where the file ends (it was sent twice, or one got lost)."""


class Uploads:
    def __init__(self, folder: Path):
        self.folder = folder  # finished videos; the unfinished ones are in parts/
        self.parts = folder / "parts"

    def _part(self, key: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{8,40}", key):
            raise ValueError("not an upload key")
        return self.parts / f"{key}.part"

    def _info(self, key: str) -> dict:
        try:
            return json.loads(self._part(key).with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise KeyError(key) from None

    def received(self, key: str) -> int:
        part = self._part(key)
        return part.stat().st_size if part.exists() else 0

    def start(self, key: str, size: int, **info) -> int:
        """Begin or continue an upload; returns how many bytes are already here. `info` (the name,
        what to do with the video) may differ from last time: the newest counts."""
        part = self._part(key)
        self.parts.mkdir(parents=True, exist_ok=True)
        self.clean(but=key)
        try:
            same = self._info(key)["size"] == size
        except KeyError:
            same = False
        if not same:
            part.write_bytes(b"")
        part.with_suffix(".json").write_text(json.dumps({"size": size, **info}), encoding="utf-8")
        return self.received(key)

    def add(self, key: str, offset: int, data: bytes) -> int:
        size, have = self._info(key)["size"], self.received(key)
        if offset != have or have + len(data) > size:
            raise WrongPlace(have)
        with open(self._part(key), "ab") as f:
            f.write(data)
        return have + len(data)

    def finish(self, key: str) -> tuple[Path, dict]:
        """The whole video is here: give it its name."""
        info, have = self._info(key), self.received(key)
        if have != info["size"]:
            raise WrongPlace(have)
        path = self.folder / f"{info['name']}{info['ext']}"
        self._part(key).replace(path)
        self._part(key).with_suffix(".json").unlink()
        return path, info

    def drop(self, key: str) -> None:
        for p in (self._part(key), self._part(key).with_suffix(".json")):
            p.unlink(missing_ok=True)

    def clean(self, but: str = "") -> None:
        old = time.time() - KEEP_DAYS * 86400
        for p in self.parts.glob("*"):
            if p.stem != but and p.stat().st_mtime < old:
                p.unlink(missing_ok=True)
