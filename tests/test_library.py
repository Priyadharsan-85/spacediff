"""library.py: titles, renaming and deleting snapshots."""
import json

import pytest

import library
from library import delete, rename, size_of, title_of


@pytest.fixture
def scans(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "SCANS_DIR", tmp_path / "scans")
    monkeypatch.setattr(library, "VIEWER_SCANS_DIR", tmp_path / "viewer")
    monkeypatch.setattr(library, "TRASH", tmp_path / "trash")
    (tmp_path / "viewer").mkdir()
    (tmp_path / "uploads").mkdir()
    for n in ("kitchen", "kitchen_2"):
        (tmp_path / "scans" / n / "diff").mkdir(parents=True)
        (tmp_path / "scans" / n / "meta.json").write_text(json.dumps({"name": n, "room": "kitchen"}))
        (tmp_path / "viewer" / f"{n}.ply").write_bytes(b"x" * 10)
        (tmp_path / "uploads" / f"{n}.mp4").write_bytes(b"x" * 100)
    for a, b in (("kitchen", "kitchen_2"), ("kitchen_2", "kitchen")):
        (tmp_path / "scans" / a / "diff" / b).mkdir()
        (tmp_path / "scans" / a / "diff" / b / "diff.json").write_text("{}")
    return tmp_path


def test_titles_in_words(scans):
    assert title_of("kitchen_2") == "kitchen 2"
    assert title_of("scan_20261222_083412") == "22 Dec 2026, 08:34"
    assert title_of("scan_20269922_0834") == "scan 20269922 0834"


def test_renaming_keeps_the_folder_and_the_rest_of_the_notes(scans):
    assert rename("kitchen", "  Kitchen,   after the move ") == "Kitchen, after the move"
    assert json.loads((scans / "scans/kitchen/meta.json").read_text())["room"] == "kitchen"
    assert rename("kitchen", "") == "kitchen"


def test_deleting_takes_the_video_and_comparisons_but_nothing_else(scans):
    assert size_of("kitchen") > 110
    delete("kitchen")
    left = sorted(p.relative_to(scans).as_posix() for p in scans.rglob("*") if p.is_file())
    assert left == ["scans/kitchen_2/meta.json", "uploads/kitchen_2.mp4", "viewer/kitchen_2.ply"]


def test_a_folder_in_use_is_left_whole(scans, monkeypatch):
    def refuse(*_):
        raise PermissionError("in use")
    monkeypatch.setattr(library.os, "replace", refuse)
    with pytest.raises(PermissionError):
        delete("kitchen")
    assert (scans / "scans/kitchen/meta.json").exists() and (scans / "uploads/kitchen.mp4").exists()
