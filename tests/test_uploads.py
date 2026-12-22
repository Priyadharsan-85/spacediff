"""uploads.py: a video arrives in pieces and survives lost connections."""
import os
import time

import pytest

from uploads import KEEP_DAYS, Uploads, WrongPlace

KEY = "abc123abc123"


def test_a_video_in_pieces_is_put_back_together(tmp_path):
    u = Uploads(tmp_path)
    assert u.start(KEY, 10, name="room", ext=".mp4") == 0
    assert u.add(KEY, 0, b"01234") == 5
    assert u.add(KEY, 5, b"56789") == 10
    path, info = u.finish(KEY)
    assert path.name == "room.mp4" and path.read_bytes() == b"0123456789" and info["name"] == "room"
    assert not list(u.parts.iterdir())


def test_the_same_video_continues_even_after_a_restart_and_under_a_new_name(tmp_path):
    Uploads(tmp_path).start(KEY, 10, name="one", ext=".mp4")
    Uploads(tmp_path).add(KEY, 0, b"0123")
    again = Uploads(tmp_path)
    assert again.start(KEY, 10, name="two", ext=".mp4") == 4
    again.add(KEY, 4, b"456789")
    assert again.finish(KEY)[0].name == "two.mp4"


def test_a_piece_sent_twice_or_out_of_order_changes_nothing(tmp_path):
    u = Uploads(tmp_path)
    u.start(KEY, 10, name="room", ext=".mp4")
    u.add(KEY, 0, b"0123")
    for offset in (0, 8):
        with pytest.raises(WrongPlace):
            u.add(KEY, offset, b"0123")
    with pytest.raises(WrongPlace):
        u.add(KEY, 4, b"too many bytes")
    with pytest.raises(WrongPlace):
        u.finish(KEY)
    assert u.received(KEY) == 4


def test_another_size_is_another_video(tmp_path):
    u = Uploads(tmp_path)
    u.start(KEY, 10, name="room", ext=".mp4")
    u.add(KEY, 0, b"0123")
    assert u.start(KEY, 12, name="room", ext=".mp4") == 0


def test_only_plain_keys_and_known_uploads(tmp_path):
    u = Uploads(tmp_path)
    with pytest.raises(ValueError):
        u.start("../../evil", 1, name="x", ext=".mp4")
    with pytest.raises(KeyError):
        u.add(KEY, 0, b"x")


def test_abandoned_uploads_are_cleared(tmp_path):
    u = Uploads(tmp_path)
    u.start(KEY, 10, name="room", ext=".mp4")
    old = time.time() - (KEEP_DAYS + 1) * 86400
    for p in u.parts.iterdir():
        os.utime(p, (old, old))
    u.start("ffffffffff", 10, name="other", ext=".mp4")
    assert {p.stem for p in u.parts.iterdir()} == {"ffffffffff"}
