"""answers.py: is a change right, and the score of a real room."""
import json

import pytest

import answers


def box(x, size=0.4):
    h = size / 2 / 3 ** 0.5
    return [[x - h, -h, -h], [x + h, h, h]]


def change(kind, x, oid, label="cube", to=None, **more):
    c = {"type": kind, "label": label, "confidence": 0.9, **more}
    if kind != "added":
        c |= {"id_before": oid, "bbox_before": box(x)}
    if kind != "removed":
        c |= {"id_after": oid, "bbox_after": box(x if to is None else to)}
    return c


@pytest.fixture
def room(tmp_path, monkeypatch):
    monkeypatch.setattr(answers, "SCANS_DIR", tmp_path)
    for scan in ("mon", "tue"):
        (tmp_path / scan).mkdir()
        (tmp_path / scan / "meta.json").write_text(json.dumps({"created": f"{scan} 9:00"}))
    (tmp_path / "tue" / "diff" / "mon").mkdir(parents=True)

    def compared(*changes):
        diff = {"before": "mon", "after": "tue", "changes": list(changes)}
        (tmp_path / "tue" / "diff" / "mon" / "diff.json").write_text(json.dumps(diff))
        return diff

    compared.dir = tmp_path
    return compared


def three():
    return (change("moved", 0, 1, "chair", to=2), change("removed", 4, 2, "bag"),
            change("added", 6, 3, "mug", doubt="partly hidden"), change("not_scanned", 9, 4, "lamp"))


def test_answers_make_a_score(room):
    d = room(*three())
    assert answers.on_diff(d)["score"]["certain"] == {"right": 0, "wrong": 0, "open": 2}
    answers.answer(room(*three()), "moved", 1, 1, "right")
    answers.answer(room(*three()), "removed", 2, None, "wrong")
    answers.answer(room(*three()), "added", None, 3, "right")
    assert answers.missed("mon", "tue", "  folded   clothes ") == ["folded clothes"]
    d = answers.on_diff(room(*three()))
    assert [c.get("answer") for c in d["changes"]] == ["right", "wrong", "right", None]
    assert d["score"] == {"certain": {"right": 1, "wrong": 1, "open": 0}, "maybe": {"right": 1, "wrong": 0, "open": 0},
                          "found": 2, "real": 3, "gone": []}


def test_an_answer_can_change_and_be_taken_back(room):
    answers.answer(room(*three()), "removed", 2, None, "wrong")
    d = answers.answer(room(*three()), "removed", 2, None, "right")
    assert d["changes"][1]["answer"] == "right" and d["score"]["certain"]["wrong"] == 0
    d = answers.answer(room(*three()), "removed", 2, None, "")
    assert "answer" not in d["changes"][1]
    assert not (room.dir / "tue" / "diff" / "mon" / "answers.json").exists()


def test_two_changes_that_overlap_keep_their_own_answers(room):
    # a patch of bed sheet and a circle printed on it: the answer to one wiped out the other's
    both = lambda: room(change("added", 0, 1, "towel"), change("added", 0.1, 2, "ball"))
    answers.answer(both(), "added", None, 1, "wrong")
    d = answers.answer(both(), "added", None, 2, "right")
    assert [c.get("answer") for c in d["changes"]] == ["wrong", "right"]
    d = answers.on_diff(room(change("added", 0.1, 7, "ball"), change("added", 0, 8, "towel")))
    assert [c.get("answer") for c in d["changes"]] == ["right", "wrong"]
    d = answers.answer(both(), "added", None, 1, "")
    assert [c.get("answer") for c in d["changes"]] == [None, "right"]


def test_answers_follow_the_place_when_the_room_is_compared_again(room):
    answers.answer(room(*three()), "moved", 1, 1, "right")
    answers.answer(room(*three()), "removed", 2, None, "wrong")
    # numbered anew, a little shifted; the wrong one is gone, which is no loss
    d = answers.on_diff(room(change("moved", 0.05, 7, "seat", to=2.05), change("moved", 0, 8, to=5)))
    assert [c.get("answer") for c in d["changes"]] == ["right", None]
    assert d["score"]["real"] == 1 and d["score"]["gone"] == []


def test_a_real_change_that_is_no_longer_reported_counts_as_missed(room):
    answers.answer(room(*three()), "removed", 2, None, "right")
    d = answers.on_diff(room(change("added", 4, 2, "bag")))  # there, but another kind of change
    assert d["score"]["gone"] == ["bag (removed)"]
    assert (d["score"]["found"], d["score"]["real"]) == (0, 1)


def test_a_snapshot_built_again_keeps_only_the_words(room):
    answers.answer(room(*three()), "moved", 1, 1, "right")
    answers.missed("mon", "tue", "clothes")
    (room.dir / "mon" / "meta.json").write_text(json.dumps({"created": "later"}))
    d = answers.on_diff(room(*three()))
    assert "answer" not in d["changes"][0] and d["missed"] == ["clothes"] and d["score"]["gone"] == []


def test_missed_things_are_listed_once_and_can_be_taken_off(room):
    room(*three())
    answers.missed("mon", "tue", "Clothes")
    assert answers.missed("mon", "tue", "clothes") == ["clothes"]
    assert answers.missed("mon", "tue", "   ") == ["clothes"]
    assert answers.missed("mon", "tue", "CLOTHES", there=False) == []


def test_what_is_shown_leaves_out_the_wrong_ones(room):
    answers.answer(room(*three()), "removed", 2, None, "wrong")
    answers.answer(room(*three()), "added", None, 3, "right")
    d = answers.settle(answers.on_diff(room(*three())))
    assert [c["label"] for c in d["changes"]] == ["chair", "mug", "lamp"]
    assert not any("doubt" in c for c in d["changes"])


def test_no_such_change_or_answer(room):
    with pytest.raises(KeyError):
        answers.answer(room(*three()), "removed", 99, None, "right")
    with pytest.raises(KeyError):
        answers.answer(room(*three()), "not_scanned", 4, 4, "right")
    with pytest.raises(ValueError):
        answers.answer(room(*three()), "removed", 2, None, "perhaps")


def test_the_command_prints_the_score(room, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["answers.py"])
    assert answers.main() == 0 and "Nothing checked yet" in capsys.readouterr().out
    answers.answer(room(*three()), "moved", 1, 1, "right")
    answers.answer(room(*three()), "removed", 2, None, "wrong")
    answers.missed("mon", "tue", "clothes")
    answers.main()
    out = capsys.readouterr().out
    assert "1 of 2 (50%)" in out and "missed: clothes" in out and "not answered yet                1" in out
