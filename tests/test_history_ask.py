"""History tracks and questions on a tiny hand-made 3-scan history (no models needed)."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

import align as al
import history as hist
from ask import Asker, parse
from sim3 import Sim3

LABELS = {"cube": 0, "ball": 1}


def obj(i, label, centre, size=0.3):
    c = np.array(centre, float)
    return {"id": i, "label": label, "num_splats": 500, "num_views": 6, "structure": False,
            "center": c.tolist(), "bbox_min": (c - size / 2).tolist(), "bbox_max": (c + size / 2).tolist()}


def emb(label):
    e = np.zeros(8)
    e[LABELS[label]] = 1
    return e


def write_scan(name, objects, day):
    d = hist.SCANS_DIR / name
    (d / "semantic").mkdir(parents=True, exist_ok=True)
    (d / "semantic" / "objects.json").write_text(json.dumps({"objects": objects}))
    np.save(d / "semantic" / "object_embeddings.npy", np.array([emb(o["label"]) for o in objects]))
    created = (datetime(2026, 12, 1) + timedelta(days=day)).isoformat()
    (d / "meta.json").write_text(json.dumps({"name": name, "created": created, "metres_per_unit": 1.0}))


def write_diff(before, after, changes, matches):
    out = al.diff_dir(before, after)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diff.json").write_text(json.dumps({
        "before": before, "after": after, "align": {"after_to_before": Sim3().to_json()},
        "changes": changes, "matches": matches}))


@pytest.fixture(scope="module")
def history():
    # mon: cube + ball; tue: cube moved 1 m, ball gone; wed: ball back (new id), cube stays
    write_scan("h_mon", [obj(0, "cube", [0, 0, 0]), obj(1, "ball", [1, 0, 1])], 0)
    write_scan("h_tue", [obj(0, "cube", [1, 0, 0])], 1)
    write_scan("h_wed", [obj(0, "cube", [1, 0, 0]), obj(5, "ball", [1, 0, 1])], 2)
    write_diff("h_mon", "h_tue", [
        {"type": "moved", "label": "cube", "id_before": 0, "id_after": 0, "from": [0, 0, 0], "to": [1, 0, 0],
         "distance": 1.0, "confidence": 0.9},
        {"type": "removed", "label": "ball", "id_before": 1, "confidence": 1.0}], [[0, 0]])
    write_diff("h_tue", "h_wed", [{"type": "added", "label": "ball", "id_after": 5, "confidence": 1.0}], [[0, 0]])
    return hist.build("test_week", ["h_mon", "h_tue", "h_wed"], log=lambda *_: None)


def tag(name, room):
    p = hist.SCANS_DIR / name / "meta.json"
    p.write_text(json.dumps(json.loads(p.read_text()) | {"room": room}))


def test_a_rooms_timeline_builds_itself_and_follows_its_snapshots(history):
    quiet = {"log": lambda *_: None}
    for n in ("h_mon", "h_tue"):
        tag(n, "h_mon")
    assert {"name": "h_mon", "snapshots": 2} in hist.listing()
    assert [s["name"] for s in hist.current("h_mon", **quiet)["scans"]] == ["h_mon", "h_tue"]
    tag("h_wed", "h_mon")  # a third video of the room
    h = hist.current("h_mon", **quiet)
    assert [s["name"] for s in h["scans"]] == ["h_mon", "h_tue", "h_wed"] and h["auto"]
    assert hist.current("h_mon", **quiet)["created"] == h["created"]  # nothing new: not built again
    old = {k: v for k, v in h.items() if k != "made_by"} | {"created": "long ago"}  # by an older version
    hist.history_path("h_mon").write_text(json.dumps(old))
    assert hist.current("h_mon", **quiet)["created"] != "long ago"
    assert hist.current("nowhere", **quiet) is None


def test_questions_use_the_titles_people_gave(history):
    h = json.loads(json.dumps(history))
    h["scans"][1]["title"] = "Tuesday, tidy"
    h["scans"][2]["title"] = "3 Dec 2026, 00:00"
    a = Asker(h)
    assert a.scan_name(0) == "h_mon (2026-12-01)"
    assert a.scan_name(1).startswith("Tuesday, tidy (") and a.scan_name(2) == "3 Dec 2026, 00:00"


class FakeSiglip:
    def embed_query(self, text):
        return emb("ball" if "ball" in text else "cube") * (0.01 if "vague" in text else 1)

    def probability(self, cosine):
        return cosine


class FakeIndex:
    def __init__(self, scan):
        objs = json.loads((hist.SCANS_DIR / scan / "semantic" / "objects.json").read_text())["objects"]
        self.objects = objs
        self.E = np.array([emb(o["label"]) for o in objs])

    def scores(self, q):
        return self.E @ q


@pytest.fixture(scope="module")
def asker(history):
    a = Asker(history, FakeSiglip())
    a._indexes = {s["name"]: FakeIndex(s["name"]) for s in history["scans"]}
    return a


def test_tracks_follow_objects_and_rejoin_gaps(history):
    by_label = {t["label"]: t for t in history["tracks"]}
    assert by_label["cube"]["present"] == [True, True, True]
    assert [e["type"] for e in by_label["cube"]["events"]] == ["moved"]
    assert by_label["ball"]["present"] == [True, False, True]  # one track with a gap, not two
    assert [e["type"] for e in by_label["ball"]["events"]] == ["removed", "added"]


@pytest.mark.parametrize("question,expected", [
    ("when did the cube move?", "moved 1.00 m between h_mon"),
    ("when did the ball come back?", "came back between h_tue"),
    ("when was the ball removed?", "was removed between h_mon"),
    ("is the ball still there?", "Yes"),
    ("how far did the cube move?", "1.00 m"),
    ("what changed between h_tue and h_wed?", "1 change"),
    ("what changed between h_mon and h_tue?", "2 changes"),
])
def test_answers(asker, question, expected):
    assert expected in asker.ask(question).text


def test_doubtful_changes_are_told_apart(history):
    h = json.loads(json.dumps(history))
    ball = next(t for t in h["tracks"] if t["label"] == "ball")
    ball["events"][0]["doubt"] = "seen clearly in only one photo"
    text = Asker(h).ask("what changed between h_mon and h_tue?").text
    assert text.startswith("1 change ") and text.endswith("Maybe also: ball removed.")
    ball["events"][1]["doubt"] = "seen clearly in only one photo"
    assert "Nothing certain" in Asker(h).ask("what changed between h_tue and h_wed?").text


def test_answer_points_the_viewer_at_the_object(asker):
    a = asker.ask("where is the ball?")
    assert a.scan == "h_wed"
    assert a.focus == pytest.approx([1, 0, 1])


@pytest.mark.parametrize("question,intent,obj,kind", [
    ("When did the red cube move?", "when", "red cube", "moved"),
    ("when was my green ball removed", "when", "green ball", "removed"),
    ("Where was the mug last seen?", "where", "mug", None),
    ("how far did the chair move", "how_far", "chair", None),
    ("is the laptop still there?", "still_there", "laptop", None),
    ("what changed since monday?", "what_changed", None, None),
])
def test_parse(question, intent, obj, kind):
    assert parse(question) == (intent, obj, kind)


def test_a_thing_indexing_was_unsure_of_is_followed_once_it_changes():
    vase, haze = (obj(i, "ball", [i, 0, 1]) | {"structure": True, "unsure": True} for i in (3, 4))
    write_scan("u_mon", [obj(0, "cube", [0, 0, 0]), vase, haze], 0)
    write_scan("u_tue", [obj(0, "cube", [0, 0, 0])], 1)
    write_diff("u_mon", "u_tue", [{"type": "removed", "label": "ball", "id_before": 3, "confidence": 1.0}], [[0, 0]])
    tracks = hist.build("unsure", ["u_mon", "u_tue"], log=lambda *_: None)["tracks"]
    assert [(t["label"], t["present"]) for t in tracks] == [("ball", [True, False]), ("cube", [True, True])]


def test_an_answer_says_when_it_may_be_about_something_else(asker, history, monkeypatch):
    assert "sure" not in asker.ask("where is the ball?").text and "Nothing" not in asker.ask("where is the ball?").text
    text = asker.ask("when did the vague thing move?").text  # looks a little like the cube, and is not called that
    assert text.startswith('Nothing here clearly matches "vague thing". The closest is the cube. The cube moved')
    # its guessed name is what was asked for: before something that looks a little more like it
    monkeypatch.setattr(FakeSiglip, "embed_query", lambda self, text: emb("ball") * 0.02 + emb("cube") * 0.01)
    a = asker.ask("where is the cube?")
    assert a.track == next(t["track"] for t in history["tracks"] if t["label"] == "cube")
    assert a.text.endswith("SpaceDiff is not sure that this is the cube.")


def test_a_thing_with_two_names_gets_the_one_the_comparison_uses():
    assert hist.one_name(["mug", "cup"]) == "cup" and hist.one_name(["mug", "mug", "cup"]) == "mug"
    write_scan("n_mon", [obj(0, "ball", [0, 0, 0])], 0)
    write_scan("n_tue", [obj(0, "cube", [1, 0, 0])], 1)
    for name in ("ball", "cube"):
        write_diff("n_mon", "n_tue", [{"type": "moved", "label": name, "id_before": 0, "id_after": 0, "from": [0, 0, 0],
                                       "to": [1, 0, 0], "distance": 1.0, "confidence": 0.9}], [[0, 0]])
        assert [t["label"] for t in hist.build("two_names", ["n_mon", "n_tue"], log=lambda *_: None)["tracks"]] == [name]


def test_a_maybe_is_told_as_one(asker, history):
    h = json.loads(json.dumps(history))
    for t in h["tracks"]:
        for e in t["events"]:
            e["doubt"] = "seen clearly in only one photo"
    a = Asker(h, FakeSiglip())
    a._indexes = asker._indexes
    assert "The cube may have moved 1.00 m between" in a.ask("when did the cube move?").text
    assert "may have been removed between" in a.ask("when was the ball removed?").text
    assert "may have come back between" in a.ask("when did the ball come back?").text
    assert a.ask("how far did the cube move?").text.endswith("SpaceDiff is not sure about that.")
    assert "may have moved" in a.ask("tell me about the cube").text


def test_a_timeline_follows_what_people_say_about_the_changes():
    import answers

    def box(at):
        return [[x - 0.15 for x in at], [x + 0.15 for x in at]]

    write_scan("m_mon", [obj(0, "cube", [0, 0, 0]), obj(1, "ball", [2, 0, 1])], 0)
    write_scan("m_tue", [obj(0, "cube", [1, 0, 0])], 1)
    write_diff("m_mon", "m_tue", [
        {"type": "moved", "label": "cube", "id_before": 0, "id_after": 0, "from": [0, 0, 0], "to": [1, 0, 0], "distance": 1.0,
         "confidence": 0.9, "doubt": "seen in few photos", "bbox_before": box([0, 0, 0]), "bbox_after": box([1, 0, 0])},
        {"type": "removed", "label": "ball", "id_before": 1, "confidence": 1.0, "bbox_before": box([2, 0, 1])}], [[0, 0]])
    for n in ("m_mon", "m_tue"):
        tag(n, "m_mon")

    def now():
        h = hist.current("m_mon", log=lambda *_: None)
        a = Asker(h, FakeSiglip())
        a._indexes = {s["name"]: FakeIndex(s["name"]) for s in h["scans"]}
        return a

    def say(kind, before, after, said):
        diff = json.loads((al.diff_dir("m_mon", "m_tue") / "diff.json").read_text())
        answers.answer(diff, kind, before, after, said)

    everything = "what changed between m_mon and m_tue?"
    assert now().ask(everything).text.endswith("ball removed. Maybe also: cube moved 1.00 m.")
    say("moved", 0, 0, "right")  # a confirmed maybe is certain
    say("removed", 1, None, "wrong")
    assert now().ask(everything).text.endswith(": cube moved 1.00 m.") and "ball" not in now().ask(everything).text
    assert "not removed" in now().ask("where is the ball?").text
    assert now().ask("is the ball still there?").text.startswith("Probably")
    say("moved", 0, 0, "")  # both taken back
    say("removed", 1, None, "")
    assert now().ask(everything).text.endswith("ball removed. Maybe also: cube moved 1.00 m.")
    assert now().ask("is the ball still there?").text.startswith("No")
