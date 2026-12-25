"""names.py: names people give to objects, and where else they count."""
import json

import pytest

import names


def thing(oid, x, label="cube", size=0.4):
    h = size / 2 / 3 ** 0.5
    return {"id": oid, "label": label, "center": [x, 0, 0], "bbox_min": [x - h, -h, -h], "bbox_max": [x + h, h, h]}


@pytest.fixture
def scans(tmp_path, monkeypatch):
    """Three snapshots of a room, compared one after the other. The bucket is #0, then #5, then #2."""
    monkeypatch.setattr(names, "SCANS_DIR", tmp_path)

    def objects(scan, *things):
        (tmp_path / scan / "semantic").mkdir(parents=True, exist_ok=True)
        (tmp_path / scan / "semantic" / "objects.json").write_text(json.dumps({"objects": things}))

    def compared(before, after, *matches):
        d = tmp_path / after / "diff" / before
        d.mkdir(parents=True)
        (d / "diff.json").write_text(json.dumps({"matches": matches}))

    objects("mon", thing(0, 0.0), thing(1, 2.0, "ball"))
    objects("tue", thing(5, 1.0), thing(1, 2.0, "ball"))
    objects("wed", thing(2, 1.0), thing(3, 2.0, "ball"))
    compared("mon", "tue", [0, 5], [1, 1])
    compared("tue", "wed", [5, 2], [1, 3])
    return objects


def test_a_name_counts_for_the_same_thing_everywhere(scans):
    assert names.all_names() == {}
    assert names.rename("tue", 5, "  my  bucket ") == "my bucket"
    assert names.all_names() == {("mon", 0): "my bucket", ("tue", 5): "my bucket", ("wed", 2): "my bucket"}


def test_a_thing_has_one_name_and_an_empty_one_brings_the_first_back(scans):
    names.rename("mon", 0, "bucket")
    names.rename("wed", 2, "bin")
    names.rename("mon", 1, "football")
    known = names.all_names()
    assert known[("mon", 0)] == "bin" and known[("wed", 3)] == "football"
    assert names.rename("tue", 5, "") == "cube"
    assert set(names.all_names().values()) == {"football"}


def test_a_name_stays_with_its_place_when_objects_are_found_again(scans):
    names.rename("mon", 0, "bucket")
    scans("mon", thing(0, 2.0, "ball"), thing(1, 0.02), thing(2, 0.0, "room", size=5))  # numbered anew
    assert names.all_names()[("mon", 1)] == "bucket"
    scans("mon", thing(0, 2.0, "ball"))  # not found this time
    assert ("mon", 0) not in names.all_names()


def test_no_such_object(scans):
    with pytest.raises(KeyError):
        names.rename("mon", 9, "x")


def test_given_names_show_in_comparisons_and_timelines(scans):
    names.rename("wed", 2, "bucket")
    d = {"before": "mon", "after": "tue", "changes": [{"label": "cube", "id_before": 0, "id_after": 5},
                                                      {"label": "ball", "id_after": 1}]}
    assert [c["label"] for c in names.on_diff(d)["changes"]] == ["bucket", "ball"]
    h = {"scans": [{"name": "mon"}, {"name": "tue"}],
         "tracks": [{"label": "cube", "scans": [None, {"id": 5, "label": "cube"}]}]}
    assert names.on_history(h)["tracks"][0]["label"] == "bucket"


def test_search_finds_a_thing_by_its_given_name(scans):
    import numpy as np

    from search import SceneIndex, search

    class Eyes:  # everything looks like a ball to it
        embed_query = staticmethod(lambda q: np.array([0.0, 1.0]))
        probability = staticmethod(lambda cos: cos / 2)

    objects = [{**thing(0, 0.0), "structure": False}, {**thing(1, 2.0, "ball"), "structure": False}]
    index = SceneIndex("mon", objects, np.eye(2))
    assert search(index, Eyes, "bucket")[0]["label"] == "ball"
    hit = search(index, Eyes, "Bucket", given={0: "my blue bucket"})[0]
    assert (hit["label"], hit["probability"]) == ("my blue bucket", 1.0)
    assert search(index, Eyes, "red bucket", given={0: "my blue bucket"})[0]["label"] == "ball"


def test_search_counts_a_guessed_name_after_what_clearly_looks_like_it():
    import numpy as np

    from search import SceneIndex, search

    class Eyes:
        embed_query = staticmethod(lambda q: np.array([1.0]))
        probability = staticmethod(lambda cos: cos)

    def hits(query, looks, given=None):
        objects = [{**thing(i, i, label), "structure": False} for i, (label, _) in enumerate(looks)]
        index = SceneIndex("mon", objects, np.array([[cos] for _, cos in looks]))
        return [(r["label"], r["named"]) for r in search(index, Eyes, query, given=given)]

    # the kettle of a real room: the desk looked a little more like one
    assert hits("kettle", [("desk", 0.006), ("kettle", 0.005), ("bag", 0.004)])[:2] == [("kettle", True), ("desk", False)]
    # a wrong guess does not get past the real thing
    assert hits("kettle", [("kettle", 0.005), ("jug", 0.6)]) == [("jug", False), ("kettle", True)]
    # a guess that somebody corrected no longer counts
    assert hits("kettle", [("desk", 0.006), ("kettle", 0.005)], {1: "jug"})[0] == ("desk", False)


def test_one_or_many_is_the_same_word():
    assert names.says("shoes", "shoe") and names.says("key", "my keys") and names.says("bottles", "water bottle")
    assert not names.says("glass", "glasses") and not names.says("glasses", "glass")
    assert not names.says("", "shoe")
