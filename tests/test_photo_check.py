"""photo_check.py: the other scan's photos can take a change back."""
import json

import numpy as np
import pytest
from PIL import Image as PILImage

from colmap_io import Camera, Image, project, rotmat2qvec
from photo_check import Photos, compare_photos, differs, still_there
from render_test_views import look_at

WALL, SCREEN = np.array([0.7, 0.72, 0.75]), np.array([0.1, 0.1, 0.12])
TV = np.array([0.0, 0.0, 3.0])  # its middle; 1 m wide, on a wall 3 m away


class Snap:
    def __init__(self, places):
        self.cameras = {1: Camera(1, "PINHOLE", 160, 120, np.array([120.0, 120, 80, 60]))}
        self.images = {i: Image(i, rotmat2qvec(R), -R @ at, 1, f"{i}.png") for i, at in enumerate(places)
                       for R in [look_at(at, TV)]}


def film(folder, places, tv: bool, light=1.0):
    """Photos of a wall with or without a TV, and the TV's cut-outs."""
    snap = Snap([np.array(p, float) for p in places])
    (folder / "colmap" / "images").mkdir(parents=True)
    (folder / "semantic" / "masks").mkdir(parents=True)
    table, keyframes = [], []
    for i, im in snap.images.items():
        u, v, _ = project(TV + [[-0.5, -0.3, 0], [0.5, 0.3, 0]], im, snap.cameras[1])
        mask = np.zeros((120, 160), bool)
        mask[round(min(v)):round(max(v)), round(min(u)):round(max(u))] = True
        pixels = np.where((mask & tv)[..., None], SCREEN, WALL) * light
        PILImage.fromarray((pixels * 255).round().astype(np.uint8)).save(folder / "colmap" / "images" / im.name)
        np.savez(folder / "semantic" / "masks" / f"{i}.npz", label=np.where(mask, 0, -1))
        table.append({"keyframe": i, "label": 0})
        keyframes.append({"image_id": i, "name": im.name})
    for name, data in (("masks", table), ("keyframes", keyframes),
                       ("objects", {"objects": [{"id": 5, "masks": list(range(len(table)))}]})):
        (folder / "semantic" / f"{name}.json").write_text(json.dumps(data))
    return snap


HERE = [(-0.4, 0, 0), (0, 0, 0), (0.4, 0, 0)]
NEARLY = [(-0.35, 0.05, 0.1), (0.06, 0, -0.1), (0.45, -0.05, 0)]


@pytest.mark.parametrize("there, expected", [(True, True), (False, False)])
def test_a_plain_tv_is_still_there_only_if_the_photos_show_it(tmp_path, there, expected):
    own = Photos(tmp_path / "a", film(tmp_path / "a", HERE, tv=True))
    other = Photos(tmp_path / "b", film(tmp_path / "b", NEARLY, tv=there))
    scores = compare_photos(own, other, 5, TV)
    assert len(scores) == 3 and still_there(scores) == expected
    assert max(scores) < 0.15 if there else min(scores) > 0.8


def test_other_light_is_no_change(tmp_path):
    own = Photos(tmp_path / "a", film(tmp_path / "a", HERE, tv=True))
    darker = film(tmp_path / "b", NEARLY, tv=True, light=0.7)
    assert still_there(compare_photos(own, Photos(tmp_path / "b", darker, relight=lambda c: c / 0.7), 5, TV))


def test_photos_from_elsewhere_and_a_single_one_prove_nothing(tmp_path):
    own = Photos(tmp_path / "a", film(tmp_path / "a", HERE, tv=True))
    aside = Photos(tmp_path / "b", film(tmp_path / "b", [(2.5, 0, 1), (-2.5, 0, 1)], tv=True))
    assert compare_photos(own, aside, 5, TV) == [] and not still_there([])
    assert not still_there([0.01])


def test_a_thing_of_the_colour_behind_it_is_not_taken_back():
    """A white box against a white wall: hardly any contrast, so small differences count."""
    thing = np.zeros((24, 24), bool)
    thing[6:18, 6:18] = True
    wall = np.full((24, 24, 3), 0.8)
    box = np.where(thing[..., None], 0.84, wall)
    assert differs(box, wall, thing) > 0.9
    assert differs(box, np.full((24, 24, 3), np.nan), thing) is None
