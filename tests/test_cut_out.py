"""Cutting things out of a photo, without the real SAM: what goes in, and what is made of what comes out."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import cut_out
import index_scan


def segment(tmp_path, monkeypatch, masks):
    """Run the segment stage on one photo, with a SAM that finds these masks."""
    monkeypatch.setattr(cut_out, "CutOut", lambda model, half: lambda photo: masks)
    Image.new("RGB", (64, 48), "white").save(tmp_path / "wall.jpg")
    scan = SimpleNamespace(out=tmp_path / "semantic", debug=tmp_path / "semantic" / "debug", images_dir=tmp_path,
                           keyframes=lambda: [{"name": "wall.jpg"}])
    scan.out.mkdir()
    index_scan.stage_segment(scan, SimpleNamespace(sam_model="any", precision="fp16", min_area=0.0005, max_area=0.5,
                                                   prefer="large"))
    return json.loads((scan.out / "masks.json").read_text()), np.load(scan.out / "masks" / "wall.npz")["label"]


def test_a_photo_of_a_bare_wall_has_no_cut_outs(tmp_path, monkeypatch):
    table, label = segment(tmp_path, monkeypatch, np.zeros((0, 48, 64), bool))
    assert table == [] and label.shape == (48, 64) and (label == -1).all()


def test_a_whole_thing_wins_over_its_part(tmp_path, monkeypatch):
    masks = np.zeros((3, 48, 64), bool)
    masks[0, 10:20, 10:20] = True  # a part of the second
    masks[1, 10:30, 10:40] = True
    masks[2] = True  # the wall itself: too big for a thing
    table, label = segment(tmp_path, monkeypatch, masks)
    assert [m["bbox"] for m in table] == [[10, 10, 40, 30]]
    assert (label >= 0).sum() == 600


def test_a_photo_is_filled_up_to_a_square_not_stretched():
    pytest.importorskip("cv2")
    for size, there, filled in (((100, 50), (511, 1023), (512, 0)), ((30, 40), (1023, 767), (0, 768))):
        square = cut_out.in_a_square(Image.new("RGB", size, "white"))
        assert square.shape == (1024, 1024, 3)
        assert (square[there] == 255).all() and (square[filled] == cut_out.FILL).all()


def test_points_and_masks_fit_a_photo_that_is_not_square():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    asked = []

    class FakeSam:
        """Every point gets the same thing: the left half of a 100 x 50 photo, and two masks it is not sure of."""

        def get_image_embeddings(self, pixels):
            return pixels

        def __call__(self, image_embeddings, input_points, input_labels, multimask_output):
            asked.append(input_points[0, :, 0])
            n = input_points.shape[1]
            masks = torch.full((1, n, 3, 256, 256), -9.0)
            masks[..., :128, :128] = 9.0  # of the square, whose lower half is only filling
            return SimpleNamespace(pred_masks=masks, iou_scores=torch.tensor([0.95, 0.5, 0.2]).repeat(1, n, 1))

    cut = cut_out.CutOut.__new__(cut_out.CutOut)
    cut.device, cut.dtype, cut.model = "cpu", torch.float32, FakeSam()
    masks = cut(Image.new("RGB", (100, 50)))
    points = torch.cat(asked)
    assert len(points) == cut_out.GRID ** 2
    assert points[:, 0].max() > 1000 and points[:, 1].max() < 512  # none in the filling
    assert masks.shape == (1, 50, 100)  # 1024 points on one thing are one mask
    assert masks[0, :, :49].all() and not masks[0, :, 51:].any()
    cut.model.__class__.__call__ = lambda *_, input_points, **__: SimpleNamespace(
        pred_masks=torch.zeros(1, input_points.shape[1], 3, 256, 256), iou_scores=torch.zeros(1, input_points.shape[1], 3))
    assert cut(Image.new("RGB", (100, 50))).shape == (0, 50, 100)
