"""Cut everything out of a photo: SAM 2.1, asked about a grid of points.

SAM answers one question: what is the thing at this point? To get every thing, it is asked about
32 x 32 points, as Meta's own automatic mask generator does. Each point gives three masks (a part, a
thing, a group). Those that SAM itself is not sure of are dropped, and so are those whose outline
depends on where exactly the line between inside and outside is drawn. Many points lie on the same
thing, so of masks that cover the same place only the best one stays.

How the photo is made ready matters more than it looks. SAM wants a square: a photo that is stretched
to one gives other masks for one thing in five than a photo that is filled up to one, and another way of
resizing still changes one in a hundred.
"""

from __future__ import annotations

import numpy as np
from PIL import Image as PILImage

MODEL = "facebook/sam2.1-hiera-tiny"  # fits a 4 GB card; -small, -base-plus and -large also exist
SIDE = 1024        # of the square that SAM looks at
FILL = 114         # grey, below or beside the photo
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # of the colours it was trained on
GRID = 32          # points along each side of the photo
AT_ONCE = 64       # points per run of the mask decoder
DRAWN_AT_ONCE = 16  # masks at full size: hundreds of them fill the card
SURE = 0.88        # SAM's own guess at how good a mask is
STABLE, SHIFT = 0.95, 0.95  # overlap of the masks for a line this much stricter and looser
SAME = 0.7         # overlap of the boxes of two masks of the same thing


def fit(W: int, H: int) -> tuple[int, int]:
    """The size of a photo in the square."""
    return round(W * SIDE / max(W, H)), round(H * SIDE / max(W, H))


def in_a_square(photo: PILImage.Image) -> np.ndarray:
    import cv2

    w, h = fit(*photo.size)
    square = np.full((SIDE, SIDE, 3), FILL, np.uint8)
    square[:h, :w] = cv2.resize(np.asarray(photo), (w, h), interpolation=cv2.INTER_LINEAR)
    return square


class CutOut:
    def __init__(self, model: str = MODEL, half: bool = True):
        import torch
        from transformers import Sam2Model, logging

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # FP16 on a GPU: about 2x faster, same masks (IoU >= 0.995 against FP32 on the demo frames)
        self.dtype = torch.float16 if half and self.device == "cuda" else torch.float32
        level = logging.get_verbosity()
        logging.set_verbosity_error()  # Meta's file also holds the part for videos: a warning, every time
        try:
            self.model = Sam2Model.from_pretrained(model, dtype=self.dtype).to(self.device).eval()
        finally:
            logging.set_verbosity(level)

    def __call__(self, photo: PILImage.Image) -> np.ndarray:
        """(N, H, W) masks, at the size of the photo. None at all is possible: a bare wall."""
        import torch
        from torch.nn.functional import interpolate
        from torchvision.ops import masks_to_boxes, nms

        def resized(masks, size):
            return interpolate(masks[:, None].to(self.dtype), size, mode="bilinear", align_corners=False)[:, 0]

        W, H = photo.size
        w, h = fit(W, H)
        pixels = torch.from_numpy(in_a_square(photo)).to(self.device).float() / 255
        pixels = (pixels - torch.tensor(MEAN, device=self.device)) / torch.tensor(STD, device=self.device)
        at = (torch.arange(GRID, device=self.device) + 0.5) / GRID
        points = torch.stack(torch.meshgrid(at * W * SIDE / max(W, H), at * H * SIDE / max(W, H), indexing="xy"), dim=-1).reshape(-1, 2).to(self.dtype)

        kept, sure, boxes = [], [], []
        with torch.inference_mode():
            seen = self.model.get_image_embeddings(pixels.permute(2, 0, 1)[None].to(self.dtype))
            for some in points.split(AT_ONCE):
                out = self.model(image_embeddings=seen, input_points=some[None, :, None],
                                 input_labels=torch.ones(1, len(some), 1, dtype=torch.int, device=self.device),
                                 multimask_output=True)
                score = out.iou_scores.flatten().float()
                good = score > SURE
                masks = out.pred_masks.flatten(0, 2)[good]  # 256 x 256; above 0 is inside
                for few, its in zip(masks.split(DRAWN_AT_ONCE), score[good].split(DRAWN_AT_ONCE)):
                    big = resized(few, (SIDE, SIDE))
                    ok = (big > SHIFT).sum((1, 2)) > STABLE * (big > -SHIFT).sum((1, 2))
                    if ok.any():
                        kept.append(few[ok])
                        sure.append(its[ok])
                        boxes.append(masks_to_boxes(big[ok] > 0))
            if not kept:
                return np.zeros((0, H, W), bool)
            best = nms(torch.cat(boxes), torch.cat(sure), SAME)
            # every pixel that a mask touches
            return np.concatenate([(resized(resized(few, (SIDE, SIDE))[:, :h, :w] > 0, (H, W)) > 0).cpu().numpy()
                                   for few in torch.cat(kept)[best].split(DRAWN_AT_ONCE)])
