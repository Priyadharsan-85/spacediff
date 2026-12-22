"""Stand a sideways video upright.

A phone decides which way is up when the recording starts. Press record while it lies flat, and the
whole video may be on its side. COLMAP does not mind, but everything after it does: SAM and SigLIP
know chairs that stand, and the alignment takes the pictures' level edge as level.

The cameras themselves show it. Whoever films a room turns around the vertical, so the picture axis
that turns least is the vertical one. If that is the picture's width, the video lies on its side. The
pictures and the camera poses are then turned a quarter; the room itself stays where it is, so
nothing has to be solved again.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import Camera, Image, read_model, read_points, rotmat2qvec, write_cameras_bin, write_images_bin  # noqa: E402

CLEARLY = 0.15  # so much steadier has to be the width than the height: 0 to 1, a full lap is about 1
CLOCKWISE = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # camera axes, when the picture turns clockwise


def quarter_turn(images, points: np.ndarray) -> int:
    """How to turn the pictures: 0 = they stand, 1 = a quarter clockwise, -1 = a quarter back."""
    images = list(images)
    if len(images) < 3:
        return 0
    right, down, ahead = (np.array([im.R[k] for im in images]) for k in range(3))
    width = right.mean(axis=0)
    if np.linalg.norm(width) - np.linalg.norm(down.mean(axis=0)) < CLEARLY:
        return 0
    # Which side is the floor? Most of a room is below a phone at chest height, and people look
    # down at it rather than up.
    width /= np.linalg.norm(width)
    below = np.mean(ahead @ width)
    if len(points) >= 100:
        away = (points - np.median([im.center for im in images], axis=0)) @ width
        below += np.mean(np.sign(away))
    return 1 if below > 0 else -1


def turned_camera(cam: Camera, turn: int) -> Camera:
    fx, fy, cx, cy = cam.intrinsics()
    middle = (cam.height - cy, cx) if turn == 1 else (cy, cam.width - cx)
    return Camera(cam.id, "PINHOLE", cam.height, cam.width, np.array([fy, fx, *middle]))


def turned_image(im: Image, turn: int) -> Image:
    Q = CLOCKWISE if turn == 1 else CLOCKWISE.T
    return Image(im.id, rotmat2qvec(Q @ im.R), Q @ im.tvec, im.camera_id, im.name)


def stand_up(pictures: Path, model: Path) -> int:
    """Turn a scan's undistorted pictures and its cameras if they lie on their side."""
    from PIL import Image as PILImage

    cameras, images = read_model(model)
    turn = quarter_turn(images.values(), read_points(model / "points3D.bin"))
    if not turn or not all(c.is_pinhole for c in cameras.values()):
        return 0
    how = PILImage.Transpose.ROTATE_270 if turn == 1 else PILImage.Transpose.ROTATE_90  # PIL turns the other way
    for im in images.values():
        path = pictures / im.name
        with PILImage.open(path) as picture:
            upright = picture.transpose(how)
        upright.save(path, quality=95)
    write_cameras_bin(model / "cameras.bin", {k: turned_camera(c, turn) for k, c in cameras.items()})
    write_images_bin(model / "images.bin", {k: turned_image(i, turn) for k, i in images.items()})
    return turn
