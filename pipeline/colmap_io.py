"""Read and write COLMAP's binary sparse model (cameras.bin, images.bin, points3D.bin).

Only what SpaceDiff needs: cameras (intrinsics) and images (camera poses).
Format reference: https://colmap.github.io/format.html#binary-file-format

Conventions (COLMAP):
  * qvec = (w, x, y, z) rotates WORLD -> CAMERA, tvec is the translation: X_cam = R @ X + t
  * camera looks along +z, x to the right, y DOWN in the image
  * camera centre in world coordinates: C = -R.T @ t
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# model_id: (name, number of params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
MODEL_IDS = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}
# Models whose first params are (f, cx, cy) vs (fx, fy, cx, cy)
_SINGLE_FOCAL = {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy). Distortion params (if any) are ignored: use undistorted images."""
        p = self.params
        if self.model in _SINGLE_FOCAL:
            return float(p[0]), float(p[0]), float(p[1]), float(p[2])
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])

    @property
    def is_pinhole(self) -> bool:
        return self.model in ("SIMPLE_PINHOLE", "PINHOLE")


@dataclass
class Image:
    id: int
    qvec: np.ndarray  # (w, x, y, z)
    tvec: np.ndarray
    camera_id: int
    name: str

    @property
    def R(self) -> np.ndarray:
        return qvec2rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec


def qvec2rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0 (same method as COLMAP's scripts)."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
    ]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    q = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    return -q if q[0] < 0 else q


# ---------------------------------------------------------------- reading

def _read(f, fmt: str):
    size = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(size))


def read_cameras_bin(path: Path) -> dict[int, Camera]:
    cameras = {}
    with open(path, "rb") as f:
        (num,) = _read(f, "<Q")
        for _ in range(num):
            cam_id, model_id, width, height = _read(f, "<iiQQ")
            name, n_params = CAMERA_MODELS[model_id]
            params = np.array(_read(f, f"<{n_params}d"))
            cameras[cam_id] = Camera(cam_id, name, width, height, params)
    return cameras


def read_images_bin(path: Path) -> dict[int, Image]:
    images = {}
    with open(path, "rb") as f:
        (num,) = _read(f, "<Q")
        for _ in range(num):
            image_id, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(f, "<idddddddi")
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                name += c
            (n_points,) = _read(f, "<Q")
            f.seek(n_points * 24, 1)  # skip 2D points: (x, y, point3D_id) = d, d, q
            images[image_id] = Image(image_id, np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]),
                                     cam_id, name.decode("utf-8"))
    return images


def read_points(path: Path) -> np.ndarray:
    """The places (N, 3) of the sparse points, without their colours and tracks."""
    points = []
    if Path(path).exists():
        with open(path, "rb") as f:
            (num,) = _read(f, "<Q")
            for _ in range(num):
                points.append(_read(f, "<Qddd3Bd")[1:4])
                (track,) = _read(f, "<Q")
                f.seek(track * 8, 1)
    return np.array(points).reshape(-1, 3)


def read_model(model_dir: Path) -> tuple[dict[int, Camera], dict[int, Image]]:
    model_dir = Path(model_dir)
    if not (model_dir / "images.bin").exists():
        raise FileNotFoundError(f"{model_dir}/images.bin not found (text models are not supported; "
                                "convert with `colmap model_converter --output_type BIN`)")
    return read_cameras_bin(model_dir / "cameras.bin"), read_images_bin(model_dir / "images.bin")


# ---------------------------------------------------------------- writing

def write_cameras_bin(path: Path, cameras: dict[int, Camera]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cam in cameras.values():
            f.write(struct.pack("<iiQQ", cam.id, MODEL_IDS[cam.model], cam.width, cam.height))
            f.write(struct.pack(f"<{len(cam.params)}d", *cam.params))


def write_images_bin(path: Path, images: dict[int, Image]) -> None:
    """(without 2D points)"""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for img in images.values():
            f.write(struct.pack("<idddddddi", img.id, *img.qvec, *img.tvec, img.camera_id))
            f.write(img.name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def write_model(model_dir: Path, cameras: dict[int, Camera], images: dict[int, Image]) -> None:
    """Write cameras.bin, images.bin and an empty points3D.bin."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_bin(model_dir / "cameras.bin", cameras)
    write_images_bin(model_dir / "images.bin", images)
    with open(model_dir / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", 0))


def project(X: np.ndarray, image: Image, camera: Camera):
    """Project world points X (N, 3) into the image. Returns (u, v, z) arrays (pixels, depth)."""
    fx, fy, cx, cy = camera.intrinsics()
    Xc = X @ image.R.T + image.tvec
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
    return u, v, z
