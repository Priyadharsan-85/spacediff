"""Read 3D Gaussian splat .ply files (as written by Brush, gsplat, the original 3DGS code...).

Only needs numpy. Reads the header to build a numpy dtype, so any set of float/int
properties works, as long as the file is binary little-endian (what splat tools write).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply_vertices(path: Path) -> np.ndarray:
    """Return the vertex element as a numpy structured array (fields = ply properties)."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a .ply file")
        fields, count, fmt, in_vertex = [], 0, None, False
        while True:
            line = f.readline().decode("ascii").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    count = int(parts[2])
                elif count:
                    break  # elements after vertex are not needed
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError("list properties in vertex element are not supported")
                fields.append((parts[2], "<" + _PLY_TYPES[parts[1]]))
        if fmt != "binary_little_endian":
            raise ValueError(f"only binary_little_endian .ply is supported, got {fmt}")
        # Skip any remaining header lines after an early break.
        if line != "end_header":
            while f.readline().strip() != b"end_header":
                pass
        data = np.fromfile(f, dtype=np.dtype(fields), count=count)
    return data


def read_splat_centers(path: Path) -> np.ndarray:
    v = read_ply_vertices(path)
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)


def solid_splats(v: np.ndarray, min_opacity: float = 0.15, max_size: float = 5.0) -> np.ndarray:
    """Splats that sit on a surface, not "haze": a trained splat also fills the air with big,
    nearly transparent blobs that make the photos look right but belong to no object. Those are
    the ones under `min_opacity`, or more than `max_size` x the median splat's largest axis.
    (Splats without opacity / scale fields count as solid.)"""
    names = v.dtype.names or ()
    keep = np.ones(len(v), bool)
    if "opacity" in names:
        keep &= 1 / (1 + np.exp(-v["opacity"].astype(np.float64))) >= min_opacity
    if all(f"scale_{i}" in names for i in range(3)):
        size = np.exp(np.stack([v[f"scale_{i}"] for i in range(3)], 1).astype(np.float64)).max(1)
        keep &= size <= max_size * np.median(size)
    return keep


def splat_colors(v: np.ndarray) -> np.ndarray:
    """Base RGB colour (0..1) from the 0th spherical-harmonic coefficients."""
    rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1) * SH_C0 + 0.5
    return np.clip(rgb, 0, 1)


def write_ply_vertices(path: Path, v: np.ndarray) -> None:
    """Write a structured array (as returned by read_ply_vertices) as binary little-endian .ply."""
    names = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort",
             "i4": "int", "u4": "uint", "f4": "float", "f8": "double"}
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(v)}"]
    for name in v.dtype.names:
        header.append(f"property {names[v.dtype[name].str.lstrip('<>|=')]} {name}")
    header.append("end_header")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        v.astype(v.dtype.newbyteorder("<")).tofile(f)


def transform_splats(v: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Apply x' = s R x + t to a splat cloud: positions, sizes, orientations (and normals)."""
    from sim3 import quat_multiply  # local import: sim3 lives next to this file
    from colmap_io import rotmat2qvec

    out = v.copy()
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    xyz = s * xyz @ R.T + t
    out["x"], out["y"], out["z"] = xyz.T
    names = v.dtype.names
    for i in range(3):
        if f"scale_{i}" in names:
            out[f"scale_{i}"] = v[f"scale_{i}"] + np.log(s)  # scales are stored as log(size)
    if "nx" in names:
        n = np.stack([v["nx"], v["ny"], v["nz"]], axis=1) @ R.T
        out["nx"], out["ny"], out["nz"] = n.T
    if "rot_0" in names:  # (w, x, y, z): rotate each splat's own orientation by R
        q = np.stack([v[f"rot_{i}"] for i in range(4)], axis=1).astype(np.float64)
        q = quat_multiply(rotmat2qvec(R)[None, :], q)
        for i in range(4):
            out[f"rot_{i}"] = q[:, i]
    return out
