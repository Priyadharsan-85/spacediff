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


def splat_colors(v: np.ndarray) -> np.ndarray:
    """Base RGB colour (0..1) from the 0th spherical-harmonic coefficients."""
    rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1) * SH_C0 + 0.5
    return np.clip(rgb, 0, 1)
