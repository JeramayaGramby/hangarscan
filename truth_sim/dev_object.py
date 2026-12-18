"""Build a small stand-in object for fast metrology tests.

The file this writes is an object mesh. Only truth_sim and the executor may touch it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def write_box(path: str | Path, size: tuple[float, float, float] = (2.0, 1.0, 1.0)) -> Path:
    """Axis-aligned box sitting on the floor, centered in XY."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh = o3d.geometry.TriangleMesh.create_box(width=size[0], height=size[1], depth=size[2])
    mesh.translate((-size[0] / 2.0, -size[1] / 2.0, 0.0))
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(path), mesh):
        raise RuntimeError(f"failed to write {path}")
    return path


def box_bounds(size: tuple[float, float, float] = (2.0, 1.0, 1.0)) -> np.ndarray:
    half = np.array([size[0] / 2.0, size[1] / 2.0, 0.0])
    mn = np.array([-half[0], -half[1], 0.0])
    mx = np.array([half[0], half[1], size[2]])
    return np.stack([mn, mx])
