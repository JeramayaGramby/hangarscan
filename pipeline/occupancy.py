"""Coarse occupancy from sensor points.

Unknown space starts empty in this grid. Object returns are marked occupied.
The grid is a planning aid. It is not the scored cloud.
"""

from __future__ import annotations

import numpy as np


class OccupancyGrid:
    def __init__(self, voxel_m: float = 0.5):
        self.voxel = float(voxel_m)
        self.origin = np.array([-40.0, -36.0, 0.0], dtype=float)
        size_m = np.array([80.0, 72.0, 24.0], dtype=float)
        self.shape = tuple(np.ceil(size_m / self.voxel).astype(int))
        self.occupied = np.zeros(self.shape, dtype=bool)

    def _index(self, points: np.ndarray) -> np.ndarray:
        ijk = np.floor((points - self.origin) / self.voxel).astype(int)
        for axis, n in enumerate(self.shape):
            ijk[:, axis] = np.clip(ijk[:, axis], 0, n - 1)
        return ijk

    def mark_object(self, points: np.ndarray) -> None:
        if len(points) == 0:
            return
        ijk = self._index(np.asarray(points, dtype=float))
        self.occupied[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    def bounds(self) -> np.ndarray | None:
        idx = np.argwhere(self.occupied)
        if len(idx) == 0:
            return None
        mn = self.origin + idx.min(axis=0) * self.voxel
        mx = self.origin + (idx.max(axis=0) + 1) * self.voxel
        return np.stack([mn, mx])

    def occupied_count(self) -> int:
        return int(np.count_nonzero(self.occupied))
