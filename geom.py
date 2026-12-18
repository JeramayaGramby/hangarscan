"""Pose helpers shared by the planner and the simulator.

This module does not know about the unknown object.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("zero-length axis")
    return v / n


def pose_from_axes(origin: np.ndarray, x_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """Sensor pose. Columns of R are the sensor X/Y/Z axes in world coordinates.

    The optical axis is +Z. X is the profile-line axis for a laser profiler.
    """
    z = normalize(z_axis)
    x = normalize(x_axis)
    y = np.cross(z, x)
    y = normalize(y)
    x = normalize(np.cross(y, z))
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, y, z])
    pose[:3, 3] = np.asarray(origin, dtype=float)
    if np.linalg.det(pose[:3, :3]) < 0:
        raise RuntimeError("pose basis is left-handed")
    return pose


def look_down(origin: np.ndarray, line_axis: np.ndarray = (0.0, 1.0, 0.0)) -> np.ndarray:
    """Look straight down. The laser line runs along `line_axis` (default world +Y)."""
    return pose_from_axes(origin, line_axis, (0.0, 0.0, -1.0))


def look_at(origin: np.ndarray, target: np.ndarray, line_axis: np.ndarray) -> np.ndarray:
    z_axis = np.asarray(target, dtype=float) - np.asarray(origin, dtype=float)
    return pose_from_axes(origin, line_axis, z_axis)


def body_bias(trans_sigma_m: np.ndarray, rot_sigma_deg: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw a small rigid bias: body-frame rotation and world-frame translation."""
    trans = rng.normal(0.0, np.asarray(trans_sigma_m, dtype=float), size=3)
    angles = rng.normal(0.0, np.asarray(rot_sigma_deg, dtype=float), size=3)
    rot = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    return rot, trans


def apply_bias(poses: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Apply one body-frame rotation and one world translation to every pose."""
    out = np.array(poses, dtype=float, copy=True)
    out[:, :3, :3] = np.einsum("nij,jk->nik", out[:, :3, :3], rot)
    out[:, :3, 3] = out[:, :3, 3] + np.asarray(trans, dtype=float)
    return out


def faro_sigma_m(ranges_m: np.ndarray, spec: dict) -> np.ndarray:
    """Datasheet 3D point accuracy: 2 mm at 10 m, 3.5 mm at 25 m, then +0.1 mm/m."""
    r = np.asarray(ranges_m, dtype=float)
    s10 = spec["sigma_mm_at_10m"] / 1000.0
    s25 = spec["sigma_mm_at_25m"] / 1000.0
    extra = spec["extra_mm_per_m_beyond_25m"] / 1000.0
    sigma = np.empty_like(r)
    near = r <= 10.0
    mid = (r > 10.0) & (r <= 25.0)
    far = r > 25.0
    sigma[near] = s10
    sigma[mid] = s10 + (s25 - s10) * (r[mid] - 10.0) / 15.0
    sigma[far] = s25 + extra * (r[far] - 25.0)
    return sigma


def undo_body_bias(poses: np.ndarray, rot: np.ndarray, trans_z: float) -> np.ndarray:
    """Remove a body-frame rotation and a world Z translation from pose estimates.

    XY translation and yaw are left alone. A flat floor cannot observe them.
    """
    out = np.array(poses, dtype=float, copy=True)
    out[:, :3, :3] = np.einsum("nij,jk->nik", out[:, :3, :3], rot.T)
    out[:, 2, 3] = out[:, 2, 3] - trans_z
    return out
