"""Collision checks and the coverage scorer.

Both need the object mesh, so both live on the truth side of the wall. The scorer
is a development proxy for the judge metric: surface coverage within 3 mm, and
RMS of submitted points that land inside 100 mm of the surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


@dataclass
class CollisionEvent:
    name: str
    kind: str
    clearance_m: float
    xyz: list[float]

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "clearance_m": self.clearance_m,
            "xyz": self.xyz,
        }


@dataclass
class RunLog:
    collisions: list[CollisionEvent] = field(default_factory=list)
    scans: list[dict] = field(default_factory=list)

    def add_collision(self, event: CollisionEvent) -> None:
        self.collisions.append(event)

    def as_dict(self) -> dict:
        return {
            "collision_count": len(self.collisions),
            "collisions": [c.as_dict() for c in self.collisions],
            "scans": self.scans,
        }


def check_poses(
    name: str,
    poses: np.ndarray,
    object_scene: o3d.t.geometry.RaycastingScene,
    hangar_scene: o3d.t.geometry.RaycastingScene,
    body_radius_m: float,
    object_is_watertight: bool,
    sdf_sign: float = 1.0,
) -> list[CollisionEvent]:
    """Flag a pose whose housing meets the object or the hangar structure.

    Signed distance catches a sensor that teleported inside a watertight object.
    Unsigned distance is the fallback, and it only sees contact with the shell.
    """
    if len(poses) == 0:
        return []
    origins = np.asarray(poses[:, :3, 3], dtype=np.float32)
    tensor = o3d.core.Tensor(origins, dtype=o3d.core.Dtype.Float32)
    events: list[CollisionEvent] = []

    hangar_d = hangar_scene.compute_distance(tensor).numpy()
    structure = np.where(hangar_d < 0.05)[0]
    for i in structure[:8]:
        events.append(
            CollisionEvent(name, "hangar", float(hangar_d[i]), origins[i].tolist())
        )

    if object_is_watertight:
        sdf = object_scene.compute_signed_distance(tensor).numpy() * sdf_sign
        too_close = np.where(sdf < body_radius_m)[0]
        clearances = sdf
    else:
        dist = object_scene.compute_distance(tensor).numpy()
        too_close = np.where(dist < body_radius_m)[0]
        clearances = dist
    for i in too_close[:8]:
        events.append(
            CollisionEvent(name, "object", float(clearances[i]), origins[i].tolist())
        )
    return events


def score_point_cloud(object_mesh_path: str, points: np.ndarray, n_samples: int = 60000) -> dict:
    """Score a submitted cloud against the object mesh.

    Coverage is the fraction of area-weighted surface samples that have a
    submitted point within 3 mm. RMS uses unsigned distance from each submitted
    point to the mesh, and only points inside 100 mm contribute, matching the
    stated scoring band.
    """
    mesh = o3d.io.read_triangle_mesh(object_mesh_path)
    if mesh.is_empty():
        raise RuntimeError(f"empty object mesh: {object_mesh_path}")
    mesh.compute_triangle_normals()
    mesh.compute_vertex_normals()
    sampled = mesh.sample_points_uniformly(number_of_points=int(n_samples))
    surface = np.asarray(sampled.points)
    normals = np.asarray(sampled.normals) if sampled.has_normals() else np.zeros_like(surface)

    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tmesh)

    empty = {
        "n_points": 0,
        "coverage_3mm": 0.0,
        "coverage_up_3mm": 0.0,
        "coverage_side_3mm": 0.0,
        "rms_mm": None,
        "median_mm": None,
        "points_within_3mm": 0.0,
        "points_3_to_100mm": 0.0,
    }
    if points is None or len(points) == 0:
        return empty

    pts = np.asarray(points, dtype=np.float64)
    tree = cKDTree(pts)
    surf_dist, _ = tree.query(surface, k=1, workers=-1)
    covered = surf_dist <= 0.003

    def _frac(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        return float(np.mean(covered[mask]))

    up = normals[:, 2] > 0.7
    side = np.abs(normals[:, 2]) < 0.3

    dist = scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()
    band = dist <= 0.100
    rms = float(np.sqrt(np.mean(dist[band] ** 2))) if np.any(band) else None
    median = float(np.median(dist[band])) if np.any(band) else None
    return {
        "n_points": int(len(pts)),
        "coverage_3mm": float(np.mean(covered)),
        "coverage_up_3mm": _frac(up),
        "coverage_side_3mm": _frac(side),
        "rms_mm": None if rms is None else rms * 1000.0,
        "median_mm": None if median is None else median * 1000.0,
        "points_within_3mm": float(np.mean(dist <= 0.003)),
        "points_3_to_100mm": float(np.mean((dist > 0.003) & (dist <= 0.100))),
        "points_beyond_100mm": float(np.mean(dist > 0.100)),
    }
