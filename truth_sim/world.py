"""Hangar raycasting and noisy sensor returns.

Rays are cast from the commanded pose. The pose returned to the pipeline is that
command plus a mount bias and a smaller vibration. The pipeline never sees which
part of the error was which.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d

from geom import apply_bias, body_bias, faro_sigma_m
from truth_sim.collision import CollisionEvent, check_poses

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)


def _mesh_scene(path: str) -> tuple[o3d.geometry.TriangleMesh, o3d.t.geometry.RaycastingScene, bool]:
    mesh = o3d.io.read_triangle_mesh(path)
    if mesh.is_empty():
        raise RuntimeError(f"could not read mesh {path}")
    mesh.compute_triangle_normals()
    watertight = bool(mesh.is_watertight())
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return mesh, scene, watertight


class World:
    def __init__(self, root: Path, config: dict, pose_model: dict, seed: int, debug_truth: bool = False):
        self.root = Path(root)
        self.config = config
        self.pose_model = pose_model
        self.debug_truth = debug_truth
        self.rng = np.random.default_rng(seed)
        hangar_path = self.root / config["hangar"]["stl"]
        self.hangar_mesh, self.hangar_scene, self.hangar_watertight = _mesh_scene(str(hangar_path))
        self.object_scene: o3d.t.geometry.RaycastingScene | None = None
        self.cast_scene: o3d.t.geometry.RaycastingScene | None = None
        self.object_watertight = False
        self.sdf_sign = 1.0
        self.object_path: str | None = None
        self._mount: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.truth_log: list[dict] = []
        self._draw_mounts()

    def _draw_mounts(self) -> None:
        for family, spec in self.pose_model.items():
            if family == "notes" or not isinstance(spec, dict):
                continue
            self._mount[family] = body_bias(
                spec["mount_trans_sigma_m"], spec["mount_rot_sigma_deg"], self.rng
            )

    def load_object(self, object_path: str | Path) -> None:
        self.object_path = str(object_path)
        mesh, self.object_scene, self.object_watertight = _mesh_scene(self.object_path)
        self.cast_scene = o3d.t.geometry.RaycastingScene()
        self.cast_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(self.hangar_mesh))
        self.cast_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self._assert_floor_hit()
        if self.object_watertight:
            probe = np.array([[39.6, 35.6, 2.0]], dtype=np.float32)
            sdf = self.object_scene.compute_signed_distance(
                o3d.core.Tensor(probe, dtype=o3d.core.Dtype.Float32)
            ).numpy()[0]
            # The probe sits in the clearance zone beside the wall, outside the object.
            self.sdf_sign = 1.0 if float(sdf) >= 0.0 else -1.0

    def _assert_floor_hit(self) -> None:
        """A ray in open floor must hit the slab. Catches a unit or winding mistake."""
        # Corner free space. The sample aircraft fills the middle of the floor.
        origin = np.array([[38.0, 33.0, 3.0]], dtype=np.float32)
        direction = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
        t_hit, _, _ = self._cast(origin, direction)
        if not np.isfinite(t_hit[0]) or not (2.5 < t_hit[0] < 3.5):
            raise RuntimeError(f"hangar floor self-check failed, t_hit={t_hit[0]}")

    def _cast(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(origins)
        t_hit = np.full(n, np.inf, dtype=np.float64)
        normals = np.zeros((n, 3), dtype=np.float64)
        if n == 0:
            return t_hit, normals, t_hit
        step = 1_000_000
        for start in range(0, n, step):
            stop = min(start + step, n)
            rays = np.concatenate(
                [origins[start:stop], directions[start:stop]], axis=1
            ).astype(np.float32)
            ans = self.cast_scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
            t_hit[start:stop] = ans["t_hit"].numpy()
            normals[start:stop] = ans["primitive_normals"].numpy()
        return t_hit, normals, t_hit

    def simulate_sweep(self, sensor_name: str, commanded: np.ndarray, profile: dict, name: str) -> dict:
        if self.cast_scene is None:
            raise RuntimeError("load_object before simulate_sweep")
        sensor = self.config["sensors"][sensor_name]
        family = sensor["family"]
        commanded = np.asarray(commanded, dtype=float)
        if commanded.ndim != 3 or commanded.shape[1:] != (4, 4):
            raise ValueError("commanded poses must have shape (N, 4, 4)")

        mount_rot, mount_trans = self._mount[family]
        vib = self.pose_model[family]
        vib_rot, vib_trans = body_bias(
            vib["vibration_trans_sigma_m"], vib["vibration_rot_sigma_deg"], self.rng
        )
        # Vibration composes with the persistent mount bias. One draw per sweep.
        rot = mount_rot @ vib_rot
        trans = mount_trans + vib_trans
        head_lock = None
        if family == "crane" and "head_mount_trans_sigma_m" in vib:
            estimated, head_lock = self._estimate_crane(commanded, vib)
        else:
            estimated = apply_bias(commanded, rot, trans)

        events = check_poses(
            name,
            commanded,
            self.object_scene,
            self.hangar_scene,
            float(sensor["body_radius_m"]),
            self.object_watertight,
            self.sdf_sign,
        )
        colliding = {tuple(np.round(e.xyz, 3)) for e in events if e.kind == "object"}
        # Drop commanded samples that penetrate the object. The rest of the sweep continues.
        keep_pose = np.ones(len(commanded), dtype=bool)
        if events:
            origins = commanded[:, :3, 3]
            for event in events:
                if event.kind != "object":
                    continue
                d = np.linalg.norm(origins - np.asarray(event.xyz), axis=1)
                keep_pose[np.argmin(d)] = False
        if not np.any(keep_pose):
            return self._empty(sensor_name, name, estimated, events)

        used = commanded[keep_pose]
        est_used = estimated[keep_pose]
        origins, dirs, pose_index = self._rays(sensor, used, profile)
        t_hit, normals, _ = self._cast(origins, dirs)
        finite = np.isfinite(t_hit) & (t_hit > 0.05)
        if np.any(finite):
            nd = np.zeros(len(t_hit), dtype=bool)
            nd[finite] = np.abs(np.sum(dirs[finite] * normals[finite], axis=1)) >= np.cos(
                np.deg2rad(sensor["max_incidence_deg"])
            )
            finite &= nd
        if not np.any(finite):
            return self._empty(sensor_name, name, est_used, events)

        hit_index = pose_index[finite]
        p_world = origins[finite] + dirs[finite] * t_hit[finite, None]
        r_true = used[hit_index, :3, :3]
        t_true = used[hit_index, :3, 3]
        p_sensor = np.einsum("pij,pj->pi", np.transpose(r_true, (0, 2, 1)), p_world - t_true)
        valid = self._valid_returns(sensor, p_sensor)
        p_sensor = p_sensor[valid]
        hit_index = hit_index[valid]
        p_sensor = self._apply_measurement_noise(sensor, p_sensor)

        if self.debug_truth:
            self.truth_log.append(
                {
                    "name": name,
                    "sensor": sensor_name,
                    "mount_trans_m": mount_trans.tolist(),
                    "mount_rot": mount_rot.tolist(),
                    "n_points": int(len(p_sensor)),
                }
            )
        return {
            "name": name,
            "sensor": sensor_name,
            "points_sensor": p_sensor.astype(np.float64),
            "point_pose_index": hit_index.astype(np.int32),
            "pose_estimates": est_used.astype(np.float64),
            "collisions": events,
            "dropped_poses": int(np.size(keep_pose) - np.count_nonzero(keep_pose)),
            "head_lock": None if head_lock is None else head_lock[keep_pose],
        }

    def _estimate_crane(self, commanded: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
        """Use the head lasers when the reflector is visible, otherwise the bridge pair."""
        if not hasattr(self, "_head_mount"):
            self._head_mount = body_bias(
                spec["head_mount_trans_sigma_m"], spec["head_mount_rot_sigma_deg"], self.rng
            )
            self._bridge_mount = body_bias(
                spec["mount_trans_sigma_m"], spec["mount_rot_sigma_deg"], self.rng
            )
        head_vib = body_bias(
            spec["head_vibration_trans_sigma_m"], spec["head_vibration_rot_sigma_deg"], self.rng
        )
        bridge_vib = body_bias(
            spec["vibration_trans_sigma_m"], spec["vibration_rot_sigma_deg"], self.rng
        )
        reflectors = (
            np.array([39.7, 0.0, 2.0]),
            np.array([0.0, 35.7, 2.0]),
        )
        estimated = np.array(commanded, dtype=float, copy=True)
        lock = np.zeros((len(commanded), 2), dtype=bool)
        for i, pose in enumerate(commanded):
            origin = pose[:3, 3]
            visible = [self._reflector_visible(origin, target) for target in reflectors]
            lock[i] = visible
            trans = self._bridge_mount[1] + bridge_vib[1]
            rot = self._bridge_mount[0] @ bridge_vib[0]
            if visible[0]:
                trans = trans.copy()
                trans[0] = self._head_mount[1][0] + head_vib[1][0]
            if visible[1]:
                trans = trans.copy()
                trans[1] = self._head_mount[1][1] + head_vib[1][1]
            if visible[0] and visible[1]:
                rot = self._head_mount[0] @ head_vib[0]
                trans[2] = self._head_mount[1][2] + head_vib[1][2]
            estimated[i : i + 1] = apply_bias(pose.reshape(1, 4, 4), rot, trans)
        return estimated, lock

    def _reflector_visible(self, origin: np.ndarray, target: np.ndarray) -> bool:
        delta = np.asarray(target, dtype=float) - np.asarray(origin, dtype=float)
        dist = float(np.linalg.norm(delta))
        if dist < 0.2 or self.cast_scene is None:
            return False
        direction = (delta / dist).reshape(1, 3)
        t_hit, _, _ = self._cast(np.asarray(origin, dtype=float).reshape(1, 3), direction)
        return bool(np.isfinite(t_hit[0]) and t_hit[0] >= dist - 0.20)

    def _empty(self, sensor_name: str, name: str, poses: np.ndarray, events: list[CollisionEvent]) -> dict:
        return {
            "name": name,
            "sensor": sensor_name,
            "points_sensor": np.zeros((0, 3)),
            "point_pose_index": np.zeros((0,), dtype=np.int32),
            "pose_estimates": np.asarray(poses, dtype=np.float64),
            "collisions": events,
            "dropped_poses": int(len(poses)),
            "head_lock": None,
        }

    def _rays(self, sensor: dict, poses: np.ndarray, profile: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pattern = sensor["pattern"]
        if pattern == "panorama":
            dirs_s = _panorama_dirs(profile["faro_step_deg"], sensor["panorama_elevation_deg"])
        elif pattern == "fan":
            dirs_s = _fan_dirs(int(profile["gocator_points_across"]), sensor)
        elif pattern == "frustum":
            dirs_s = _frustum_dirs(int(profile["zivid_grid"]), sensor)
        else:
            raise KeyError(pattern)
        rot = poses[:, :3, :3]
        trans = poses[:, :3, 3]
        dirs_w = np.einsum("pij,mj->pmi", rot, dirs_s)
        p, m, _ = dirs_w.shape
        origins = np.broadcast_to(trans[:, None, :], (p, m, 3)).reshape(-1, 3).copy()
        dirs = dirs_w.reshape(-1, 3)
        # Broadcast can hand back a view; ray directions must be unit vectors already.
        nrm = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.maximum(nrm, 1e-12)
        index = np.repeat(np.arange(p, dtype=np.int32), m)
        return origins, dirs, index

    def _valid_returns(self, sensor: dict, p_sensor: np.ndarray) -> np.ndarray:
        if len(p_sensor) == 0:
            return np.zeros((0,), dtype=bool)
        pattern = sensor["pattern"]
        if pattern == "panorama":
            r = np.linalg.norm(p_sensor, axis=1)
            lo, hi = sensor["range_m"]
            return (r >= lo) & (r <= hi)
        if pattern == "fan":
            z = p_sensor[:, 2]
            x = p_sensor[:, 0]
            z0 = sensor["clearance_m"]
            mr = sensor["measurement_range_m"]
            width = sensor["fov_width_near_m"] + (z - z0) / mr * (
                sensor["fov_width_far_m"] - sensor["fov_width_near_m"]
            )
            return (z >= z0) & (z <= z0 + mr) & (np.abs(x) <= width * 0.5)
        z = p_sensor[:, 2]
        lo, hi = sensor["working_distance_m"]
        scale = z / sensor["focus_distance_m"]
        hx = 0.5 * sensor["fov_at_focus_m"][0] * scale
        hy = 0.5 * sensor["fov_at_focus_m"][1] * scale
        return (z >= lo) & (z <= hi) & (np.abs(p_sensor[:, 0]) <= hx) & (np.abs(p_sensor[:, 1]) <= hy)

    def _apply_measurement_noise(self, sensor: dict, p_sensor: np.ndarray) -> np.ndarray:
        if len(p_sensor) == 0:
            return p_sensor
        out = p_sensor.copy()
        if sensor["pattern"] == "panorama":
            ranges = np.linalg.norm(out, axis=1)
            sigma = faro_sigma_m(ranges, sensor["accuracy_3d"]) / np.sqrt(3.0)
            out += self.rng.normal(0.0, 1.0, size=out.shape) * sigma[:, None]
            return out
        sigma = sensor["range_sigma_mm"] / 1000.0
        # Profiler and structured-light error is mostly along the optical axis.
        out[:, 2] += self.rng.normal(0.0, sigma, size=len(out))
        out[:, 0] += self.rng.normal(0.0, sigma * 0.5, size=len(out))
        out[:, 1] += self.rng.normal(0.0, sigma * 0.5, size=len(out))
        return out


def _panorama_dirs(step_deg: float, elevation_deg: list[float]) -> np.ndarray:
    step = np.deg2rad(step_deg)
    az = np.arange(0.0, 2.0 * np.pi, step)
    el = np.arange(np.deg2rad(elevation_deg[0]), np.deg2rad(elevation_deg[1]), step)
    azg, elg = np.meshgrid(az, el, indexing="ij")
    dirs = np.stack(
        [
            np.cos(elg) * np.cos(azg),
            np.cos(elg) * np.sin(azg),
            np.sin(elg),
        ],
        axis=-1,
    ).reshape(-1, 3)
    return dirs.astype(np.float64)


def _fan_dirs(n_points: int, sensor: dict) -> np.ndarray:
    half = np.arctan((0.5 * sensor["fov_width_near_m"]) / sensor["clearance_m"])
    alpha = np.linspace(-half, half, n_points)
    dirs = np.stack([np.sin(alpha), np.zeros_like(alpha), np.cos(alpha)], axis=1)
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def _frustum_dirs(grid: int, sensor: dict) -> np.ndarray:
    hx = 0.5 * sensor["fov_at_focus_m"][0]
    hy = 0.5 * sensor["fov_at_focus_m"][1]
    z = sensor["focus_distance_m"]
    xs = np.linspace(-hx, hx, grid)
    ys = np.linspace(-hy, hy, grid)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    dirs = np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, z)], axis=1)
    return dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def load_config(root: Path) -> dict:
    path = Path(root) / "config" / "sensors_config.json"
    return json.loads(path.read_text(encoding="utf-8"))
