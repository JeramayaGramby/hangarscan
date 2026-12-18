"""Register sweeps to the hangar floor and decide which points are safe to export.

Open3D point-to-plane ICP levels each sweep against a dense patch of the known
floor (z = 0). A flat floor cannot observe XY or yaw, so those components of the
ICP result are removed. Stable roll, pitch, and Z estimated on the calibration
sweep are reused for later crane sweeps that only see the object.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from geom import faro_sigma_m


class FacilityMap:
    def __init__(self, hangar_stl: str):
        mesh = o3d.io.read_triangle_mesh(hangar_stl)
        if mesh.is_empty():
            raise RuntimeError(f"could not read hangar mesh {hangar_stl}")
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    def distance(self, points: np.ndarray) -> np.ndarray:
        if len(points) == 0:
            return np.zeros((0,), dtype=np.float64)
        tensor = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
        return self.scene.compute_distance(tensor).numpy()


class Registrar:
    def __init__(self, facility: FacilityMap, sensors: dict, pose_model: dict, facility_distance_m: float = 0.10):
        self.facility = facility
        self.sensors = sensors
        self.pose_model = pose_model
        self.facility_distance_m = facility_distance_m
        self.discovery = []
        self.exported = []
        self.withheld = []
        self.crane_level: tuple[float, float, float] | None = None
        self.reports: list[dict] = []

    def ingest(self, sweep: dict) -> dict:
        points_w = _to_world(sweep["points_sensor"], sweep["pose_estimates"], sweep["point_pose_index"])
        sensor = self.sensors[sweep["sensor"]]
        report = {
            "name": sweep["name"],
            "sensor": sweep["sensor"],
            "role": sweep.get("role", "scan"),
            "raw_points": int(len(points_w)),
            "exported": 0,
            "withheld": 0,
            "leveled": False,
            "floor_points": 0,
        }
        if len(points_w) == 0:
            self.reports.append(report)
            return report

        if sweep["sensor"] == "gocator_2490" and self.crane_level is not None and sweep.get("role") != "calibrate":
            points_w = _apply_level(points_w, self.crane_level)
            report["applied_crane_level"] = True

        dist = self.facility.distance(points_w)
        facility_mask = dist < self.facility_distance_m
        floor = facility_mask & (points_w[:, 2] < 0.25)
        report["floor_points"] = int(np.count_nonzero(floor))
        if np.count_nonzero(floor) >= 40:
            points_w, correction, fit = _level_on_floor(points_w, floor)
            report["leveled"] = True
            report["level_rmse_mm"] = fit["rmse_mm"]
            report["level_fitness"] = fit["fitness"]
            if sweep.get("role") == "calibrate" and correction is not None:
                rx, ry, _rz = Rotation.from_matrix(correction[0]).as_euler("xyz")
                self.crane_level = (float(rx), float(ry), float(correction[1]))
                report["stored_crane_level"] = True
            dist = self.facility.distance(points_w)
            facility_mask = dist < self.facility_distance_m

        object_mask = ~facility_mask
        self._keep_discovery(points_w[object_mask])
        accurate = self._accurate(sensor, sweep, object_mask)
        # Calibration views the empty floor on purpose. Nothing there is object.
        if sweep.get("role") == "calibrate":
            accurate[:] = False
        keep = object_mask & accurate
        report["exported"] = int(np.count_nonzero(keep))
        report["withheld"] = int(np.count_nonzero(object_mask & ~accurate))
        if np.any(keep):
            self.exported.append(points_w[keep])
        if np.any(object_mask & ~accurate):
            self.withheld.append(points_w[object_mask & ~accurate])
        self.reports.append(report)
        return report

    def _keep_discovery(self, points: np.ndarray) -> None:
        if len(points) == 0:
            return
        # Discovery can be coarse. Cap memory on the long-range scanners.
        if len(points) > 80000:
            step = int(np.ceil(len(points) / 80000))
            points = points[::step]
        self.discovery.append(points)

    def discovery_points(self) -> np.ndarray:
        if not self.discovery:
            return np.zeros((0, 3))
        return np.vstack(self.discovery)

    def export_points(self) -> np.ndarray:
        if not self.exported:
            return np.zeros((0, 3))
        pts = np.vstack(self.exported)
        return _voxel(pts, 0.003)

    def withheld_points(self) -> np.ndarray:
        if not self.withheld:
            return np.zeros((0, 3))
        pts = np.vstack(self.withheld)
        if len(pts) > 200000:
            pts = pts[:: int(np.ceil(len(pts) / 200000))]
        return pts

    def _accurate(self, sensor: dict, sweep: dict, object_mask: np.ndarray) -> np.ndarray:
        """Keep an object point only when its expected normal error is inside the gate.

        XY slide along a surface the camera is facing does not move the point off
        the surface, so it is not part of this gate. Range, optical-axis translation,
        and tilt across the field of view are.
        """
        n = len(object_mask)
        if sensor["pattern"] == "panorama":
            ranges = np.linalg.norm(sweep["points_sensor"], axis=1)
            sigma = faro_sigma_m(ranges, sensor["accuracy_3d"])
            ok = np.zeros(n, dtype=bool)
            # points_sensor rows align with point_pose_index, and with points_w.
            ok_pts = sigma <= sensor["export_sigma_max_mm"] / 1000.0
            ok[np.arange(n)] = ok_pts if len(ok_pts) == n else False
            return ok
        # Floor calibration observes world Z and tilt. It does not observe XY.
        # A top-down view's surface normal is Z, so XY error only slides along
        # the skin. A side view's normal is horizontal, so the same XY error
        # misses the 3 mm band and those points stay out of the submission.
        family = sensor["family"]
        mount = np.asarray(self.pose_model[family]["mount_trans_sigma_m"], dtype=float)
        vib = np.asarray(self.pose_model[family]["vibration_trans_sigma_m"], dtype=float)
        mount_tilt = float(self.pose_model[family]["mount_rot_sigma_deg"][0])
        vib_tilt = float(self.pose_model[family]["vibration_rot_sigma_deg"][0])
        z_known = self.crane_level is not None or sweep.get("role") == "calibrate"
        sigma_xyz = mount.copy()
        tilt_deg = mount_tilt
        if z_known and family == "crane":
            sigma_xyz[2] = vib[2]
            tilt_deg = vib_tilt
        idx = sweep["point_pose_index"]
        view = sweep["pose_estimates"][idx, :3, 2]
        sigma_along = np.sqrt(np.sum((view * sigma_xyz) ** 2, axis=1))
        lat = np.hypot(sweep["points_sensor"][:, 0], sweep["points_sensor"][:, 1])
        range_sigma = sensor["range_sigma_mm"] / 1000.0
        sigma = np.sqrt(sigma_along**2 + (np.deg2rad(tilt_deg) * lat) ** 2 + range_sigma**2)
        return sigma <= sensor["export_sigma_max_mm"] / 1000.0


def _apply_level(points: np.ndarray, level: tuple[float, float, float]) -> np.ndarray:
    """Apply a roll/pitch/Z correction about this cloud's own footprint.

    The calibration sweep observes that tilt where it can see the floor. Reusing
    the same angles about a later sweep's centroid does not swing the cloud
    across the hangar the way a rotation about the calibration site would.
    """
    rx, ry, tz = level
    rot = Rotation.from_euler("xyz", [rx, ry, 0.0]).as_matrix()
    centroid = np.array([points[:, 0].mean(), points[:, 1].mean(), 0.0])
    out = (points - centroid) @ rot.T
    out[:, 2] += tz
    out += centroid
    return out


def _to_world(points_sensor: np.ndarray, poses: np.ndarray, index: np.ndarray) -> np.ndarray:
    if len(points_sensor) == 0:
        return np.zeros((0, 3))
    rot = poses[index, :3, :3]
    trans = poses[index, :3, 3]
    return np.einsum("pij,pj->pi", rot, points_sensor) + trans


def _level_on_floor(points: np.ndarray, floor_mask: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, float] | None, dict]:
    floor = points[floor_mask]
    centroid = floor.mean(axis=0)
    centroid = np.array([centroid[0], centroid[1], 0.0])
    local = floor - centroid
    target = _floor_cloud(local[:, :2])
    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(local)
    reg = o3d.pipelines.registration.registration_icp(
        source,
        target,
        0.05,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40),
    )
    leveled_local, correction = _strip_to_leveling(np.asarray(source.points), reg.transformation)
    # Apply the same rigid leveling about the floor centroid to every point.
    rot = correction[0]
    tz = correction[1]
    shifted = points - centroid
    # rot here is the 3x3 applied in the local frame.
    leveled = shifted @ rot.T
    leveled[:, 2] += tz
    leveled += centroid
    # Keep floor points from the ICP sample path consistent: use the rigid formula,
    # not the stripped cloud, so object and floor share one transform.
    del leveled_local
    fit = {"rmse_mm": float(reg.inlier_rmse * 1000.0), "fitness": float(reg.fitness)}
    return leveled, (rot, tz), fit


def _strip_to_leveling(local_floor: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, float]]:
    """Keep roll, pitch, and Z from an ICP result. Drop XY slide and yaw.

    ICP is run about the origin of a centroid-centered cloud, so zeroing the
    XY translation does not swing the patch across the hangar.
    """
    rx, ry, rz = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")
    rot = Rotation.from_euler("xyz", [rx, ry, 0.0]).as_matrix()
    tz = float(transform[2, 3])
    leveled = local_floor @ rot.T
    leveled[:, 2] += tz
    return leveled, (rot, tz)


def _floor_cloud(xy: np.ndarray, step: float = 0.02) -> o3d.geometry.PointCloud:
    pad = 0.15
    x0, y0 = xy.min(axis=0) - pad
    x1, y1 = xy.max(axis=0) + pad
    xs = np.arange(x0, x1 + step, step)
    ys = np.arange(y0, y1 + step, step)
    if len(xs) < 2 or len(ys) < 2:
        xs = np.linspace(x0, x1 if x1 > x0 else x0 + step, 4)
        ys = np.linspace(y0, y1 if y1 > y0 else y0 + step, 4)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pts)
    cloud.normals = o3d.utility.Vector3dVector(np.tile([[0.0, 0.0, 1.0]], (len(pts), 1)))
    return cloud


def _voxel(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) == 0:
        return points
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    down = cloud.voxel_down_sample(voxel)
    return np.asarray(down.points)


def write_ply(path: str | Path, points: np.ndarray) -> None:
    path = Path(path)
    cloud = o3d.geometry.PointCloud()
    if len(points) == 0:
        # Open3D refuses an empty cloud. A zero-vertex binary PLY is still valid.
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            "element vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
        )
        path.write_bytes(header.encode("ascii"))
        return
    cloud.points = o3d.utility.Vector3dVector(points)
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=False):
        raise RuntimeError(f"failed to write {path}")


def self_test() -> None:
    """A tilted, raised floor patch must come back to z = 0 without sliding in XY."""
    xs = np.linspace(-0.8, 0.8, 40)
    ys = np.linspace(-0.4, 0.4, 20)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    true_xy = pts[:, :2].copy()
    rx, ry, tz = np.deg2rad(0.4), np.deg2rad(-0.25), 0.004
    rot = Rotation.from_euler("xyz", [rx, ry, 0.0]).as_matrix()
    shifted = pts @ rot.T
    shifted[:, 2] += tz
    mask = np.ones(len(shifted), dtype=bool)
    leveled, correction, fit = _level_on_floor(shifted, mask)
    z_rms = float(np.sqrt(np.mean(leveled[:, 2] ** 2)))
    xy_shift = float(np.mean(np.linalg.norm(leveled[:, :2] - true_xy, axis=1)))
    if z_rms > 0.0015 or xy_shift > 0.002 or fit["fitness"] < 0.5:
        raise RuntimeError(f"floor leveling self-test failed: z_rms={z_rms:.4f} xy={xy_shift:.4f} fit={fit}")
