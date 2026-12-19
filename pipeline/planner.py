"""Viewpoint planner.

Tier 1 is four fixed catwalk scanners. Their job is to find the object.
Tier 2 flies the line profiler over the discovered points, plus one floor
calibration sweep in a patch the discovery cloud says is empty.
Tier 3 parks the arm beside low surfaces that a 1.3 m arm can actually reach.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from geom import look_at, look_down, pose_from_axes


class Planner:
    def __init__(self, config: dict, profile: dict):
        self.config = config
        self.profile = profile
        self.hangar = config["hangar"]
        self.sensors = config["sensors"]

    def tier1_poses(self) -> list[dict]:
        h = self.hangar
        # Sit the head just inboard of the inner guardrail. The deck center is
        # behind that rail, and a ray from there dies on the rail in the first metre.
        inset_x = h["interior_half_x_m"] - h["catwalk_width_m"] - 0.40
        inset_y = h["interior_half_y_m"] - h["catwalk_width_m"] - 0.40
        z = h["catwalk_deck_top_z_m"][1] + 0.55
        corners = [
            (inset_x, inset_y, z),
            (inset_x, -inset_y, z),
            (-inset_x, inset_y, z),
            (-inset_x, -inset_y, z),
        ]
        sweeps = []
        for i, origin in enumerate(corners):
            pose = np.eye(4)
            pose[:3, 3] = np.asarray(origin, dtype=float)
            sweeps.append(
                {
                    "name": f"faro_{i}",
                    "sensor": "faro_focus_s70",
                    "poses": pose.reshape(1, 4, 4),
                    "role": "discover",
                }
            )
        return sweeps

    def tier2_sweeps(self, discovery: np.ndarray) -> list[dict]:
        discovery = main_cluster(discovery)
        if len(discovery) < 12:
            return []
        sweeps = [self._floor_calibration(discovery)]
        sweeps.extend(self._top_strips(discovery))
        sweeps.extend(self._side_strips(discovery))
        return [s for s in sweeps if s is not None and len(s["poses"]) > 0]

    def tier3_sweeps(self, discovery: np.ndarray) -> list[dict]:
        discovery = main_cluster(discovery)
        if len(discovery) < 12:
            return []
        sensor = self.sensors["zivid_lr110"]
        standoff = float(sensor["nominal_standoff_m"])
        reach = float(sensor["reach_m"])
        base_z = float(sensor["arm_base_z_m"])
        low = discovery[discovery[:, 2] < 2.2]
        if len(low) < 20:
            low = discovery
        mn = np.percentile(low, 5, axis=0)
        mx = np.percentile(low, 95, axis=0)
        views_per = int(self.profile["zivid_views_per_side"])
        z_frac = float(self.profile.get("zivid_z_frac", 0.45))
        look_frac = float(self.profile.get("zivid_look_frac", 0.60))
        sweeps = []
        faces = [
            ("plus_y", np.array([0.0, 1.0, 0.0]), 1),
            ("minus_y", np.array([0.0, -1.0, 0.0]), 1),
            ("plus_x", np.array([1.0, 0.0, 0.0]), 0),
            ("minus_x", np.array([-1.0, 0.0, 0.0]), 0),
        ]
        for name, outward, axis in faces:
            face_coord = mx[axis] if outward[axis] > 0 else mn[axis]
            along_axis = 1 - axis
            along0, along1 = mn[along_axis], mx[along_axis]
            stations = np.linspace(along0, along1, views_per + 2)[1:-1]
            if len(stations) == 0:
                stations = np.array([(along0 + along1) * 0.5])
            z_cam = float(np.clip((mn[2] + mx[2]) * z_frac, 0.35, 1.3))
            for s_i, s in enumerate(stations):
                origin = np.zeros(3)
                origin[axis] = face_coord + outward[axis] * standoff
                origin[along_axis] = s
                origin[2] = z_cam
                target = origin.copy()
                target[axis] = face_coord
                target[2] = min(z_cam, float(mx[2]) * look_frac + 0.2)
                arm_base = origin.copy()
                arm_base[axis] = face_coord + outward[axis] * (standoff + 0.55)
                arm_base[2] = base_z
                # Keep the base outside the discovered footprint.
                if np.linalg.norm(origin - arm_base) > reach + 0.15:
                    continue
                if np.linalg.norm(np.array([origin[0], origin[1], base_z]) - arm_base) > reach:
                    continue
                pose = look_at(origin, target, line_axis=(0.0, 0.0, 1.0))
                sweeps.append(
                    {
                        "name": f"zivid_{name}_{s_i}",
                        "sensor": "zivid_lr110",
                        "poses": pose.reshape(1, 4, 4),
                        "role": "fill",
                        "arm_base": arm_base,
                    }
                )
        return sweeps

    def _floor_calibration(self, discovery: np.ndarray) -> dict:
        mn = np.percentile(discovery, 2, axis=0)
        mx = np.percentile(discovery, 98, axis=0)
        x = float(mn[0] - 4.0)
        half_x = self.hangar["interior_half_x_m"] - 2.0
        if x < -half_x:
            x = float(mx[0] + 4.0)
        x = float(np.clip(x, -half_x, half_x))
        y = float(np.clip(0.0, -self.hangar["interior_half_y_m"] + 2.0, self.hangar["interior_half_y_m"] - 2.0))
        z = 1.20
        xs = np.arange(x - 1.0, x + 1.0, max(self.profile["gocator_x_step_m"], 0.02))
        poses = [look_down(np.array([xx, y, z])) for xx in xs]
        return {
            "name": "crane_floor_cal",
            "sensor": "gocator_2490",
            "poses": np.stack(poses),
            "role": "calibrate",
        }

    def _top_strips(self, discovery: np.ndarray) -> list[dict]:
        y_step = float(self.profile["gocator_y_step_m"])
        x_step = float(self.profile["gocator_x_step_m"])
        standoff = float(self.sensors["gocator_2490"]["nominal_standoff_m"])
        chunk_m = float(self.profile["gocator_chunk_m"])
        y0, y1 = float(discovery[:, 1].min()), float(discovery[:, 1].max())
        # Overhang the footprint so edge profiles see some floor on short objects.
        overhang = float(self.profile.get("top_overhang_m", 0.25))
        ys = np.arange(y0 - overhang, y1 + overhang + y_step, y_step)
        # Discovery is sparse, and a short window can sit on a low surface while a
        # higher surface beside it was missed. Use a wide neighborhood, and if that
        # neighborhood is empty, fly above the highest point seen anywhere.
        radius = max(3.0, y_step)
        global_top = float(discovery[:, 2].max())
        sweeps = []
        for i, y in enumerate(ys):
            band = discovery[np.abs(discovery[:, 1] - y) < max(y_step, radius)]
            if len(band) < 4:
                nearby = discovery[np.abs(discovery[:, 1] - y) < radius * 1.5]
                if len(nearby) < 4:
                    continue
                band = nearby
            x0, x1 = float(band[:, 0].min()), float(band[:, 0].max())
            xs = np.arange(x0 - 0.4, x1 + 0.4, x_step)
            poses = []
            for x in xs:
                window = band[np.abs(band[:, 0] - x) < radius]
                if len(window):
                    z_top = float(window[:, 2].max())
                    high = window[window[:, 2] >= z_top - 0.08]
                    borrow = float(np.min(np.hypot(high[:, 0] - x, high[:, 1] - y)))
                else:
                    z_top = global_top
                    borrow = radius
                # A height borrowed from farther away is less trustworthy, so the
                # margin grows with that distance and stays inside the sensor range.
                margin = float(self.profile.get("top_margin_m", 0.20)) + 0.35 * min(borrow, 2.0)
                z_s = z_top + standoff + margin
                rail = self.hangar["crane_rail_underside_z_m"] - 0.4
                z_s = min(z_s, rail)
                poses.append(look_down(np.array([x, y, z_s])))
            poses = _lift_clear(
                poses,
                discovery,
                self.sensors["gocator_2490"]["body_radius_m"],
                float(self.profile.get("clearance_margin_m", 0.22)),
            )
            sweeps.extend(_chunk(poses, chunk_m, x_step, f"crane_top_{i}", "gocator_2490", "scan"))
        return sweeps

    def _side_strips(self, discovery: np.ndarray) -> list[dict]:
        """Horizontal profiles on four sides of the discovered footprint."""
        x_step = float(self.profile["gocator_x_step_m"])
        standoff = float(self.sensors["gocator_2490"]["nominal_standoff_m"])
        chunk_m = float(self.profile["gocator_chunk_m"])
        # Use the outermost discovery point, then stand further out. A percentile
        # face sits inside the object when the cloud is sparse.
        mn = discovery.min(axis=0)
        mx = discovery.max(axis=0)
        pad = float(self.profile.get("side_pad_m", 0.20))
        z_frac = float(self.profile.get("side_z_frac", 0.45))
        z_cam = float(np.clip((mn[2] + mx[2]) * z_frac, 0.45, 6.0))
        # Skip side scans that would be above the measurement range of a low camera
        # only when the object is huge: still emit them, the sensor gate drops misses.
        specs = [
            ("plus_y", np.array([0.0, mx[1] + standoff + pad, z_cam]), np.array([0.0, -1.0, 0.0]), 0, mn[0], mx[0]),
            ("minus_y", np.array([0.0, mn[1] - standoff - pad, z_cam]), np.array([0.0, 1.0, 0.0]), 0, mn[0], mx[0]),
            ("plus_x", np.array([mx[0] + standoff + pad, 0.0, z_cam]), np.array([-1.0, 0.0, 0.0]), 1, mn[1], mx[1]),
            ("minus_x", np.array([mn[0] - standoff - pad, 0.0, z_cam]), np.array([1.0, 0.0, 0.0]), 1, mn[1], mx[1]),
        ]
        sweeps = []
        for name, origin_template, view, along, a0, a1 in specs:
            samples = np.arange(a0 - 0.3, a1 + 0.3, max(x_step, 0.02))
            poses = []
            for s in samples:
                origin = origin_template.copy()
                origin[along] = s
                pose = pose_from_axes(origin, (0.0, 0.0, 1.0), view)
                poses.append(pose)
            poses = _lift_clear(
                poses,
                discovery,
                self.sensors["gocator_2490"]["body_radius_m"],
                float(self.profile.get("clearance_margin_m", 0.22)),
            )
            sweeps.extend(_chunk(poses, chunk_m, max(x_step, 0.02), f"crane_side_{name}", "gocator_2490", "scan"))
        return sweeps


def main_cluster(points: np.ndarray, cell_m: float = 1.5) -> np.ndarray:
    """Keep the largest XY cluster. Sparse floor outliers otherwise stretch the path into the walls."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 12:
        return pts
    ij = np.floor(pts[:, :2] / cell_m).astype(int)
    cells: dict[tuple[int, int], list[int]] = {}
    for n, key in enumerate(map(tuple, ij)):
        cells.setdefault(key, []).append(n)
    unseen = set(cells)
    best: list[int] = []
    while unseen:
        start = unseen.pop()
        stack = [start]
        members = [start]
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nxt = (cx + dx, cy + dy)
                    if nxt in unseen:
                        unseen.remove(nxt)
                        stack.append(nxt)
                        members.append(nxt)
        idxs = [i for cell in members for i in cells[cell]]
        if len(idxs) > len(best):
            best = idxs
    return pts[np.asarray(best, dtype=int)]


def _lift_clear(
    poses: list[np.ndarray],
    discovery: np.ndarray,
    body_radius_m: float,
    margin_m: float = 0.22,
) -> list[np.ndarray]:
    """Push a pose away from the discovered cloud until the housing clears it.

    The planner never sees the mesh. Clearance is measured against the points
    the scanners already returned, plus the housing radius and a small margin.
    """
    if not poses or len(discovery) == 0:
        return poses
    need = float(body_radius_m) + float(margin_m)
    tree = cKDTree(np.asarray(discovery, dtype=float))
    out = []
    for pose in poses:
        pose = np.array(pose, dtype=float, copy=True)
        view = pose[:3, 2]
        view = view / max(float(np.linalg.norm(view)), 1e-9)
        for _ in range(4):
            nearest = float(tree.query(pose[:3, 3], k=1)[0])
            if nearest >= need:
                break
            # Move opposite the look direction, which points at the surface.
            pose[:3, 3] = pose[:3, 3] - view * (need - nearest + 0.02)
        out.append(pose)
    return out


def _chunk(poses: list[np.ndarray], chunk_m: float, step_m: float, name: str, sensor: str, role: str) -> list[dict]:
    if not poses:
        return []
    per = max(1, int(round(chunk_m / max(step_m, 1e-3))))
    out = []
    stacked = np.stack(poses)
    for i in range(0, len(stacked), per):
        out.append(
            {
                "name": f"{name}_{i // per}",
                "sensor": sensor,
                "poses": stacked[i : i + per],
                "role": role,
            }
        )
    return out
