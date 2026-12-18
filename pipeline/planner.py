"""Viewpoint planner.

Tier 1 is four fixed catwalk scanners. Their job is to find the object.
Tier 2 flies the line profiler over the discovered points, plus one floor
calibration sweep in a patch the discovery cloud says is empty.
Tier 3 parks the arm beside low surfaces that a 1.3 m arm can actually reach.
"""

from __future__ import annotations

import numpy as np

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
        if len(discovery) < 12:
            return []
        sweeps = [self._floor_calibration(discovery)]
        sweeps.extend(self._top_strips(discovery))
        sweeps.extend(self._side_strips(discovery))
        return [s for s in sweeps if s is not None and len(s["poses"]) > 0]

    def tier3_sweeps(self, discovery: np.ndarray) -> list[dict]:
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
            z_cam = float(np.clip((mn[2] + mx[2]) * 0.45, 0.35, 1.3))
            for s_i, s in enumerate(stations):
                origin = np.zeros(3)
                origin[axis] = face_coord + outward[axis] * standoff
                origin[along_axis] = s
                origin[2] = z_cam
                target = origin.copy()
                target[axis] = face_coord
                target[2] = min(z_cam, float(mx[2]) * 0.6 + 0.2)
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
        y0, y1 = np.percentile(discovery[:, 1], [2, 98])
        # Overhang the footprint so edge profiles see some floor on short objects.
        ys = np.arange(y0 - 0.25, y1 + 0.25 + y_step, y_step)
        sweeps = []
        for i, y in enumerate(ys):
            band = discovery[np.abs(discovery[:, 1] - y) < max(y_step, 0.35)]
            if len(band) < 8:
                nearby = discovery[np.abs(discovery[:, 1] - y) < y_step * 1.5]
                if len(nearby) < 8:
                    continue
                band = nearby
            x0, x1 = np.percentile(band[:, 0], [2, 98])
            xs = np.arange(x0 - 0.4, x1 + 0.4, x_step)
            poses = []
            for x in xs:
                window = band[np.abs(band[:, 0] - x) < max(0.4, x_step * 4)]
                z_top = float(np.percentile(window[:, 2], 92)) if len(window) else float(np.percentile(band[:, 2], 90))
                z_s = z_top + standoff
                rail = self.hangar["crane_rail_underside_z_m"] - 0.4
                z_s = min(z_s, rail)
                poses.append(look_down(np.array([x, y, z_s])))
            sweeps.extend(_chunk(poses, chunk_m, x_step, f"crane_top_{i}", "gocator_2490", "scan"))
        return sweeps

    def _side_strips(self, discovery: np.ndarray) -> list[dict]:
        """Horizontal profiles on four sides of the discovered footprint."""
        x_step = float(self.profile["gocator_x_step_m"])
        standoff = float(self.sensors["gocator_2490"]["nominal_standoff_m"])
        chunk_m = float(self.profile["gocator_chunk_m"])
        mn = np.percentile(discovery, 3, axis=0)
        mx = np.percentile(discovery, 97, axis=0)
        z_cam = float(np.clip((mn[2] + mx[2]) * 0.45, 0.45, 6.0))
        # Skip side scans that would be above the measurement range of a low camera
        # only when the object is huge: still emit them, the sensor gate drops misses.
        specs = [
            ("plus_y", np.array([0.0, mx[1] + standoff, z_cam]), np.array([0.0, -1.0, 0.0]), 0, mn[0], mx[0]),
            ("minus_y", np.array([0.0, mn[1] - standoff, z_cam]), np.array([0.0, 1.0, 0.0]), 0, mn[0], mx[0]),
            ("plus_x", np.array([mx[0] + standoff, 0.0, z_cam]), np.array([-1.0, 0.0, 0.0]), 1, mn[1], mx[1]),
            ("minus_x", np.array([mn[0] - standoff, 0.0, z_cam]), np.array([1.0, 0.0, 0.0]), 1, mn[1], mx[1]),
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
            sweeps.extend(_chunk(poses, chunk_m, max(x_step, 0.02), f"crane_side_{name}", "gocator_2490", "scan"))
        return sweeps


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
