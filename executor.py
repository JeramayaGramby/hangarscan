"""Bridge between the simulator and the autonomy stack.

truth_sim sees the object mesh and returns noisy measurements.
pipeline sees those measurements and the hangar, never the object file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pipeline.occupancy import OccupancyGrid
from pipeline.planner import Planner
from pipeline.registration import FacilityMap, Registrar, self_test, write_ply
from truth_sim.collision import score_point_cloud
from truth_sim.dev_object import write_box
from truth_sim.world import World, load_config


ROOT = Path(__file__).resolve().parent


def assert_pipeline_wall() -> None:
    banned = ("truth_sim", "b787", "object.stl")
    for path in (ROOT / "pipeline").rglob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for token in banned:
            if token in text:
                raise RuntimeError(f"pipeline wall broken in {path.name}: found {token}")


def _path_length(poses: np.ndarray) -> float:
    if len(poses) < 2:
        return 0.0
    step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    return float(np.sum(step))


def _duration(sensor: dict, poses: np.ndarray) -> float:
    if sensor["pattern"] == "panorama":
        return float(sensor["scan_duration_s"])
    if sensor["pattern"] == "fan":
        return _path_length(poses) / float(sensor["travel_speed_m_s"]) + 1.0
    return float(sensor["capture_s"]) + _path_length(poses) / float(sensor["amr_speed_m_s"])


def run_case(
    config: dict,
    object_path: Path,
    out_dir: Path,
    quality: str,
    pose_model: str,
    seed: int,
    debug_truth: bool,
    profile_override: dict | None = None,
    record_history: bool = True,
) -> dict:
    profile = dict(config["profiles"][quality])
    if profile_override:
        profile.update(profile_override)
    model = config["pose_models"][pose_model]
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    world = World(ROOT, config, model, seed=seed, debug_truth=debug_truth)
    world.load_object(object_path)
    facility = FacilityMap(str(ROOT / config["hangar"]["stl"]))
    planner = Planner(config, profile)
    registrar = Registrar(facility, config["sensors"], model)
    grid = OccupancyGrid(voxel_m=0.5)

    collisions = []
    timeline = []
    tier_time = {1: 0.0, 2: 0.0, 3: 0.0}
    clock = {1: 0.0, 2: 0.0, 3: 0.0}

    def consume(spec: dict, tier: int) -> None:
        sensor = config["sensors"][spec["sensor"]]
        packet = world.simulate_sweep(spec["sensor"], spec["poses"], profile, spec["name"])
        packet["role"] = spec.get("role", "scan")
        report = registrar.ingest(packet)
        dt = _duration(sensor, spec["poses"])
        # Tier 1 scanners run together, so the tier lasts as long as the slowest one.
        if tier == 1:
            tier_time[1] = max(tier_time[1], dt)
            t0 = 0.0
            t1 = dt
        else:
            if tier == 3 and clock[3] == 0.0:
                clock[3] = clock[2]
            t0 = clock[tier]
            t1 = t0 + dt
            clock[tier] = t1
            tier_time[tier] += dt
        for event in packet["collisions"]:
            collisions.append(event.as_dict())
        lock = packet.get("head_lock")
        lock_counts = None
        if lock is not None and len(lock):
            locked = np.asarray(lock, dtype=bool)
            lock_counts = {
                "both": int(np.all(locked, axis=1).sum()),
                "one": int((locked.sum(axis=1) == 1).sum()),
                "none": int((locked.sum(axis=1) == 0).sum()),
            }
        timeline.append(
            {
                "name": spec["name"],
                "tier": tier,
                "sensor": spec["sensor"],
                "role": packet["role"],
                "t0_s": t0,
                "t1_s": t1,
                "n_poses": int(len(spec["poses"])),
                "n_points": int(len(packet["points_sensor"])),
                "exported": report["exported"],
                "collision": bool(packet["collisions"]),
                "collision_xyz": [event.xyz for event in packet["collisions"][:8]],
                "pose_start": spec["poses"][0].reshape(-1).tolist(),
                "pose_end": spec["poses"][-1, :3, 3].tolist(),
                "pose_end_matrix": spec["poses"][-1].reshape(-1).tolist(),
                "head_lock": lock_counts,
                "arm_base": None if spec.get("arm_base") is None else np.asarray(spec["arm_base"], dtype=float).tolist(),
            }
        )
        print(
            f"  {spec['name']:22} pts={len(packet['points_sensor']):7d}  "
            f"exported={report['exported']:7d}  floor={report['floor_points']:6d}  "
            f"level={report['leveled']}"
        )

    print(f"\n== {pose_model} / {quality} ==")
    print("tier 1 discovery")
    for spec in planner.tier1_poses():
        consume(spec, 1)
    discovery = registrar.discovery_points()
    grid.mark_object(discovery)
    print(f"discovery points={len(discovery)}  occupied_voxels={grid.occupied_count()}")

    print("tier 2 crane")
    for spec in planner.tier2_sweeps(discovery):
        consume(spec, 2)

    print("tier 3 arm")
    for spec in planner.tier3_sweeps(discovery):
        consume(spec, 3)

    exported = registrar.export_points()
    withheld = registrar.withheld_points()
    ply_path = out_dir / "scan.ply"
    write_ply(ply_path, exported)
    write_ply(out_dir / "withheld.ply", withheld)

    score = score_point_cloud(str(object_path), exported, n_samples=int(profile["score_samples"]))
    sequential_s = tier_time[1] + tier_time[2] + tier_time[3]
    parallel_s = tier_time[1] + max(tier_time[2], tier_time[3])
    report = {
        "pose_model": pose_model,
        "quality": quality,
        "object": str(object_path),
        "discovery_points": int(len(discovery)),
        "occupied_voxels": grid.occupied_count(),
        "exported_points": int(len(exported)),
        "withheld_points": int(len(withheld)),
        "collision_count": len(collisions),
        "collisions": collisions[:30],
        "duration_sequential_s": sequential_s,
        "duration_if_tier2_and_tier3_overlap_s": parallel_s,
        "wall_time_s": time.perf_counter() - started,
        "score": score,
        "sweeps": registrar.reports,
        "crane_level_rad_z": None if registrar.crane_level is None else list(registrar.crane_level),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if record_history:
        _append_history(out_dir, report)
    (out_dir / "timeline.json").write_text(json.dumps({"events": timeline}, indent=2), encoding="utf-8")
    if debug_truth:
        (out_dir / "truth_log.json").write_text(json.dumps(world.truth_log, indent=2), encoding="utf-8")
    _print_score(pose_model, score, report)
    return report


def _append_history(out_dir: Path, report: dict) -> None:
    """Keep every finished run, including repeats that overwrite the case folder."""
    path = ROOT / "outputs" / "run_history.json"
    rows = []
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
    score = report.get("score") or {}
    rows.append(
        {
            "case": out_dir.name,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "object": Path(report.get("object", "")).name,
            "quality": report.get("quality"),
            "pose_model": report.get("pose_model"),
            "coverage_3mm": score.get("coverage_3mm"),
            "coverage_up_3mm": score.get("coverage_up_3mm"),
            "coverage_side_3mm": score.get("coverage_side_3mm"),
            "rms_mm": score.get("rms_mm"),
            "median_mm": score.get("median_mm"),
            "points_within_3mm": score.get("points_within_3mm"),
            "collisions": report.get("collision_count"),
            "scan_time_s": report.get("duration_sequential_s"),
            "exported_points": report.get("exported_points"),
            "withheld_points": report.get("withheld_points"),
        }
    )
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _print_score(name: str, score: dict, report: dict) -> None:
    rms = score["rms_mm"]
    rms_s = "n/a" if rms is None else f"{rms:.2f} mm"
    print(
        f"RESULT {name}: coverage={score['coverage_3mm'] * 100:.1f}%  "
        f"up={score['coverage_up_3mm'] * 100:.1f}%  side={score['coverage_side_3mm'] * 100:.1f}%  "
        f"rms={rms_s}  exported={report['exported_points']}  "
        f"collisions={report['collision_count']}  "
        f"scan_time={report['duration_sequential_s']:.0f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hangar scan pipeline")
    parser.add_argument("--object", type=str, help="Object STL. Omit and pass --box for the stand-in.")
    parser.add_argument("--box", action="store_true", help="Scan a 2 x 1 x 1 m box on the floor.")
    parser.add_argument("--quality", choices=["draft", "metrology"], default="metrology")
    parser.add_argument("--pose-model", default="bom_as_written")
    parser.add_argument("--compare", action="store_true", help="Run the BOM pose model and the head-metrology variant.")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--debug-truth", action="store_true")
    args = parser.parse_args()

    assert_pipeline_wall()
    print("floor-leveling self-test")
    self_test()
    print("self-test passed")

    config = load_config(ROOT)
    out_root = ROOT / args.out
    if args.box or not args.object:
        object_path = write_box(out_root / "dev_box.stl")
    else:
        object_path = Path(args.object)
        if not object_path.is_absolute():
            object_path = ROOT / object_path
    if not object_path.exists():
        raise SystemExit(f"object mesh not found: {object_path}")

    models = ["bom_as_written", "head_metrology"] if args.compare else [args.pose_model]
    for model in models:
        case_dir = out_root / f"{object_path.stem}_{args.quality}_{model}"
        run_case(config, object_path, case_dir, args.quality, model, args.seed, args.debug_truth)


if __name__ == "__main__":
    main()
