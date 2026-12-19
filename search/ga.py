"""Genetic search over planner geometry.

The search scores validation objects at metrology density, because a coarser
profile cannot be scored at 3 mm. The sample aircraft stays out of training.
Scan density, hardware, pose model, export gates, and registration thresholds
stay fixed. A candidate is rejected when it collides, exports nothing, breaks
the pipeline wall, or loses coverage or RMS on any object relative to the
current planner. Live metrology settings are not overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from executor import assert_pipeline_wall, run_case
from pipeline.registration import self_test
from truth_sim.world import load_config


TRAIN = [
    "vector_w8_approx.stl",
    "cadillac_cien_approx.stl",
    "coth_sinc_j0_half.stl",
    "math_surface_a.stl",
]
HOLD_OUT = [
    "aston_lagonda_approx.stl",
    "r3air_sweeper_approx.stl",
    "math_surface_b.stl",
]
ALLOWED_OBJECTS = set(TRAIN) | set(HOLD_OUT)

# Geometry genes only. Lower bounds stay at or above the live planner so a
# candidate cannot buy coverage by flying the housing closer to the object.
GENES = {
    "zivid_views_per_side": (2, 4),
    "side_pad_m": (0.18, 0.32),
    "side_z_frac": (0.35, 0.55),
    "top_overhang_m": (0.15, 0.40),
    "top_margin_m": (0.18, 0.28),
    "zivid_z_frac": (0.35, 0.60),
    "zivid_look_frac": (0.45, 0.75),
    "clearance_margin_m": (0.22, 0.30),
}
INTEGER_GENES = {"zivid_views_per_side"}
LIVE_DEFAULTS = {
    "zivid_views_per_side": 3,
    "side_pad_m": 0.20,
    "side_z_frac": 0.45,
    "top_overhang_m": 0.25,
    "top_margin_m": 0.20,
    "zivid_z_frac": 0.45,
    "zivid_look_frac": 0.60,
    "clearance_margin_m": 0.22,
}

# Scorecard weights the planner can move. Hardware and presentation stay out.
COVERAGE_WEIGHT = 0.30
TIME_WEIGHT = 0.20
RMS_WEIGHT = 0.10
TIME_BUDGET_S = 480.0
RMS_BUDGET_MM = 8.0
COVERAGE_DROP_LIMIT = 0.03
RMS_RISE_LIMIT_MM = 1.0


def baseline_genes(config: dict) -> dict:
    profile = config["profiles"]["metrology"]
    genes = {}
    for name, default in LIVE_DEFAULTS.items():
        genes[name] = profile.get(name, default)
    return _clamp(genes)


def _clamp(genes: dict) -> dict:
    unknown = set(genes) - set(GENES)
    if unknown:
        raise RuntimeError(f"refusing non-planner genes: {sorted(unknown)}")
    out = {}
    for name, (lo, hi) in GENES.items():
        value = float(genes[name])
        value = min(hi, max(lo, value))
        if name in INTEGER_GENES:
            value = int(round(value))
        out[name] = value
    return out


def _random_genes(rng: np.random.Generator) -> dict:
    genes = {}
    for name, (lo, hi) in GENES.items():
        genes[name] = float(rng.uniform(lo, hi))
    return _clamp(genes)


def _mutate(genes: dict, rng: np.random.Generator, scale: float = 0.18) -> dict:
    child = dict(genes)
    for name, (lo, hi) in GENES.items():
        if rng.random() < 0.45:
            child[name] = float(child[name]) + float(rng.normal(0.0, scale * (hi - lo)))
    return _clamp(child)


def _crossover(a: dict, b: dict, rng: np.random.Generator) -> dict:
    child = {}
    for name in GENES:
        child[name] = a[name] if rng.random() < 0.5 else b[name]
    return _clamp(child)


def _object_score(report: dict) -> dict:
    score = report.get("score") or {}
    collisions = int(report.get("collision_count") or 0)
    exported = int(report.get("exported_points") or 0)
    coverage = float(score.get("coverage_3mm") or 0.0)
    rms = score.get("rms_mm")
    scan_s = float(report.get("duration_sequential_s") or 0.0)
    failed = collisions > 0 or exported <= 0 or rms is None
    rms_term = 0.0 if rms is None else float(np.clip(1.0 - float(rms) / RMS_BUDGET_MM, 0.0, 1.0))
    time_term = float(np.clip(1.0 - scan_s / TIME_BUDGET_S, 0.0, 1.0))
    fitness = -1.0 if failed else (
        COVERAGE_WEIGHT * coverage + TIME_WEIGHT * time_term + RMS_WEIGHT * rms_term
    )
    return {
        "failed": failed,
        "fitness": fitness,
        "coverage_3mm": coverage,
        "rms_mm": rms,
        "collisions": collisions,
        "exported_points": exported,
        "scan_time_s": scan_s,
        "points_within_3mm": score.get("points_within_3mm"),
        "points_3_to_100mm": score.get("points_3_to_100mm"),
    }


def _regressed(row: dict, baseline_row: dict | None) -> bool:
    if baseline_row is None:
        return False
    if row["coverage_3mm"] + 1e-9 < float(baseline_row["coverage_3mm"]) - COVERAGE_DROP_LIMIT:
        return True
    if row["rms_mm"] is None or baseline_row["rms_mm"] is None:
        return True
    if float(row["rms_mm"]) > float(baseline_row["rms_mm"]) + RMS_RISE_LIMIT_MM:
        return True
    return False


def evaluate(
    config: dict,
    genes: dict,
    objects: list[str],
    out_root: Path,
    seed: int,
    baseline_rows: dict | None = None,
) -> dict:
    assert_pipeline_wall()
    genes = _clamp(genes)
    rows = []
    for name in objects:
        if name not in ALLOWED_OBJECTS or "b787" in name.lower():
            raise RuntimeError(f"refusing object outside the validation split: {name}")
        object_path = ROOT / "assets" / "validation" / name
        case_dir = out_root / object_path.stem
        report = run_case(
            config,
            object_path,
            case_dir,
            "metrology",
            "head_and_bridge",
            seed,
            False,
            profile_override=genes,
            record_history=False,
        )
        assert_pipeline_wall()
        row = _object_score(report)
        row["object"] = name
        base = None if baseline_rows is None else baseline_rows.get(name)
        row["regressed"] = _regressed(row, base)
        if row["regressed"]:
            row["failed"] = True
            row["fitness"] = -1.0
        rows.append(row)
        print(
            f"  {name}: coverage={row['coverage_3mm'] * 100:.1f}%  "
            f"rms={row['rms_mm']}  collisions={row['collisions']}  "
            f"time={row['scan_time_s']:.0f}s  fitness={row['fitness']:.3f}"
            + ("  REGRESSED" if row["regressed"] else "")
        )
    fitnesses = [row["fitness"] for row in rows]
    failed = any(row["failed"] for row in rows)
    # Mean minus spread keeps a setting from winning by overfitting one shape.
    aggregate = -1.0 if failed else float(np.mean(fitnesses) - 0.5 * np.std(fitnesses))
    return {
        "genes": genes,
        "failed": failed,
        "fitness": aggregate,
        "objects": rows,
    }


def _rows_by_object(result: dict) -> dict:
    return {row["object"]: row for row in result["objects"]}


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search planner settings on the validation models")
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()

    assert_pipeline_wall()
    self_test()
    config = load_config(ROOT)
    if "metrology" not in config["profiles"]:
        raise RuntimeError("metrology profile missing")
    rng = np.random.default_rng(args.seed)
    out_root = ROOT / "outputs" / "ga"
    out_root.mkdir(parents=True, exist_ok=True)

    base = baseline_genes(config)
    print("baseline train")
    baseline_train = evaluate(config, base, TRAIN, out_root / "baseline_train", args.seed)
    print("baseline holdout")
    baseline_hold = evaluate(config, base, HOLD_OUT, out_root / "baseline_holdout", args.seed)
    state = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "train": TRAIN,
        "hold_out": HOLD_OUT,
        "excluded": ["b787_10.stl"],
        "fixed": [
            "hardware",
            "pose_model",
            "export_gates",
            "registration_thresholds",
            "scan_density",
            "faro_step_deg",
        ],
        "baseline_genes": base,
        "baseline_train": baseline_train,
        "baseline_holdout": baseline_hold,
        "generations": [],
        "promoted": False,
        "note": "Fitness uses the metrology profile. Live settings stay unchanged until a holdout check beats this baseline.",
    }
    _save(out_root / "state.json", state)
    if baseline_train["failed"] or baseline_hold["failed"]:
        state["decision"] = "stop; the current planner failed a scorecard guard"
        _save(out_root / "state.json", state)
        raise SystemExit(state["decision"])
    if args.baseline_only:
        return

    train_base_rows = _rows_by_object(baseline_train)
    hold_base_rows = _rows_by_object(baseline_hold)
    population = [base] + [_random_genes(rng) for _ in range(max(1, args.population - 1))]
    best = None
    for generation in range(args.generations):
        print(f"generation {generation}")
        scored = []
        for index, genes in enumerate(population):
            print(f" individual {index}")
            # The live planner is already scored. Reuse that baseline instead of rescanning it.
            if genes == base and generation == 0 and index == 0:
                result = dict(baseline_train)
                result["genes"] = base
            else:
                result = evaluate(
                    config,
                    genes,
                    TRAIN,
                    out_root / f"gen{generation}_ind{index}",
                    args.seed,
                    baseline_rows=train_base_rows,
                )
            scored.append(result)
        scored.sort(key=lambda row: row["fitness"], reverse=True)
        state["generations"].append(scored)
        _save(out_root / "state.json", state)
        if best is None or scored[0]["fitness"] > best["fitness"]:
            best = scored[0]
        elite = [row["genes"] for row in scored[:2] if not row["failed"]]
        if not elite:
            elite = [base]
        population = list(elite)
        while len(population) < args.population:
            if len(elite) > 1 and rng.random() < 0.6:
                child = _crossover(elite[0], elite[1], rng)
            else:
                child = dict(elite[0])
            population.append(_mutate(child, rng))

    if best is None or best["failed"] or best["fitness"] <= baseline_train["fitness"]:
        state["decision"] = "keep baseline; no train improvement"
        _save(out_root / "state.json", state)
        print(state["decision"])
        return

    print("holdout check")
    hold = evaluate(
        config,
        best["genes"],
        HOLD_OUT,
        out_root / "best_holdout",
        args.seed,
        baseline_rows=hold_base_rows,
    )
    state["best_train"] = best
    state["best_holdout"] = hold
    if hold["failed"] or hold["fitness"] <= baseline_hold["fitness"]:
        state["decision"] = "keep baseline; holdout did not improve"
        state["promoted"] = False
    else:
        state["decision"] = "holdout improved, but live metrology settings were left unchanged"
        state["promoted"] = False
        state["candidate_genes"] = best["genes"]
    _save(out_root / "state.json", state)
    print(state["decision"])


if __name__ == "__main__":
    main()
