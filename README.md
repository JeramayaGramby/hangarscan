# Hangar scan

Autonomous scan pipeline for the GrayMatter Robotics hangar challenge. Three sensor tiers find an unknown object and write one stitched binary PLY in the hangar frame.

`truth_sim/` is the only code that loads the object mesh. `pipeline/` sees noisy sensor points, noisy pose estimates, and the hangar model.

## Run the metrology check

A 2 m box is the fast stand-in. It is dense enough that a point within 3 mm of the surface can actually cover it. The full 787 is the next run, after this check is healthy.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe executor.py --box --compare --quality metrology
```

Each case writes:

- `outputs/<case>/scan.ply` — points the pipeline is willing to submit
- `outputs/<case>/withheld.ply` — object returns whose expected error is outside the 3 mm gate
- `outputs/<case>/report.json` — coverage, RMS, collisions, timing
- `outputs/<case>/timeline.json` — sweep poses and time

`--quality draft` is a wiring check. Its point spacing is too coarse to score well at 3 mm.

## Scan the sample aircraft

```powershell
.\.venv\Scripts\python.exe executor.py --object assets/b787_10.stl --quality draft --pose-model bom_as_written
```

Draft mode on the 787 checks that discovery, the crane path, and export all run. It is not a coverage result. Dense aircraft spacing is the next planner change: a 4 mm step over a 60 m wing is a different runtime problem than the same step over a 2 m box.
