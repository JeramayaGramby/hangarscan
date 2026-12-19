# Hangar scan

Autonomous scan pipeline for the GrayMatter Robotics hangar challenge. Three sensor tiers find an unknown object and write one stitched binary PLY in the hangar frame.

`truth_sim/` is the only code that loads the object mesh. `pipeline/` sees noisy sensor points, noisy pose estimates, and the hangar model.

Sensor field of view, range, resolution, noise, battery life, and datasheet links are in `config/sensors_config.json`.

The hardware bill of materials and the system write-up are in `docs/Hangar_Scan_BOM_and_Writeup.pdf`.

## Run the full simulation locally

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe executor.py --box --quality metrology --pose-model head_and_bridge
```

Each case writes:

- `outputs/<case>/scan.ply` — points the pipeline is willing to submit
- `outputs/<case>/withheld.ply` — object returns whose expected error is outside the 3 mm gate
- `outputs/<case>/report.json` — coverage, RMS, collisions, timing
- `outputs/<case>/timeline.json` — sweep poses and time

`--quality draft` is a wiring check. Its point spacing is too coarse to score well at 3 mm.

## Scan an uploaded or sample STL

```powershell
.\.venv\Scripts\python.exe executor.py --object path\to\object.stl --quality metrology --pose-model head_and_bridge
```

The sample aircraft is `assets/b787_10.stl`. A metrology run on that aircraft is a long crane path. Draft mode checks that discovery, the crane path, and export all run.

## Viewer

```powershell
.\.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Upload an STL to start an autonomous scan, play the timeline with fast-forward, see the sensor path and field of view, check collision marks, and download the PLY. The yellow marks on the walls are the head-laser reflectors.

The current public link is `https://induction-know-prints-precipitation.trycloudflare.com`. That tunnel stays up only while this computer, the viewer, and the Cloudflare process keep running.
