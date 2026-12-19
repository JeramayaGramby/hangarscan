"""Local viewer for a finished hangar scan.

The page plays timeline.json, shows the hangar and the submitted cloud,
and can start a draft scan from an uploaded STL.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
UPLOADS = OUT / "uploads"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Hangar scan viewer")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _case_dir(name: str) -> Path:
    path = (OUT / name).resolve()
    if path.parent != OUT.resolve() or not path.is_dir():
        raise FileNotFoundError(name)
    return path


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/stats")
def stats_page() -> FileResponse:
    return FileResponse(STATIC / "stats.html")


@app.get("/archive")
def archive_page() -> FileResponse:
    return FileResponse(STATIC / "archive" / "index.html")


@app.get("/archive/viewer")
def archive_viewer() -> FileResponse:
    return FileResponse(STATIC / "archive" / "viewer-2026-12-18.html")


@app.get("/api/history")
def history() -> dict:
    path = OUT / "run_history.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    changes = json.loads((STATIC / "changes.json").read_text(encoding="utf-8"))
    return {"runs": rows, "changes": changes}


@app.get("/api/cases")
def cases() -> dict:
    found = []
    if OUT.exists():
        for path in sorted(OUT.iterdir()):
            report = path / "report.json"
            if report.exists():
                found.append(path.name)
    return {"cases": found}


@app.get("/api/cases/{name}")
def case_report(name: str) -> dict:
    path = _case_dir(name)
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    timeline = json.loads((path / "timeline.json").read_text(encoding="utf-8"))
    return {"report": report, "timeline": timeline}


@app.get("/api/cases/{name}/scan.ply")
def case_ply(name: str) -> FileResponse:
    return FileResponse(_case_dir(name) / "scan.ply", filename=f"{name}.ply")


@app.get("/assets/Hangar_model.stl")
def hangar() -> FileResponse:
    return FileResponse(ROOT / "assets" / "Hangar_model.stl")


@app.get("/api/sensors")
def sensors() -> dict:
    config = json.loads((ROOT / "config" / "sensors_config.json").read_text(encoding="utf-8"))
    return {"sensors": config["sensors"], "hangar": config["hangar"]}


@app.post("/api/scan")
async def scan(file: UploadFile = File(...), quality: str = "draft") -> dict:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS / Path(file.filename or "object.stl").name
    dest.write_bytes(await file.read())
    if quality not in {"draft", "metrology"}:
        quality = "metrology"
    cmd = [
        sys.executable,
        str(ROOT / "executor.py"),
        "--object",
        str(dest),
        "--quality",
        quality,
        "--pose-model",
        "head_and_bridge",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    case = f"{dest.stem}_{quality}_head_and_bridge"
    return {
        "ok": proc.returncode == 0,
        "case": case,
        "log": proc.stdout[-4000:],
        "error": proc.stderr[-2000:],
    }
