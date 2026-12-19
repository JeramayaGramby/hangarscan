"""Closed validation solids for the two requested surfaces.

Readings used, because the typed formulas leave two symbols open:
- li2 is the dilogarithm Li_2.
- gi is the order-1 generalized Airy combination Ai(u) + Bi(u).
  At n = 1, A_n and B_n are the ordinary Airy functions.
- exp^-1(u) is exp(-u).
- sinc is the unnormalized Mathematica sinc, sin(u)/u.
- The second surface uses ln|x|, and z = 1 at x = 0, so the stated
  domain x = -10..10 is defined.

The x,y grid is the shape. Each solid is then scaled uniformly to a
seeded random size that fits inside the hangar, and given a thin base
so the file is a physical body.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy.special import airy, j0, spence


SEED = 20261218
# Stay well inside the 80 m by 72 m floor and below the crane rail.
MAX_SPAN_M = 12.0
MIN_SPAN_M = 4.0


def sinc(u: np.ndarray) -> np.ndarray:
    out = np.ones_like(u, dtype=float)
    nz = np.abs(u) > 1e-12
    out[nz] = np.sin(u[nz]) / u[nz]
    return out


def li2(y: np.ndarray) -> np.ndarray:
    # SciPy spence(z) = Li_2(1 - z).
    return spence(1.0 - y)


def surface_a(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    tanx = np.tan(x)
    tanx = np.where(np.abs(tanx) > 40.0, np.nan, tanx)
    ai, _aip, bi, _bip = airy(li2(y))
    inner = sinc(ai + bi)
    return np.log(y * y + 1.0) * j0(5.0 * tanx) * np.exp(-inner)


def surface_b(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # ln(x) is undefined for x <= 0. |x| keeps the requested interval.
    mag = np.abs(x)
    expo = np.zeros_like(x, dtype=float)
    nz = mag > 0.0
    expo[nz] = np.exp(np.log(mag[nz]) - np.cos(y[nz]))
    return sinc(expo)


def fill_nan(z: np.ndarray) -> np.ndarray:
    out = z.copy()
    bad = ~np.isfinite(out)
    if not np.any(bad):
        return out
    good = np.isfinite(out)
    if not np.any(good):
        raise RuntimeError("surface has no finite samples")
    # Nearest finite sample in index space.
    idx = np.argwhere(good)
    for i, j in np.argwhere(bad):
        d = np.abs(idx[:, 0] - i) + np.abs(idx[:, 1] - j)
        k = idx[int(np.argmin(d))]
        out[i, j] = out[k[0], k[1]]
    return out


def grid_mesh(xs: np.ndarray, ys: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = z.shape
    xx, yy = np.meshgrid(xs, ys)
    top = np.column_stack([xx.ravel(), yy.ravel(), z.ravel()])
    bot = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    verts = np.vstack([top, bot])
    faces = []

    def vid(i, j, lower=False):
        return (ny * nx if lower else 0) + i * nx + j

    for i in range(ny - 1):
        for j in range(nx - 1):
            a, b = vid(i, j), vid(i, j + 1)
            c, d = vid(i + 1, j), vid(i + 1, j + 1)
            faces.append((a, c, b))
            faces.append((b, c, d))
            a, b = vid(i, j, True), vid(i, j + 1, True)
            c, d = vid(i + 1, j, True), vid(i + 1, j + 1, True)
            faces.append((a, b, c))
            faces.append((b, d, c))
    for j in range(nx - 1):
        faces.append((vid(0, j), vid(0, j + 1), vid(0, j, True)))
        faces.append((vid(0, j + 1), vid(0, j + 1, True), vid(0, j, True)))
        faces.append((vid(ny - 1, j), vid(ny - 1, j, True), vid(ny - 1, j + 1)))
        faces.append((vid(ny - 1, j + 1), vid(ny - 1, j, True), vid(ny - 1, j + 1, True)))
    for i in range(ny - 1):
        faces.append((vid(i, 0), vid(i, 0, True), vid(i + 1, 0)))
        faces.append((vid(i + 1, 0), vid(i, 0, True), vid(i + 1, 0, True)))
        faces.append((vid(i, nx - 1), vid(i + 1, nx - 1), vid(i, nx - 1, True)))
        faces.append((vid(i + 1, nx - 1), vid(i + 1, nx - 1, True), vid(i, nx - 1, True)))
    return verts, np.asarray(faces, dtype=np.int32)


def write_stl(path: Path, verts: np.ndarray, faces: np.ndarray, label: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(label[:80].ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(faces)))
        for tri in faces:
            p = verts[tri]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            norm = np.linalg.norm(n)
            n = n / norm if norm > 0 else np.zeros(3)
            fh.write(struct.pack("<3f", *n.astype(np.float32)))
            for q in p:
                fh.write(struct.pack("<3f", *q.astype(np.float32)))
            fh.write(struct.pack("<H", 0))


def build(name: str, xs: np.ndarray, ys: np.ndarray, z: np.ndarray, span_m: float, out: Path) -> dict:
    z = fill_nan(z)
    z = z - np.nanmin(z)
    thickness = 0.04 * max(float(np.ptp(xs)), float(np.ptp(ys)), 1.0)
    verts, faces = grid_mesh(xs, ys, z + thickness)
    # Uniform scale so the sampled proportions stay intact.
    extent = verts.max(axis=0) - verts.min(axis=0)
    scale = span_m / max(float(extent[0]), float(extent[1]))
    verts *= scale
    verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    verts[:, 1] -= 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    verts[:, 2] -= verts[:, 2].min()
    path = out / name
    write_stl(path, verts, faces, name.encode("ascii"))
    size = (verts.max(axis=0) - verts.min(axis=0)).tolist()
    return {"file": str(path), "span_m": span_m, "size_m": size, "triangles": int(len(faces))}


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = Path(__file__).resolve().parent
    xa = np.linspace(-10.0, 10.0, 161)
    ya = np.linspace(0.0, 1.0, 41)
    xb = np.linspace(-10.0, 10.0, 161)
    yb = np.linspace(0.0, 2.0, 49)
    xa_g, ya_g = np.meshgrid(xa, ya)
    xb_g, yb_g = np.meshgrid(xb, yb)
    span_a = float(rng.uniform(MIN_SPAN_M, MAX_SPAN_M))
    span_b = float(rng.uniform(MIN_SPAN_M, MAX_SPAN_M))
    reports = [
        build("math_surface_a.stl", xa, ya, surface_a(xa_g, ya_g), span_a, out),
        build("math_surface_b.stl", xb, yb, surface_b(xb_g, yb_g), span_b, out),
    ]
    meta = {"seed": SEED, "objects": reports}
    (out / "math_validation_sizes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
