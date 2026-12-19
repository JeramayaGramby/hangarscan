"""Write a closed mesh of z = coth(sinc(J0(x^2 - y^2))).

The functions follow Mathematica: Sinc(0) = 1 and Sinc(u) = sin(u)/u otherwise.
The sampled sheet is the reference object. The exported solid is scaled to half
of that sheet's length, width, and height, then given a small thickness so the
file is a physical body rather than a single surface.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import j0


def sinc(u: np.ndarray) -> np.ndarray:
    out = np.ones_like(u, dtype=float)
    nz = np.abs(u) > 1e-12
    out[nz] = np.sin(u[nz]) / u[nz]
    return out


def height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    arg = sinc(j0(x * x - y * y))
    return np.cosh(arg) / np.sinh(arg)


def grid_mesh(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, z_shift: float) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = z.shape
    xx, yy = np.meshgrid(xs, ys)
    top = np.column_stack([xx.ravel(), yy.ravel(), (z + z_shift).ravel()])
    bot = np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, 0.0)])
    verts = np.vstack([top, bot])
    faces = []
    def vid(i, j, lower=False):
        base = ny * nx if lower else 0
        return base + i * nx + j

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
    # Side walls.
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


def write_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    import struct

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(b"coth sinc J0 surface, half-scale solid".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(faces)))
        for tri in faces:
            p = verts[tri]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            norm = np.linalg.norm(n)
            n = n / norm if norm > 0 else n
            fh.write(struct.pack("<3f", *n))
            for q in p:
                fh.write(struct.pack("<3f", *q))
            fh.write(struct.pack("<H", 0))


def main() -> None:
    # Domain chosen so J0(x^2 - y^2) completes several oscillations.
    n = 81
    xs = np.linspace(-3.0, 3.0, n)
    ys = np.linspace(-3.0, 3.0, n)
    xx, yy = np.meshgrid(xs, ys)
    z = height(xx, yy)
    ref = np.array([xs[-1] - xs[0], ys[-1] - ys[0], float(z.max() - z.min())])
    scale = 0.5
    xs_s = xs * scale
    ys_s = ys * scale
    # Thickness counts toward the height limit, so the relief uses what remains.
    thickness = 0.012
    relief = max(0.5 * ref[2] - thickness, 0.01)
    z_span = float(z.max() - z.min())
    z_s = (z - z.min()) * (relief / z_span)
    verts, faces = grid_mesh(xs_s, ys_s, z_s, thickness)
    # Sit the solid on z = 0 and center it in XY, matching the other scan objects.
    verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    verts[:, 1] -= 0.5 * (verts[:, 1].min() + verts[:, 1].max())
    out = Path(__file__).resolve().parent / "coth_sinc_j0_half.stl"
    write_stl(out, verts, faces)
    size = verts.max(axis=0) - verts.min(axis=0)
    print("reference_sheet_m", ref.tolist())
    print("half_limit_m", (0.5 * ref).tolist())
    print("exported_size_m", size.tolist())
    print("triangles", len(faces))
    print("wrote", out)


if __name__ == "__main__":
    main()
