"""Original scan-test meshes inspired by four vehicles.

These are not manufacturer CAD files. Each body is a closed loft sized to
published overall length, width, and height, with wheels and a few hard edges
so a scanner sees curves, shut lines, and occlusions.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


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


def loft(stations: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """stations: list of (K, 3) rings with the same K, ordered around the section."""
    rings = [np.asarray(s, dtype=float) for s in stations]
    k = len(rings[0])
    verts = np.vstack(rings)
    faces = []
    for i in range(len(rings) - 1):
        for j in range(k):
            a = i * k + j
            b = i * k + (j + 1) % k
            c = (i + 1) * k + j
            d = (i + 1) * k + (j + 1) % k
            faces.append((a, c, b))
            faces.append((b, c, d))
    # End caps.
    c0 = rings[0].mean(axis=0)
    c1 = rings[-1].mean(axis=0)
    i0 = len(verts)
    i1 = i0 + 1
    verts = np.vstack([verts, c0, c1])
    last = (len(rings) - 1) * k
    for j in range(k):
        faces.append((i0, j, (j + 1) % k))
        faces.append((i1, last + (j + 1) % k, last + j))
    return verts, np.asarray(faces, dtype=np.int32)


def ring(x: float, half_w: float, z0: float, z1: float, z2: float, roof_half: float) -> np.ndarray:
    """Six-point section: sill, shoulder, roof, both sides."""
    hw = max(half_w, 0.05)
    rh = min(max(roof_half, 0.04), hw - 0.01)
    return np.array(
        [
            [x, -hw, z0],
            [x, -hw, z1],
            [x, -rh, z2],
            [x, rh, z2],
            [x, hw, z1],
            [x, hw, z0],
        ],
        dtype=float,
    )


def cylinder_y(center: np.ndarray, radius: float, width: float, n: int = 36) -> tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    y0 = center[1] - width * 0.5
    y1 = center[1] + width * 0.5
    left = np.column_stack([center[0] + radius * np.cos(ang), np.full(n, y0), center[2] + radius * np.sin(ang)])
    right = np.column_stack([center[0] + radius * np.cos(ang), np.full(n, y1), center[2] + radius * np.sin(ang)])
    verts = np.vstack([left, right, [center[0], y0, center[2]], [center[0], y1, center[2]]])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + i))
        faces.append((j, n + j, n + i))
        faces.append((2 * n, j, i))
        faces.append((2 * n + 1, n + i, n + j))
    return verts, np.asarray(faces, dtype=np.int32)


def merge(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    faces = []
    offset = 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(verts), np.vstack(faces)


def fit_size(verts: np.ndarray, length: float, width: float, height: float) -> np.ndarray:
    out = verts.copy()
    out[:, 0] -= 0.5 * (out[:, 0].min() + out[:, 0].max())
    out[:, 1] -= 0.5 * (out[:, 1].min() + out[:, 1].max())
    out[:, 2] -= out[:, 2].min()
    size = out.max(axis=0) - out.min(axis=0)
    out[:, 0] *= length / size[0]
    out[:, 1] *= width / size[1]
    out[:, 2] *= height / size[2]
    out[:, 2] -= out[:, 2].min()
    return out


def _densify(stations_spec: list[tuple], count: int = 28) -> list[tuple]:
    src = np.asarray(stations_spec, dtype=float)
    ts = np.linspace(0.0, 1.0, count)
    out = []
    for t in ts:
        row = [t]
        for col in range(1, src.shape[1]):
            row.append(float(np.interp(t, src[:, 0], src[:, col])))
        out.append(tuple(row))
    return out


def car_body(length: float, stations_spec: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    rings = []
    for t, half_w, z0, z1, z2, roof_half in _densify(stations_spec):
        x = -0.5 * length + t * length
        # A slightly crowned roof gives the scanner a curve instead of a flat lid.
        crown = 0.025 * np.sin(np.pi * t)
        rings.append(ring(x, half_w, z0, z1, z2 + crown, roof_half))
    return loft(rings)


def add_wheels(body, centers, radius, width):
    parts = [body]
    for c in centers:
        parts.append(cylinder_y(np.asarray(c, dtype=float), radius, width))
    return merge(parts)


def cien() -> tuple[np.ndarray, np.ndarray]:
    # Low mid-engine wedge: long nose, cabin set back, wide rear deck.
    L, W, H = 4.457, 1.975, 1.170
    spec = [
        (0.00, 0.72, 0.10, 0.28, 0.34, 0.40),
        (0.08, 0.92, 0.09, 0.38, 0.46, 0.55),
        (0.22, 0.98, 0.08, 0.48, 0.62, 0.62),
        (0.38, 0.99, 0.08, 0.55, 0.78, 0.58),
        (0.52, 0.97, 0.08, 0.58, 1.05, 0.52),
        (0.66, 0.99, 0.08, 0.56, 0.92, 0.60),
        (0.82, 1.00, 0.09, 0.50, 0.70, 0.72),
        (0.94, 0.96, 0.10, 0.42, 0.55, 0.70),
        (1.00, 0.78, 0.12, 0.32, 0.40, 0.50),
    ]
    body = car_body(L, spec)
    wheels = [
        (0.95, 0.78, 0.33),
        (0.95, -0.78, 0.33),
        (-1.15, 0.80, 0.34),
        (-1.15, -0.80, 0.34),
    ]
    verts, faces = add_wheels(body, wheels, 0.33, 0.28)
    return fit_size(verts, L, W, H), faces


def lagonda() -> tuple[np.ndarray, np.ndarray]:
    # Long folded wedge: flat nose, sharp shoulder, low roof, long rear deck.
    L, W, H = 5.281, 1.816, 1.302
    spec = [
        (0.00, 0.78, 0.16, 0.42, 0.48, 0.62),
        (0.10, 0.96, 0.14, 0.55, 0.62, 0.78),
        (0.28, 0.99, 0.14, 0.62, 0.70, 0.82),
        (0.42, 1.00, 0.14, 0.68, 1.18, 0.70),
        (0.62, 1.00, 0.14, 0.68, 1.16, 0.68),
        (0.78, 0.99, 0.14, 0.64, 0.78, 0.80),
        (0.92, 0.96, 0.15, 0.55, 0.64, 0.76),
        (1.00, 0.80, 0.16, 0.42, 0.50, 0.60),
    ]
    body = car_body(L, spec)
    wheels = [
        (1.35, 0.72, 0.34),
        (1.35, -0.72, 0.34),
        (-1.45, 0.72, 0.34),
        (-1.45, -0.72, 0.34),
    ]
    verts, faces = add_wheels(body, wheels, 0.34, 0.24)
    return fit_size(verts, L, W, H), faces


def vector_w8() -> tuple[np.ndarray, np.ndarray]:
    # Very low, wide, angular coupe with a short cabin and a blunt tail.
    L, W, H = 4.369, 1.930, 1.080
    spec = [
        (0.00, 0.80, 0.08, 0.26, 0.32, 0.48),
        (0.12, 0.98, 0.07, 0.36, 0.44, 0.70),
        (0.30, 1.00, 0.07, 0.42, 0.55, 0.74),
        (0.46, 0.99, 0.07, 0.46, 0.96, 0.55),
        (0.62, 1.00, 0.07, 0.46, 0.90, 0.58),
        (0.78, 1.00, 0.08, 0.42, 0.62, 0.78),
        (0.92, 0.97, 0.09, 0.36, 0.48, 0.74),
        (1.00, 0.84, 0.10, 0.28, 0.36, 0.55),
    ]
    body = car_body(L, spec)
    wheels = [
        (1.05, 0.76, 0.32),
        (1.05, -0.76, 0.32),
        (-1.05, 0.78, 0.33),
        (-1.05, -0.78, 0.33),
    ]
    verts, faces = add_wheels(body, wheels, 0.32, 0.30)
    return fit_size(verts, L, W, H), faces


def sweeper() -> tuple[np.ndarray, np.ndarray]:
    """Cab-over three-wheel sweeper with a rear hopper and two gutter brooms."""
    L, W, H = 4.801, 2.489, 2.693
    # Main body, narrower than the broom envelope.
    spec = [
        (0.00, 0.95, 0.35, 1.10, 2.35, 0.85),
        (0.18, 1.05, 0.32, 1.20, 2.45, 0.95),
        (0.38, 1.05, 0.32, 1.15, 2.40, 0.92),
        (0.48, 1.10, 0.40, 1.40, 1.70, 1.00),
        (0.72, 1.12, 0.45, 1.55, 1.85, 1.02),
        (0.92, 1.05, 0.50, 1.45, 1.70, 0.95),
        (1.00, 0.90, 0.55, 1.20, 1.40, 0.80),
    ]
    body = car_body(L * 0.92, spec)
    parts = [body]
    # Front duals and a single rear wheel.
    parts.append(cylinder_y(np.array([1.55, 0.55, 0.48]), 0.48, 0.28))
    parts.append(cylinder_y(np.array([1.55, -0.55, 0.48]), 0.48, 0.28))
    parts.append(cylinder_y(np.array([-1.35, 0.0, 0.52]), 0.52, 0.32))
    # Gutter brooms, modeled as short closed cylinders so the mesh stays scannable.
    parts.append(cylinder_y(np.array([1.85, 1.05, 0.28]), 0.28, 0.22))
    parts.append(cylinder_y(np.array([1.85, -1.05, 0.28]), 0.28, 0.22))
    # Pickup hood under the belly.
    hood = car_body(
        1.6,
        [
            (0.0, 0.85, 0.12, 0.28, 0.42, 0.70),
            (1.0, 0.90, 0.10, 0.30, 0.46, 0.75),
        ],
    )
    hood_v = hood[0].copy()
    hood_v[:, 0] += 0.3
    parts.append((hood_v, hood[1]))
    verts, faces = merge(parts)
    return fit_size(verts, L, W, H), faces


def main() -> None:
    out = Path(__file__).resolve().parent
    jobs = [
        ("cadillac_cien_approx.stl", cien, b"original Cien-like scan mesh"),
        ("aston_lagonda_approx.stl", lagonda, b"original Lagonda-like scan mesh"),
        ("vector_w8_approx.stl", vector_w8, b"original Vector W8-like scan mesh"),
        ("r3air_sweeper_approx.stl", sweeper, b"original R3Air-like scan mesh"),
    ]
    for name, builder, label in jobs:
        verts, faces = builder()
        path = out / name
        write_stl(path, verts, faces, label)
        size = verts.max(axis=0) - verts.min(axis=0)
        print(f"{name}  size_m={np.round(size, 3).tolist()}  tris={len(faces)}  z0={verts[:, 2].min():.3f}")


if __name__ == "__main__":
    main()
