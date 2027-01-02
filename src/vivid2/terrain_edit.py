"""Terrain edits for disaster maps: what an event (or a road) did to the ground, in metres.

``vivid2 terrain build --layout layout.json --stage pre|post`` applies a layout's ``terrain``
operations to the DEM's elevations before they are quantised into the heightmap:

    terrain {
      like: "<map>"                pin the quantisation to this map's (vivid2.dem: --like)
      pre:  [op, ...]              the map before the event (e.g. a road bench)
      post: [op, ...]              what the event did (applied after ``pre``)
    }

Operations (regions are the layout's ``regions``, vivid2.damage.regions):

    {"op": "road_bench", "road": "<roads id>" | "polyline_ne": [...], "width_m", "max_grade" (0.10),
     "batter" (1.0: cut and fill faces rise 1 m per m), "smooth_m" (20)}
        a flat road along the polyline, its height a smoothed, grade-limited profile of the ground;
        beside it the ground may differ from the road's height by at most batter x distance
    {"op": "lower" | "raise", "region": name, "amount_m", "taper_m" (20), "noise_m" (0),
     "noise_scale_m" (15), "seed" (0)}
        ground lowered (a slide scar) or raised (a deposit) by amount_m, tapering to 0 over
        taper_m inside the region's (noisy) edge, with optional lumpy noise. Two options for what
        flowed: "along" {"axis_ne": [[n, e], [n, e]], "factors": [[m, k], ...]} scales the amount and
        the noise by k at m metres along the axis (a deposit that thickens towards its toe; "ease_m"
        rounds the profile's corners, which low sun would show as lines across the slope), and
        "grain" {"axis_ne": ..., "along_m"} stretches the noise along the axis (grooves down a slide path)
    {"op": "ridges", "region": name, "axis_ne": [[n, e], [n, e]], "height_m", "spacing_m", "taper_m" (6),
     "bow_m" (0), "half_width_m" (50), "wander_m" (0), "wander_scale_m" (25), "patchy" (0.5), "along", "seed"}
        pressure ridges across a flow: gentle on the side they came from, steep on the side they moved
        to, bowed bow_m forward in the middle, and uneven (patchy 0..1: how far some parts fade)
    {"op": "flatten", "region": name | "polygon_ne": [...], "level": "median" | "min" | "max" | metres,
     "blend_m" (10)}
        ground set to one level inside, blending over blend_m outside (a town's plain)

Grids are the terrain build's: ``N``, ``E`` (vertices, ``[i = north, j = east]``) and ``z``
(elevation in metres, any datum).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from vivid2.damage import regions as rg


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _bilinear(grid: np.ndarray, N: np.ndarray, E: np.ndarray, n, e) -> np.ndarray:
    n0, e0 = float(N[0, 0]), float(E[0, 0])
    cell = float(N[1, 0] - N[0, 0])
    fi = np.clip((np.asarray(n, float) - n0) / cell, 0, grid.shape[0] - 1.000001)
    fj = np.clip((np.asarray(e, float) - e0) / cell, 0, grid.shape[1] - 1.000001)
    i0, j0 = fi.astype(int), fj.astype(int)
    di, dj = fi - i0, fj - j0
    return ((1 - di) * (1 - dj) * grid[i0, j0] + di * (1 - dj) * grid[i0 + 1, j0]
            + (1 - di) * dj * grid[i0, j0 + 1] + di * dj * grid[i0 + 1, j0 + 1])


def _resample(polyline, step: float) -> Tuple[np.ndarray, np.ndarray]:
    """Points every ``step`` m along a polyline and their arc length."""
    p = np.asarray(polyline, float)[:, :2]
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.arange(0.0, cum[-1] + 1e-9, step)
    if s[-1] < cum[-1] - 1e-9:
        s = np.append(s, cum[-1])
    return np.column_stack([np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])]), s


def grade_limit(profile: np.ndarray, ds: float, max_grade: float) -> np.ndarray:
    """A profile clamped so no step climbs more than ``max_grade``: a forward pass, then a backward
    pass (which leaves every step within the limit)."""
    p = profile.astype(float).copy()
    lim = max_grade * ds
    for i in range(1, len(p)):
        p[i] = np.clip(p[i], p[i - 1] - lim, p[i - 1] + lim)
    for i in range(len(p) - 2, -1, -1):
        p[i] = np.clip(p[i], p[i + 1] - lim, p[i + 1] + lim)
    return p


def road_bench(N: np.ndarray, E: np.ndarray, z: np.ndarray, polyline, width_m: float, max_grade: float = 0.10,
               batter: float = 1.0, smooth_m: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    """Cut and fill a flat road into the ground; returns (new z, the road's height profile every 1 m)."""
    import cv2

    pts, s = _resample(polyline, 1.0)
    ground = _bilinear(z, N, E, pts[:, 0], pts[:, 1])
    k = max(1, int(round(smooth_m)))
    kernel = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    padded = np.pad(ground, 3 * k, mode="edge")
    prof = np.convolve(padded, kernel / kernel.sum(), mode="valid")
    prof = grade_limit(prof, 1.0, max_grade)
    # nearest road sample for every vertex: label each vertex with its closest sample
    cell = float(N[1, 0] - N[0, 0])
    n0, e0 = float(N[0, 0]), float(E[0, 0])
    src = np.ones(z.shape, np.uint8)
    ii = np.clip(np.rint((pts[:, 0] - n0) / cell).astype(int), 0, z.shape[0] - 1)
    jj = np.clip(np.rint((pts[:, 1] - e0) / cell).astype(int), 0, z.shape[1] - 1)
    src[ii, jj] = 0
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    zero_i, zero_j = np.nonzero(src == 0)  # label k (1-based) = k-th zero pixel in row-major order
    sample_of_pixel = {}
    for k_s, (a, b) in enumerate(zip(ii, jj)):
        sample_of_pixel.setdefault((a, b), k_s)
    lut = np.array([sample_of_pixel[(a, b)] for a, b in zip(zero_i, zero_j)])
    nearest = lut[labels - 1]
    # exact distance to the two road segments around the nearest sample
    P = np.stack([N, E], -1)
    best_d = np.full(z.shape, np.inf)
    best_h = np.zeros(z.shape)
    for off in range(-4, 4):  # the labels come from an approximate distance: check the segments around them
        a_idx = np.clip(nearest + off, 0, len(pts) - 2)
        a, b = pts[a_idx], pts[a_idx + 1]
        ab = b - a
        t = np.clip(((P - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)
        h = prof[a_idx] + t * (prof[a_idx + 1] - prof[a_idx])
        closer = d < best_d
        best_d = np.where(closer, d, best_d)
        best_h = np.where(closer, h, best_h)
    half = width_m / 2.0
    out = np.where(best_d <= half, best_h,
                   best_h + np.clip(z - best_h, -batter * (best_d - half), batter * (best_d - half)))
    return out, prof


def _sdf_at(layout: Dict[str, Any], shape: Dict[str, Any], N, E) -> np.ndarray:
    """Signed distance (m, + inside) of a region (or ``{"polygon_ne": ...}``) at the vertices, on the
    layout's mask grid."""
    m = layout.get("mask") or {"size_px": 1024, "extent_m": 2.0 * float(max(np.abs(N).max(), np.abs(E).max())) + 2.0}
    extent = float(m["extent_m"])
    return rg.sample(rg.region_sdf(shape, int(m["size_px"]), extent), N, E, extent)


def _region_shape(layout: Dict[str, Any], name: str, taper_m: float, N, E) -> np.ndarray:
    """0..1 at the vertices: 1 deep inside the region, tapering to 0 at its (noisy) edge."""
    return _smoothstep(_sdf_at(layout, layout["regions"][name], N, E) / max(taper_m, 1e-6))


def _noise(shape, scale_cells: float, seed: int) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(int(seed))
    n = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), max(scale_cells, 0.5))
    return n / max(float(n.std()), 1e-6)


def _axis(axis_ne, N, E) -> Tuple[np.ndarray, np.ndarray]:
    """Metres along an axis from its first point, and across it."""
    a, b = (np.asarray(p, float) for p in axis_ne)
    u = (b - a) / np.linalg.norm(b - a)
    return (N - a[0]) * u[0] + (E - a[1]) * u[1], -(N - a[0]) * u[1] + (E - a[1]) * u[0]


def _along(spec, N, E) -> np.ndarray:
    """The factor an operation's "along" gives at the vertices (1 without one)."""
    if not spec:
        return np.ones(N.shape)
    k = np.asarray(spec["factors"], float)
    ease = float(spec.get("ease_m", 0.0))
    if ease > 0:  # round the corners off: the profile averaged over a bell ease_m wide (standard deviation)
        m = np.arange(k[0, 0] - 4 * ease, k[-1, 0] + 4 * ease + 1.0)
        off = np.arange(-3 * ease, 3 * ease + 0.5)
        w = np.exp(-0.5 * (off / ease) ** 2)
        k = np.column_stack([m, (np.interp(m[:, None] + off, k[:, 0], k[:, 1]) * w).sum(1) / w.sum()])
    return np.interp(_axis(spec["axis_ne"], N, E)[0], k[:, 0], k[:, 1])


def _grained(shape, scale_cells: float, along_cells: float, axis_ne, seed: int) -> np.ndarray:
    """Noise stretched along an axis: ``scale_cells`` wide, ``along_cells`` long."""
    import cv2

    a, b = (np.asarray(p, float) for p in axis_ne)
    deg = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))  # from north (rows) towards east (columns)
    size = int(np.ceil(np.hypot(*shape))) + 2
    n = np.random.default_rng(int(seed)).standard_normal((size, size)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigmaX=max(scale_cells, 0.5), sigmaY=max(along_cells, 0.5))  # long down the rows
    c = (size - 1) / 2.0
    m = cv2.getRotationMatrix2D((c, c), deg, 1.0)  # cv2 turns counter-clockwise: rows (down) towards columns (right)
    m[:, 2] -= [c - (shape[1] - 1) / 2.0, c - (shape[0] - 1) / 2.0]
    n = cv2.warpAffine(n, m, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return n / max(float(n.std()), 1e-6)


def ridges(N: np.ndarray, E: np.ndarray, op: Dict[str, Any]) -> np.ndarray:
    """Pressure ridges across a flow (the "ridges" operation), in metres, about zero on average."""
    cell = float(N[1, 0] - N[0, 0])
    seed = int(op.get("seed", 0))
    s, t = _axis(op["axis_ne"], N, E)
    s = s + float(op.get("bow_m", 0.0)) * (t / float(op.get("half_width_m", 50.0))) ** 2  # the middle runs ahead
    if float(op.get("wander_m", 0.0)) > 0:
        s = s + float(op["wander_m"]) * _noise(N.shape, float(op.get("wander_scale_m", 25.0)) / cell, seed)
    p = np.mod(s / float(op["spacing_m"]), 1.0)
    wave = np.where(p < 0.72, _smoothstep(p / 0.72), _smoothstep((1.0 - p) / 0.28)) - 0.5
    fade = float(op.get("patchy", 0.5)) * np.clip(0.5 + 0.6 * _noise(N.shape, 0.9 * float(op["spacing_m"]) / cell, seed + 1), 0, 1)
    return float(op["height_m"]) * wave * (1.0 - fade)


def apply_edits(layout: Dict[str, Any], stage: str, N: np.ndarray, E: np.ndarray,
                z: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """The layout's terrain operations for ``stage`` ("pre", or "post" = pre then post) applied to ``z``."""
    t = layout.get("terrain") or {}
    if stage not in ("pre", "post"):
        raise ValueError("stage is pre or post")
    ops = list(t.get("pre", [])) + (list(t.get("post", [])) if stage == "post" else [])
    roads = {r["id"]: r for r in layout.get("roads", [])}
    cell = float(N[1, 0] - N[0, 0])
    report = []
    z = z.astype(float).copy()
    for op in ops:
        before = z.copy()
        kind = op["op"]
        if kind == "road_bench":
            line = op.get("polyline_ne") or roads[op["road"]]["polyline_ne"]
            width = float(op.get("width_m", roads.get(op.get("road"), {}).get("width_m", 6.0)))
            z, _ = road_bench(N, E, z, line, width, float(op.get("max_grade", 0.10)), float(op.get("batter", 1.0)),
                              float(op.get("smooth_m", 20.0)))
        elif kind in ("lower", "raise"):
            shape = _region_shape(layout, op["region"], float(op.get("taper_m", 20.0)), N, E)
            if op.get("along"):
                shape = shape * _along(op["along"], N, E)
            amount = float(op["amount_m"]) * shape
            if float(op.get("noise_m", 0.0)) > 0:
                scale, seed, grain = float(op.get("noise_scale_m", 15.0)) / cell, int(op.get("seed", 0)), op.get("grain")
                noise = (_grained(z.shape, scale, float(grain["along_m"]) / cell, grain["axis_ne"], seed) if grain
                         else _noise(z.shape, scale, seed))
                amount = amount + float(op["noise_m"]) * shape * noise
            z = z - amount if kind == "lower" else z + amount
        elif kind == "ridges":
            shape = _region_shape(layout, op["region"], float(op.get("taper_m", 6.0)), N, E) * _along(op.get("along"), N, E)
            z = z + shape * ridges(N, E, op)
        elif kind == "flatten":
            shape = layout["regions"][op["region"]] if "region" in op else {"polygon_ne": op["polygon_ne"]}
            sd = _sdf_at(layout, shape, N, E)
            level = op.get("level", "median")
            if isinstance(level, str):
                lv = {"median": np.median, "min": np.min, "max": np.max}[level](z[sd >= 0])
            else:
                lv = float(level)
            w = _smoothstep(1.0 + sd / max(float(op.get("blend_m", 10.0)), 1e-6))
            z = z + w * (lv - z)
        elif kind == "smooth":  # calmer ground around some points (where people and things lie)
            import cv2

            calm = cv2.GaussianBlur(z, (0, 0), float(op.get("sigma_m", 4.0)) / cell, borderType=cv2.BORDER_REPLICATE)
            r, blend = float(op["radius_m"]), max(float(op.get("blend_m", 3.0)), 1e-6)
            d = np.min([np.hypot(N - n0, E - e0) for n0, e0 in op["points_ne"]], axis=0)
            z = z + _smoothstep(1.0 - (d - r) / blend) * (calm - z)
        else:
            raise ValueError(f"unknown terrain operation {kind!r}")
        dz = z - before
        changed = np.abs(dz) > 0.005
        rec = {"op": kind, "changed_vertices": int(changed.sum()),
               "cut_m3": round(float(-dz[dz < 0].sum() * cell * cell), 1),
               "fill_m3": round(float(dz[dz > 0].sum() * cell * cell), 1)}
        if changed.any():
            rec["bbox_ne"] = [[round(float(N[changed].min()), 1), round(float(E[changed].min()), 1)],
                              [round(float(N[changed].max()), 1), round(float(E[changed].max()), 1)]]
        report.append(rec)
    return z, report
