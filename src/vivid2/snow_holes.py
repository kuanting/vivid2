"""Holes in deep snow: where people have fallen in (a tree well, a pit, a slump in avalanche debris).

A landscape has one height per metre, too coarse for a hole a person fits in. So a layout's
``snow_holes`` become two things that fit together:

* the heightmap is cut away under each hole (``cut``), deeper and wider than the hole;
* a patch mesh (``patch``) covers the cut: the snow surface with the hole, its rim and the disturbed
  snow round it, at ``STEP_M`` spacing (coarser towards its edge, which tucks just under the landscape).

The join must not show, or a model could learn the patch's outline instead of the person. So the patch
is shaded like the landscape (``smooth_surface``) and reaches past every landscape vertex whose shading
the cut tilts. Its shape follows the landscape's flat triangles (``facets``), first just above, then just
below them: in rough snow they differ from the smooth surface by centimetres, and low sun would draw a
line wherever one sticks out of the other.

The terrain model (terrain_dtm.npz) keeps the snow surface *without* the holes: what the drone's map
knows, and the height scenarios are authored from. Someone at the bottom of a pit is authored at the
pit's depth below it; ``hole_at`` tells the placement checks that there is a hole there.

Frame: metres, n north, e east, heights up (``z = -down``).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

KINDS = ("tree_well", "pit", "slump")
STEP_M = 0.06         # patch vertex spacing in and round the hole, out to FINE_M past its radius; then it
FINE_M = 1.7          # grows by GROW per vertex up to COARSE_M
GROW, COARSE_M = 1.09, 0.25
FADE_M = (1.2, 1.3)   # the hole's relief fades out from this far past its radius, over this many metres
CUT_BELOW_M = 0.7     # the landscape lies this far below the hole's floor
CUT_MARGIN_M = 2.2    # ... out to this far past the hole's radius, rising back over CUT_TAPER_M
CUT_TAPER_M = 0.6
# The cut ends 2.8 m past the radius and tilts the normals of landscape vertices up to 1.42 m further out, so
# the patch lies on top (LIFT_M) to 4.3 m, then goes under (to TUCK_M) gently enough for low sun to show no ring.
RIM_M = 6.3           # the patch reaches this far past the hole's radius
LIFT_M, TUCK_M, TUCK_OVER_M = 0.008, 0.015, 2.0
SNOW_ALBEDO = 0.85    # fresh snow, as the winter map's ground material


def holes(layout: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = list((layout.get("snow_holes") or {}).get("holes", []))
    for h in out:
        if h["kind"] not in KINDS:
            raise ValueError(f"snow hole {h['id']}: unknown kind {h['kind']!r} (one of {', '.join(KINDS)})")
    return out


def hole_at(layout_holes: List[Dict[str, Any]], n: float, e: float) -> Optional[Dict[str, Any]]:
    """The hole whose opening holds the point, or None."""
    for h in layout_holes:
        if np.hypot(n - h["ne"][0], e - h["ne"][1]) <= float(h["radius_m"]):
            return h
    return None


def _smooth(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def cut(layout: Dict[str, Any], N: np.ndarray, E: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Heights for the Unreal landscape: ``z`` with the ground cut away under every hole."""
    z = np.asarray(z, float).copy()
    for h in holes(layout):
        d = np.hypot(N - h["ne"][0], E - h["ne"][1])
        flat = float(h["radius_m"]) + CUT_MARGIN_M
        z -= (float(h["depth_m"]) + CUT_BELOW_M) * (1.0 - _smooth((d - flat) / CUT_TAPER_M))
    return z


def _noise(shape: Tuple[int, int], scale_cells: float, rng) -> np.ndarray:
    import cv2

    k = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), max(scale_cells, 0.6),
                         borderType=cv2.BORDER_REFLECT)
    return k / max(float(k.std()), 1e-6)


def relief(hole: Dict[str, Any], dn: np.ndarray, de: np.ndarray, step: float = STEP_M) -> np.ndarray:
    """The hole's height relative to the undisturbed snow at offsets from its centre (a regular grid)."""
    rng = np.random.default_rng(int(hole.get("seed", 0)))
    r0, depth, kind = float(hole["radius_m"]), float(hole["depth_m"]), hole["kind"]
    d, a = np.hypot(dn, de), np.arctan2(de, dn)
    ph = rng.uniform(0, 2 * np.pi, 4)
    ragged = 1.0 + 0.09 * np.sin(2 * a + ph[0]) + 0.07 * np.sin(3 * a + ph[1]) + 0.045 * np.sin(5 * a + ph[2]) \
        + 0.03 * np.sin(9 * a + ph[3])
    u = d / (r0 * ragged)
    fine, mid = _noise(dn.shape, 0.10 / step, rng), _noise(dn.shape, 0.32 / step, rng)
    near = np.exp(-np.maximum(u - 1.0, 0.0) * r0 / 0.9)  # disturbed snow fades over a metre past the rim
    if kind == "pit":            # steep walls, a flat floor, the lip slightly broken down
        bowl = -depth * (1.0 - _smooth((u - 0.62) / 0.38))
        rim = -0.16 * np.exp(-((u - 1.04) / 0.13) ** 2)
        rough = (0.035 * fine + 0.05 * mid) * near
    elif kind == "tree_well":    # a funnel, its rim pushed up where the rider went in
        bowl = -depth * (1.0 - _smooth(u)) ** 0.8
        rim = 0.10 * np.exp(-((u - 1.18) / 0.20) ** 2)
        rough = (0.045 * fine + 0.07 * mid) * near
    else:                        # slump: a shallow bowl in broken snow, chunks piled round it
        bowl = -depth * (1.0 - _smooth(u))
        rim = 0.24 * np.exp(-((u - 1.35) / 0.34) ** 2)
        # the chunks lie round the person, not on them: seen from above, head and arms stay clear
        rough = (0.07 * fine + 0.14 * np.abs(mid)) * near * (0.15 + 0.85 * _smooth((u - 0.45) / 0.5))
    z = bowl + rim + rough
    if "approach_deg" in hole:   # the trench the rider left, leading in from this bearing
        b = np.radians(float(hole["approach_deg"]))
        along, across = dn * np.cos(b) + de * np.sin(b), -dn * np.sin(b) + de * np.cos(b)
        across = across + 0.12 * np.sin(along * 1.7 + ph[0])
        z += -0.32 * np.exp(-(across / 0.33) ** 4) * _smooth(along / 0.8) * (u > 0.6)
        z += 0.07 * np.exp(-((np.abs(across) - 0.52) / 0.14) ** 2) * _smooth(along / 0.8) * (u > 0.9)
    return z


def smooth_surface(terrain) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """The snow's height (up) at (n, e), Catmull-Rom between the terrain model's nodes.

    Its slope at a node is the central difference, as in the landscape's own vertex normals: the patch
    and the landscape are shaded alike where they meet. (``TerrainModel.down_at`` has a crease at every
    cell edge.)
    """
    up, n0, e0, cell = -np.asarray(terrain.down, float), terrain.n0, terrain.e0, terrain.cell_m

    def weights(t):
        return np.stack([((2 - t) * t - 1) * t, (3 * t - 5) * t * t + 2, ((4 - 3 * t) * t + 1) * t, (t - 1) * t * t]) / 2

    def at(n, e):
        fi, fj = (np.asarray(n, float) - n0) / cell, (np.asarray(e, float) - e0) / cell
        i, j = np.floor(fi).astype(int), np.floor(fj).astype(int)
        wi, wj = weights(fi - i), weights(fj - j)
        ii = [np.clip(i + k, 0, up.shape[0] - 1) for k in (-1, 0, 1, 2)]
        jj = [np.clip(j + k, 0, up.shape[1] - 1) for k in (-1, 0, 1, 2)]
        return sum(wi[a] * wj[b] * up[ii[a], jj[b]] for a in range(4) for b in range(4))

    return at


def facets(terrain) -> Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """The height (up) at (n, e) of the landscape's triangles: the lower and the higher of the two ways to
    split each cell."""
    up, n0, e0, cell = -np.asarray(terrain.down, float), terrain.n0, terrain.e0, terrain.cell_m

    def at(n, e):
        fi, fj = (np.asarray(n, float) - n0) / cell, (np.asarray(e, float) - e0) / cell
        i = np.clip(np.floor(fi).astype(int), 0, up.shape[0] - 2)
        j = np.clip(np.floor(fj).astype(int), 0, up.shape[1] - 2)
        a, b = fi - i, fj - j
        z00, z10, z01, z11 = up[i, j], up[i + 1, j], up[i, j + 1], up[i + 1, j + 1]
        one = z00 + np.where(a >= b, a * (z10 - z00) + b * (z11 - z10), b * (z01 - z00) + a * (z11 - z01))
        two = np.where(a + b <= 1, z00 + a * (z10 - z00) + b * (z01 - z00), z11 + (1 - a) * (z01 - z11) + (1 - b) * (z10 - z11))
        return np.minimum(one, two), np.maximum(one, two)

    return at


def bounced_light(hole: Dict[str, Any], rel: np.ndarray, step: float = STEP_M) -> np.ndarray:
    """Light each point of the hole gets from its own snow walls, as a share of the daylight on open snow.

    Snow reflects most light, so a real hole in it is pale, not black, and a renderer's few bounces miss
    that. What enters through the opening (area A_o) bounces between walls of area A_w until it is
    absorbed or leaves: the mean light inside is A_o / (A_o + (1 - albedo) A_w). A point gets that,
    times the albedo, from the part of its sky the walls hide. ``rel``: ``relief`` on a regular grid.
    """
    r0, depth = float(hole["radius_m"]), float(hole["depth_m"])
    a_o = np.pi * r0 ** 2
    a_w = a_o + 2 * np.pi * r0 * depth
    inside = SNOW_ALBEDO * a_o / (a_o + (1 - SNOW_ALBEDO) * a_w)
    hidden = np.zeros_like(rel)
    k = rel.shape[0]
    dirs = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    pad = int(np.ceil((2 * r0 + 1.0) / step))
    wide = np.pad(rel, pad, mode="edge")
    for a in dirs:
        slope = np.zeros_like(rel)
        for d in np.geomspace(2, pad - 1, 22):
            i, j = int(round(d * np.cos(a))), int(round(d * np.sin(a)))
            rise = wide[pad + i:pad + i + k, pad + j:pad + j + k] - rel
            slope = np.maximum(slope, rise / (np.hypot(i, j) * step))
        hidden += slope ** 2 / (1 + slope ** 2) / len(dirs)  # sin^2 of the horizon's height: a level point's share
    return inside * hidden


def _axis(r0: float, step: float) -> np.ndarray:
    """Vertex offsets along n or e: ``step`` apart round the hole, wider towards the patch's edge."""
    half = list(np.arange(0, int(np.ceil((r0 + FINE_M) / step)) + 1) * step)
    gap = step
    while half[-1] < r0 + RIM_M:
        gap = min(gap * GROW, max(COARSE_M, step))
        half.append(half[-1] + gap)
    return np.array([-v for v in half[:0:-1]] + half)


def patch(hole: Dict[str, Any], surface: Callable[[np.ndarray, np.ndarray], np.ndarray],
          step: float = STEP_M, land: Optional[Callable] = None) -> Dict[str, np.ndarray]:
    """The hole's mesh: ``verts`` (n, e, up; metres from the hole's centre at the snow surface there),
    ``bounce`` (each one's ``bounced_light``), ``normals`` (n, e, up) and ``faces``, counter-clockwise from above in a right-handed (n, -e, up) frame as
    tools/backdrop_blender.py wants them. ``surface(n, e)``: the snow's height (``smooth_surface``);
    ``land``: the landscape's triangles round the hole (``facets``; default: the surface itself)."""
    import cv2

    r0 = float(hole["radius_m"])
    R = r0 + RIM_M
    ax = _axis(r0, step)
    dn, de = np.meshgrid(ax, ax, indexing="ij")
    n0, e0 = (float(v) for v in hole["ne"])
    z0 = float(surface(np.array([n0]), np.array([e0]))[0])
    base = np.asarray(surface((n0 + dn).ravel(), (e0 + de).ravel()), float).reshape(dn.shape) - z0
    d = np.hypot(dn, de)
    # the relief has noise, so it comes from a regular grid, and is over before the landscape takes over
    ux, rel = _relief_grid(hole)
    at = ((ax - ux[0]) / STEP_M).astype(np.float32)
    light = bounced_light(hole, rel)
    rel, light = (cv2.remap(x.astype(np.float32), *np.meshgrid(at, at), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0) for x in (rel, light))
    fade = 1.0 - _smooth((d - (r0 + FADE_M[0])) / FADE_M[1])
    edge = _smooth((d - (R - TUCK_OVER_M)) / TUCK_OVER_M)
    tuck = LIFT_M - (LIFT_M + TUCK_M) * edge
    shaded = base + rel * fade  # what the light sees: no facets, so no creases
    if land is not None:
        low, high = (x.reshape(dn.shape) - z0 for x in land((n0 + dn).ravel(), (e0 + de).ravel()))
        over = base + (1.0 - fade) * (np.maximum(base, high) - base)
        base = over + edge * (low - over)
    z = base + rel * fade + tuck
    normals = np.dstack([-np.gradient(shaded, ax, axis=0), -np.gradient(shaded, ax, axis=1), np.ones_like(shaded)])
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    idx = np.full(dn.shape, -1)
    inside = d <= R
    idx[inside] = np.arange(int(inside.sum()))
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    q = q[(q >= 0).all(1)]
    faces = np.vstack([q[:, [0, 2, 1]], q[:, [0, 3, 2]]])
    verts = np.column_stack([dn[inside], de[inside], z[inside]])
    # counter-clockwise from above once east becomes -y
    p = verts[faces[0]] * np.array([1, -1, 1])
    if np.cross(p[1] - p[0], p[2] - p[0])[2] < 0:
        faces = faces[:, ::-1]
    return {"verts": verts, "faces": faces, "bounce": (light * fade)[inside], "normals": normals[inside],
            "origin": np.array([n0, e0, z0])}


def _relief_grid(hole: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """``relief`` on a regular grid of STEP_M round the hole: the offsets along each side, and the heights."""
    k = int(np.ceil((float(hole["radius_m"]) + sum(FADE_M)) / STEP_M)) + 1
    ax = np.arange(-k, k + 1) * STEP_M
    return ax, relief(hole, *np.meshgrid(ax, ax, indexing="ij"))


def floor_height(hole: Dict[str, Any], dn: float, de: float) -> float:
    """The hole's surface at an offset from its centre, relative to the snow surface there."""
    ax, z = _relief_grid(hole)
    k = len(ax) // 2
    i, j = int(round(dn / STEP_M)) + k, int(round(de / STEP_M)) + k
    return float(z[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].mean())
