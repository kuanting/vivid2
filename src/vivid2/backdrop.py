"""Distant terrain around a map: the backdrop.

A map's landscape is 1 km across (+-504 m). Past its edge, a camera tilted towards the horizon saw
nothing but the sky atmosphere's blue below the horizon. The backdrop is one static mesh per site
that carries the ground on out to about 20 km, so the horizon is terrain in every direction.

* **Heights:** the site's DEM (Copernicus GLO-30, as the map) on nested square rings: 12 m apart
  next to the map, then 24, 48 and 96 m. Rings meet without cracks: a coarse ring's cells along
  its inner edge take the finer ring's extra vertex. The ground is lowered for the Earth's
  curvature (with standard refraction). The inner edge is the landscape's edge with the map's own
  heights, and the heights blend from them to the DEM over ``BLEND_M``. A skirt hangs ``SKIRT_M``
  below the edge, so no gap opens where the landscape's level of detail moves its edge.
* **Rim lift (not real heights):** where the real ground within 20 km doesn't rise above the
  horizon seen from the map, the outer band (``LIFT_FROM_M`` out and on) is raised, with a seeded
  ridge noise, until the skyline stands at least ``MARGIN_DEG`` above the horizon from every eye
  point (the map's centre, corners and edge midpoints, at the site's ``eye_z_m``).
* **Colours:** a linear albedo per vertex from height, slope and seeded noise (forest, clearings,
  rock, grass, snow), stored as its square root in the vertex colour; A is how strongly the
  material's canopy detail texture shows.

Frame: Unreal metres, the actor at the world origin: x north, y east, z up from the site's
Unreal Z = 0 (``home_geo_point.altitude`` of its terrain.json). Triangles wind counter-clockwise
seen from above in Blender's right-handed frame, where Blender y = -east: tools/backdrop_blender.py
writes the FBX, and Unreal's FBX import turns Blender (x, y, z) into Unreal (x, -y, z).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from vivid2.terrain import TerrainModel

PathLike = Union[str, Path]

MAP_HALF_M = 504.0              # the landscapes span +-504 m (1009 vertices, 1 m apart)
UNIT_M = 12.0                   # ring grid unit: the finest spacing
RINGS = ((42, 128, 1), (128, 256, 2), (256, 512, 4), (512, 1728, 8))  # (inner, outer, spacing) in units
EXTENT_M = RINGS[-1][1] * UNIT_M  # 20,736 m: the backdrop's half-size
SKIRT_M = 5.0
BLEND_M = 100.0                 # map edge heights -> DEM over this distance outside the edge
SLOPE_STEP_M = 15.0             # finite-difference step for the colours' slope
EARTH_R_M = 6371000.0
REFRACTION_K = 0.13             # standard atmospheric refraction: the drop is d^2 / 2R * (1 - k)
LIFT_FROM_M, LIFT_FULL_M = 8000.0, 16000.0
LIFT_BINS = 720                 # rim lift amplitude per half degree of azimuth (seen from the centre)
LIFT_SMOOTH_DEG = 4.0
MARGIN_DEG = 0.5
FALLOFF_W_M = 1500.0            # over the last this many metres to the outer edge the ground falls away ...
FALLOFF_M = 500.0               # ... by this much, so the skyline is a crest, never the mesh's cut edge
RAY_STEP_M = 60.0
RAY_AZ_STEP_DEG = 0.5

SITES: Dict[str, Dict[str, Any]] = {
    # eye_z_m: the highest camera to hide the horizon from (Unreal Z); drones fly at most 120 m above the ground
    "Lishan": {"map": "ForestSAR", "eye_z_m": 500.0, "palette": "lishan", "seed": 2424},
    "Tateyama": {"map": "Avalanche", "eye_z_m": 650.0, "palette": "tateyama", "seed": 3658},
}
SITE_OF_MAP = {v["map"]: k for k, v in SITES.items()}
SITE_OF_MAP["AvalancheWinter"] = "Tateyama"  # Avalanche's terrain under deeper snow, tapering to it at the edges


def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# -- noise --------------------------------------------------------------------------------------------

class Noise:
    """Seeded smooth value noise over the backdrop, in [0, 1]; lattices are made once per cell size."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._lattices: Dict[Tuple[float, int], np.ndarray] = {}

    def value(self, n: np.ndarray, e: np.ndarray, cell_m: float, octave: int = 0) -> np.ndarray:
        key = (float(cell_m), int(octave))
        size = int(math.ceil(2 * (EXTENT_M + 2 * cell_m) / cell_m)) + 3
        lat = self._lattices.get(key)
        if lat is None:
            rng = np.random.default_rng([self.seed, int(round(cell_m * 100)), int(octave)])
            lat = self._lattices[key] = rng.random((size, size))
        fi = (np.asarray(n, float) + EXTENT_M + 2 * cell_m) / cell_m
        fj = (np.asarray(e, float) + EXTENT_M + 2 * cell_m) / cell_m
        i0 = np.clip(np.floor(fi).astype(int), 0, size - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, size - 2)
        ti, tj = smoothstep(0.0, 1.0, fi - i0), smoothstep(0.0, 1.0, fj - j0)
        return ((1 - ti) * (1 - tj) * lat[i0, j0] + ti * (1 - tj) * lat[i0 + 1, j0]
                + (1 - ti) * tj * lat[i0, j0 + 1] + ti * tj * lat[i0 + 1, j0 + 1])

    def fbm(self, n, e, cell_m: float, octaves: int = 4, gain: float = 0.5) -> np.ndarray:
        """Fractal sum of octaves (cell halves each time), back in [0, 1]."""
        total, amp, norm = 0.0, 1.0, 0.0
        for k in range(octaves):
            total = total + amp * self.value(n, e, cell_m / 2 ** k, k)
            norm += amp
            amp *= gain
        return total / norm

    def ridged(self, n, e, cell_m: float, octaves: int = 4) -> np.ndarray:
        """Ridged fractal noise in [0, 1]: sharp crests, rounded troughs (mountain-like skylines)."""
        total, amp, norm = 0.0, 1.0, 0.0
        for k in range(octaves):
            v = 1.0 - np.abs(2.0 * self.value(n, e, cell_m / 2 ** k, 100 + k) - 1.0)
            total = total + amp * v * v
            norm += amp
            amp *= 0.5
        return total / norm


# -- the site's ground ----------------------------------------------------------------------------------

@dataclass
class Site:
    name: str
    lat0: float
    lon0: float
    home_alt: float                  # real elevation of Unreal Z = 0
    dem: Any                         # vivid2.dem.GeoDEM (or anything with .z and .pixel_of)
    edge: TerrainModel               # the map's terrain model: the landscape's heights
    eye_z_m: float
    seed: int
    palette: str
    canopy_m: float = 0.0            # raise forested ground by this much (a canopy surface); 0 = bare ground
    lift: Optional[np.ndarray] = None  # rim lift amplitude per azimuth bin, m

    def __post_init__(self):
        self.noise = Noise(self.seed)
        if self.lift is None:
            self.lift = np.zeros(LIFT_BINS)


def curvature_drop(n, e) -> np.ndarray:
    d2 = np.asarray(n, float) ** 2 + np.asarray(e, float) ** 2
    return d2 / (2.0 * EARTH_R_M) * (1.0 - REFRACTION_K)


def outside_m(n, e) -> np.ndarray:
    """How far (n, e) lies outside the map's square (negative inside), Chebyshev."""
    return np.maximum(np.abs(np.asarray(n, float)), np.abs(np.asarray(e, float))) - MAP_HALF_M


def dem_z(site: Site, n, e) -> np.ndarray:
    """The real ground at (n, e) in Unreal Z metres, lowered for the Earth's curvature."""
    from vivid2.dem import bicubic, enu_to_geo

    n, e = np.asarray(n, float), np.asarray(e, float)
    lat, lon = enu_to_geo(n, e, site.lat0, site.lon0)
    r, c = site.dem.pixel_of(lat, lon)
    z = bicubic(site.dem.z, r, c)
    if not np.isfinite(z).all():
        raise ValueError(f"{site.name}: the DEM has no data under the backdrop")
    return z - site.home_alt - curvature_drop(n, e)


def base_z(site: Site, n, e) -> np.ndarray:
    """The map's own ground inside it and at its edge, blending to the DEM over BLEND_M outside."""
    n, e = np.asarray(n, float), np.asarray(e, float)
    own = -site.edge.down_at(n, e)  # clamped at the grid edge: outside, the nearest edge height
    w = smoothstep(0.0, BLEND_M, outside_m(n, e))
    out = own.copy()
    far = w > 0
    if far.any():
        out[far] = (1 - w[far]) * own[far] + w[far] * dem_z(site, n[far], e[far])
    return out


def lift_shape(site: Site, n, e) -> np.ndarray:
    """The rim lift's shape (amplitude 1): rising from LIFT_FROM_M to LIFT_FULL_M out, ridged noise."""
    n, e = np.asarray(n, float), np.asarray(e, float)
    s = smoothstep(LIFT_FROM_M, LIFT_FULL_M, np.hypot(n, e))
    return s * (0.55 + 0.9 * site.noise.ridged(n, e, 4000.0, 4))


def falloff(n, e) -> np.ndarray:
    """How far the ground is pulled down near the backdrop's outer edge (square, like the edge)."""
    cheb = np.maximum(np.abs(np.asarray(n, float)), np.abs(np.asarray(e, float)))
    return FALLOFF_M * smoothstep(EXTENT_M - FALLOFF_W_M, EXTENT_M, cheb)


def lift_amp(site: Site, n, e) -> np.ndarray:
    """The rim lift amplitude at (n, e): the per-azimuth table, interpolated round the circle."""
    az = np.degrees(np.arctan2(np.asarray(e, float), np.asarray(n, float))) % 360.0
    f = az / (360.0 / LIFT_BINS)
    i0 = np.floor(f).astype(int) % LIFT_BINS
    t = f - np.floor(f)
    return (1 - t) * site.lift[i0] + t * site.lift[(i0 + 1) % LIFT_BINS]


def height(site: Site, n, e, base: Optional[np.ndarray] = None) -> np.ndarray:
    """The backdrop's ground at (n, e), rim lift included (canopy lift is added with the colours)."""
    b = base_z(site, n, e) if base is None else base
    return b + lift_amp(site, n, e) * lift_shape(site, n, e) - falloff(n, e)


# -- horizon -----------------------------------------------------------------------------------------

def eye_points(site: Site) -> np.ndarray:
    """Where the horizon must be hidden from: the map's centre, corners and edge midpoints, at eye_z_m."""
    h = MAP_HALF_M
    ne = [(0, 0), (h, h), (h, -h), (-h, h), (-h, -h), (h, 0), (-h, 0), (0, h), (0, -h)]
    return np.array([(a, b, site.eye_z_m) for a, b in ne], float)


def _rays(eyes: np.ndarray):
    """Sample points of rays from each eye in each azimuth, up to the backdrop's outer edge."""
    az = np.radians(np.arange(0.0, 360.0, RAY_AZ_STEP_DEG))
    t = np.arange(RAY_STEP_M, EXTENT_M * math.sqrt(2) + MAP_HALF_M, RAY_STEP_M)
    cn, ce = np.cos(az), np.sin(az)
    n = eyes[:, 0, None, None] + cn[None, :, None] * t[None, None, :]
    e = eyes[:, 1, None, None] + ce[None, :, None] * t[None, None, :]
    inside = (np.abs(n) <= EXTENT_M) & (np.abs(e) <= EXTENT_M)
    return n, e, np.broadcast_to(t, n.shape), inside


def horizon_angles(site: Site, eyes: Optional[np.ndarray] = None,
                   z_of=None) -> Tuple[np.ndarray, np.ndarray]:
    """Per eye and azimuth, the highest elevation angle (degrees) of the ground along the ray.

    Every view ray below that angle meets the ground. ``z_of(n, e)``: the ground (default ``height``).
    Returns (angles [eyes, azimuths], azimuths in degrees).
    """
    eyes = eye_points(site) if eyes is None else eyes
    n, e, t, inside = _rays(eyes)
    z = np.full(n.shape, -np.inf)
    f = z_of or (lambda a, b: height(site, a, b))
    z[inside] = f(n[inside], e[inside])
    ang = np.degrees(np.arctan2(z - eyes[:, 2, None, None], t)).max(axis=2)
    return ang, np.arange(0.0, 360.0, RAY_AZ_STEP_DEG)


def fit_lift(site: Site, margin_deg: float = MARGIN_DEG, iterations: int = 40) -> Dict[str, Any]:
    """Raise the rim (site.lift) until the skyline stands ``margin_deg`` above the horizon from every eye."""
    eyes = eye_points(site)
    n, e, t, inside = _rays(eyes)
    ni, ei, ti = n[inside], e[inside], t[inside]
    base = np.full(n.shape, -np.inf)
    base[inside] = base_z(site, ni, ei) - falloff(ni, ei)
    shape = np.zeros(n.shape)
    shape[inside] = lift_shape(site, ni, ei)
    bins = np.zeros(n.shape, int)
    bins[inside] = (np.degrees(np.arctan2(ei, ni)) % 360.0 / (360.0 / LIFT_BINS)).astype(int) % LIFT_BINS
    eye_z = eyes[:, 2, None, None]
    want = np.tan(np.radians(margin_deg)) * t + eye_z  # ground height that stands margin_deg above the eye
    k = np.arange(-int(3 * LIFT_SMOOTH_DEG * LIFT_BINS / 360), int(3 * LIFT_SMOOTH_DEG * LIFT_BINS / 360) + 1)
    kern = np.exp(-0.5 * (k * 360.0 / LIFT_BINS / LIFT_SMOOTH_DEG) ** 2)
    kern /= kern.max()  # a peak of the need keeps its full height after smoothing (max-like spreading)
    for it in range(iterations):
        amp = np.zeros(n.shape)
        amp[inside] = lift_amp(site, ni, ei)
        z = base + amp * shape
        ang = np.degrees(np.arctan2(z - eye_z, t)).max(axis=2)
        failing = ang < margin_deg
        if not failing.any():
            return {"iterations": it, "min_margin_deg": float(ang.min()), "max_lift_m": float(site.lift.max())}
        # along each failing ray, the extra amplitude its best point (fully lifted part) needs
        need = np.where(inside & (shape > 0.2), (want - z) / np.maximum(shape, 1e-6), np.inf)
        best = need.argmin(axis=2)
        fe, fa = np.nonzero(failing)
        add = np.zeros(LIFT_BINS)
        b = bins[fe, fa, best[fe, fa]]
        np.maximum.at(add, b, need[fe, fa, best[fe, fa]] * 1.05 + 5.0)
        spread = np.zeros(LIFT_BINS)
        for off, w in zip(k, kern):  # widen each need round the circle so the skyline rises smoothly
            spread = np.maximum(spread, np.roll(add, off) * w)
        site.lift = site.lift + spread
    raise RuntimeError(f"{site.name}: the rim lift did not converge in {iterations} iterations")


# -- mesh --------------------------------------------------------------------------------------------

@dataclass
class RingMesh:
    ij: np.ndarray          # (N, 2) grid points in UNIT_M units (north, east)
    faces: np.ndarray       # (M, 3) triangles over the grid points
    border: np.ndarray      # vertex ids of the inner edge loop (the landscape's edge), in order


def ring_mesh(rings: Sequence[Tuple[int, int, int]] = RINGS) -> RingMesh:
    """Nested square rings with a hole for the map. Corners c0 (i, j), c1 east, c2 north-east,
    c3 north wind counter-clockwise in Blender's frame (y = -east)."""
    index: Dict[Tuple[int, int], int] = {}
    pts: List[Tuple[int, int]] = []

    def vid(i: int, j: int) -> int:
        k = (i, j)
        v = index.get(k)
        if v is None:
            v = index[k] = len(pts)
            pts.append(k)
        return v

    faces: List[Tuple[int, int, int]] = []
    for r, (inner, outer, s) in enumerate(rings):
        if inner % s or outer % s:
            raise ValueError(f"ring {r}: bounds {inner}..{outer} are not multiples of its spacing {s}")
        if r and rings[r - 1][1] != inner:
            raise ValueError(f"ring {r} does not start where ring {r - 1} ends")
        for i in range(-outer, outer, s):
            for j in range(-outer, outer, s):
                if -inner <= i and i + s <= inner and -inner <= j and j + s <= inner:
                    continue  # inside the hole (the map, or the finer rings)
                c = [(i, j), (i, j + s), (i + s, j + s), (i + s, j)]
                mids = []
                if r and s > 1:  # along the inner edge, the finer ring has a vertex halfway
                    for q in range(4):
                        (a0, b0), (a1, b1) = c[q], c[(q + 1) % 4]
                        mid = ((a0 + a1) // 2, (b0 + b1) // 2)
                        if mid in index and max(abs(mid[0]), abs(mid[1])) == inner:
                            mids.append((q, mid))
                if not mids:
                    v = [vid(*p) for p in c]
                    faces += [(v[0], v[1], v[2]), (v[0], v[2], v[3])]
                elif len(mids) == 1:
                    q, mid = mids[0]
                    v = [vid(*c[(q + x) % 4]) for x in range(4)]  # the split edge is v0 -> v1
                    m = vid(*mid)
                    faces += [(v[0], m, v[3]), (m, v[1], v[2]), (m, v[2], v[3])]
                else:
                    raise RuntimeError(f"cell {c} has {len(mids)} split edges")
    inner = rings[0][0]
    loop = ([(-inner, j) for j in range(-inner, inner)] + [(i, inner) for i in range(-inner, inner)]
            + [(inner, j) for j in range(inner, -inner, -1)] + [(i, -inner) for i in range(inner, -inner, -1)])
    border = np.array([index[p] for p in loop], int)
    return RingMesh(ij=np.array(pts, int), faces=np.array(faces, int), border=border)


def blender_frame(v: np.ndarray) -> np.ndarray:
    """Unreal (north, east, up) -> Blender (x, y, z) = (north, -east, up)."""
    out = np.array(v, float, copy=True)
    out[..., 1] *= -1.0
    return out


def face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unnormalised normals in Blender's frame (counter-clockwise winding)."""
    p = blender_frame(verts)
    a, b, c = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    return np.cross(b - a, c - a)


# -- colours -----------------------------------------------------------------------------------------

def _mix(a, b, t):
    t = np.asarray(t, float)[:, None]
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def palette_lishan(site: Site, n, e, elev, slope_deg) -> Tuple[np.ndarray, np.ndarray]:
    """Taiwan's Central Range near Lishan: broadleaf and conifer forest, olive dwarf-bamboo grass
    on the high ridges, rock on cliffs; clearings near the map as in its forest."""
    nz = site.noise
    out = outside_m(n, e)
    tone = nz.fbm(n, e, 700.0, 4)
    bright = 0.8 + 0.4 * nz.fbm(n, e, 90.0, 3)
    forest = _mix([0.042, 0.072, 0.026], [0.060, 0.070, 0.034], smoothstep(0.35, 0.7, tone))
    conifer = np.array([0.032, 0.048, 0.030])
    alt_noise = (nz.fbm(n, e, 1500.0, 3) - 0.5) * 300.0
    forest = _mix(forest, conifer, smoothstep(2400.0, 2700.0, elev + alt_noise))
    # clearings: brown litter and grass, a few more near the map (whose open forest the material
    # draws: ground between the crowns of its canopy texture)
    clear_thr = 0.62 + 0.08 * smoothstep(300.0, 3000.0, out)
    clearing = smoothstep(clear_thr, clear_thr + 0.08, nz.fbm(n, e, 130.0, 3))
    ground = _mix([0.10, 0.065, 0.04], [0.085, 0.085, 0.045], nz.value(n, e, 50.0))
    col = _mix(forest, ground, clearing * 0.85)
    detail = 1.0 - 0.4 * clearing
    grass = smoothstep(3150.0, 3450.0, elev + alt_noise)  # Yushania grassland on the high ridges
    col = _mix(col, [0.095, 0.10, 0.048], grass)
    detail = detail * (1 - grass) + 0.35 * grass
    rock = smoothstep(47.0, 56.0, slope_deg + (nz.value(n, e, 200.0) - 0.5) * 10.0)  # forest holds most steep slopes
    col = _mix(col, [0.12, 0.11, 0.095], rock * 0.85)
    detail = detail * (1 - rock) + 0.5 * rock
    return col * bright[:, None], detail


def palette_tateyama(site: Site, n, e, elev, slope_deg) -> Tuple[np.ndarray, np.ndarray]:
    """The Northern Alps in late April: snow above about 1600 m, rock faces, dwarf pine melting out
    on the scoured ridges, forest with patchy snow in the valleys."""
    nz = site.noise
    line = 1600.0 + (nz.fbm(n, e, 1500.0, 3) - 0.5) * 400.0
    snowy = smoothstep(line - 150.0, line + 150.0, elev)
    forest = _mix([0.038, 0.052, 0.034], [0.050, 0.055, 0.040], nz.fbm(n, e, 400.0, 3))
    patchy = smoothstep(0.5, 0.62, nz.fbm(n, e, 120.0, 3)) * smoothstep(line - 600.0, line, elev)
    low = _mix(forest, [0.55, 0.57, 0.60], patchy)
    snow = _mix([0.80, 0.81, 0.84], [0.66, 0.66, 0.67], smoothstep(0.55, 0.8, nz.fbm(n, e, 300.0, 3)))
    col = _mix(low, snow, snowy)
    detail = (1 - snowy) * (1 - 0.7 * patchy) + snowy * 0.12
    # melted out: dwarf pine and dry grass on scoured spurs above the line
    melt = smoothstep(0.66, 0.74, nz.fbm(n, e, 220.0, 3)) * snowy * smoothstep(18.0, 28.0, slope_deg)
    col = _mix(col, [0.045, 0.05, 0.035], melt)
    detail = detail * (1 - melt) + 0.6 * melt
    rock = smoothstep(40.0, 48.0, slope_deg + (nz.value(n, e, 200.0) - 0.5) * 10.0)
    col = _mix(col, [0.075, 0.075, 0.08], rock)
    detail = detail * (1 - rock) + 0.45 * rock
    bright = 0.9 + 0.2 * nz.fbm(n, e, 90.0, 3)
    return col * bright[:, None], detail


PALETTES = {"lishan": palette_lishan, "tateyama": palette_tateyama}

CANOPY_TEX_PX = 512
CANOPY_TILE_M = 48.0   # the material repeats the canopy texture every this many metres (world-aligned)


def canopy_texture(px: int = CANOPY_TEX_PX, tile_m: float = CANOPY_TILE_M, seed: int = 11) -> np.ndarray:
    """A tileable grey image of tree crowns from above (uint8, mean about 128): round crowns 3-7 m
    across, lit from the south-west and above, darker in the gaps. The material multiplies it into
    the backdrop's colour where the vertex alpha says forest, so the ground next to the map isn't flat."""
    rng = np.random.default_rng(seed)
    k = int(tile_m * tile_m / (math.pi * 2.4 ** 2) * 1.3)
    cx, cy = rng.uniform(0, tile_m, k), rng.uniform(0, tile_m, k)
    rad, top = rng.uniform(1.5, 3.5, k), rng.uniform(0.0, 2.0, k)
    ax = (np.arange(px) + 0.5) * tile_m / px
    y, x = np.meshgrid(ax, ax, indexing="ij")

    def tiled_noise(cells: int) -> np.ndarray:  # value noise that wraps at the tile's edges
        lat = rng.random((cells, cells))
        f = ax / tile_m * cells
        i0 = np.floor(f).astype(int)
        t = smoothstep(0.0, 1.0, f - i0)
        a, b = lat[i0 % cells], lat[(i0 + 1) % cells]
        rows = a * (1 - t)[:, None] + b * t[:, None]          # (px, cells): along y
        c0, c1 = rows[:, i0 % cells], rows[:, (i0 + 1) % cells]
        return c0 * (1 - t)[None, :] + c1 * t[None, :]

    leaves = 0.55 * tiled_noise(int(tile_m / 0.35)) + 0.45 * tiled_noise(int(tile_m / 0.9))  # leaf clumps
    ragged = tiled_noise(int(tile_m / 0.8))
    h = np.full((px, px), -1.0)
    for i in range(k):
        dx = (x - cx[i] + tile_m / 2) % tile_m - tile_m / 2  # wrapped: the image tiles
        dy = (y - cy[i] + tile_m / 2) % tile_m - tile_m / 2
        r = rad[i] * (0.8 + 0.4 * ragged)                       # ragged crown edges
        d2 = 1.0 - (dx * dx + dy * dy) / r ** 2
        h = np.maximum(h, np.where(d2 > 0, top[i] + rad[i] * np.sqrt(np.clip(d2, 0, 1)), -1.0))
    cell = tile_m / px
    gy, gx = np.gradient(h, cell)
    lit = np.clip(0.6 - 0.3 * (gx + gy) / np.sqrt(1 + gx * gx + gy * gy), 0.0, 1.0)  # sun from the south-west
    img = np.where(h > 0, lit * (0.75 + 0.1 * h) * (0.55 + 0.9 * leaves), 0.2 + 0.15 * leaves)
    img = img / img.mean() * 0.5
    return np.clip(np.rint(img * 255.0), 8, 247).astype(np.uint8)


def write_canopy_texture(path: PathLike) -> Path:
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canopy_texture(), mode="L").save(path)
    return path


# -- build -------------------------------------------------------------------------------------------

@dataclass
class Backdrop:
    verts: np.ndarray       # (N, 3) float32, Unreal metres (north, east, up)
    faces: np.ndarray       # (M, 3) int32, counter-clockwise in Blender's frame
    colour: np.ndarray      # (N, 4) float32: sqrt(linear albedo), canopy detail strength
    info: Dict[str, Any]


def build(site: Site, rings: Sequence[Tuple[int, int, int]] = RINGS, fit: bool = True) -> Backdrop:
    if fit:
        fitted = fit_lift(site)
    else:
        fitted = {"iterations": 0}
    mesh = ring_mesh(rings)
    n, e = mesh.ij[:, 0] * UNIT_M, mesh.ij[:, 1] * UNIT_M
    b = base_z(site, n, e)
    z = height(site, n, e, base=b)
    h = SLOPE_STEP_M
    dzn = (height(site, n + h, e) - height(site, n - h, e)) / (2 * h)
    dze = (height(site, n, e + h) - height(site, n, e - h)) / (2 * h)
    slope = np.degrees(np.arctan(np.hypot(dzn, dze)))
    elev = z + site.home_alt + curvature_drop(n, e)
    albedo, detail = PALETTES[site.palette](site, n, e, elev, slope)
    if site.canopy_m:
        forested = np.clip(detail, 0.0, 1.0) * (elev < 3150.0)
        z = z + site.canopy_m * forested * smoothstep(0.0, 30.0, outside_m(n, e))
    # the inner edge is the landscape's: exactly the map's heights there
    on_edge = outside_m(n, e) <= 1e-6
    z[on_edge] = -site.edge.down_at(n[on_edge], e[on_edge])
    verts = np.column_stack([n, e, z])
    faces = mesh.faces

    # skirt: its own copy of the edge loop (so normals don't bend) and one SKIRT_M below it
    loop = mesh.border
    k = len(loop)
    top = np.arange(len(verts), len(verts) + k)
    bot = top + k
    verts = np.vstack([verts, verts[loop], verts[loop] - [0.0, 0.0, SKIRT_M]])
    albedo = np.vstack([albedo, albedo[loop], albedo[loop]])
    detail = np.concatenate([detail, detail[loop], detail[loop]])
    nxt = np.roll(np.arange(k), -1)
    skirt = np.vstack([np.column_stack([top, top[nxt], bot[nxt]]), np.column_stack([top, bot[nxt], bot])])
    mid = verts[skirt].mean(axis=1)
    inward = blender_frame(np.column_stack([-mid[:, 0], -mid[:, 1], np.zeros(len(mid))]))
    flip = (face_normals(verts, skirt) * inward).sum(axis=1) < 0
    skirt[flip] = skirt[flip][:, ::-1]
    faces = np.vstack([faces, skirt])

    colour = np.column_stack([np.sqrt(np.clip(albedo, 0.0, 1.0)), np.clip(detail, 0.0, 1.0)]).astype(np.float32)
    ang, _ = horizon_angles(site)
    info = {
        "site": site.name, "home_geo_point": {"latitude": site.lat0, "longitude": site.lon0, "altitude": site.home_alt},
        "extent_m": EXTENT_M, "map_half_m": MAP_HALF_M, "rings_m": [[a * UNIT_M, b * UNIT_M, s * UNIT_M] for a, b, s in rings],
        "skirt_m": SKIRT_M, "blend_m": BLEND_M, "refraction_k": REFRACTION_K, "seed": site.seed, "palette": site.palette,
        "canopy_m": site.canopy_m, "eye_z_m": site.eye_z_m, "margin_deg": MARGIN_DEG,
        "lift": {"from_m": LIFT_FROM_M, "full_m": LIFT_FULL_M, "bins": LIFT_BINS,
                 "amplitude_m": [round(float(a), 1) for a in site.lift], "fit": fitted,
                 "lifted_share_of_azimuths": round(float((site.lift > 1.0).mean()), 3)},
        "falloff": {"width_m": FALLOFF_W_M, "drop_m": FALLOFF_M},
        "vertices": int(len(verts)), "triangles": int(len(faces)),
        "z_m": {"min": round(float(verts[:, 2].min()), 1), "max": round(float(verts[:, 2].max()), 1)},
        "horizon": {"min_margin_deg": round(float(ang.min()), 3),
                    "worst_azimuth_deg": float(np.arange(0.0, 360.0, RAY_AZ_STEP_DEG)[ang.min(axis=0).argmin()])},
    }
    return Backdrop(verts=verts.astype(np.float32), faces=faces.astype(np.int32), colour=colour, info=info)


def load_site(name: str, repo: PathLike, cache_dir: PathLike, canopy_m: float = 0.0) -> Tuple[Site, Dict[str, Any]]:
    """A site from its map's terrain.json and the cached DEM tiles (downloaded once if missing)."""
    from vivid2 import dem as dm
    from vivid2.terrain import terrain_file

    cfg = SITES[name]
    repo = Path(repo)
    tj = json.loads((repo / "sim_config" / "maps" / cfg["map"] / "terrain.json").read_text(encoding="utf-8"))
    pin = dm.pin_of(tj)
    tiles = dm.fetch_copernicus_area(pin["lat"], pin["lon"], EXTENT_M, Path(cache_dir).expanduser())
    present = [(t, p) for t, p in tiles if p is not None]
    src = dm.mosaic([(t, dm.read_geotiff(p, p.name) if p else None) for t, p in tiles])
    dem_info = {"name": "Copernicus GLO-30 DSM", "attribution": dm.COPERNICUS_ATTRIBUTION,
                "tiles": [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for _, p in present]}
    edge_path = terrain_file(repo / "sim_config", cfg["map"])
    site = Site(name=name, lat0=pin["lat"], lon0=pin["lon"], home_alt=pin["home_alt"], dem=src,
                edge=TerrainModel.load(edge_path), eye_z_m=cfg["eye_z_m"], seed=cfg["seed"], palette=cfg["palette"],
                canopy_m=canopy_m)
    return site, {"dem": dem_info, "map": cfg["map"],
                  "edge_terrain": {"file": edge_path.relative_to(repo).as_posix(),
                                   "sha256": hashlib.sha256(edge_path.read_bytes()).hexdigest()}}


def write(bd: Backdrop, out_dir: PathLike, extra: Dict[str, Any]) -> Dict[str, Path]:
    """backdrop_mesh.npz (for tools/backdrop_blender.py) and backdrop.json (parameters and stats)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "backdrop_mesh.npz"
    np.savez_compressed(npz, verts=bd.verts, faces=bd.faces, colour=bd.colour)
    info = dict(bd.info, **extra)
    info["mesh_sha256"] = hashlib.sha256(np.ascontiguousarray(bd.verts).tobytes() + np.ascontiguousarray(bd.faces).tobytes()
                                         + np.ascontiguousarray(bd.colour).tobytes()).hexdigest()
    meta = out / "backdrop.json"
    meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return {"mesh": npz, "info": meta}
