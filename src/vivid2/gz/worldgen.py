"""Build a VIVID 2 map for Gazebo from its Lite rasters: ground tiles and trees, as OBJ meshes.

    vivid2 gz build ForestTaiwan --rasters maps/ForestTaiwan.npz --out gz_worlds

The ground is the map's bare-ground raster (``ground_down``), cut into 100 m tiles and textured: forest floor
under the canopy, grass in the open, rock on steep slopes, and the map's painted trail. Trees stand where the
canopy height model (``ground_down - top_down``) has a local top; each tree's height is the canopy height there
and its crown radius how far the canopy around it stays high. They are low-poly (about 100 triangles) and
merged into one mesh per tile, so Gazebo handles a few dozen objects, not thousands. Trees are visual only:
VIVID 2 Gz decides crashes from the rasters, as Lite does (see ``vivid2.gz.world``).

Coordinates: Gazebo x = east, y = north, z = up = -down (VIVID 2's NED, in metres). The build is pure numpy
and deterministic: the same rasters give the same files.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.gz.meshes import (MeshBuilder, grid_mesh, grid_normals, icosphere, png_bytes, prism, rot_z, value_noise,
                               vertex_normals, write_glb)

BUILD_VERSION = 3  # 2: GLB trees with see-through leaves, VIVID 2's colours, shrubs; trunks off trails;
#                    3: ground_rgb.npy (the ground's colour on 1 m cells, to dress people for their contrast),
#                       one-sided leaves
TILE_M = 100.0


@dataclass
class MapStyle:
    """How a map looks in Gazebo."""
    conifer_share: float = 0.125  # ForestTaiwan: 1 tree in 8 is a tall pine or hemlock
    birch_bark: bool = True
    # colours (albedo, 0..1) matched to VIVID 2's ForestTaiwan photos: a light leaf-litter floor with grass,
    # dotted with low shrubs (dwarf bamboo), and light yellow-green crowns
    floor_rgb: Tuple[float, float, float] = (0.66, 0.60, 0.46)  # leaf litter
    open_rgb: Tuple[float, float, float] = (0.52, 0.56, 0.36)  # grass, low plants (more of it in the open)
    shrub_rgb: Tuple[float, float, float] = (0.30, 0.40, 0.18)
    shrub_share: float = 0.11  # of the floor
    rock_rgb: Tuple[float, float, float] = (0.55, 0.53, 0.49)
    trail_rgb: Tuple[float, float, float] = (0.72, 0.62, 0.48)
    leaf_rgb: Tuple[Tuple[float, float, float], ...] = ((0.42, 0.52, 0.25), (0.48, 0.57, 0.29), (0.37, 0.48, 0.22),
                                                        (0.52, 0.58, 0.32))
    conifer_rgb: Tuple[Tuple[float, float, float], ...] = ((0.24, 0.35, 0.17), (0.29, 0.39, 0.21))
    # share of a crown's surface that is gaps between the leaves (alpha cutout): ForestTaiwan's birches have
    # thin crowns that hide almost nobody (Lite's fitted canopy extinction there is 0); conifers are denser
    crown_open: float = 0.5
    conifer_open: float = 0.35
    trails: List[Dict[str, Any]] = field(default_factory=list)  # {"width_m", "soft_m", "polylines_ne"}


STYLES = Path(__file__).resolve().parent / "styles"  # per map: its trails (shipped with the package)


def map_style(map_name: str) -> MapStyle:
    """A map's look in Gazebo: ForestTaiwan's for now (other maps get its forest look without trails). Trails
    come from ``styles/<map>.json`` (copied from the map's layout by ``tools/gz/export_styles.py``)."""
    f = STYLES / f"{map_name}.json"
    trails = json.loads(f.read_text(encoding="utf-8"))["trails"] if f.exists() else []
    return MapStyle(trails=trails)


# -- trees -------------------------------------------------------------------------------------------------------
@dataclass
class Tree:
    n: float
    e: float
    ground_z: float  # up, metres
    height: float  # canopy height over the ground
    radius: float  # crown radius
    kind: str  # "broadleaf" | "conifer"
    seed: int


def _max_filter(a: np.ndarray, r: int) -> np.ndarray:
    p = np.pad(a, r, mode="edge")
    out = np.full_like(a, -np.inf)
    h, w = a.shape
    for di in range(2 * r + 1):
        for dj in range(2 * r + 1):
            out = np.maximum(out, p[di:di + h, dj:dj + w])
    return out


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    h, w = a.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / (k * k)


def find_trees(ground_down: np.ndarray, top_down: np.ndarray, n0: float, e0: float, cell: float, style: MapStyle,
               seed: int = 0, min_height: float = 3.0) -> List[Tree]:
    """Trees from the canopy height model: local tops (5 m window, ties broken by a fixed tiny jitter), thinned so
    crowns don't sit inside each other, each with a crown radius measured along 8 rays."""
    chm = np.maximum(ground_down - top_down, 0.0).astype(float)
    rng = np.random.RandomState(seed)
    smooth = _box_blur(chm, 1) + rng.rand(*chm.shape) * 1e-3
    tops = (smooth >= _max_filter(smooth, 2)) & (chm > min_height)
    ii, jj = np.nonzero(tops)
    order = np.lexsort((jj, ii, -chm[ii, jj]))  # tallest first, then by position: deterministic
    ii, jj = ii[order], jj[order]
    h = chm[ii, jj]
    # crown radius: along 8 directions, how far the canopy stays above 55 % of the tree's height
    dirs = np.array([[math.cos(a), math.sin(a)] for a in np.arange(8) * math.pi / 4])
    steps = np.arange(1, 9, dtype=float) / cell
    rows, cols = chm.shape
    ri = np.clip(np.rint(ii[:, None, None] + dirs[None, :, 0, None] * steps[None, None, :]), 0, rows - 1).astype(int)
    rj = np.clip(np.rint(jj[:, None, None] + dirs[None, :, 1, None] * steps[None, None, :]), 0, cols - 1).astype(int)
    prof = chm[ri, rj]  # (T, 8 dirs, 8 steps)
    low = prof < 0.55 * h[:, None, None]
    first = np.where(low.any(2), low.argmax(2), len(steps))  # steps that stay high
    radius = np.clip(np.median(first, axis=1) * cell + 0.5, 1.0, 5.0)
    # thin: a top inside an already kept crown (closer than 70 % of the larger radius) is the same tree
    kept: List[int] = []
    grid: Dict[Tuple[int, int], List[int]] = {}
    cell_g = 6.0
    for k in range(len(ii)):
        y, x = n0 + ii[k] * cell, e0 + jj[k] * cell
        gi, gj = int(y // cell_g), int(x // cell_g)
        ok = True
        for a in range(gi - 1, gi + 2):
            for b in range(gj - 1, gj + 2):
                for q in grid.get((a, b), ()):
                    yq, xq = n0 + ii[q] * cell, e0 + jj[q] * cell
                    if math.hypot(y - yq, x - xq) < 0.7 * max(radius[k], radius[q]):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            kept.append(k)
            grid.setdefault((gi, gj), []).append(k)
    trees = []
    rows, cols = ground_down.shape
    for k in kept:
        s = int(hashlib.sha1(f"{seed}:{ii[k]}:{jj[k]}".encode()).hexdigest()[:8], 16)
        kind = "conifer" if (s % 1000) / 1000.0 < style.conifer_share else "broadleaf"
        n, e = _off_trails(float(n0 + ii[k] * cell), float(e0 + jj[k] * cell), style.trails)
        gi = min(max(int(round((n - n0) / cell)), 0), rows - 1)
        gj = min(max(int(round((e - e0) / cell)), 0), cols - 1)
        trees.append(Tree(n=n, e=e, ground_z=float(-ground_down[gi, gj]), height=float(h[k]), radius=float(radius[k]),
                          kind=kind, seed=s))
    return trees


TRAIL_CLEAR_M = 0.5  # trunks stand at least this far beyond a trail's edge (crowns may hang over it)


def _off_trails(n: float, e: float, trails: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """A trunk on (or at the edge of) a trail, moved straight off it: trails are clear in VIVID 2."""
    for tr in trails:
        clear = tr["width_m"] / 2.0 + TRAIL_CLEAR_M
        for line in tr["polylines_ne"]:
            pts = np.asarray(line, float)
            for (n1, e1), (n2, e2) in zip(pts[:-1], pts[1:]):
                dn, de = n2 - n1, e2 - e1
                ll = dn * dn + de * de or 1e-9
                t = min(1.0, max(0.0, ((n - n1) * dn + (e - e1) * de) / ll))
                qn, qe = n1 + t * dn, e1 + t * de
                d = math.hypot(n - qn, e - qe)
                if d < clear:
                    if d < 1e-6:  # on the centre line: step off to the left of the segment
                        un, ue = -de / math.sqrt(ll), dn / math.sqrt(ll)
                    else:
                        un, ue = (n - qn) / d, (e - qe) / d
                    n, e = qn + un * clear, qe + ue * clear
    return n, e


LEAF_TEX_M = 2.5  # metres of crown one repeat of a foliage texture covers
Part = Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]


def _foliage_part(material: str, v: np.ndarray, f: np.ndarray) -> Part:
    """A foliage mesh with each face's texture projected along its main axis (from above, east or north), in
    world metres, so leaves are the same size on every tree. Faces get their own vertices (a projection per
    face, nothing smeared between them); the normals stay the smooth ones of the shared mesh."""
    n = vertex_normals(v, f)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    axis = np.argmax(np.abs(fn), axis=1)  # 0: faces east/west, 1: north/south, 2: up/down
    vv = v[f].reshape(-1, 3)
    nn = n[f].reshape(-1, 3)
    ax = np.repeat(axis, 3)
    uv = np.where(ax[:, None] == 2, vv[:, [0, 1]], np.where(ax[:, None] == 0, vv[:, [1, 2]], vv[:, [0, 2]]))
    return material, vv, np.arange(len(vv)).reshape(-1, 3), uv / LEAF_TEX_M, nn


def tree_parts(t: Tree, style: MapStyle) -> List[Part]:
    """A tree as (material, vertices, faces, uv, normals) parts in world coordinates (x east, y north, z up).
    Broadleaf crowns are a loose cluster of leaf clumps (thin crowns: you see the ground between them, as under
    ForestTaiwan's birches); conifers are two stacked cones."""
    rng = np.random.RandomState(t.seed)
    base = np.array([t.e, t.n, t.ground_z])
    yaw = rng.rand() * 2 * math.pi
    out: List[Part] = []
    if t.kind == "conifer":
        trunk_top = 0.25 * t.height
        v, f = prism(6, 0.10 + 0.012 * t.height, 0.06, -0.3, trunk_top)
        out.append(("trunk_dark", rot_z(v, yaw) + base, f, None, None))
        r = 0.85 * t.radius
        mat = f"conifer_{rng.randint(len(style.conifer_rgb))}"
        for z0, z1, rr in ((0.18, 0.78, r), (0.48, 1.0, 0.62 * r)):
            v, f = prism(9, rr, 0.0, z0 * t.height, z1 * t.height)
            v[:-1, :2] *= 1.0 + 0.16 * (rng.rand(len(v) - 1, 1) - 0.5)
            out.append(_foliage_part(mat, rot_z(v, yaw) + base, f))
        return out
    crown_base = 0.42 * t.height
    trunk = "trunk_birch" if style.birch_bark else "trunk_dark"
    top_branch = crown_base + 0.55 * (t.height - crown_base)
    v, f = prism(6, 0.08 + 0.01 * t.height, 0.04, -0.3, top_branch)
    out.append((trunk, rot_z(v, yaw) + base, f, None, None))
    mat = f"leaf_{rng.randint(len(style.leaf_rgb))}"
    semi_z = 0.5 * (t.height - crown_base)
    cz = t.height - semi_z
    # clumps in the crown's ellipsoid: one near the top, the rest round it, a little lower (a rounded outline)
    n_clumps = 4 + int(round(min(t.radius, 4.0)))
    for k in range(n_clumps):
        if k == 0:
            off = np.array([0.0, 0.0, 0.55 * semi_z])
        else:
            a = yaw + 2.0 * math.pi * k / (n_clumps - 1) + 0.5 * (rng.rand() - 0.5)
            d = (0.40 + 0.25 * rng.rand()) * t.radius
            off = np.array([d * math.cos(a), d * math.sin(a), (rng.rand() - 0.65) * semi_z])
        rr = (0.34 + 0.10 * rng.rand()) * t.radius
        rz = min(rr, (0.45 + 0.15 * rng.rand()) * semi_z)
        v, f = icosphere(1)
        v = v * (1.0 + 0.30 * (rng.rand(len(v), 1) - 0.5))  # lumpy
        v = v * np.array([rr, rr, rz]) + off + np.array([0.0, 0.0, cz])
        out.append(_foliage_part(mat, v + base, f))
    return out


def foliage_texture(rgb: Sequence[float], seed: int, open_frac: float = 0.0, size: int = 256,
                    gap_rgb: Sequence[float] = (0.05, 0.08, 0.03)) -> np.ndarray:
    """A repeating foliage texture (RGBA): leaf clumps (light tops, darker edges) in the given green, and a share
    ``open_frac`` of fully transparent gaps between them (the sky or the ground shows through)."""
    rng = np.random.RandomState(seed)
    big = value_noise((size, size), size / 4, rng, tile=True)
    mid = value_noise((size, size), size / 16, rng, tile=True)
    fine = value_noise((size, size), size / 64, rng, tile=True)
    clump = 0.45 * big + 0.35 * mid + 0.20 * fine
    cut = float(np.quantile(clump, open_frac)) if open_frac > 0 else -1.0
    lo = cut if open_frac > 0 else float(clump.min())
    shade = np.clip((clump - lo) / max(float(clump.max()) - lo, 1e-6), 0.0, 1.0) ** 0.8  # 0 at a clump's edge
    col = np.array(rgb)[None, None, :] * (0.6 + 0.65 * shade[..., None]) * (0.9 + 0.2 * fine[..., None])
    edge = np.clip(1.0 - shade / 0.15, 0.0, 1.0)[..., None]  # dark rims round the clumps
    col = col * (1 - 0.6 * edge) + np.array(gap_rgb) * 0.6 * edge
    alpha = np.where(clump > cut, 255, 0).astype(np.uint8)
    return np.dstack([np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8), alpha])


def tree_materials(style: MapStyle, seed: int) -> Dict[str, Dict[str, object]]:
    """Materials for the trees' GLB meshes: plain trunks; foliage with embedded RGBA textures and alpha cutout,
    one-sided: a leaf clump is one layer of leaves from any side (two-sided, a ray from above crosses two per
    clump, and the crowns hide far more than VIVID 2's thin ForestTaiwan crowns, which Lite's sensor model
    treats as see-through: canopy_mu 0)."""
    m: Dict[str, Dict[str, object]] = {"trunk_birch": {"kd": (0.70, 0.68, 0.62)},
                                       "trunk_dark": {"kd": (0.28, 0.22, 0.16)}}
    for k, rgb in enumerate(style.leaf_rgb):
        m[f"leaf_{k}"] = {"kd": (1.0, 1.0, 1.0), "mask": True, "double_sided": False,
                          "texture": png_bytes(foliage_texture(rgb, seed + 101 + k, style.crown_open))}
    for k, rgb in enumerate(style.conifer_rgb):
        m[f"conifer_{k}"] = {"kd": (1.0, 1.0, 1.0), "mask": True, "double_sided": False,
                             "texture": png_bytes(foliage_texture(rgb, seed + 201 + k, style.conifer_open,
                                                                  gap_rgb=(0.03, 0.06, 0.03)))}
    return m


# -- ground ------------------------------------------------------------------------------------------------------
def _resize(a: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resize of a 2D array to (h, w), corners aligned."""
    rows, cols = a.shape
    y = np.linspace(0, rows - 1, h)
    x = np.linspace(0, cols - 1, w)
    y0 = np.clip(np.floor(y).astype(int), 0, rows - 2)
    x0 = np.clip(np.floor(x).astype(int), 0, cols - 2)
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]
    return ((a[y0][:, x0] * (1 - fx) + a[y0][:, x0 + 1] * fx) * (1 - fy)
            + (a[y0 + 1][:, x0] * (1 - fx) + a[y0 + 1][:, x0 + 1] * fx) * fy)


def _trail_distance(xs: np.ndarray, ys: np.ndarray, polylines_ne: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    """Distance (m) from each (x east, y north) pixel centre to the nearest polyline."""
    px, py = np.meshgrid(xs, ys)
    best = np.full(px.shape, np.inf)
    x_lo, x_hi, y_lo, y_hi = xs.min() - 5, xs.max() + 5, ys.min() - 5, ys.max() + 5
    for line in polylines_ne:
        pts = np.asarray(line, float)
        for (n1, e1), (n2, e2) in zip(pts[:-1], pts[1:]):
            if max(e1, e2) < x_lo or min(e1, e2) > x_hi or max(n1, n2) < y_lo or min(n1, n2) > y_hi:
                continue
            dx, dy = e2 - e1, n2 - n1
            ll = dx * dx + dy * dy or 1e-9
            t = np.clip(((px - e1) * dx + (py - n1) * dy) / ll, 0.0, 1.0)
            best = np.minimum(best, np.hypot(px - (e1 + t * dx), py - (n1 + t * dy)))
    return best


def ground_texture(ground_down: np.ndarray, top_down: np.ndarray, x0: float, y0: float, cell: float,
                   style: MapStyle, px_per_m: float, seed: int) -> np.ndarray:
    """The ground's colour over the whole raster as an RGB image, ``k = px_per_m * cell`` pixels per cell, with
    pixel (r, c) exactly at node (r / k, c / k) and row 0 = the south edge. Made once for the whole map (and cut
    into tiles that share their edge pixels), so the noise and the slopes run on across tile edges."""
    rows, cols = ground_down.shape
    k = px_per_m * cell
    h, w = int(round((rows - 1) * k)) + 1, int(round((cols - 1) * k)) + 1
    gy, gx = np.gradient(-ground_down, cell)
    slope = _resize(np.degrees(np.arctan(np.hypot(gx, gy))), h, w)
    rng = np.random.RandomState(seed)
    n1 = value_noise((h, w), 12.0 * px_per_m, rng)
    n2 = value_noise((h, w), 2.0 * px_per_m, rng)
    n3 = value_noise((h, w), 4.0 * px_per_m, rng)
    # shrubs: white noise blurred to ~2 m blobs (round, irregular outlines; thresholded value noise looks boxy)
    blob = rng.rand(h, w)
    r_px = max(1, int(round(0.8 * px_per_m)))
    for _ in range(3):
        blob = _box_blur(blob, r_px)
    blob = (blob - blob.mean()) / (blob.std() + 1e-9)
    # the canopy's outline, softened over a few metres (the 1 m raster's steps don't show)
    canopy = np.clip((_resize(_box_blur(np.maximum(ground_down - top_down, 0.0), max(1, int(round(1.5 / cell)))),
                              h, w) - 1.0) / 4.0, 0.0, 1.0)
    grass = np.clip((0.35 * n1 + 0.65 * n3 - 0.58 + 0.2 * (1.0 - canopy)) / 0.2, 0.0, 1.0)[..., None]
    rgb = np.array(style.floor_rgb) * (1 - grass) + np.array(style.open_rgb) * grass
    cut = float(np.quantile(blob, 1.0 - style.shrub_share))
    shrub = np.clip((blob - cut) / 0.15, 0.0, 1.0)[..., None]
    shrub_col = np.array(style.shrub_rgb) * (0.8 + 0.5 * np.clip((blob - cut) / 0.8, 0.0, 1.0))[..., None]
    rgb = rgb * (1 - shrub) + shrub_col * shrub
    rock = np.clip((slope - 32.0) / 10.0, 0.0, 1.0)[..., None]
    rgb = rgb * (1 - rock) + np.array(style.rock_rgb) * rock
    rgb = rgb * (0.88 + 0.18 * n1[..., None] + 0.12 * (n2[..., None] - 0.5))
    if style.trails:
        xs = x0 + np.arange(w) / px_per_m
        ys = y0 + np.arange(h) / px_per_m
        for tr in style.trails:
            d = _trail_distance(xs, ys, tr["polylines_ne"])
            half, soft = tr["width_m"] / 2.0, max(tr["soft_m"], 1e-3)
            a = np.clip((half + soft - d) / soft, 0.0, 1.0)[..., None]
            trail = np.array(style.trail_rgb) * (0.9 + 0.2 * n2[..., None])
            rgb = rgb * (1 - a) + trail * a
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


# -- the map build -----------------------------------------------------------------------------------------------
def build_map(rasters, out_dir: Path, style: Optional[MapStyle] = None, tile_m: float = TILE_M,
              px_per_m: float = 4.0, seed: int = 0) -> Dict[str, Any]:
    """Writes ``out_dir/<map>/`` (tiles/*.obj, *.mtl, *.png and manifest.json); returns the manifest."""
    name = rasters.name
    style = style or map_style(name)
    cell = float(rasters.cell_m)
    gd = np.asarray(rasters.ground_down, float)
    td = np.asarray(rasters.top_down, float)
    rows, cols = gd.shape
    root = Path(out_dir) / name
    tiles_dir = root / "tiles"
    if tiles_dir.is_dir():  # a rebuild: no stale files from an older build
        for f in tiles_dir.iterdir():
            if f.suffix in (".obj", ".mtl", ".png", ".glb"):
                f.unlink()
    tiles_dir.mkdir(parents=True, exist_ok=True)
    trees = find_trees(gd, td, rasters.n0, rasters.e0, cell, style, seed=seed)
    step = int(round(tile_m / cell))
    tiles = []
    mats = tree_materials(style, seed)
    normals = grid_normals(-gd, cell)  # the whole map's, so tiles shade alike at their edges
    tex_all = ground_texture(gd, td, rasters.e0, rasters.n0, cell, style, px_per_m, seed)
    k = int(round(px_per_m * cell))
    # the ground's colour per raster cell (node-centred k x k blocks), row 0 = south, as the rasters
    pad = np.pad(tex_all, ((k // 2, k), (k // 2, k), (0, 0)), mode="edge")[:rows * k, :cols * k].astype(np.float32)
    np.save(root / "ground_rgb.npy", np.round(pad.reshape(rows, k, cols, k, 3).mean(axis=(1, 3))).astype(np.uint8))
    for ti in range(0, rows - 1, step):
        for tj in range(0, cols - 1, step):
            i1, j1 = min(ti + step, rows - 1), min(tj + step, cols - 1)
            key = f"t{ti // step:02d}_{tj // step:02d}"
            y0, x0 = rasters.n0 + ti * cell, rasters.e0 + tj * cell
            y1, x1 = rasters.n0 + i1 * cell, rasters.e0 + j1 * cell
            win_g = gd[ti:i1 + 1, tj:j1 + 1]
            v, f, uv = grid_mesh(-win_g, x0, y0, cell)  # uv v = 0 at the south edge: OBJ's image bottom
            tex = tex_all[ti * k:i1 * k + 1, tj * k:j1 * k + 1][::-1]  # row 0 = the tile's north edge
            th, tw = tex.shape[:2]
            # edges on texel centres, so a tile's edge doesn't blend with the opposite edge (a seam line)
            uv = np.stack([(0.5 + uv[:, 0] * (tw - 1)) / tw, (0.5 + uv[:, 1] * (th - 1)) / th], 1)
            ground = MeshBuilder()
            ground.add("ground", v, f, uv, normals[ti:i1 + 1, tj:j1 + 1].reshape(-1, 3))
            (tiles_dir / f"{key}_ground.png").write_bytes(png_bytes(tex))
            ground.write(tiles_dir / f"{key}_ground.obj", {"ground": {"kd": (1, 1, 1), "map_kd": f"{key}_ground.png"}})
            forest = MeshBuilder()
            n_trees = 0
            for t in trees:
                if x0 <= t.e < x1 and y0 <= t.n < y1:
                    for mat, tv, tf, tuv, tn in tree_parts(t, style):
                        forest.add(mat, tv, tf, tuv, tn)
                    n_trees += 1
            rec = {"key": key, "bounds_en": [x0, y0, x1, y1], "ground": f"tiles/{key}_ground.obj",
                   "ground_triangles": ground.n_triangles, "trees": n_trees}
            if n_trees:
                write_glb(tiles_dir / f"{key}_trees.glb", forest, mats)
                rec["forest"] = f"tiles/{key}_trees.glb"
                rec["forest_triangles"] = forest.n_triangles
            tiles.append(rec)
    manifest = {"map": name, "build_version": BUILD_VERSION, "frame": "x east, y north, z up (= -NED down), metres",
                "cell_m": cell, "n0": rasters.n0, "e0": rasters.e0, "shape": [rows, cols], "tile_m": tile_m,
                "px_per_m": px_per_m, "seed": seed, "n_trees": len(trees), "tiles": tiles,
                "rasters_sha1": rasters_sha1(rasters)}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def rasters_sha1(rasters) -> str:
    return hashlib.sha1(np.asarray(rasters.ground_down, float).tobytes()
                        + np.asarray(rasters.top_down, float).tobytes()).hexdigest()


def ensure_built(rasters, maps_dir: Path, quiet: bool = False) -> Dict[str, Any]:
    """The map's Gazebo world in ``maps_dir/<map>/``: built now (about a minute) if it is missing, from another
    version of the builder or from other rasters. Returns its manifest."""
    f = Path(maps_dir) / rasters.name / "manifest.json"
    if f.exists():
        man = json.loads(f.read_text(encoding="utf-8"))
        if man.get("build_version") == BUILD_VERSION and man.get("rasters_sha1") == rasters_sha1(rasters):
            return man
    if not quiet:
        print(f"building the Gazebo world of {rasters.name} in {Path(maps_dir) / rasters.name} (about a minute)...",
              flush=True)
    return build_map(rasters, Path(maps_dir))


def ground_rgb(maps_dir: Path, manifest: Dict[str, Any], n: float, e: float, radius_m: float = 2.0) -> np.ndarray:
    """The ground's mean colour (albedo, sRGB 0-1) within ``radius_m`` of (n, e), from the build's ground_rgb.npy."""
    img = np.load(Path(maps_dir) / manifest["map"] / "ground_rgb.npy").astype(float) / 255.0
    cell = float(manifest["cell_m"])
    r, c = (n - manifest["n0"]) / cell, (e - manifest["e0"]) / cell
    rr, cc = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    near = (rr - r) ** 2 + (cc - c) ** 2 <= max(radius_m / cell, 0.75) ** 2
    if not near.any():
        i, j = int(np.clip(round(r), 0, img.shape[0] - 1)), int(np.clip(round(c), 0, img.shape[1] - 1))
        return img[i, j]
    return img[near].mean(axis=0)


def tiles_near(manifest: Dict[str, Any], polygon_ne: Sequence[Sequence[float]], margin_m: float) -> List[Dict]:
    """The tiles whose box comes within ``margin_m`` of the polygon's bounding box."""
    p = np.asarray(polygon_ne, float)
    n_lo, e_lo = p.min(0) - margin_m
    n_hi, e_hi = p.max(0) + margin_m
    return [t for t in manifest["tiles"]
            if t["bounds_en"][2] >= e_lo and t["bounds_en"][0] <= e_hi
            and t["bounds_en"][3] >= n_lo and t["bounds_en"][1] <= n_hi]
