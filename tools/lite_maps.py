"""Build VIVID 2 Lite map rasters (ground + top surface) from a map's terrain model and recorded depth photos.

The ground is the map's terrain model (sim_config/maps/<map>/terrain_dtm.npz). The top surface (tree tops,
rocks, roofs, debris) is fused from rgbd frame banks: every depth pixel is back-projected to the world, and each
1 m cell keeps its highest point. People are masked out (their own cells are ground). Cells no photo saw get the
highest top within ``--fill-radius`` cells of observed ground, else ``--default-canopy`` m above the ground,
and are listed in the ``observed`` mask so mission areas can stay inside what was mapped.

    python tools/lite_maps.py --map Landslide --runs C:/UnrealProjects/VIVID2/runs --out sim_config/maps/Landslide/lite_rasters.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vivid2.geo import focal_px, quat_to_rot  # noqa: E402
from vivid2.lite.core import Rasters  # noqa: E402
from vivid2.terrain import TerrainModel, terrain_file  # noqa: E402

DEPTH_MAX_MM = 65000  # the PNG saturates at 65.535 m
PERSON_MASK_M = 1.5
SNAP_M = 0.5
OPEN_BELOW_M = 2.5


def rgbd_runs(roots, map_name):
    for root in roots:
        for meta_p in Path(root).rglob("meta.json"):
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if meta.get("map") != map_name or (meta.get("frame_bank") or {}).get("mode") != "rgbd":
                continue
            if (meta_p.parent / "frames.jsonl").exists():
                yield meta_p.parent, meta


def fuse(runs, terrain: TerrainModel, bounds, cell_m: float, stride: int, min_range: float = 8.0,
         max_height: float = 45.0):
    n0, n1, e0, e1 = bounds
    nn, ne = int(round((n1 - n0) / cell_m)) + 1, int(round((e1 - e0) / cell_m)) + 1
    top = np.full((nn, ne), np.inf, np.float32)  # min down seen in each cell
    hits = np.zeros((nn, ne), np.int32)
    people = []
    frames = 0
    for run_dir, meta in runs:
        people += [t["ned"][:2] for t in meta.get("targets", [])]
        per_unit_mm = 1000.0  # PNG is mm; the plugin's whole metres are already scaled
        for line in (run_dir / "frames.jsonl").open(encoding="utf-8"):
            rec = json.loads(line)
            if not rec.get("depth") or rec.get("camera", "Payload") != "Payload":
                continue
            if not (run_dir / rec["depth"]).exists():  # a copied record (e.g. an offline mapper's) without images
                continue
            d = cv2.imread(str(run_dir / rec["depth"]), cv2.IMREAD_UNCHANGED)
            if d is None:
                continue
            h, w = d.shape
            v, u = np.mgrid[0:h:stride, 0:w:stride]
            z = d[::stride, ::stride].astype(np.float32)
            ok = (z > min_range * per_unit_mm) & (z < DEPTH_MAX_MM)  # near points: snowflakes, rain
            if not ok.any():
                continue
            z = z[ok] / per_unit_mm
            u = u[ok].astype(np.float32) + 0.5
            v = v[ok].astype(np.float32) + 0.5
            f = focal_px(w, float(rec["fov_deg"]))
            pc = np.stack([z, z * (u - w / 2.0) / f, z * (v - h / 2.0) / f])
            pw = np.asarray(rec["cam_pos"], float)[:, None] + quat_to_rot(rec["cam_q"]) @ pc
            i = np.rint((pw[0] - n0) / cell_m).astype(int)
            j = np.rint((pw[1] - e0) / cell_m).astype(int)
            inside = (i >= 0) & (i < nn) & (j >= 0) & (j < ne)
            i, j, dn = i[inside], j[inside], pw[2][inside].astype(np.float32)
            tall = terrain.down_at(pw[0][inside], pw[1][inside]) - dn > max_height  # weather particles
            i, j, dn = i[~tall], j[~tall], dn[~tall]
            np.minimum.at(top, (i, j), dn)
            np.add.at(hits, (i, j), 1)
            frames += 1
    return top, hits, people, frames


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="folders searched for rgbd runs of the map")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bounds", nargs=4, type=float, metavar=("N0", "N1", "E0", "E1"),
                    help="raster extent (default: what the photos saw, plus 20 m)")
    ap.add_argument("--cell", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=2, help="use every k-th depth pixel")
    ap.add_argument("--fill-radius", type=int, default=6)
    ap.add_argument("--default-canopy", type=float, default=25.0,
                    help="height assumed over ground no photo saw (m); 0 for open maps")
    ap.add_argument("--min-hits", type=int, default=2, help="cells with fewer depth points count as unseen")
    ap.add_argument("--min-range", type=float, default=8.0, help="ignore depth closer to the camera (m)")
    ap.add_argument("--max-height", type=float, default=45.0, help="ignore points higher above the ground (m)")
    ap.add_argument("--sim-config", default=str(ROOT / "sim_config"))
    ap.add_argument("--preview", help="write a canopy-height PNG here")
    a = ap.parse_args(argv)

    tf = terrain_file(a.sim_config, a.map)
    if tf is None:
        print(f"no terrain model for {a.map}", file=sys.stderr)
        return 2
    terrain = TerrainModel.load(tf)
    runs = list(rgbd_runs(a.runs, a.map))
    if not runs:
        print(f"no rgbd runs of {a.map} under {a.runs}", file=sys.stderr)
        return 2
    print(f"{len(runs)} rgbd runs of {a.map}")
    if a.bounds:
        bounds = a.bounds
    else:  # a first coarse pass to find what was seen
        top, hits, _, _ = fuse(runs, terrain, (-600, 600, -600, 600), 4.0, 8, a.min_range, a.max_height)
        ii, jj = np.nonzero(hits >= 1)
        bounds = (-600 + ii.min() * 4.0 - 20, -600 + ii.max() * 4.0 + 20, -600 + jj.min() * 4.0 - 20,
                  -600 + jj.max() * 4.0 + 20)
        bounds = [float(np.floor(bounds[0])), float(np.ceil(bounds[1])), float(np.floor(bounds[2])),
                  float(np.ceil(bounds[3]))]
    n0, n1, e0, e1 = bounds
    top, hits, people, frames = fuse(runs, terrain, bounds, a.cell, a.stride, a.min_range, a.max_height)
    nn, ne = top.shape
    gn, ge = np.meshgrid(n0 + np.arange(nn) * a.cell, e0 + np.arange(ne) * a.cell, indexing="ij")
    ground = terrain.down_at(gn, ge).astype(np.float32)
    seen = hits >= a.min_hits
    top = np.where(seen, np.minimum(top, ground), np.nan)
    # people are not obstacles: their cells are ground
    for pn, pe in people:
        m = (gn - pn) ** 2 + (ge - pe) ** 2 <= PERSON_MASK_M ** 2
        top[m & seen] = ground[m & seen]
    height = ground - top  # >= 0 where seen
    # whole-metre depth and the highest point per cell put open ground ~1 m too high: take the typical
    # height of open ground off everything
    low = height[seen & (height < OPEN_BELOW_M)]
    bias = float(np.median(low)) if low.size else 0.0
    height = np.maximum(height - bias, 0.0)
    # fill unseen cells: the highest neighbour within fill_radius, else default canopy
    filled = np.where(seen, height, np.nan).astype(np.float32)
    h_nan = np.where(seen, height, -1.0).astype(np.float32)
    k = 2 * a.fill_radius + 1
    dil = cv2.dilate(h_nan, np.ones((k, k), np.uint8))
    near = cv2.dilate(seen.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    filled = np.where(seen, height, np.where(near, np.maximum(dil, 0.0), a.default_canopy)).astype(np.float32)
    # whole-metre depth puts open ground up to ~0.5 m high: below SNAP_M it is ground
    filled[filled < SNAP_M] = 0.0
    rasters = Rasters(ground, ground - filled, n0, e0, a.cell, a.map)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ground_down=rasters.ground_down, top_down=rasters.top_down, n0=n0, e0=e0,
                        cell_m=a.cell, name=a.map, observed=seen,
                        source=f"tools/lite_maps.py: {len(runs)} rgbd runs, {frames} depth frames, "
                               f"terrain {Path(tf).name}, open-ground bias {bias:.2f} m removed")
    share = seen.mean()
    print(f"open-ground bias {bias:.2f} m removed")
    print(f"{out}: {nn}x{ne} cells, bounds n[{n0:g},{n1:g}] e[{e0:g},{e1:g}], {frames} depth frames, "
          f"{share:.0%} seen; canopy >= 2 m on {(filled >= 2).mean():.0%}, max {np.nanmax(filled):.1f} m")
    if a.preview:
        img = np.clip(filled / 30.0 * 255, 0, 255).astype(np.uint8)
        img = cv2.applyColorMap(img, cv2.COLORMAP_VIRIDIS)
        img[~seen] = (img[~seen] * 0.4).astype(np.uint8)
        cv2.imwrite(a.preview, np.flipud(img))  # north up
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
