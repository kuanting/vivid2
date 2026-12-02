"""A map of what the drone's cameras have seen: the mapping half of SLAM, with known positions.

Every straight-down search photo is laid onto the ground (an orthomosaic): each map cell inside
the photo's footprint is projected into the image through the camera's pose, onto the surface the
depth camera measured there (``CanopyMap``) or, where it measured none, onto the coarse ground the
stack is given. A cell keeps the colour of the photo that saw it most nearly straight on (nearest
the photo's centre). The depth camera's surface heights make a second layer: how tall the trees
and anything else are above the ground.

Positions are known (``ctx.pose()``, like a perfect GPS), so nothing is estimated. The map lives in
world north/east coordinates and records which drone saw each cell, so several drones' photos can
go onto one map (``merge``).

``render`` draws both layers as images for a model to plan on, north up, with a labelled grid, the
search area, the launch point, the track flown, the route, the drone, and the spots reported or
dismissed.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vivid2.geo import focal_px, pixel_ray_to_ground, quat_to_rot
from vivid2.stack.base import Frame
from vivid2.terrain import TerrainModel

MAP_CELL_M = 0.5
PHOTO_STRIDE_PX = 4        # photos are sampled at a quarter of their resolution
TREE_ALLOWANCE_M = 45.0    # how far above the highest ground a surface may be, when finding a footprint
UNSEEN_BGR = (48, 48, 48)
UNMEASURED_BGR = (110, 110, 110)
# Measured height above the ground: (upper bound in m, BGR colour, legend label)
HEIGHT_BANDS: List[Tuple[float, Tuple[int, int, int], str]] = [
    (2.0, (196, 222, 236), "under 2 m"),
    (8.0, (150, 228, 170), "2-8 m"),
    (15.0, (60, 190, 90), "8-15 m"),
    (25.0, (30, 115, 40), "15-25 m"),
    (35.0, (0, 140, 255), "25-35 m"),
    (math.inf, (0, 0, 220), "over 35 m"),
]
LABEL_LEFT_PX, LABEL_BOTTOM_PX, BORDER_PX = 64, 26, 8
FONT = cv2.FONT_HERSHEY_SIMPLEX


def is_straight_down(frame: Frame) -> bool:
    """A search photo taken straight down at full field of view (the gimbal at rest)."""
    return getattr(frame, "gimbal", None) is None and getattr(frame, "camera", "Payload") == "Payload"


class PhotoMap:
    """The photos and measured surface heights of one or more drones, on a grid over the search area."""

    def __init__(self, polygon_ne: Sequence[Sequence[float]], terrain: TerrainModel,
                 start_ne: Optional[Sequence[float]] = None, cell_m: float = MAP_CELL_M, margin_m: float = 30.0,
                 canopy=None, stride_px: int = PHOTO_STRIDE_PX):
        poly = np.asarray(polygon_ne, float)[:, :2]
        pts = poly if start_ne is None else np.vstack([poly, np.asarray(start_ne, float)[None, :2]])
        self.polygon = poly
        self.cell = float(cell_m)
        self.n0 = math.floor((pts[:, 0].min() - margin_m) / self.cell) * self.cell
        self.e0 = math.floor((pts[:, 1].min() - margin_m) / self.cell) * self.cell
        nn = int(math.ceil((pts[:, 0].max() + margin_m - self.n0) / self.cell)) + 1
        ne = int(math.ceil((pts[:, 1].max() + margin_m - self.e0) / self.cell)) + 1
        self.shape = (nn, ne)
        self.terrain = terrain
        self.canopy = canopy  # CanopyMap: the depth camera's surface (None: lay photos on the coarse ground)
        self.stride = int(stride_px)
        cn = self.n0 + np.arange(nn) * self.cell
        ce = self.e0 + np.arange(ne) * self.cell
        self.ground = np.asarray(terrain.down_at(*np.meshgrid(cn, ce, indexing="ij")), np.float32)
        self.ground = np.broadcast_to(self.ground, self.shape).copy()
        self.rgb = np.zeros((nn, ne, 3), np.uint8)
        self.score = np.full(self.shape, np.inf, np.float32)  # how far off the photo's centre the colour came from (0-1)
        self.count = np.zeros(self.shape, np.uint16)          # photos that saw the cell
        self.first_s = np.full(self.shape, np.nan, np.float32)  # mission time it was first seen
        self.drone = np.full(self.shape, -1, np.int8)         # index into ``drones`` of the drone that coloured it
        self.drones: List[str] = []
        self.photos = 0
        inside = np.zeros(self.shape, np.uint8)
        px = np.round(np.stack([(poly[:, 1] - self.e0) / self.cell, (poly[:, 0] - self.n0) / self.cell], 1) * 16)
        cv2.fillPoly(inside, [px.astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        self.inside = inside.astype(bool)

    # -- building ---------------------------------------------------------------------------
    def _drone_index(self, drone: str) -> int:
        if drone not in self.drones:
            self.drones.append(drone)
        return self.drones.index(drone)

    def _surface_down(self, n: np.ndarray, e: np.ndarray, ground: np.ndarray) -> np.ndarray:
        """NED down of the surface at (n, e): the measured one where there is one, else the ground."""
        c = self.canopy
        if c is None:
            return ground
        i = np.round((n - c.n0) / c.cell).astype(int)
        j = np.round((e - c.e0) / c.cell).astype(int)
        ok = (i >= 0) & (i < c.top.shape[0]) & (j >= 0) & (j < c.top.shape[1])
        top = np.full(n.shape, np.inf)
        top[ok] = c.top[i[ok], j[ok]]
        return np.where(np.isfinite(top), top, ground)

    def _footprint(self, frame: Frame, lowest: float, highest: float) -> Optional[Tuple[int, int, int, int]]:
        """Map rows and columns (i0, i1, j0, j1) the photo can see on surfaces between NED downs
        ``lowest`` and ``highest``: its corners' rays on both planes."""
        H, W = frame.rgb.shape[:2]
        corners = []
        for plane in (lowest, highest):
            for u, v in ((0, 0), (W, 0), (0, H), (W, H)):
                p = pixel_ray_to_ground(u, v, frame.cam_pos, frame.cam_q, W, H, frame.fov_deg, plane)
                if p is not None:
                    corners.append(p[:2])
        if not corners:
            return None
        c = np.asarray(corners)
        i0 = max(int(math.floor((c[:, 0].min() - self.n0) / self.cell)), 0)
        i1 = min(int(math.ceil((c[:, 0].max() - self.n0) / self.cell)), self.shape[0] - 1)
        j0 = max(int(math.floor((c[:, 1].min() - self.e0) / self.cell)), 0)
        j1 = min(int(math.ceil((c[:, 1].max() - self.e0) / self.cell)), self.shape[1] - 1)
        return (i0, i1, j0, j1) if i1 >= i0 and j1 >= j0 else None

    def _surface_block(self, n: np.ndarray, e: np.ndarray, ground: np.ndarray) -> np.ndarray:
        """NED down of the surface over a block of cells (rows at norths ``n``, columns at easts ``e``):
        the measured one where there is one, else the ground."""
        c = self.canopy
        if c is None:
            return ground
        ci = np.round((n - c.n0) / c.cell).astype(int)
        cj = np.round((e - c.e0) / c.cell).astype(int)
        oki = (ci >= 0) & (ci < c.top.shape[0])
        okj = (cj >= 0) & (cj < c.top.shape[1])
        top = np.full(ground.shape, np.inf, np.float32)
        top[np.ix_(oki, okj)] = c.top[np.ix_(ci[oki], cj[okj])]
        return np.where(np.isfinite(top), top, ground)

    def add(self, frame: Frame, drone: str = "Drone1", t_s: Optional[float] = None) -> int:
        """Lay a straight-down search photo onto the map; returns the number of cells it covered."""
        if not is_straight_down(frame) or frame.rgb is None:
            return 0
        img = frame.rgb
        H, W = img.shape[:2]
        pos = np.asarray(frame.cam_pos, float)
        # The footprint between the lowest ground and the highest surface: first with the whole map's
        # ground, then with the ground inside that box (much smaller on a hilly map).
        box = None
        g = self.ground
        for _ in range(2):
            box = self._footprint(frame, float(g.max()), max(float(g.min()) - TREE_ALLOWANCE_M, float(pos[2]) + 1.0))
            if box is None:
                return 0
            i0, i1, j0, j1 = box
            g = self.ground[i0:i1 + 1, j0:j1 + 1]
        block = (slice(i0, i1 + 1), slice(j0, j1 + 1))
        n = self.n0 + np.arange(i0, i1 + 1) * self.cell
        e = self.e0 + np.arange(j0, j1 + 1) * self.cell
        down = self._surface_block(n, e, g)
        dn = (n - pos[0]).astype(np.float32)[:, None]
        de = (e - pos[1]).astype(np.float32)[None, :]
        dd = (down - pos[2]).astype(np.float32)
        r = quat_to_rot(frame.cam_q).T  # world -> camera (x forward, y right, z down in the image)
        x = r[0, 0] * dn + r[0, 1] * de + r[0, 2] * dd
        y = r[1, 0] * dn + r[1, 1] * de + r[1, 2] * dd
        z = r[2, 0] * dn + r[2, 1] * de + r[2, 2] * dd
        ahead = x > 0.5
        f = focal_px(W, frame.fov_deg)
        xs = np.where(ahead, x, 1.0)
        u = W / 2.0 + f * y / xs
        v = H / 2.0 + f * z / xs
        seen = ahead & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not seen.any():
            return 0
        off = np.maximum(np.abs(u - W / 2.0) / (W / 2.0), np.abs(v - H / 2.0) / (H / 2.0))
        score = self.score[block]
        better = seen & (off <= score)
        small = cv2.resize(img, (max(W // self.stride, 1), max(H // self.stride, 1)), interpolation=cv2.INTER_AREA)
        su = np.clip((u[better] * small.shape[1] / W).astype(int), 0, small.shape[1] - 1)
        sv = np.clip((v[better] * small.shape[0] / H).astype(int), 0, small.shape[0] - 1)
        self.rgb[block][better] = small[sv, su]
        score[better] = off[better]
        self.drone[block][better] = self._drone_index(drone)
        count = self.count[block]
        count[seen] = np.minimum(count[seen].astype(np.int32) + 1, 65535).astype(np.uint16)
        if t_s is not None:
            first = self.first_s[block]
            first[seen & np.isnan(first)] = t_s
        self.photos += 1
        return int(seen.sum())

    def merge(self, other: "PhotoMap") -> None:
        """Add another map of the same grid (another drone's): each cell keeps the straighter view."""
        if other.shape != self.shape or other.n0 != self.n0 or other.e0 != self.e0 or other.cell != self.cell:
            raise ValueError("maps on different grids")
        remap = np.array([self._drone_index(d) for d in other.drones] + [-1], np.int8)
        better = other.score < self.score
        self.rgb[better] = other.rgb[better]
        self.score[better] = other.score[better]
        self.drone[better] = remap[other.drone[better]]
        self.count = np.minimum(self.count.astype(np.int32) + other.count, 65535).astype(np.uint16)
        self.first_s = np.fmin(self.first_s, other.first_s)
        self.photos += other.photos

    # -- queries ----------------------------------------------------------------------------
    def seen_share(self) -> float:
        """Share of the search area (0-1) on at least one photo."""
        total = int(self.inside.sum())
        return float((self.inside & (self.count > 0)).sum()) / total if total else 0.0

    def heights(self) -> np.ndarray:
        """Measured surface height above the coarse ground per map cell (NaN where unmeasured)."""
        c = self.canopy
        out = np.full(self.shape, np.nan, np.float32)
        if c is None:
            return out
        cn = self.n0 + np.arange(self.shape[0]) * self.cell
        ce = self.e0 + np.arange(self.shape[1]) * self.cell
        n, e = np.meshgrid(cn, ce, indexing="ij")
        top = self._surface_down(n, e, np.full(self.shape, np.inf))
        ok = np.isfinite(top)
        out[ok] = (self.ground[ok] - top[ok]).astype(np.float32)
        return out

    # -- drawing ----------------------------------------------------------------------------
    def render(self, max_side_px: int = 1024, track: Sequence[Sequence[float]] = (),
               route: Sequence[Sequence[float]] = (), route_marks: Sequence[Tuple[str, float, float]] = (),
               drone: Optional[Sequence[float]] = None,
               drone_yaw_deg: Optional[float] = None, launch: Optional[Sequence[float]] = None,
               reports: Sequence[Sequence[float]] = (), dismissed: Sequence[Sequence[float]] = (),
               grid_m: Optional[float] = None) -> Dict[str, Any]:
        """The photo map and the height map as BGR images (``"photo"``, ``"height"``), and the drawing
        scale (``"px_per_m"``). Points are (north, east) in metres; ``route_marks`` are labelled route points
        (label, north, east), such as the waypoints a model chose."""
        nn, ne = self.shape
        s = min(1.0, max_side_px / float(max(nn, ne)))  # image pixels per map cell
        size = (max(int(round(ne * s)), 1), max(int(round(nn * s)), 1))
        photo = self.rgb.copy()
        photo[self.count == 0] = UNSEEN_BGR
        h = self.heights()
        hmap = np.empty((nn, ne, 3), np.uint8)
        hmap[:] = UNMEASURED_BGR
        lo = -np.inf
        for hi, colour, _ in HEIGHT_BANDS:
            hmap[(h >= lo) & (h < hi)] = colour
            lo = hi
        hmap[np.isfinite(h) & (h < 0)] = HEIGHT_BANDS[0][1]
        grid = grid_m or (50.0 if max(nn, ne) * self.cell <= 700 else 100.0)
        out = {}
        for key, layer in (("photo", photo), ("height", hmap)):
            img = cv2.resize(layer[::-1], size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
            out[key] = self._decorate(img, s, grid, track, route, route_marks, drone, drone_yaw_deg, launch, reports,
                                      dismissed,
                                      legend=key == "height")
        out["px_per_m"] = s / self.cell
        return out

    def _decorate(self, img, s, grid, track, route, marks, drone, yaw, launch, reports, dismissed,
                  legend) -> np.ndarray:
        nn, ne = self.shape
        ppm = s / self.cell
        h, w = img.shape[:2]
        bottom = LABEL_BOTTOM_PX + (22 if legend else 0)
        canvas = np.full((h + BORDER_PX + bottom, w + LABEL_LEFT_PX + BORDER_PX, 3), 24, np.uint8)
        x0, y0 = LABEL_LEFT_PX, BORDER_PX
        canvas[y0:y0 + h, x0:x0 + w] = img

        def px(p) -> Tuple[int, int]:
            n, e = float(p[0]), float(p[1])
            return (int(round(x0 + (e - self.e0) * ppm)), int(round(y0 + (nn - 1) * s - (n - self.n0) * ppm)))

        # grid, labelled in metres north (left) and east (bottom)
        n_hi, e_hi = self.n0 + (nn - 1) * self.cell, self.e0 + (ne - 1) * self.cell
        over = canvas.copy()
        for n in np.arange(math.ceil(self.n0 / grid) * grid, n_hi + 1e-6, grid):
            y = px((n, self.e0))[1]
            cv2.line(over, (x0, y), (x0 + w - 1, y), (235, 235, 235), 1)
            cv2.putText(canvas, f"N {n:.0f}", (4, y + 4), FONT, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        for e in np.arange(math.ceil(self.e0 / grid) * grid, e_hi + 1e-6, grid):
            x = px((self.n0, e))[0]
            cv2.line(over, (x, y0), (x, y0 + h - 1), (235, 235, 235), 1)
            label = f"E {e:.0f}"
            tw = cv2.getTextSize(label, FONT, 0.38, 1)[0][0]
            cv2.putText(canvas, label, (x - tw // 2, y0 + h + 16), FONT, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        region = (slice(y0, y0 + h), slice(x0, x0 + w))
        canvas[region] = cv2.addWeighted(over[region], 0.35, canvas[region], 0.65, 0)
        cv2.polylines(canvas, [np.array([px(p) for p in self.polygon], np.int32)], True, (0, 230, 255), 2,
                      cv2.LINE_AA)
        if len(track) > 1:
            cv2.polylines(canvas, [np.array([px(p) for p in track], np.int32)], False, (255, 170, 40), 2, cv2.LINE_AA)
        if len(route) > 1:
            cv2.polylines(canvas, [np.array([px(p) for p in route], np.int32)], False, (255, 60, 255), 2, cv2.LINE_AA)
        for label, n, e in marks:
            c = px((n, e))
            cv2.circle(canvas, c, 4, (255, 60, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas, str(label), (c[0] + 5, c[1] - 5), FONT, 0.45, (255, 60, 255), 1, cv2.LINE_AA)
        if launch is not None:
            c = px(launch)
            cv2.circle(canvas, c, 9, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, "H", (c[0] - 5, c[1] + 5), FONT, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        for p in dismissed:
            c = px(p)
            cv2.drawMarker(canvas, c, (170, 170, 170), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
        for k, p in enumerate(reports, 1):
            c = px(p)
            cv2.circle(canvas, c, 8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, f"P{k}", (c[0] + 9, c[1] - 6), FONT, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
        if drone is not None:
            c = np.array(px(drone), float)
            a = math.radians(yaw or 0.0)  # 0 north (up), 90 east (right)
            fwd, side = np.array([math.sin(a), -math.cos(a)]), np.array([math.cos(a), math.sin(a)])
            tri = np.array([c + 11 * fwd, c - 7 * fwd + 7 * side, c - 7 * fwd - 7 * side], np.int32)
            cv2.fillPoly(canvas, [tri], (0, 140, 255), cv2.LINE_AA)
            cv2.polylines(canvas, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
        # scale bar
        bar = int(round(grid * ppm))
        bx, by = x0 + w - bar - 10, y0 + h - 12
        cv2.rectangle(canvas, (bx - 4, by - 14), (bx + bar + 4, by + 5), (24, 24, 24), -1)
        cv2.line(canvas, (bx, by), (bx + bar, by), (255, 255, 255), 2)
        cv2.putText(canvas, f"{grid:.0f} m", (bx, by - 4), FONT, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        if legend:
            x, y = 6, y0 + h + LABEL_BOTTOM_PX + 14
            for colour, label in [(UNMEASURED_BGR, "not measured")] + [(c, l) for _, c, l in HEIGHT_BANDS]:
                cv2.rectangle(canvas, (x, y - 10), (x + 12, y + 2), colour, -1)
                cv2.putText(canvas, label, (x + 16, y), FONT, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
                x += 22 + cv2.getTextSize(label, FONT, 0.38, 1)[0][0]
        return canvas
