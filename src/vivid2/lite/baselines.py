"""Baseline plans for VIVID 2 Lite.

``lawnmower``: the starter baseline (the sample submission). It climbs straight up at the home pad, flies to
the area, sweeps it in lanes at a fixed height over the tree tops and stops. It ignores the prior, the time
limit and the no-fly areas.

``routed_lawnmower``: the same lanes, flown around the no-fly areas (lanes cut at them, detours round their
corners inside the geofence) and above the height floors of the ones with a ceiling. A stronger reference for
the instructor: what a first round of student work should reach.
"""
from __future__ import annotations

import math
import heapq
from typing import List, Optional, Sequence, Tuple

import numpy as np

from vivid2.lite.core import (Camera, Gains, Mission, Rasters, distance_to_polygon, format_plan,
                              point_in_polygon)


def safe_down(rasters: Rasters, n: float, e: float, above_m: float, window_m: float = 15.0) -> float:
    """NED down that keeps ``above_m`` over the highest top surface within ``window_m``."""
    return rasters.top_near(n, e, window_m) - above_m


def lawnmower(mission: Mission, rasters: Rasters, above_m: float = 50.0, speed: float = 8.0,
              sidelap: float = 0.2, step_m: float = 20.0, gains: Optional[Gains] = None,
              camera: Optional[Camera] = None) -> str:
    camera = camera or Camera()
    poly = np.asarray(mission.area_ne, float)
    n0, n1 = poly[:, 0].min(), poly[:, 0].max()
    e0, e1 = poly[:, 1].min(), poly[:, 1].max()
    swath = 2 * above_m * math.tan(math.radians(camera.fov_deg) / 2) * (1 - sidelap)
    home_down = float(rasters.ground(*mission.home_ne))
    along_n = (n1 - n0) >= (e1 - e0)  # lanes along the long side
    lanes: List[List[float]] = []
    if along_n:
        cross = np.arange(e0 + swath / 2, e1, swath)
        for k, c in enumerate(cross):
            ns = np.arange(n0, n1 + 1e-6, step_m)
            pts = [(n, c) for n in (ns if k % 2 == 0 else ns[::-1])]
            lanes += pts
    else:
        cross = np.arange(n0 + swath / 2, n1, swath)
        for k, c in enumerate(cross):
            es = np.arange(e0, e1 + 1e-6, step_m)
            pts = [(c, e) for e in (es if k % 2 == 0 else es[::-1])]
            lanes += pts

    def alt(n, e):
        return home_down - safe_down(rasters, n, e, above_m)

    hn, he = mission.home_ne
    first = lanes[0]
    transit_alt = max(alt(hn, he), alt(*first))
    wps = [[hn, he, transit_alt, 4.0, -90, 0]]
    # transit in 20 m steps so the height follows the ground on the way
    d = math.hypot(first[0] - hn, first[1] - he)
    for s in np.arange(step_m, d, step_m):
        n, e = hn + (first[0] - hn) * s / d, he + (first[1] - he) * s / d
        wps.append([n, e, alt(n, e), speed, -90, 0])
    for n, e in lanes:
        wps.append([n, e, alt(n, e), speed, -90, 0])
    return format_plan(gains, "wp", wps)


# -- routing round the no-fly areas ----------------------------------------------------------------------

def grow_polygon(poly: Sequence[Sequence[float]], margin_m: float) -> List[List[float]]:
    """A convex polygon grown by ``margin_m`` (each vertex moved along its mitre)."""
    p = np.asarray(poly, float)
    k = len(p)
    area2 = sum(p[i - 1][0] * p[i][1] - p[i][0] * p[i - 1][1] for i in range(k))
    sign = 1.0 if area2 > 0 else -1.0
    out = []
    for i in range(k):
        a, b, c = p[i - 1], p[i], p[(i + 1) % k]
        n1 = sign * np.array([(b - a)[1], -(b - a)[0]])
        n2 = sign * np.array([(c - b)[1], -(c - b)[0]])
        n1 /= max(np.linalg.norm(n1), 1e-9)
        n2 /= max(np.linalg.norm(n2), 1e-9)
        out.append((b + margin_m * (n1 + n2) / max(1.0 + float(n1 @ n2), 1e-3)).tolist())
    return out


def _blocked(a, b, polys, step_m: float = 2.0) -> bool:
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    for s in np.linspace(0.0, 1.0, max(2, int(d / step_m) + 2)):
        n, e = a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])
        if any(point_in_polygon(n, e, q) for q in polys):
            return True
    return False


def detour(a, b, mission: Mission, margin_m: float = 12.0) -> List[Tuple[float, float]]:
    """Corner points to fly from ``a`` to ``b`` (both (n, e)) without entering a no-fly area that forbids
    every height: the shortest path over the corners of the areas grown by ``margin_m`` that stays inside the
    geofence. [] when the straight line is clear (or no way round is found)."""
    hard = [z.polygon_ne for z in mission.no_fly if z.ceiling_agl_m >= 1e8]
    if not hard:
        return []
    test = [grow_polygon(q, margin_m / 2) for q in hard]
    if not _blocked(a, b, test):
        return []
    fence = mission.geofence_ne or mission.area_ne
    nodes = [tuple(a), tuple(b)]
    for q in hard:
        for v in grow_polygon(q, margin_m):
            if distance_to_polygon(v[0], v[1], fence) <= max(0.0, mission.geofence_margin_m - 5.0):
                nodes.append(tuple(v))
    dist = {0: 0.0}
    prev = {}
    heap = [(0.0, 0)]
    while heap:
        d, i = heapq.heappop(heap)
        if i == 1:
            break
        if d > dist.get(i, float("inf")):
            continue
        for j in range(1, len(nodes)):
            if j == i or _blocked(nodes[i], nodes[j], test):
                continue
            nd = d + math.hypot(nodes[j][0] - nodes[i][0], nodes[j][1] - nodes[i][1])
            if nd < dist.get(j, float("inf")):
                dist[j], prev[j] = nd, i
                heapq.heappush(heap, (nd, j))
    if 1 not in prev:
        return []
    path, i = [], prev[1]
    while i != 0:
        path.append(nodes[i])
        i = prev[i]
    return path[::-1]


def routed_lawnmower(mission: Mission, rasters: Rasters, above_m: float = 50.0, speed: float = 8.0,
                     sidelap: float = 0.2, step_m: float = 20.0, margin_m: float = 12.0, gains: Optional[Gains] = None,
                     camera: Optional[Camera] = None) -> str:
    """The lawnmower's lanes, cut where they enter a no-fly area (grown by ``margin_m``), joined by detours
    round the areas' corners, and lifted 5 m over the height floor of an area with a ceiling."""
    camera = camera or Camera()
    poly = np.asarray(mission.area_ne, float)
    n0, n1 = poly[:, 0].min(), poly[:, 0].max()
    e0, e1 = poly[:, 1].min(), poly[:, 1].max()
    swath = 2 * above_m * math.tan(math.radians(camera.fov_deg) / 2) * (1 - sidelap)
    home_down = float(rasters.ground(*mission.home_ne))
    hard = [grow_polygon(z.polygon_ne, margin_m) for z in mission.no_fly if z.ceiling_agl_m >= 1e8]
    floors = [(grow_polygon(z.polygon_ne, margin_m), z.ceiling_agl_m) for z in mission.no_fly if z.ceiling_agl_m < 1e8]
    along_n = (n1 - n0) >= (e1 - e0)
    pts: List[Tuple[float, float]] = []
    cross = np.arange((e0 if along_n else n0) + swath / 2, (e1 if along_n else n1), swath)
    for k, c in enumerate(cross):
        line = np.arange(n0, n1 + 1e-6, step_m) if along_n else np.arange(e0, e1 + 1e-6, step_m)
        line = line if k % 2 == 0 else line[::-1]
        pts += [(x, c) if along_n else (c, x) for x in line]
    pts = [p for p in pts if not any(point_in_polygon(p[0], p[1], q) for q in hard)]

    def alt(n, e):
        down = safe_down(rasters, n, e, above_m)
        for q, ceiling in floors:
            if point_in_polygon(n, e, q):
                down = min(down, float(rasters.ground(n, e)) - ceiling - 5.0)
        return home_down - down

    def leg(a, b, out):
        """Points from a (exclusive) to b (inclusive): round the no-fly areas, every ``step_m``."""
        corners = detour(a, b, mission, margin_m)
        for p, q in zip([a] + corners, corners + [b]):
            d = math.hypot(q[0] - p[0], q[1] - p[1])
            for s in list(np.arange(step_m, d, step_m)) + [d]:
                n, e = p[0] + (q[0] - p[0]) * s / max(d, 1e-9), p[1] + (q[1] - p[1]) * s / max(d, 1e-9)
                out.append([n, e, alt(n, e), speed, -90, 0])

    hn, he = mission.home_ne
    wps = [[hn, he, max(alt(hn, he), alt(*pts[0])), 4.0, -90, 0]]
    prev = (hn, he)
    for p in pts:
        leg(prev, p, wps)
        prev = p
    return format_plan(gains, "wp", wps)
