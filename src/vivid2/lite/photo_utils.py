"""Helpers for the photo competition ("Find and locate"): from a pixel in a drone photo to a place on the ground.

numpy only; shipped with the competition data as ``vivid2_photo_utils.py``.

Frames (the same as VIVID 2): world = NED metres (north, east, down). A camera's pose is its position
(cam_n, cam_e, cam_d) and the quaternion (qw, qx, qy, qz) that turns camera axes into world axes; the camera
axes are x forward (the optical axis), y right, z down. A pinhole camera with the principal point in the image
centre and focal length f = (width / 2) / tan(fov / 2) maps a camera-frame point (x, y, z) to the pixel
u = width / 2 + f y / x, v = height / 2 + f z / x.

Depth PNGs are "planar" depth (distance along the optical axis) in millimetres at half the photo's size;
0 means no data, and the simulator only gives whole metres up to 65.5 m.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def focal_px(width: int, fov_deg: float) -> float:
    return (width / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


def pixel_ray(u: float, v: float, pose) -> Tuple[np.ndarray, np.ndarray]:
    """Camera position and unit direction (NED) of the ray through pixel (u, v). ``pose``: a poses.csv row."""
    f = focal_px(int(pose["width"]), float(pose["fov_deg"]))
    r = quat_to_rot(pose["qw"], pose["qx"], pose["qy"], pose["qz"])
    d_cam = np.array([1.0, (u - pose["width"] / 2.0) / f, (v - pose["height"] / 2.0) / f])
    d = r @ d_cam
    return np.array([pose["cam_n"], pose["cam_e"], pose["cam_d"]], float), d / np.linalg.norm(d), d_cam[0]


class Ground:
    """A map's ground model (maps/<map>_dtm.npz): NED down on a grid, bilinear between nodes."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.down = z["down"].astype(float)
        self.n0, self.e0, self.cell = float(z["n0"]), float(z["e0"]), float(z["cell_m"])

    def down_at(self, n: float, e: float) -> float:
        nn, ne = self.down.shape
        fi = min(max((n - self.n0) / self.cell, 0.0), nn - 1.0)
        fj = min(max((e - self.e0) / self.cell, 0.0), ne - 1.0)
        i0, j0 = min(int(fi), nn - 2), min(int(fj), ne - 2)
        di, dj = fi - i0, fj - j0
        d = self.down
        return float((1 - di) * (1 - dj) * d[i0, j0] + di * (1 - dj) * d[i0 + 1, j0]
                     + (1 - di) * dj * d[i0, j0 + 1] + di * dj * d[i0 + 1, j0 + 1])


def ray_to_ground(origin: np.ndarray, direction: np.ndarray, ground: Ground, max_m: float = 1500.0,
                  step_m: float = 1.0) -> Optional[np.ndarray]:
    """First point where the ray goes below the ground (bisection to 5 cm), or None."""
    prev_s = 0.0
    s = step_m
    while s <= max_m:
        p = origin + s * direction
        if p[2] >= ground.down_at(p[0], p[1]):
            lo, hi = prev_s, s
            while hi - lo > 0.05:
                mid = (lo + hi) / 2
                q = origin + mid * direction
                if q[2] >= ground.down_at(q[0], q[1]):
                    hi = mid
                else:
                    lo = mid
            return origin + hi * direction
        prev_s = s
        s += step_m
    return None


def depth_at(depth_png: np.ndarray, u: float, v: float, width: int, height: int, half: int = 3,
             box: Optional[Sequence[float]] = None, q: float = 90.0) -> Optional[float]:
    """Planar depth (m) of what pixel (u, v) of the full-size photo shows, from the half-size depth PNG: the
    ``q`` percentile of the valid values in a small window around it, or inside ``box`` (x0, y0, x1, y1 in
    full-size pixels) when given; None when there are none (no data, or farther than 65.5 m). The far end of the
    window (q = 90), not its median: around a person seen through branches the nearer values are leaves, and a
    person's own pixels are never much nearer than the ground or roof around them."""
    h, w = depth_png.shape
    if box is not None:
        x0, y0, x1, y1 = box
        i0, j0 = int(y0 * h / height), int(x0 * w / width)
        i1 = max(i0 + 1, int(math.ceil(y1 * h / height)))
        j1 = max(j0 + 1, int(math.ceil(x1 * w / width)))
        win = depth_png[max(0, i0):i1, max(0, j0):j1]
    else:
        i, j = int(v * h / height), int(u * w / width)
        win = depth_png[max(0, i - half):i + half + 1, max(0, j - half):j + half + 1]
    win = win.astype(float)
    win = win[(win > 0) & (win < 65000)]
    return float(np.percentile(win, q)) / 1000.0 if win.size else None


def locate(u: float, v: float, pose, ground: Optional[Ground] = None,
           depth_png: Optional[np.ndarray] = None, box: Optional[Sequence[float]] = None) -> Optional[np.ndarray]:
    """Position (n, e, d) of what pixel (u, v) shows, usually a box's centre (pass the box too: its depth is
    read from the whole box). With depth: back-project, so a person on a roof or a rock is placed where they
    are. Without depth (none in the photo, or farther than 65.5 m): follow the ray down to the ground model,
    which places a person standing on something high behind it (a person on a roof seen from 100 m at 45
    degrees, about 7 m behind the house's wall)."""
    origin, direction, _ = pixel_ray(u, v, pose)
    if depth_png is not None:
        z = depth_at(depth_png, u, v, int(pose["width"]), int(pose["height"]), box=box)
        if z is not None:
            f = focal_px(int(pose["width"]), float(pose["fov_deg"]))
            r = quat_to_rot(pose["qw"], pose["qx"], pose["qy"], pose["qz"])
            return origin + r @ (z * np.array([1.0, (u - pose["width"] / 2.0) / f, (v - pose["height"] / 2.0) / f]))
    if ground is not None:
        return ray_to_ground(origin, direction, ground)
    return None


def cluster(points: Sequence[Tuple[float, float, float]], radius_m: float = 6.0) -> List[Tuple[float, float, float]]:
    """Merge sightings (confidence, n, e) of the same person: greedy by confidence, everything within
    ``radius_m`` of a kept report joins it. Returns (confidence, n, e) with the confidence of the best sighting
    raised a little by each extra one, and the position averaged."""
    pts = sorted(points, key=lambda p: -p[0])
    out = []
    used = [False] * len(pts)
    for i, (c, n, e) in enumerate(pts):
        if used[i]:
            continue
        group = [(c, n, e)]
        used[i] = True
        for j in range(i + 1, len(pts)):
            if not used[j] and math.hypot(pts[j][1] - n, pts[j][2] - e) <= radius_m:
                used[j] = True
                group.append(pts[j])
        w = np.array([g[0] for g in group])
        conf = 1.0 - np.prod(1.0 - np.clip(w, 0, 0.999) * np.r_[1.0, np.full(len(w) - 1, 0.3)])
        out.append((float(conf), float(np.average([g[1] for g in group], weights=w)),
                    float(np.average([g[2] for g in group], weights=w))))
    return out


MAX_REPORTS = 50  # per flight, the metric's limit
NOBODY = "nobody"  # a flight's reports when no one was found: Kaggle refuses empty cells in a submission


def format_reports(reports: Sequence[Tuple[float, float, float]], max_reports: int = MAX_REPORTS) -> str:
    """(confidence, n, e) reports as the submission's text: the ``max_reports`` most confident, best first;
    ``"nobody"`` when there are none."""
    best = sorted(reports, key=lambda r: -r[0])[:max_reports]
    return "; ".join(f"{c:.4f} {n:.2f} {e:.2f}" for c, n, e in best) or NOBODY


def validation_solution(split_dir: str, flight_ids: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
    """The answers for training flights, in the test solution's form, to score a validation split with
    ``vivid2_photo_metric.score``: per flight, the people clearly visible in at least one of its photos
    (boxes.csv state "visible") and the others (don't care). Rows: {"flight_id", "people", "dontcare"}."""
    seen = set()
    with open(f"{split_dir}/boxes.csv", newline="") as f:
        for b in csv.DictReader(f):
            if b["state"] == "visible":
                seen.add((b["image_id"].rsplit("_", 1)[0], b["person_id"]))
    people = defaultdict(list)
    with open(f"{split_dir}/people.csv", newline="") as f:
        for p in csv.DictReader(f):
            people[p["flight_id"]].append(p)
    rows = []
    for fid in (flight_ids if flight_ids is not None else sorted(people)):
        ppl = people.get(fid, [])
        rows.append({"flight_id": fid,
                     "people": json.dumps([[float(p["n"]), float(p["e"])] for p in ppl if (fid, p["person_id"]) in seen]),
                     "dontcare": json.dumps([[float(p["n"]), float(p["e"])] for p in ppl
                                             if (fid, p["person_id"]) not in seen])})
    return rows
