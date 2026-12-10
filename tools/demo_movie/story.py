"""The film's beats, chosen from the real run (nothing here is invented: every time, drone and frame
comes from the logs). Chen = Hiker1 (fell in the forest), Lin = Hiker2 (cut off by the fire).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from demo_movie.run_data import FilmRun
from vivid2.metrics.planning import points_in_polygon

CHEN, LIN = "Hiker1", "Hiker2"


@dataclass
class Find:
    target: str
    drone: str
    report_rt: float
    error_m: float
    frame_id: Optional[int]           # the photo the report cites
    verify: Optional[Dict[str, Any]]  # verify_start/end around it (closer look)
    survey_frame: Optional[int]       # the photo that triggered the closer look (or the cited one)
    closeup_frame: Optional[int]      # the closest look at the target during the verify


@dataclass
class Story:
    run: FilmRun
    finds: Dict[str, Find]
    takeoff_rt: float
    end_rt: float
    landed_rt: Dict[str, float]
    dip: Optional[Dict[str, Any]]
    fire_pass: Optional[Dict[str, Any]]
    chase: Dict[str, Any]
    notes: List[str] = field(default_factory=list)
    # every closer look of the run, with the person it found (None: nobody, or a report outside the tolerance;
    # "confirmed": the stack confirmed a sighting and reported it)
    looks: List[Dict[str, Any]] = field(default_factory=list)
    # the closest pass of a drone by a hovering helicopter: {"aircraft", "drone", "t", "distance_m"}
    heli_pass: Optional[Dict[str, Any]] = None

    def target(self, tid: str) -> Dict[str, Any]:
        return self.run.target(tid)


def _near(a, b, r):
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= r


def _visible(rec, tid) -> int:
    return max([g.get("visible_px", 0) for g in rec.get("gt", []) if g.get("object_id") == tid] or [0])


def build_story(run: FilmRun, people: Optional[Tuple[str, ...]] = (CHEN, LIN)) -> Story:
    """``people``: the target ids the film follows (a note for each one not found); None = all targets."""
    notes = []
    km = run.key_moments()
    takeoff = min(km["takeoff"].values()) if km["takeoff"] else 0.0
    finds: Dict[str, Find] = {}
    for tid, rep in run.matched_reports().items():
        t = run.target(tid)
        drone = rep.get("drone", run.drones[0])
        ver = None
        for v in km["verify"]:
            cand = v.get("candidate") or (v["event"].get("candidate") if v.get("event") else None)
            if v["drone"] == drone and v["start"] <= rep["rt"] + 0.5 and cand and _near(cand, t["ned"], 20):
                ver = v
        survey = (ver["event"].get("frame_id") if ver else None) or rep.get("frame_id")
        close = None
        if ver and ver.get("end") is not None:
            best = 0
            for f in run.frames("Payload", drone):
                if ver["start"] <= f["rt"] <= ver["end"] + 0.5 and _visible(f, tid) > best:
                    best, close = _visible(f, tid), f["frame_id"]
        finds[tid] = Find(tid, drone, rep["rt"], rep["error_m"], rep.get("frame_id"), ver, survey, close)
    for tid in (people if people is not None else [t["id"] for t in run.meta["targets"]]):
        if tid not in finds:
            notes.append(f"{tid} was not found in this run")
    looks = []
    for v in km["verify"]:
        found = next((tid for tid, f in finds.items() if f.verify is v), None)
        looks.append(dict(v, found=found, frame_id=(v.get("event") or {}).get("frame_id")))

    dips = run.events("dip_start")
    dip = None
    if dips:
        d0 = dips[0]
        drone = d0.get("drone", run.drones[0])
        bottom = next((e for e in run.events("dip_bottom", drone) if e["rt"] >= d0["rt"]), None)
        end = next((e for e in run.events("dip_end", drone) if e["rt"] >= d0["rt"]), None)
        dip = {"drone": drone, "start": d0["rt"], "bottom": bottom["rt"] if bottom else None,
               "end": end["rt"] if end else None, "at": d0.get("at"), "radius_m": d0.get("radius_m")}
    else:
        notes.append("no dips in this run")

    # the drone that spends longest over the fire front: the band round the front's fires in the search area
    fire_pass = None
    band = front_band(run.meta)
    if band is not None:
        poly = band
        best = None
        for d, tr in run.tracks.items():
            inside = points_in_polygon(tr.pos[:, :2], poly)
            if inside.any():
                # longest contiguous stretch inside
                runs_, start = [], None
                for k, flag in enumerate(inside):
                    if flag and start is None:
                        start = k
                    if (not flag or k == len(inside) - 1) and start is not None:
                        runs_.append((start, k))
                        start = None
                s, e = max(runs_, key=lambda x: tr.t[x[1]] - tr.t[x[0]])
                dur = tr.t[e] - tr.t[s]
                if best is None or dur > best[1]:
                    best = (d, dur, tr.t[s], tr.t[e])
        if best:
            fire_pass = {"drone": best[0], "start": float(best[2]), "end": float(best[3])}
            # the fire of the front it flies over most closely (the biggest of the near ones)
            tr = run.tracks[best[0]]
            span = (tr.t >= best[2]) & (tr.t <= best[3])
            near = []
            for f in run.meta.get("fires") or []:
                if not str(f.get("description", "")).startswith("front") or not span.any():
                    continue
                dist = np.hypot(tr.pos[span, 0] - f["ned"][0], tr.pos[span, 1] - f["ned"][1])
                k = int(np.argmin(dist))
                size = {"Large": 0, "Medium": 1}.get(str(f.get("asset", "")).rsplit("_", 1)[-1], 2)
                near.append((size, float(dist[k]), f, float(tr.t[span][k])))
            close = [x for x in near if x[1] <= 15.0] or near
            if close:
                _, dist_m, f, t_f = min(close, key=lambda x: (x[0], x[1]))
                fire_pass.update(fire=f["id"], fire_ned=[float(v) for v in f["ned"]], t_fire=t_f, fire_dist_m=dist_m)

    # the closest any drone comes (horizontally) to a hovering helicopter
    heli_pass = None
    for a in run.meta.get("aircraft") or []:
        for d, tr in run.tracks.items():
            dist = np.hypot(tr.pos[:, 0] - a["ned"][0], tr.pos[:, 1] - a["ned"][1])
            k = int(np.argmin(dist))
            if heli_pass is None or dist[k] < heli_pass["distance_m"]:
                heli_pass = {"aircraft": a["id"], "drone": d, "t": float(tr.t[k]), "distance_m": float(dist[k])}

    # a calm survey stretch for the chase shot: the drone with the longest straight lane
    chase = {"drone": run.drones[min(1, len(run.drones) - 1)], "start": takeoff + 40.0}
    paths = run.events("path_start")
    if paths:
        p = max(paths, key=lambda e: max((np.linalg.norm(np.subtract(a[:2], b[:2])) for a, b in
                                          zip(e["waypoints"], e["waypoints"][1:])), default=0))
        chase = {"drone": p.get("drone", run.drones[0]), "start": p["rt"] + 8.0}

    return Story(run=run, finds=finds, takeoff_rt=takeoff, end_rt=run.duration, landed_rt=km["landed"],
                 dip=dip, fire_pass=fire_pass, chase=chase, notes=notes, looks=looks, heli_pass=heli_pass)


def front_band(meta: Dict[str, Any], pad_e_m: float = 30.0, pad_n_m: float = 10.0) -> Optional[np.ndarray]:
    """The fire front as a box (NE polygon): its fires ("front..." in their description) inside the search
    area, padded. None without such fires. (Until 2026-12-10 the film took the fire's no-fly area.)"""
    area = np.asarray(meta["search_area"]["polygon_ne"], float)
    pts = [f["ned"][:2] for f in meta.get("fires") or [] if str(f.get("description", "")).startswith("front")]
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts):
        pts = pts[points_in_polygon(pts, area)]
    if not len(pts):
        return None
    lo, hi = pts.min(0) - (pad_n_m, pad_e_m), pts.max(0) + (pad_n_m, pad_e_m)
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
