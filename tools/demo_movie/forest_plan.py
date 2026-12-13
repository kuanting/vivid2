"""The story shots of "Under the Canopy" (ForestTaiwan), planned from a real run of the AI pilot
(``film.FILMS["forest"]``: the agent ``ai_pilot`` with the AI model planning its own routes and heights and
deciding every closer look; forest_trail_03 in campaign ``films_v3_forest``, as in ``forest_sar_v0.3``).

Built like the disaster films (``disaster_plan.py``): the drone flies its logged path (one key per film
frame), people and decoys stand where the run placed them, and a shot that re-enacts part of the run maps
run time [t0, t1] onto its frames. Closer looks are found from the run's events, not fixed times.

The forest hides people from the ground as well as from the air, so the cameras on the people were chosen
from test renders of candidate positions around each of them (``probe_plan``; ``film.py plan --name
forest --probe``): ``PEOPLE_CAMS`` keeps the chosen ones.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from demo_movie import planlib as pl
from demo_movie import ue_coords as uc
from demo_movie.disaster_plan import (DRONE, Rig2, Shots, chase, drone_follow, map_plate, match_cut, pass_time,
                                      person_track, takeoff)
from demo_movie.run_data import gt_box
from demo_movie.story import Story

FRAMES = {"forest": {"T01": 240, "T02": 105, "T03": 105, "T04": 120, "T05": 150, "T06": 150, "T07": 45,
                     "T08": 150, "T09": 120, "T10": 90, "T11": 150, "T12": 150, "MAP": 2}}

# the cameras on the people: (bearing from the person in degrees from north, distance m, eye height above the
# ground at the eye m, aim height above the person's feet m, focal mm), chosen from the probe renders
PEOPLE_CAMS: Dict[str, Tuple[float, float, float, float, float]] = {
    "Hiker1": (270.0, 8.0, 2.0, 1.1, 35.0),   # waving, facing the camera, bamboo in front
    "Hiker3": (110.0, 7.0, 1.6, 0.5, 35.0),   # sitting in the clearing, a bamboo thicket behind (forest_trail_03)
    "Hiker2": (240.0, 7.0, 1.6, 0.25, 35.0),  # lying hurt at the crown's edge, seen from the feet (forest_trail_03)
}
# forest_trail_01 (the 2026-12-03 film) had Hiker3 standing, camera (240, 8, 2.0, 1.0), and Hiker2 crouching,
# (300, 8, 1.8, 0.6)
INTRO = ("Hiker1", "Hiker3", "Hiker2")  # the order the film introduces the party in
LAUNCH_CAM = (30.0, 7.0)  # the take-off, seen from this bearing (deg) and distance (m) off the pad


class FShots(Shots):
    def __init__(self, frames: Dict[str, int], sun: Dict[str, Any]):
        self.frames, self.sun = frames, sun
        self.cams: List[Dict[str, Any]] = []
        self.shots: List[Dict[str, Any]] = []


def time_of_day(meta: Dict[str, Any], default: str) -> str:
    """The run's clock time: a swept environment (whole or one key), else the scenario file's."""
    params = meta.get("params") or {}
    tod = params.get("environment.time_of_day") or (params.get("environment") or {}).get("time_of_day")
    if tod:
        return tod
    src = meta.get("scenario_source")
    if src and Path(src).exists():
        from vivid2.scenario import load_jsonc
        tod = (load_jsonc(src).get("environment") or {}).get("time_of_day")
    return tod or default


def person_eye(rig: Rig2, p: Dict[str, Any], bearing: float, dist: float, eye_h: float) -> np.ndarray:
    """NED eye ``dist`` m from a person on ``bearing``, ``eye_h`` m above the ground there."""
    b = math.radians(bearing)
    n, e = p["ned"][0] + dist * math.cos(b), p["ned"][1] + dist * math.sin(b)
    return np.array([n, e, rig.g.down(n, e) - eye_h])


def person_shot(sh: Shots, rig: Rig2, sid: str, p: Dict[str, Any], cam: Sequence[float], push: float = 0.2):
    """A slow push in on a person from the chosen camera (``PEOPLE_CAMS``)."""
    bearing, dist, eye_h, aim_h, focal = cam
    n = sh.frames[sid]
    e0 = person_eye(rig, p, bearing, dist, eye_h)
    e1 = person_eye(rig, p, bearing, dist * (1.0 - push), eye_h * (1.0 - 0.5 * push))
    tgt = list(rig.body(p["ned"], aim_h))
    sh.add(sid, rig.look([0, n], [list(uc.ned_to_ue_cm(e0)), list(uc.ned_to_ue_cm(e1))], [tgt, tgt]), focal=focal,
           aperture=4.0, focus=dist * 100.0 * (1.0 - push / 2), tracks=[person_track(p, n)])


def crane(rig: Rig2, n: int) -> Dict[str, Any]:
    """T01: over the main trail south of the launch clearing, rising and pulling back, looking north at the
    clearing and the forest around it (steeply enough that the map's edge stays out of the frame)."""
    eyes = [rig.at(-85.0, -12.0, 60.0), rig.at(-125.0, -20.0, 100.0)]
    tgts = [rig.at(0.0, -5.0, 0.0), rig.at(5.0, -5.0, 0.0)]
    return rig.look([0, n], eyes, tgts)


def look_of(story: Story, frame_id: int) -> Dict[str, Any]:
    return next(v for v in story.looks if v.get("frame_id") == frame_id)


def first_goto(story: Story, t: float) -> float:
    return next(e["rt"] for e in story.run.events("goto") if e["rt"] >= t)


def forest_plan(story: Story, film: Dict[str, Any]) -> Dict[str, Any]:
    """``film``: the film's beats in this run (``forest_beats``)."""
    run, meta = story.run, story.run.meta
    ground = pl.Ground(meta)
    rig = Rig2(ground)
    actors = pl.scene_actors(meta, fires=False)
    actors.append(pl.quad_actor(DRONE, uc.ned_to_ue_cm(meta["start_ned"]), [0, 0, 0]))
    sun = pl.sun_of(time_of_day(meta, "2026-09-28 10:30:00"))
    sh = FShots(FRAMES["forest"], sun)
    F = sh.frames
    P = {t["id"]: t for t in meta["targets"]}
    D = {d["id"]: d for d in meta.get("distractors") or []}

    sh.add("T01", crane(rig, F["T01"]), focal=24.0, aperture=11.0)
    # the three hikers where the run placed them, in the order the film introduces them
    for sid, tid in zip(("T02", "T03", "T04"), film["intro"]):
        person_shot(sh, rig, sid, P[tid], PEOPLE_CAMS[tid])

    # T05 the take-off from the launch clearing (real time)
    b, d = LAUNCH_CAM
    takeoff(sh, rig, "T05", story, (d * math.cos(math.radians(b)), d * math.sin(math.radians(b))))

    # T06 chase along a lane of its first route, 60 m up (real time)
    chase(sh, "T06", story, film["chase_t"], back=10.0, up=5.0)

    # T07 match cut: the search photo in which the AI model first saw the first person it found
    v1 = look_of(story, film["first_sighting"])
    match_cut(sh, "T07", story, film["first_sighting"])

    # T08 the closer look at the first person found: down along the line of sight
    t0 = first_goto(story, v1["start"]) + 1.0
    drone_follow(sh, rig, "T08", story, P[film["first"]]["ned"], t0, v1["end"] - 1.0, P[film["first"]])

    # T09 the second person found: the end of its closer look, over the drone's shoulder (real time); with one
    # find, the drone passing over the second person it missed, as T11
    if film["second"]:
        v2 = look_of(story, film["second_sighting"])
        t1 = v2["end"] - 1.0
        drone_follow(sh, rig, "T09", story, P[film["second"]]["ned"], t1 - F["T09"] / 30.0, t1, P[film["second"]],
                     back=8.0, up=4.0, aim=0.5, orbit_deg=35.0)
    elif len(film["missed"]) > 1:
        miss_pass(sh, rig, "T09", story, P[film["missed"][1]], film["miss_t"][film["missed"][1]])

    # T10 a closer look at a red speck: a backpack (4x)
    vd = look_of(story, film["dismissed"])
    spot = D.get(film.get("dismissed_decoy") or "", {}).get("ned") or vd["candidate"]
    t1 = vd["end"] - 1.0
    drone_follow(sh, rig, "T10", story, spot, t1 - 4 * F["T10"] / 30.0, t1)

    # T11 the miss: riding behind the drone as it passes over the (first) hiker it missed (real time)
    miss_pass(sh, rig, "T11", story, P[film["missed"][0]], film["miss_t"][film["missed"][0]])

    # T12 the last closer look (4x), up to its end (or the mission's, if the AI model ended it there)
    vl = look_of(story, film["last"])
    spot = D.get(film.get("last_decoy") or "", {}).get("ned") or vl["candidate"]
    t1 = min(story.end_rt, (vl["end"] or story.end_rt) + 1.0)
    drone_follow(sh, rig, "T12", story, spot, t1 - 4 * F["T12"] / 30.0, t1, orbit_deg=25.0)

    keys, plate = map_plate(meta, ground)
    sh.add("MAP", keys, focal=plate["focal"], aperture=16.0, map_plate=plate)
    return pl.plan_doc("forest", actors + sh.cams, sh.shots, story_notes=story.notes,
                       level=pl.film_levels(meta.get("map") or "ForestTaiwan"))


def miss_pass(sh: Shots, rig: Rig2, sid: str, story: Story, p: Dict[str, Any], tm: float) -> None:
    """Riding behind the drone as it passes over a person it missed, around run time ``tm`` (real time)."""
    n = sh.frames[sid]
    drone_follow(sh, rig, sid, story, p["ned"], tm - n / 60.0, tm + n / 60.0, p, back=8.0, up=6.0, aim=0.55, focal=35.0)


def nearest(items: Sequence[Dict[str, Any]], ne: Sequence[float], within: float) -> Optional[str]:
    best = min(items, key=lambda x: math.hypot(x["ned"][0] - ne[0], x["ned"][1] - ne[1]), default=None)
    if best is None or math.hypot(best["ned"][0] - ne[0], best["ned"][1] - ne[1]) > within:
        return None
    return best["id"]


def described_point(desc: str, rec: Dict[str, Any], box: Sequence[float], pad: float = 30.0) -> Optional[List[float]]:
    """A point the AI model named in its own words ("a shape near (775,253)", in its 0-1000 image coordinates)
    that falls on ``box`` (frame pixels), as frame pixels; else None."""
    import re
    for m in re.finditer(r"\((\d{1,4})\s*,\s*(\d{1,4})(?:\s*px)?\)", desc or ""):
        u, v = int(m.group(1)) / 1000.0 * rec["width"], int(m.group(2)) / 1000.0 * rec["height"]
        if box[0] - pad <= u <= box[2] + pad and box[1] - pad <= v <= box[3] + pad:
            return [u, v]
    return None


def described_as(desc: str, rec: Dict[str, Any], point: Sequence[float], tol: float = 2.0) -> Optional[str]:
    """What the AI model took the shape at ``point`` (frame pixels, from ``described_point``) for, if its words say:
    "small grey objects near (523,697) and (210,466) look like rocks" -> "rock"; else None."""
    import re
    pat = r"\((\d{1,4})\s*,\s*(\d{1,4})(?:\s*px)?\)"
    desc = desc or ""
    flat = re.sub(pat, lambda m: "(" + "x" * (len(m.group(0)) - 2) + ")", desc)  # no commas inside coordinates
    for m in re.finditer(pat, desc):
        u, v = int(m.group(1)) / 1000.0 * rec["width"], int(m.group(2)) / 1000.0 * rec["height"]
        if abs(u - point[0]) > tol or abs(v - point[1]) > tol:
            continue
        start = max(flat.rfind(d, 0, m.start()) for d in ";.,") + 1
        ends = [k for k in (flat.find(d, m.end()) for d in ";.,") if k >= 0]
        clause = flat[start:min(ends) if ends else len(flat)]
        k = re.search(r"\blooks? like (?:a |an )?([a-z]+)", clause)
        if k:
            w = k.group(1)
            return w[:-1] if w.endswith("s") and not w.endswith("ss") else w
    return None


def miss_photos(story: Story, tid: str) -> List[Tuple[Dict[str, Any], Optional[List[float]]]]:
    """The search photos of a missed person to show: those in which the AI model described a shape where they
    are (with that point), in run order; if there are none, the photo showing them best (no point)."""
    run = story.run
    words = {d.get("frame_id"): (d.get("output") or {}) for d in run.log["decisions"]}
    described, best, best_px = [], None, 0
    for f in run.frames("Payload"):
        g = next((g for g in f.get("gt", []) if g["object_id"] == tid and g.get("visible_px", 0) > 0), None)
        if g is None:
            continue
        pt = described_point(words.get(f["frame_id"], {}).get("description", ""), f, gt_box(g))
        if pt is not None:
            described.append((f, pt))
        if g["visible_px"] > best_px:
            best, best_px = f, g["visible_px"]
    if best is None:
        raise ValueError(f"{tid} is in none of the run's photos")
    return described or [(best, None)]


def calm_time(story: Story, until: float, dur: float = 5.0, margin: float = 3.0) -> float:
    """A run time on the survey (not in a closer look or the flight back from one) before ``until`` from which
    the drone flies straight on for ``dur`` seconds (a lane, no turn): the one nearest the middle of the
    longest calm stretch that has one."""
    run = story.run
    tr = run.tracks[run.drones[0]]
    rejoins = run.events("rejoin_end")
    busy = []
    for v in story.looks:
        back = next((e["rt"] for e in rejoins if e["rt"] >= (v["end"] or v["start"])), v["end"] or v["start"])
        busy.append((v["start"] - margin, back + margin))
    t, gaps = run.events("path_start")[0]["rt"] + 15.0, []
    for a, b in sorted(busy) + [(until, until)]:
        if a > t:
            gaps.append((t, min(a, until)))
        t = max(t, b)

    def straight(t0: float) -> bool:
        ts = np.arange(t0 - 1.0, t0 + dur + 1.0, 0.5)
        v = np.array([(tr.pose_at(float(x) + 0.5)[0] - tr.pose_at(float(x) - 0.5)[0])[:2] for x in ts])
        if np.linalg.norm(v, axis=1).min() < 3.0:
            return False
        h = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
        return float(np.ptp(h)) < math.radians(6.0)

    for a, b in sorted(gaps, key=lambda g: g[0] - g[1]):
        mid = (a + b) / 2
        ok = [float(x) for x in np.arange(a, b - dur, 0.5) if straight(float(x))]
        if ok:
            return min(ok, key=lambda x: abs(x + dur / 2 - mid))
    a, b = max(gaps, key=lambda g: g[1] - g[0])
    return a + 0.3 * (b - a)


def forest_beats(story: Story) -> Dict[str, Any]:
    """What the film follows in this run: the people found (in the order found: one or two), the people missed
    (in the order its photos first show them) and the photos of them the film shows (``miss_photos``), a
    dismissed closer look at a decoy (the first), the last closer look, and a calm stretch of the first route
    for the chase."""
    run = story.run
    found = sorted(story.finds, key=lambda t: story.finds[t].report_rt)
    if not found:
        raise ValueError("the film follows a find; this run found no one")
    photos = {t["id"]: miss_photos(story, t["id"]) for t in run.meta["targets"] if t["id"] not in story.finds}
    if not photos:
        raise ValueError("the film follows a person the run missed; this run found everyone")
    missed = sorted(photos, key=lambda t: photos[t][0][0]["rt"])
    decoys = run.meta.get("distractors") or []
    empty = [v for v in story.looks if v["found"] is None and not v.get("confirmed")]
    if len(empty) < 2:
        raise ValueError("the film needs two dismissed closer looks")
    plans = [run.rt(p["t"]) for p in run.log["plans"]]
    second = found[1] if len(found) > 1 else None
    return {"intro": list(INTRO), "first": found[0], "second": second, "missed": missed,
            "first_sighting": story.finds[found[0]].survey_frame,
            "second_sighting": story.finds[second].survey_frame if second else None,
            "dismissed": empty[0]["frame_id"], "dismissed_decoy": nearest(decoys, empty[0]["candidate"], 5.0),
            "last": story.looks[-1]["frame_id"], "last_decoy": nearest(decoys, story.looks[-1]["candidate"], 5.0),
            "miss_frames": {t: [[f["frame_id"], pt] for f, pt in photos[t]] for t in missed},
            "miss_t": {t: float(photos[t][0][0]["rt"]) for t in missed},
            "chase_t": float(calm_time(story, plans[1] if len(plans) > 1 else story.end_rt))}


# -- choosing the cameras on the people ---------------------------------------------------------------

def probe_plan(story: Story, hold: int = 6, bearings: Sequence[float] = tuple(range(0, 360, 30)),
               setups: Sequence[Tuple[float, float, float]] = ((8.0, 2.0, 1.0), (12.0, 5.0, 0.8))) -> Dict[str, Any]:
    """One shot (PROBE) that holds each candidate camera for ``hold`` frames: every person (and the launch
    pad) from every bearing at every (distance, eye height, aim height). ``probe_index`` lists them."""
    meta = story.run.meta
    rig = Rig2(pl.Ground(meta))
    actors = pl.scene_actors(meta, fires=False)
    actors.append(pl.quad_actor(DRONE, uc.ned_to_ue_cm(meta["start_ned"]), [0, 0, 0]))
    subjects = [dict(t) for t in meta["targets"]] + [{"id": "Launch", "ned": meta["start_ned"], "asset": ""}]
    frames, eyes, tgts, index = [], [], [], []
    for p in subjects:
        for dist, eye_h, aim_h in setups:
            for b in bearings:
                eye = person_eye(rig, p, b, dist, eye_h)
                k = len(index) * hold
                for f in (k, k + hold - 1):
                    frames.append(f)
                    eyes.append(list(uc.ned_to_ue_cm(eye)))
                    tgts.append(rig.body(p["ned"], aim_h))
                index.append({"subject": p["id"], "bearing": b, "dist": dist, "eye_h": eye_h, "frame": k + hold - 1})
    n = len(index) * hold
    keys = pl.look_keys(frames, eyes, tgts, "constant")
    sh = FShots({"PROBE": n}, pl.sun_of(time_of_day(meta, "2026-09-28 10:30:00")))
    sh.add("PROBE", keys, focal=35.0, aperture=8.0,
           tracks=[person_track(t, n) for t in meta["targets"]])
    return pl.plan_doc("forest_probe", actors + sh.cams, sh.shots, probe_index=index,
                       level=pl.film_levels(meta.get("map") or "ForestTaiwan"))
