"""The story shots of "White Silence" on the AvalancheWinter map (``--name avalanche_winter``): deep powder, and
people stuck in the snow as rescuers find them. Planned from a real run of the vlm stack on avalanche_sar_07
(film.FILMS), with the disaster films' tools (``disaster_plan.py``).

The cut follows the run: whom the AI model found first, whom it found next, and whom it missed, if anyone
(``subjects``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from demo_movie import planlib as pl
from demo_movie import ue_coords as uc
from demo_movie.disaster_plan import (Rig2, Shots, _base, _people, _time_of_day, alongside, chase, drone_follow,
                                      map_plate, match_cut, pass_time, person_track, takeoff)
from demo_movie.story import Story

# the cameras run over as the scenario's do (scene.exposure_ev): auto exposure alone makes snow mid-grey
SNOW_EXPOSURE = {"bias": 1.0}
# Deeper in the loose snow than in the run, for the film only: one boot's toe broke the surface, a black dot from above
SINK_M = {"Hole1": 0.06}

# whom the film follows first, when found: the people stuck in the snow before the one who got out
ORDER = ("Rider1", "Hole1", "Trapped1", "Survivor1")
# the shots of the finds after the first, and of the misses. W14 serves both: a third find leaves nobody to miss
FIND_SHOTS, MISS_SHOTS = ("W12", "W13", "W14"), ("W14", "W15")


class WinterShots(Shots):
    """Shots whose cameras expose for snow."""

    def add(self, sid, cam_keys, focal, tracks=(), aperture=5.6, focus=None, exposure=None, **extra):
        super().add(sid, cam_keys, focal, tracks, aperture, focus, exposure or SNOW_EXPOSURE, **extra)


def px_of(rec: Dict[str, Any], tid: str) -> int:
    return max([g.get("visible_px", 0) for g in rec.get("gt", []) if g["object_id"] == tid] or [0])


def subjects(story: Story) -> Dict[str, Any]:
    """Whom Act III follows: the people found (the first with its closer look), and those missed, the one the
    photos showed best first."""
    found = sorted(story.finds, key=lambda t: ORDER.index(t) if t in ORDER else len(ORDER))
    if not found:
        raise ValueError("nobody was found in this run: Act III needs a find")
    main = next((t for t in found if story.finds[t].verify), found[0])
    missed = [t["id"] for t in story.run.meta["targets"] if t["id"] not in story.finds]
    best = {t: max([px_of(f, t) for f in story.run.frames("Payload")] or [0]) for t in missed}
    return {"main": main, "others": [t for t in found if t != main], "missed": sorted(missed, key=lambda t: -best[t])}


def best_pass(story: Story, tid: str) -> float:
    """When the survey camera saw a person best (run seconds), outside the closer looks."""
    busy = [(v["start"], v["end"] or v["start"]) for v in story.looks]
    seen = [(px_of(f, tid), f["rt"]) for f in story.run.frames("Payload") if not any(a <= f["rt"] <= b for a, b in busy)]
    px, rt = max(seen)
    if not px:
        raise ValueError(f"{tid} is in no survey photo")
    return rt


def dropped_look(story: Story, tid: str, within_m: float = 8.0) -> Optional[Dict[str, Any]]:
    """The closer look at a person the run missed: the AI model saw something there, flew in, and did not confirm it."""
    p = story.target(tid)["ned"]
    return next((v for v in story.looks if v["found"] is None and not v.get("confirmed") and v.get("candidate")
                 and math.hypot(v["candidate"][0] - p[0], v["candidate"][1] - p[1]) <= within_m), None)


def polar(rig: Rig2, ned: Sequence[float], az_deg: float, dist: float, agl: float) -> List[float]:
    """An eye ``dist`` metres from a spot towards ``az_deg`` (from north, clockwise), ``agl`` above the snow there."""
    a = math.radians(az_deg)
    return rig.at(ned[0] + dist * math.cos(a), ned[1] + dist * math.sin(a), agl)


def snow_shots(sh: Shots, rig: Rig2, people: Dict[str, Dict[str, Any]], clues: Dict[str, Dict[str, Any]]) -> None:
    """Act I: the slope, the gear, and how each person is stuck. The winter sun stands in the south-south-east."""
    F = sh.frames
    # W01 from the trees on the valley floor, rising, looking up the avalanche path to the crown
    n = F["W01"]
    eyes = [rig.alt(10, -478, 30.0), rig.alt(22, -452, 74.0)]
    tgts = [rig.alt(0, -140, 92.0), rig.alt(5, -110, 126.0)]
    sh.add("W01", rig.look([0, n], eyes, tgts), focal=32.0, aperture=11.0)

    # W02 the skis on the debris, the bare track up to the crown behind (slow push)
    n = F["W02"]
    sn, se = clues["Skis1"]["ned"][:2]
    eyes = [rig.at(sn - 0.8, se - 5.5, 1.5), rig.at(sn - 0.5, se - 4.0, 1.3)]
    tgts = [rig.at(sn + 1.0, se + 26.0, 1.0), rig.at(sn + 1.0, se + 26.0, 0.0)]
    sh.add("W02", rig.look([0, n], eyes, tgts), focal=22.0, aperture=8.0)

    # W03 the snowboarder head down beside the spruce: legs and board, from the sunny side, the tree behind
    n = F["W03"]
    p = people["Rider1"]
    feet = rig.at(p["ned"][0], p["ned"][1], 0.35)
    eyes = [polar(rig, p["ned"], 150.0, 6.6, 1.25), polar(rig, p["ned"], 138.0, 4.6, 1.45)]
    sh.add("W03", rig.look([0, n], eyes, [feet, feet]), focal=35.0, aperture=4.0, focus=560.0, tracks=[person_track(p, n)])

    # W04 the hole: level over smooth snow nothing shows, then the camera rises and looks down into it
    n = F["W04"]
    p = people["Hole1"]
    az = float(p["yaw_deg"])  # from the side the person faces
    steps = [(0.0, 10.5, 0.85, 0.3), (0.3, 9.6, 1.0, 0.1), (0.65, 6.2, 3.6, -0.6), (1.0, 3.3, 5.0, -1.0)]
    eyes = [polar(rig, p["ned"], az, d, h) for _, d, h, _ in steps]
    tgts = [rig.at(p["ned"][0], p["ned"][1], t) for *_, t in steps]
    sh.add("W04", rig.look([n * k for k, *_ in steps], eyes, tgts), focal=30.0, aperture=8.0, tracks=[person_track(p, n)])

    # W05 the one buried to the waist in the debris, slumped on the snow: from downslope where they face, rising over
    # the rim of the pit that hides them from the side
    n = F["W05"]
    p = people["Trapped1"]
    aim = [rig.body(p["ned"], 0.3), rig.body(p["ned"], -0.2)]
    eyes = [polar(rig, p["ned"], 228.0, 5.2, 2.2), polar(rig, p["ned"], 240.0, 3.3, 3.3)]
    sh.add("W05", rig.look([0, n], eyes, aim), focal=35.0, aperture=4.0, focus=450.0, tracks=[person_track(p, n)])

    # W06 the one who got out, waving at the edge of the debris
    n = F["W06"]
    p = people["Survivor1"]
    eyes = [polar(rig, p["ned"], 38.0, 9.0, 1.5), polar(rig, p["ned"], 32.0, 7.4, 1.5)]
    chest = rig.body(p["ned"], 1.15)
    sh.add("W06", rig.look([0, n], eyes, [chest, chest]), focal=35.0, aperture=5.6, tracks=[person_track(p, n)])


def winter_plan(story: Story) -> Dict[str, Any]:
    meta, ground, rig, _, actors = _base(story, "AvalancheWinter")
    sh = WinterShots("avalanche_winter", pl.sun_of(_time_of_day(meta, "2026-01-17 10:30:00")))
    F, P = sh.frames, _people(meta)
    for act in actors:
        act["location"][2] -= 100.0 * SINK_M.get(act["name"], 0.0)
    clues = {c["id"]: c for c in meta.get("clues") or []}
    snow_shots(sh, rig, P, clues)

    # Act II: the take-off near the hut, the climb over the foot of the slope (4x), a lane over the debris
    takeoff(sh, rig, "W07", story, (-1.5, -6.5))
    t0 = pass_time(story, (-89.6, -205.1), (-1.0, 0.0))
    alongside(sh, rig, "W08", story, t0, t0 + 4 * F["W08"] / 30.0, side_deg=180.0, dist=9.0, up=9.0, ahead=0.0,
              focal=24.0, look_ahead=10.0, look_down=12.0)
    chase(sh, "W09", story, pass_time(story, (-31.4, -272.2), (1.0, 0.0)))

    # Act III: the first person found, step by step
    sub = subjects(story)
    f = story.finds[sub["main"]]
    match_cut(sh, "W10", story, f.survey_frame)
    if f.verify:
        t0 = next(e["rt"] for e in story.run.events("goto") if e["rt"] >= f.verify["start"]) + 1.0
        drone_follow(sh, rig, "W11", story, P[sub["main"]]["ned"], t0 + 1.0, f.verify["end"] - 1.0, P[sub["main"]])
    # the next finds: the end of their closer looks, over the drone's shoulder (real time)
    for sid, tid in zip(FIND_SHOTS, sub["others"]):
        v = story.finds[tid].verify
        if v:
            t1 = v["end"] - 1.0
            drone_follow(sh, rig, sid, story, P[tid]["ned"], t1 - F[sid] / 30.0, t1, P[tid], back=8.0, up=4.0, aim=0.5,
                         orbit_deg=35.0)
    # the misses: the closer look that did not confirm them, or behind the drone as it passes 50 m over them and
    # flies on (real time)
    for sid, tid in zip(MISS_SHOTS, sub["missed"]):
        look = dropped_look(story, tid)
        if look:
            t0 = next(e["rt"] for e in story.run.events("goto") if e["rt"] >= look["start"]) + 2.0
            drone_follow(sh, rig, sid, story, P[tid]["ned"], t0, look["end"] - 1.0, P[tid])
            continue
        t0 = best_pass(story, tid) - F[sid] / 60.0
        drone_follow(sh, rig, sid, story, P[tid]["ned"], t0, t0 + F[sid] / 30.0, P[tid], back=8.0, up=6.0, aim=0.55, focal=35.0)

    keys, plate = map_plate(meta, ground)
    sh.add("MAP", keys, focal=plate["focal"], aperture=16.0, map_plate=plate)
    return pl.plan_doc("avalanche_winter", actors + sh.cams, sh.shots, story_notes=story.notes,
                       level=pl.film_levels("AvalancheWinter"))


def people_probe(story: Story, hold: int = 6) -> Dict[str, Any]:
    """A plan with the Act I shots only (``plan --probe``): to judge the cameras before the rest is planned."""
    meta, _, rig, _, actors = _base(story, "AvalancheWinter")
    sh = WinterShots("avalanche_winter", pl.sun_of(_time_of_day(meta, "2026-01-17 10:30:00")))
    snow_shots(sh, rig, _people(meta), {c["id"]: c for c in meta.get("clues") or []})
    return pl.plan_doc("avalanche_winter_probe", actors + sh.cams, sh.shots, level=pl.film_levels("AvalancheWinter"))
