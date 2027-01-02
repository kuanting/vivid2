"""The story shots of the disaster films ("The Road Is Cut": Landslide; "White Silence": Avalanche),
planned from real runs of the vlm stack (film.FILMS: one-run campaigns flown for the films).

Like ``golden_plan.py``: the drone flies its logged path (one key per film frame), people and clues
stand where the run placed them, and a shot that re-enacts part of the run maps run time [t0, t1]
onto its frames (``run_window``; faster than real time where the shot says so). Positions below are
NED metres on the run's map; ``Rig.at(n, e, agl)`` puts a point ``agl`` metres above the ground,
``Rig.alt(n, e, elev)`` at an absolute height (metres above the map origin, = -NED down).

The landslide film opens on the same crane twice: on LandslideBefore (the twin map before the slide;
its own plan ``landslide_before`` and film level) and on Landslide; the edit wipes from one to the other.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from demo_movie import planlib as pl
from demo_movie import ue_coords as uc
from demo_movie.golden_plan import Rig, drone_actor_keys
from demo_movie.story import Story

ANIM = {
    "wave2": "/Game/VIVID2/Targets/Anims/VIVID2_Wave_TwoArms_Anim",
    "wave1": "/Game/VIVID2/Targets/Anims/VIVID2_Wave_OneArm_Anim",
    "hurt": "/Game/MorbidMotions_Pack/Animations/anim_22",   # near-still loops (breathing, pain): Morbid Motions
    "sit": "/Game/MorbidMotions_Pack/Animations/anim_03_B",
}
WAVES = {"Waving": ANIM["wave2"], "WavingOneArm": ANIM["wave1"]}
MOVES = dict(WAVES, LyingHurt=ANIM["hurt"], Sitting=ANIM["sit"])  # poses whose clip plays in a shot
PROPS = pl.PROP_DEG_PER_FRAME
DRONE = "Drone1"
MAP_HALF_EXTENT_M = 488.0  # the maps are 1008 m square around the origin: keep the plate inside them

# film frames of the story shots (the edits in disaster_edit.py use these)
FRAMES = {
    "landslide": {"L01": 270, "L02": 120, "L03": 105, "L04": 105, "L05": 150, "L06": 195, "L07": 150,
                  "L08": 45, "L09": 150, "L10": 120, "L11": 90, "L12": 75, "MAP": 2},
    "avalanche": {"A01": 240, "A02": 105, "A03": 105, "A04": 105, "A05": 150, "A06": 165, "A07": 150,
                  "A08": 45, "A09": 150, "A10": 90, "A11": 120, "A12": 150, "A13": 75, "MAP": 2},
    # winter_plan.py, winter_edit.py
    "avalanche_winter": {"W01": 240, "W02": 90, "W03": 120, "W04": 180, "W05": 105, "W06": 90, "W07": 150, "W08": 165,
                         "W09": 150, "W10": 45, "W11": 150, "W12": 120, "W13": 120, "W14": 105, "W15": 120, "MAP": 2},
}


class Rig2(Rig):
    def alt(self, n: float, e: float, elev: float) -> List[float]:
        return list(uc.ned_to_ue_cm((n, e, -elev)))

    def body(self, ned: Sequence[float], up_m: float = 0.0) -> List[float]:
        """A point ``up_m`` above a recorded NED position (a person's pivot is at their feet)."""
        return list(uc.ned_to_ue_cm((ned[0], ned[1], ned[2] - up_m)))


class Shots:
    """Collects cameras and shots (one CineCamera per shot)."""

    def __init__(self, film: str, sun: Dict[str, Any]):
        self.frames, self.sun = FRAMES[film], sun
        self.cams: List[Dict[str, Any]] = []
        self.shots: List[Dict[str, Any]] = []

    def add(self, sid, cam_keys, focal, tracks=(), aperture=5.6, focus=None, exposure=None, **extra):
        name = f"Cam_{sid}"
        self.cams.append(pl.camera_actor(name, focal_mm=focal, aperture=aperture, focus_cm=focus, exposure=exposure,
                                         location=cam_keys["loc"][0], rotation=cam_keys["rot"][0]))
        s = {"id": sid, "frames": self.frames[sid], "sun": self.sun, "camera": {"actor": name, "transform": cam_keys},
             "tracks": list(tracks)}
        s.update(extra)
        self.shots.append(s)


def _people(meta) -> Dict[str, Dict[str, Any]]:
    return {t["id"]: t for t in meta["targets"]}


def pose_kind(asset: str) -> str:
    """'Waving', 'WavingOneArm', 'LyingSide', ... from VIVID2_Hiker_<Outfit>_<Pose>."""
    return asset.rsplit("_", 1)[-1]


def person_track(p: Dict[str, Any], n: int) -> Dict[str, Any]:
    """A person in a shot: waving people wave, and the hurt and the sitting breathe and stir (their benchmark
    pose is a still of the same clip; each loops seamlessly from its start)."""
    tr = {"actor": p["id"]}
    clip = MOVES.get(pose_kind(p["asset"]))
    if clip:
        tr["anims"] = [{"clip": clip, "start": 0, "end": n}]
    return tr


def flight(story: Story, t0: float, t1: float, n: int) -> Dict[str, Any]:
    return {"actor": DRONE, "transform": drone_actor_keys(story, DRONE, t0, t1, n), "props_deg_per_frame": PROPS}


MAP_EDGE_M = 496.0   # the maps' landscapes end at about +-500 m
MAP_RES = (3840, 2160)  # the plate is rendered large: the edit resamples it into an orthographic map


def ortho_rect(meta, margin_m: float = 30.0) -> Dict[str, float]:
    """The north-up orthographic map of the edit (1920 x 1080): fits the search area with ``margin_m``,
    kept over the map where it can be. {n0, e0, mpp} (centre and metres per pixel)."""
    poly = np.asarray(meta["search_area"]["polygon_ne"], float)
    lo, hi = poly.min(0) - margin_m, poly.max(0) + margin_m
    mpp = max((hi[1] - lo[1]) / 1920, (hi[0] - lo[0]) / 1080)
    c = (lo + hi) / 2
    half_e, half_n = 960 * mpp, 540 * mpp
    e0 = float(np.clip(c[1], -MAP_EDGE_M + half_e, MAP_EDGE_M - half_e)) if half_e < MAP_EDGE_M else 0.0
    n0 = float(np.clip(c[0], -MAP_EDGE_M + half_n, MAP_EDGE_M - half_n)) if half_n < MAP_EDGE_M else 0.0
    return {"n0": n0, "e0": e0, "mpp": float(mpp)}


def map_plate(meta, ground, clear_m: float = 450.0) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """A north-up nadir camera over the edit's orthographic map, ``clear_m`` above its highest ground, with a
    field of view that takes in every point of it, high or low (high ground near the camera projects
    further out). The edit reprojects the render through the terrain (disaster_shots.OrthoPlate)."""
    o = ortho_rect(meta)
    ns = o["n0"] + (np.linspace(-540, 540, 25)) * o["mpp"]
    es = o["e0"] + (np.linspace(-960, 960, 41)) * o["mpp"]
    nn, ee = np.meshgrid(ns, es, indexing="ij")
    clip = lambda x: np.clip(x, -MAP_EDGE_M, MAP_EDGE_M)
    downs = np.asarray(ground.model.down_at(clip(nn), clip(ee)), float)
    cam_down = float(downs.min()) - clear_m
    depth = downs - cam_down
    tan_h = float(np.max(np.abs(ee - o["e0"]) / depth)) * 1.03
    tan_v = float(np.max(np.abs(nn - o["n0"]) / depth)) * 1.03
    tan_h = max(tan_h, tan_v * 16 / 9)
    hfov = math.degrees(2 * math.atan(tan_h))
    eye = list(uc.ned_to_ue_cm((o["n0"], o["e0"], cam_down)))
    keys = pl.static_keys(eye, {"roll": 0.0, "pitch": -90.0, "yaw": 0.0})
    plate = {"n0": o["n0"], "e0": o["e0"], "cam_down": cam_down, "f_px": (1920 / 2) / tan_h,
             "focal": uc.hfov_to_focal_mm(hfov), "ortho": o, "res": list(MAP_RES)}
    return keys, plate


def match_cut(sh: Shots, sid: str, story: Story, frame_id: int):
    """The film camera exactly where the search camera was for a photo (the edit dissolves into it)."""
    rec = story.run.frame(frame_id)
    cam = uc.camera_from_frame(rec)
    sh.add(sid, pl.static_keys(cam["location"], cam["rotation"]), focal=cam["focal_mm"], aperture=16.0,
           match_frame=frame_id)


def chase(sh: Shots, sid: str, story: Story, t0: float, back: float = 9.0, up: float = 4.0):
    """Behind and above the drone, looking ahead and down past it (real time)."""
    n = sh.frames[sid]
    tr = story.run.tracks[DRONE]
    eyes, tgts, frames = [], [], list(range(0, n + 1, 6))
    for k in frames:
        p, q = tr.pose_at(t0 + k / 30.0)
        yawr = math.radians(uc.quat_ned_to_rotator(q)["yaw"])
        v = tr.pose_at(t0 + k / 30.0 + 0.5)[0] - tr.pose_at(t0 + k / 30.0 - 0.5)[0]
        h = math.atan2(v[1], v[0]) if np.linalg.norm(v[:2]) > 0.5 else yawr
        eyes.append(list(uc.ned_to_ue_cm((p[0] - back * math.cos(h), p[1] - back * math.sin(h), p[2] - up))))
        tgts.append(list(uc.ned_to_ue_cm((p[0] + 14 * math.cos(h), p[1] + 14 * math.sin(h), p[2] + 4.0))))
    sh.add(sid, pl.look_keys(frames, eyes, tgts, "auto"), focal=28.0, aperture=8.0,
           tracks=[flight(story, t0, t0 + n / 30.0, n)], run_window=[t0, t0 + n / 30.0])


def clear_view(rig: Rig2, eye: Sequence[float], target: Sequence[float], margin: float = 0.6,
               back_m: float = 700.0) -> Tuple[bool, bool]:
    """(the line eye -> target clears the ground by ``margin``, the ground is behind the target within
    ``back_m``: no sky or map edge behind the subject). NED metres."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = target - eye
    L = float(np.linalg.norm(d))
    for f in np.linspace(0.05, 0.92, 24):
        q = eye + d * f
        if rig.g.down(q[0], q[1]) - q[2] < margin:
            return False, False
    u = d / max(L, 1e-6)
    for s_ in np.arange(5.0, back_m, 10.0):
        q = target + u * s_
        if abs(q[0]) > MAP_HALF_EXTENT_M or abs(q[1]) > MAP_HALF_EXTENT_M:
            return True, False
        if rig.g.down(q[0], q[1]) <= q[2]:
            return True, True
    return True, False


def pick_eye(rig: Rig2, target: Sequence[float], dist: float, height: float, prefer_deg: float,
             also: Sequence[Sequence[float]] = (), min_agl: float = 1.5) -> Tuple[np.ndarray, float]:
    """A camera position ``dist`` metres from ``target`` (NED) at ``height`` metres above it, on the bearing
    nearest ``prefer_deg`` from which the target (and the points in ``also``) are in clear view with
    ground behind the target. Falls back to the clearest bearing."""
    best = None
    for k in range(72):
        off = (k + 1) // 2 * 5.0 * (1 if k % 2 else -1)
        b = math.radians(prefer_deg + off)
        en, ee = target[0] + dist * math.cos(b), target[1] + dist * math.sin(b)
        ed = target[2] - height
        if rig.g.down(en, ee) - ed < min_agl:
            continue
        eye = np.array([en, ee, ed])
        ok, ground_behind = clear_view(rig, eye, target)
        if not ok or not all(clear_view(rig, eye, q, back_m=0.0)[0] for q in also):
            continue
        if ground_behind:
            return eye, prefer_deg + off
        if best is None:
            best = (eye, prefer_deg + off)
    if best is None:
        raise ValueError(f"no clear camera position {dist} m from {list(map(float, target))}")
    return best


def drone_follow(sh: Shots, rig: Rig2, sid: str, story: Story, spot: Sequence[float], t0: float, t1: float,
                 person: Optional[Dict[str, Any]] = None, back: float = 9.0, up: float = 7.5, aim: float = 0.5,
                 orbit_deg: float = 0.0, focal: float = 20.0, extra_tracks=()):
    """A camera riding behind and above the drone during a closer look, looking down past it at the spot:
    the drone big in the foreground, the person (or what it went to see) below it coming closer.
    ``spot``: NED (down = the ground there if missing); ``orbit_deg``: swing around the drone over the shot;
    ``aim``: the look direction between the directions to the drone (0) and to the spot (1)."""
    n = sh.frames[sid]
    tr = story.run.tracks[DRONE]
    sn, se = spot[0], spot[1]
    g = rig.g.down(sn, se) if len(spot) < 3 else spot[2]
    target = np.array([sn, se, g - 0.8])
    p_start = tr.pose_at(t0 - 15.0)[0]
    frames, eyes, tgts = [], [], []
    b0 = None
    for k in range(9):
        t = t0 + (t1 - t0) * k / 8
        dp = tr.pose_at(t)[0]
        v = np.array([dp[0] - sn, dp[1] - se])
        if np.linalg.norm(v) >= 3.0:
            b0 = math.atan2(v[1], v[0])
        elif b0 is None:  # right above it from the start: the side it came from
            b0 = math.atan2(p_start[1] - se, p_start[0] - sn)
        # (right above it later: keep the last bearing; the side it came from can be behind, a whip pan)
        b = b0 + math.radians(orbit_deg * k / 8)
        eye = dp + np.array([back * math.cos(b), back * math.sin(b), -up])
        eye[2] = min(eye[2], rig.g.down(eye[0], eye[1]) - 2.0)
        ud = (dp - eye) / np.linalg.norm(dp - eye)
        ut = (target - eye) / np.linalg.norm(target - eye)
        look = (1 - aim) * ud + aim * ut
        frames.append(n * k / 8)
        eyes.append(list(uc.ned_to_ue_cm(eye)))
        tgts.append(list(uc.ned_to_ue_cm(eye + 10.0 * look / np.linalg.norm(look))))
    tracks = [flight(story, t0, t1, n)] + ([person_track(person, n)] if person else []) + list(extra_tracks)
    sh.add(sid, rig.look(frames, eyes, tgts), focal=focal, aperture=5.6, tracks=tracks, run_window=[t0, t1])


def pl_lerp(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def alongside(sh: Shots, rig: Rig2, sid: str, story: Story, t0: float, t1: float, side_deg: float = 90.0,
              dist: float = 12.0, up: float = 3.0, ahead: float = 3.0, focal: float = 30.0,
              look_ahead: float = 2.0, look_down: float = 2.5):
    """A camera flying beside the drone (``side_deg`` from its heading, ``dist`` metres off, ``up`` above),
    looking down past it at the slope (any speed)."""
    n = sh.frames[sid]
    tr = story.run.tracks[DRONE]
    frames, eyes, tgts = [], [], []
    for k in range(13):
        t = t0 + (t1 - t0) * k / 12
        p = tr.pose_at(t)[0]
        v = tr.pose_at(t + 1.5)[0] - tr.pose_at(t - 1.5)[0]
        h = math.atan2(v[1], v[0])
        s_ = h + math.radians(side_deg)
        eye = p + np.array([dist * math.cos(s_) - ahead * math.cos(h), dist * math.sin(s_) - ahead * math.sin(h), -up])
        eye[2] = min(eye[2], rig.g.down(eye[0], eye[1]) - 3.0)
        tgt = p + np.array([look_ahead * math.cos(h), look_ahead * math.sin(h), look_down])
        frames.append(n * k / 12)
        eyes.append(list(uc.ned_to_ue_cm(eye)))
        tgts.append(list(uc.ned_to_ue_cm(tgt)))
    sh.add(sid, rig.look(frames, eyes, tgts), focal=focal, aperture=8.0, tracks=[flight(story, t0, t1, n)],
           run_window=[t0, t1])


def lift_off(story: Story, rise_m: float = 0.3) -> float:
    """When the drone leaves the ground (it can sit on the pad for a while after the take-off command)."""
    tr = story.run.tracks[DRONE]
    z0 = tr.pose_at(story.takeoff_rt)[0][2]
    for t in np.arange(story.takeoff_rt, story.takeoff_rt + 120.0, 0.25):
        if tr.pose_at(float(t))[0][2] < z0 - rise_m:
            return float(t)
    return story.takeoff_rt


def takeoff(sh: Shots, rig: Rig2, sid: str, story: Story, eye_off: Tuple[float, float]):
    n = sh.frames[sid]
    t0 = lift_off(story) - 1.5
    pad = story.run.meta["start_ned"]
    eye = rig.at(pad[0] + eye_off[0], pad[1] + eye_off[1], 0.45)
    tr = story.run.tracks[DRONE]
    ks = [k / 6 for k in range(7)]
    tgts = [list(uc.ned_to_ue_cm(tr.pose_at(t0 + n / 30.0 * k)[0] + np.array([0.0, 0.0, -0.6 - 1.5 * k]))) for k in ks]
    sh.add(sid, rig.look([n * k for k in ks], [eye] * 7, tgts),
           focal=24.0, aperture=5.6, tracks=[flight(story, t0, t0 + n / 30.0, n)], run_window=[t0, t0 + n / 30.0])


def landing(sh: Shots, rig: Rig2, sid: str, story: Story, eye_off: Tuple[float, float]):
    n = sh.frames[sid]
    t1 = story.landed_rt.get(DRONE) or story.end_rt
    t0 = t1 - n / 30.0
    pad = story.run.meta["start_ned"]
    eye = rig.at(pad[0] + eye_off[0], pad[1] + eye_off[1], 1.0)
    sh.add(sid, rig.look([0, n], [eye, eye], [rig.at(pad[0], pad[1], 2.5), rig.at(pad[0], pad[1], 1.0)]),
           focal=35.0, aperture=5.6, tracks=[flight(story, t0, t1, n)], run_window=[t0, t1])


def finish(sh: Shots, rig: Rig2, sid: str, story: Story, eye_off: Tuple[float, float]):
    """The landing at home, if the drone flew home. A run with a link to the rescue team ends where its survey
    ends: no shot (the cut goes from the damage map to the scores)."""
    if story.landed_rt.get(DRONE):
        landing(sh, rig, sid, story, eye_off)


def _base(story: Story, map_name: str):
    meta = story.run.meta
    ground = pl.Ground(meta)
    rig = Rig2(ground)
    actors = pl.scene_actors(meta) + pl.clue_actors(meta)
    actors.append(pl.quad_actor(DRONE, uc.ned_to_ue_cm(meta["start_ned"]), [0, 0, 0]))
    return meta, ground, rig, None, actors


def _time_of_day(meta, default: str) -> str:
    """The run's clock time: a swept parameter, else the scenario file's environment."""
    tod = (meta.get("params") or {}).get("environment.time_of_day")
    if tod:
        return tod
    src = meta.get("scenario_source")
    if src and Path(src).exists():
        from vivid2.scenario import load_jsonc
        tod = (load_jsonc(src).get("environment") or {}).get("time_of_day")
    return tod or default


def pass_time(story: Story, at_ne: Sequence[float], heading_ne: Sequence[float], max_off_m: float = 6.0) -> float:
    """When the drone passes ``at_ne`` (NED north, east) flying along ``heading_ne`` on its survey (not during a
    closer look, which shifts the survey's clock from run to run). The lawnmower lanes are the same in every run
    of a scenario, so a shot anchored on a place keeps its framing."""
    tr = story.run.tracks[DRONE]
    busy = [(v["start"] - 3.0, v["end"] + 3.0) for v in story.looks]
    h = np.asarray(heading_ne, float) / np.linalg.norm(heading_ne)
    best, best_d = None, max_off_m
    for t in np.arange(story.takeoff_rt + 5.0, story.end_rt - 5.0, 0.25):
        t = float(t)
        if any(a <= t <= b for a, b in busy):
            continue
        p = tr.pose_at(t)[0]
        v = (tr.pose_at(t + 1.0)[0] - tr.pose_at(t - 1.0)[0])[:2]
        if np.linalg.norm(v) < 1.0 or float(v @ h) / np.linalg.norm(v) < 0.9:
            continue
        d = math.hypot(p[0] - at_ne[0], p[1] - at_ne[1])
        if d < best_d:
            best, best_d = t, d
    if best is None:
        raise ValueError(f"the drone never passes {list(at_ne)} heading {list(heading_ne)} on its survey")
    return best


def _find(story: Story, tid: str):
    f = story.finds.get(tid)
    if f is None:
        raise ValueError(f"{tid} is not found in this run: the film's shots need its closer look")
    return f


def _look(story: Story, frame_id: int) -> Dict[str, Any]:
    return next(v for v in story.looks if v.get("frame_id") == frame_id)


# -- "The Road Is Cut" (Landslide) ------------------------------------------------------------

def landslide_crane(rig: Rig2, n: int) -> Dict[str, Any]:
    """L01: from below the toe (south-east), rising, looking up the slope at the slide (the plateau behind)."""
    eyes = [rig.alt(-462, 476, 150.0), rig.alt(-440, 456, 205.0)]
    tgts = [rig.alt(-262, 330, 175.0), rig.alt(-252, 322, 180.0)]
    return rig.look([0, n], eyes, tgts)


LANDSLIDE_ORDER = ("Roof1", "Trapped1", "Driver1")  # whom the film follows first, when found


def landslide_subjects(story: Story) -> Dict[str, Any]:
    """Who Act III follows: the first and second people found, a confirmed sighting reported outside the
    tolerance (and the person it was), and a closer look that found nobody."""
    found = [t for t in LANDSLIDE_ORDER if t in story.finds] + [t for t in story.finds if t not in LANDSLIDE_ORDER]
    if not found:
        raise ValueError("nobody was found in this run: Act III needs a find")
    near = next((v for v in story.looks if v["found"] is None and v.get("confirmed")), None)
    near_target = None
    if near is not None:
        rep = next((r for r in story.run.reports() if r["rt"] >= near["start"] - 0.5), None)
        if rep is not None:
            near_target = min(story.run.meta["targets"],
                              key=lambda t: math.hypot(t["ned"][0] - rep["ned"][0], t["ned"][1] - rep["ned"][1]))["id"]
    # a closer look that found nobody: best one after a sighting of nothing (no person in that photo), not a
    # person the AI model placed in the wrong spot (2026-12-13: it saw the driver again, its point off the photo)
    empties = [v for v in story.looks if v["found"] is None and not v.get("confirmed")]
    empty = next((v for v in empties if not _people_in(story, v.get("frame_id"))), empties[0] if empties else None)
    return {"main": found[0], "second": found[1] if len(found) > 1 else None, "near": near,
            "near_target": near_target, "empty": empty,
            "empty_seen": _people_in(story, empty.get("frame_id")) if empty is not None else []}


def _people_in(story: Story, frame_id: Optional[int]) -> List[str]:
    """The people visible in a photo (its ground truth); every person when the photo is unknown."""
    try:
        rec = story.run.frame(frame_id)
    except KeyError:
        return [t["id"] for t in story.run.meta["targets"]]
    return [a["object_id"] for a in rec.get("gt", []) if a.get("visible_px", 0) > 0]


def landslide_plans(story: Story, before_meta: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(the Landslide plan, the LandslideBefore plan with the opening crane only)."""
    meta, ground, rig, _, actors = _base(story, "Landslide")
    sun = pl.sun_of(_time_of_day(meta, "2026-09-28 12:00:00"))
    sh = Shots("landslide", sun)
    F = sh.frames
    P = _people(meta)
    drv, roof, trap = P["Driver1"], P["Roof1"], P["Trapped1"]

    sh.add("L01", landslide_crane(rig, F["L01"]), focal=30.0, aperture=11.0)

    # L02 the driver beside his car at the debris front: from up the road (north-east), pushing in
    n = F["L02"]
    dn, de = drv["ned"][0], drv["ned"][1]
    eyes = [rig.at(dn + 9.0, de + 21.0, 1.7), rig.at(dn + 6.5, de + 14.5, 1.6)]
    tgts = [rig.body(drv["ned"], 1.2), rig.body(drv["ned"], 1.3)]
    sh.add("L02", rig.look([0, n], eyes, tgts), focal=45.0, aperture=4.0, focus=1600.0, tracks=[person_track(drv, n)])

    # L03 the resident on farmhouse B02's roof: level with her, from across the road (south-east), closing in
    n = F["L03"]
    chest = np.array(roof["ned"]) - np.array([0.0, 0.0, 1.0])
    e0, b0 = pick_eye(rig, chest, 24.0, 1.0, 140.0)
    e1 = chest + (e0 - chest) * (19.0 / 24.0) - np.array([0.0, 0.0, 2.0])
    eyes = [list(uc.ned_to_ue_cm(e0)), list(uc.ned_to_ue_cm(e1))]
    tgts = [rig.body(roof["ned"], 0.6), rig.body(roof["ned"], 0.9)]
    sh.add("L03", rig.look([0, n], eyes, tgts), focal=35.0, aperture=5.6, focus=2100.0, tracks=[person_track(roof, n)])

    # L04 the man trapped in the debris below the road: low, from downslope, pushing in
    n = F["L04"]
    tn, te = trap["ned"][0], trap["ned"][1]
    eyes = [rig.at(tn - 7.5, te + 7.0, 1.0), rig.at(tn - 5.2, te + 4.8, 1.0)]
    tgts = [rig.body(trap["ned"], 0.7), rig.body(trap["ned"], 0.8)]
    sh.add("L04", rig.look([0, n], eyes, tgts), focal=32.0, aperture=2.8, focus=800.0, tracks=[person_track(trap, n)])

    # L05 take-off from the road north-east of the slide (real time)
    takeoff(sh, rig, "L05", story, (-6.5, 2.4))

    # L06 terrain following: the drone comes down the deposit's east edge, 50 m above the slope, towards a
    # camera below the toe (4x real time; the steepest 30 s of the survey)
    t0 = pass_time(story, (-266.1, 444.9), (-1.0, 0.0))
    alongside(sh, rig, "L06", story, t0, t0 + 4 * F["L06"] / 30.0, side_deg=-70.0)

    # L07 chase along a lane over the scar and the debris (real time)
    chase(sh, "L07", story, pass_time(story, (-293.0, 377.8), (1.0, 0.0)))  # northwards up the slope over the debris

    # Act III follows the run: the first person found step by step (the resident on the roof if Claude found
    # her), a second find, and a confirmed sighting reported outside the tolerance (else an empty closer look)
    sub = landslide_subjects(story)
    main, second = sub["main"], sub["second"]
    # L08 match cut: the search photo in which Claude first saw the first person found
    f_main = _find(story, main)
    match_cut(sh, "L08", story, f_main.survey_frame)

    # L09 the closer look: the drone flies in along the line of sight and aims its camera (3.8x)
    v = f_main.verify
    t0 = next(e["rt"] for e in story.run.events("goto") if e["rt"] >= v["start"]) + 5.0
    drone_follow(sh, rig, "L09", story, P[main]["ned"], t0 - 2.0, v["end"] - 1.0, P[main])

    # L10 the second find: the end of its closer look, the drone hovering over the person (real time)
    if second:
        f2 = _find(story, second)
        t1 = f2.verify["end"] - 1.5
        drone_follow(sh, rig, "L10", story, P[second]["ned"], t1 - F["L10"] / 30.0, t1, P[second], back=8.0, up=4.0,
                     aim=0.5, orbit_deg=35.0)

    # L11 the near miss's closer look, or a closer look that found nobody (4x)
    look = sub["near"] or sub["empty"]
    if look is not None:
        near = sub["near_target"]
        spot = P[near]["ned"] if near else (look["candidate"][0], look["candidate"][1])
        t1 = look["end"] - 2.0
        drone_follow(sh, rig, "L11", story, spot, t1 - 4 * F["L11"] / 30.0, t1, P[near] if near else None)

    # L12 the landing back on the road, if the drone flew home
    finish(sh, rig, "L12", story, (11.0, -4.2))

    keys, plate = map_plate(meta, ground)
    sh.add("MAP", keys, focal=plate["focal"], aperture=16.0, map_plate=plate)

    plan = pl.plan_doc("landslide", actors + sh.cams, sh.shots, story_notes=story.notes,
                       level=pl.film_levels("Landslide"))

    # the twin map before the slide: the same crane, no people, no drone
    before = Shots("landslide", sun)
    before.add("L01", landslide_crane(rig, F["L01"]), focal=30.0, aperture=11.0)
    plan_b = pl.plan_doc("landslide_before", before.cams, before.shots, level=pl.film_levels("LandslideBefore"))
    return plan, plan_b


# -- "White Silence" (Avalanche) --------------------------------------------------------------

def avalanche_plan(story: Story) -> Dict[str, Any]:
    meta, ground, rig, _, actors = _base(story, "Avalanche")
    sun = pl.sun_of(_time_of_day(meta, "2026-04-25 10:00:00"))
    sh = Shots("avalanche", sun)
    F = sh.frames
    P = _people(meta)
    trap, inj, surv = P["Trapped1"], P["Injured1"], P["Survivor1"]
    clues = {c["id"]: c for c in meta.get("clues") or []}
    skis = clues.get("Skis1")

    # A01 from the valley floor west of the debris, rising, looking up the avalanche path to the crown
    n = F["A01"]
    eyes = [rig.alt(10, -478, 40.0), rig.alt(22, -452, 78.0)]
    tgts = [rig.alt(0, -140, 105.0), rig.alt(5, -110, 130.0)]
    sh.add("A01", rig.look([0, n], eyes, tgts), focal=32.0, aperture=11.0)

    # A02 on the debris: the orange skis in front, the bare track up to the crown behind (slow push)
    n = F["A02"]
    sn, se = (skis["ned"][0], skis["ned"][1]) if skis else (15.0, -205.0)
    eyes = [rig.at(sn - 0.8, se - 5.5, 1.5), rig.at(sn - 0.5, se - 4.0, 1.3)]
    tgts = [rig.at(sn + 1.0, se + 26.0, 1.0), rig.at(sn + 1.0, se + 26.0, 0.0)]
    sh.add("A02", rig.look([0, n], eyes, tgts), focal=22.0, aperture=8.0)

    # A03 the skier buried to the chest, one arm waving: low, three-quarter front, looking up-slope
    n = F["A03"]
    tn, te = trap["ned"][0], trap["ned"][1]
    eyes = [rig.at(tn + 3.0, te - 7.0, 1.0), rig.at(tn + 2.0, te - 5.2, 0.9)]
    tgts = [rig.body(trap["ned"], 0.9), rig.body(trap["ned"], 0.9)]
    sh.add("A03", rig.look([0, n], eyes, tgts), focal=35.0, aperture=2.8, focus=600.0, tracks=[person_track(trap, n)])

    # A04 the injured skier lying on the debris (standing height, slow push)
    n = F["A04"]
    jn, je = inj["ned"][0], inj["ned"][1]
    eyes = [rig.at(jn + 2.0, je - 7.5, 1.8), rig.at(jn + 1.5, je - 5.5, 1.6)]
    tgts = [rig.body(inj["ned"], 0.2), rig.body(inj["ned"], 0.2)]
    sh.add("A04", rig.look([0, n], eyes, tgts), focal=35.0, aperture=4.0, focus=600.0, tracks=[person_track(inj, n)])

    # A05 take-off from the valley floor near the hut, looking east at the slope
    takeoff(sh, rig, "A05", story, (-1.5, -6.5))

    # A06 terrain following: the drone climbs over the foot of the slope (4x, the steepest 30 s)
    # from behind and above, looking steeply down past the drone (no horizon: the map ends 400 m south)
    t0 = pass_time(story, (-89.6, -205.1), (-1.0, 0.0))
    alongside(sh, rig, "A06", story, t0, t0 + 4 * F["A06"] / 30.0, side_deg=180.0, dist=9.0, up=9.0, ahead=0.0,
              focal=24.0, look_ahead=10.0, look_down=12.0)

    # A07 chase over the debris (real time)
    chase(sh, "A07", story, pass_time(story, (-31.4, -272.2), (1.0, 0.0)))

    # A08 match cut: the search photo of Claude's first sighting of the injured skier
    f_inj = _find(story, "Injured1")
    match_cut(sh, "A08", story, f_inj.survey_frame)

    # A09 the closer look at the injured skier (the drone comes down to 13 m)
    v = f_inj.verify
    t0 = next(e["rt"] for e in story.run.events("goto") if e["rt"] >= v["start"]) + 1.0
    drone_follow(sh, rig, "A09", story, inj["ned"], t0 + 1.0, v["end"] - 1.0, inj)

    # A10 a closer look at an orange spot: the skis, not a person (5x)
    look = next((x for x in story.looks if x["found"] is None and skis is not None
                 and math.hypot(x["candidate"][0] - sn, x["candidate"][1] - se) < 8.0), None)
    if look is not None:
        t1 = look["end"] - 1.0
        drone_follow(sh, rig, "A10", story, skis["ned"], t1 - 4 * F["A10"] / 30.0, t1)

    # A11 the survivor found: the end of the closer look, over the drone's shoulder (real time)
    f_surv = _find(story, "Survivor1")
    t1 = f_surv.verify["end"] - 1.0
    drone_follow(sh, rig, "A11", story, surv["ned"], t1 - F["A11"] / 30.0, t1, surv, back=8.0, up=4.0, aim=0.5,
                 orbit_deg=35.0)

    # A12 the miss: riding behind the drone as it passes 50 m over the buried skier and flies on (real time)
    seen = [f for f in story.run.frames("Payload") if any(g["object_id"] == trap["id"] and g["visible_px"] > 0
                                                         for g in f.get("gt", []))]
    tmid = float(np.mean([f["rt"] for f in seen])) if seen else 276.0
    t0 = tmid - F["A12"] / 60.0
    drone_follow(sh, rig, "A12", story, trap["ned"], t0, t0 + F["A12"] / 30.0, trap, back=8.0, up=6.0, aim=0.55,
                 focal=35.0)

    # A13 the landing at the hut, if the drone flew home
    finish(sh, rig, "A13", story, (-3.0, -8.0))

    keys, plate = map_plate(meta, ground)
    sh.add("MAP", keys, focal=plate["focal"], aperture=16.0, map_plate=plate)
    return pl.plan_doc("avalanche", actors + sh.cams, sh.shots, story_notes=story.notes,
                       level=pl.film_levels("Avalanche"))
