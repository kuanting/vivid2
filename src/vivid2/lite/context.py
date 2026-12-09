"""Run a VIVID 2 agent on VIVID 2 Lite: develop a closed-loop search agent on a laptop or a Kaggle CPU, then fly
the same code in VIVID 2 (the course fly-off).

    from vivid2.lite.context import LiteWorld, run_agent
    world = LiteWorld(mission, rasters)                      # a Lite mission (vivid2.lite.core.Mission)
    agent = MyAgent(perception=world.sensor_perception())    # in VIVID 2: your ONNX detector instead
    result = run_agent(agent, world)                         # {"score", "found", "false_alarms", ...}

The agent is a ``vivid2.stack.base.Agent``: its ``run(ctx)`` gets a ``MissionContext`` with the mission
(``ctx.mission``, a ``MissionSpec``), a controller (``ctx.controller``: takeoff, fly_path, goto, turn_to, hover,
return_and_land), photos (``ctx.get_frame``), the gimbal (``ctx.point_camera``), its pose, the clock and
``ctx.report_target``. Lite keeps VIVID 2's rules where it can:

- mission time only moves when the agent waits for it (``ctx.sleep``, a blocking ``goto``/``turn_to``, a
  photo, ``ctx.think``), as in VIVID 2, where the simulator pauses while a photo is taken;
- the drone is Lite's quadrotor under Lite's default gains (VIVID 2 uses Project AirSim's controller);
- photos have no pixels: ``sensor_perception()`` stands in for a detector, from Lite's sensor model (who is in
  the photo and how many pixels they cover) with misses, noisy scores and a few false alarms;
- there is no depth image: put detections on the ground with ``ctx.mission.terrain`` (the coarse 20 m terrain
  a VIVID 2 stack also gets), e.g. ``vivid2.stack.reference.agents.geolocate(frame, u, v, ground, terrain)``;
- scoring is VIVID 2's mission score: each person reported within 10 m counts 1 - 0.5 t_report / T_limit,
  minus 10 per false alarm; plus Lite's rules: a crash halves it and ends the mission, and no-fly / geofence /
  height-ceiling time costs the same as in the planning competition. The mission ends when everyone has been
  reported (a link to the control team, as in VIVID 2), at the time limit, on a crash, or when ``run`` returns.
"""
from __future__ import annotations

import asyncio
import dataclasses
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.cameras import GIMBAL_SETTLE_S, GimbalState, clamp_gimbal, slew_time_s
from vivid2.geo import rpy_to_quat
from vivid2.lite.core import (CEILING_PENALTY_PER_S, CRASH_FACTOR, DT, GEOFENCE_PENALTY_PER_S, NO_FLY_PENALTY_PER_S,
                              TIME_WEIGHT, Airframe, Camera, Flight, Gains, Mission, Rasters, SensorParams,
                              WaypointFollower, rot_cam)
from vivid2.stack.base import (Agent, Controller, Detection, Frame, MissionContext, MissionSpec, Perception,
                               TargetReport)
from vivid2.terrain import TerrainModel

MATCH_M = 10.0  # VIVID 2's localization tolerance
FALSE_ALARM_POINTS = 10.0  # VIVID 2's mission score
CAPTURE_S = 0.25  # mission time a photo takes (one capture step, as in VIVID 2)
COARSE_TERRAIN_M = 20.0  # the terrain a stack gets: bare ground on a 20 m grid, no trees (as in VIVID 2)


def coarse_terrain(rasters: Rasters, cell_m: float = COARSE_TERRAIN_M) -> TerrainModel:
    """The map's bare ground on a ``cell_m`` grid (no trees, no houses), like VIVID 2's public DEM."""
    nn, ne = rasters.ground_down.shape
    step = max(1, int(round(cell_m / rasters.cell_m)))
    down = rasters.ground_down[::step, ::step].astype(float)
    return TerrainModel(down=down, n0=rasters.n0, e0=rasters.e0, cell_m=rasters.cell_m * step,
                        source=f"lite:{rasters.name}:{cell_m:g}m")


def lite_mission_spec(m: Mission, rasters: Rasters, camera: Camera, altitude_m: float = 50.0) -> MissionSpec:
    """What the agent may know about a Lite mission, as a VIVID 2 MissionSpec (no people, no seed)."""
    home_down = float(rasters.ground(*m.home_ne))
    zones = [{"polygon_ne": [list(map(float, p)) for p in z.polygon_ne],
              **({"closed": True} if z.ceiling_agl_m >= 1e8 else {"ceiling_agl_m": float(z.ceiling_agl_m)})}
             for z in m.no_fly]
    cam = {"width": camera.width, "height": camera.height, "fov_deg": camera.fov_deg}
    return MissionSpec(
        mission=f"lite:{m.map}", brief=str(m.conditions.get("story", "Find the missing people.")),
        search_polygon_ne=[list(map(float, p)) for p in m.area_ne], altitude_m=altitude_m, ground_down_m=home_down,
        start_ned=[float(m.home_ne[0]), float(m.home_ne[1]), home_down - 1.0], max_speed_mps=15.0,
        timeout_s=float(m.time_limit_s), expected_targets=int(m.n_people), geofence_margin_m=m.geofence_margin_m,
        camera=cam, cameras={"Payload": {**cam, "role": "search",
                                         "gimbal": {"tilt_range_deg": [-90.0, 10.0], "pan_range_deg": [-180.0, 180.0],
                                                    "fov_range_deg": [8.0, camera.fov_deg],
                                                    "slew_dps": camera.slew_dps}}},
        terrain=coarse_terrain(rasters), no_fly_zones=zones or None, control_link=True,
        altitude_ref="terrain")  # every Lite map has relief: altitude_m is above the ground under the drone


class _Hold:
    """Hold a point (the reference for hover, and between commands)."""

    def __init__(self, p):
        self.p = np.asarray(p, float)

    def update(self, _p, _dt):
        return self.p, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def done(self, _p, _v) -> bool:
        return True


class LiteController(Controller):
    """VIVID 2's Controller on Lite's drone. ``fly_path`` returns at once; the others wait until done."""

    name = "lite"

    def __init__(self, world: "LiteWorld"):
        self.w = world

    def _set(self, follower, heading: Any = "hold") -> None:
        drone = self.w.flight.drone
        if heading == "travel":
            drone.yaw_hold = None
        elif heading == "hold":
            drone.yaw_hold = drone.yaw if drone.yaw_hold is None else drone.yaw_hold
        elif heading is not None:
            drone.yaw_hold = float(heading)
        self.w.follower = follower

    def _path(self, waypoints: Sequence[Sequence[float]], speed: float):
        hd = self.w.flight.home_down
        speed = float(min(max(speed, 0.5), 15.0))
        pts = np.array([[w[0], w[1], hd - w[2], speed, -90.0, 0.0] for w in waypoints], float)
        return WaypointFollower(self.w.flight.drone.p, pts, hd)

    async def _wait(self, done: Callable[[], bool], timeout_s: float) -> None:
        end = self.w.t + timeout_s
        while not self.w.should_stop() and not done() and self.w.t < end:
            self.w.advance(0.1)

    async def takeoff(self, altitude_down_m: float) -> None:
        p = self.w.flight.drone.p
        self.w.log("events", {"t": self.w.t_ns, "kind": "takeoff", "down": altitude_down_m})
        self._set(self._path([[p[0], p[1], altitude_down_m]], 5.0), "hold")
        await self._wait(self.path_done, 120.0)

    async def fly_path(self, waypoints, speed_mps, heading="hold") -> None:
        self.w.log("events", {"t": self.w.t_ns, "kind": "path_start", "points": len(waypoints), "speed": speed_mps})
        self._set(self._path(waypoints, speed_mps), heading)

    def path_done(self) -> bool:
        d = self.w.flight.drone
        return self.w.follower.done(d.p, d.v)

    async def goto(self, ned, speed_mps, yaw_deg=None) -> None:
        self.w.log("events", {"t": self.w.t_ns, "kind": "goto", "target": [float(x) for x in ned]})
        self._set(self._path([ned], speed_mps), "hold" if yaw_deg is None else yaw_deg)
        far = math.dist(self.w.flight.drone.p, [float(x) for x in ned])
        await self._wait(self.path_done, 30.0 + 3.0 * far / max(speed_mps, 0.5))

    async def turn_to(self, yaw_deg: float, rate_dps: Optional[float] = None) -> None:
        drone = self.w.flight.drone
        self._set(_Hold(drone.p), float(yaw_deg))

        def turned() -> bool:
            return abs((float(yaw_deg) - drone.yaw + 180.0) % 360.0 - 180.0) < 2.0

        await self._wait(turned, 10.0)

    async def hover(self) -> None:
        self._set(_Hold(self.w.flight.drone.p))

    async def return_and_land(self, home_ned, speed_mps) -> None:
        d = self.w.flight.drone
        await self.goto([home_ned[0], home_ned[1], d.p[2]], speed_mps)
        # down to 1.5 m over the pad (the crash check would count a touchdown as hitting the ground)
        await self.goto([home_ned[0], home_ned[1], self.w.flight.home_down - 1.5], 1.5)
        self.w.landed = True


class LiteWorld(MissionContext):
    """A Lite mission as a VIVID 2 MissionContext (see the module notes). Ground truth stays inside."""

    def __init__(self, mission: Mission, rasters: Rasters, params: Optional[SensorParams] = None,
                 camera: Optional[Camera] = None, airframe: Optional[Airframe] = None, gains: Optional[Gains] = None,
                 think_s: float = 0.1, altitude_m: float = 50.0):
        self.lite = mission
        self.rasters = rasters
        self.cam0 = camera or Camera()
        self.flight = Flight(mission, rasters, gains or Gains(), params, self.cam0, airframe)
        self.mission = lite_mission_spec(mission, rasters, self.cam0, altitude_m)
        self.controller = LiteController(self)
        self.follower: Any = _Hold(self.flight.start)
        self.gimbal = GimbalState(fov_deg=self.cam0.fov_deg, base_fov_deg=self.cam0.fov_deg)
        self.think_s = think_s
        self.frame_id = 0
        self.reports: List[Dict[str, Any]] = []
        self.logs: Dict[str, List[Dict[str, Any]]] = {}
        self.landed = False
        self.ended = False
        self._seen: Dict[int, Dict[str, Tuple[float, float, float, float]]] = {}  # frame -> person -> u, v, px, c
        self._claimed: Dict[str, float] = {}
        self._owed = 0.0  # mission time asked for but less than a time step: flown with the next wait

    # -- the clock --------------------------------------------------------------------------------------
    @property
    def t(self) -> float:
        """Mission time (s): the flight's, plus any fraction of a time step not flown yet."""
        return self.flight.t + self._owed

    @property
    def t_ns(self) -> int:
        return int(round(self.t * 1e9))

    def advance(self, seconds: float) -> None:
        """Fly on for ``seconds`` of mission time (stops at a crash, a landing or the time limit)."""
        self._owed += max(0.0, float(seconds))
        while self._owed >= DT - 1e-9:
            if (self.flight.crash is not None or self.landed
                    or self.flight.t >= self.lite.time_limit_s - 1e-9):
                self._owed = 0.0  # the clock stops with the flight
                return
            ref, vff, aff = self.follower.update(self.flight.drone.p, DT)
            self.flight.step(ref, vff, aff, (self.gimbal.tilt_deg, self.gimbal.pan_deg))
            self._owed -= DT

    def elapsed_s(self) -> float:
        return self.t

    def should_stop(self) -> bool:
        return (self.ended or self.landed or self.flight.crash is not None
                or self.t >= self.lite.time_limit_s - 1e-9 or len(self._claimed) >= len(self.lite.people) > 0)

    async def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    async def think(self, fn, *args, **kwargs):
        """Runs ``fn`` and charges ``think_s`` of mission time (a fixed cost, so runs repeat exactly)."""
        out = await fn(*args, **kwargs) if asyncio.iscoroutinefunction(fn) else fn(*args, **kwargs)
        self.advance(self.think_s)
        return out

    # -- sensing ----------------------------------------------------------------------------------------
    def _cam(self) -> Camera:
        return dataclasses.replace(self.cam0, fov_deg=self.gimbal.fov_deg)

    def cam_q(self) -> Tuple[float, float, float, float]:
        yaw = self.flight.drone.yaw + self.gimbal.pan_deg
        return rpy_to_quat(0.0, math.radians(self.gimbal.tilt_deg), math.radians(yaw))

    async def get_frame(self, camera: Optional[str] = None) -> Optional[Frame]:
        if camera not in (None, "Payload"):
            return None  # Lite has no navigation cameras
        self.advance(CAPTURE_S)
        fl = self.flight
        saved_cam, fl.camera = fl.camera, self._cam()
        ph = fl.photo()
        fl.camera = saved_cam
        self.frame_id += 1
        cam = self._cam()
        r = rot_cam(fl.drone.yaw + fl.pan, fl.tilt)
        c = np.asarray(fl.drone.p, float)
        seen = {}
        for k, person in enumerate(fl.people):
            if person.id not in ph["seen"]:
                continue
            x, y, z = (fl.people_pts[k] - c) @ r
            seen[person.id] = (cam.width / 2 + cam.focal_px * y / x, cam.height / 2 + cam.focal_px * z / x,
                               *ph["seen"][person.id])
        self._seen[self.frame_id] = seen
        gimbal = None if self.gimbal.is_default() else self.gimbal.record()
        rgb = np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (cam.height, cam.width, 3))  # no pixels in Lite
        self.log("frames", {"t": self.t_ns, "frame_id": self.frame_id, "cam_pos": [float(v) for v in c],
                            "yaw": round(fl.drone.yaw, 2), "tilt": round(fl.tilt, 2), "pan": round(fl.pan, 2),
                            "fov_deg": cam.fov_deg})
        return Frame(self.t_ns, self.frame_id, rgb, c.copy(), self.cam_q(), cam.fov_deg, depth=None, gimbal=gimbal)

    async def point_camera(self, tilt_deg=None, pan_deg=None, fov_deg=None) -> Dict[str, float]:
        new = clamp_gimbal(self.gimbal, tilt_deg, pan_deg, fov_deg)
        took = slew_time_s(self.gimbal, new)
        self.gimbal = new
        if took:
            self.log("events", {"t": self.t_ns, "kind": "gimbal", **new.record(), "move_s": round(took, 3)})
            self.advance(took + GIMBAL_SETTLE_S)
        return new.record()

    def sensor_perception(self, **kw) -> "SensorPerception":
        return SensorPerception(self, **kw)

    # -- the rest of the context ------------------------------------------------------------------------
    def pose(self):
        d = self.flight.drone
        return np.asarray(d.p, float).copy(), rpy_to_quat(0.0, 0.0, math.radians(d.yaw))

    def report_target(self, report: TargetReport) -> None:
        rec = {"t": int(report.t_ns), "t_report": self.t_ns, "frame_id": int(report.frame_id),
               "ned": [float(x) for x in report.ned], "confidence": float(report.confidence), "note": report.note}
        if not 0 < report.frame_id <= self.frame_id:
            rec["invalid"] = "cites no photo of this drone"
        self.reports.append(rec)
        self.log("reports", rec)
        if "invalid" not in rec:  # the control team's tally: who has been reported (ends the mission when all are)
            for p in self.lite.people:
                if p.id not in self._claimed and math.hypot(p.n - rec["ned"][0], p.e - rec["ned"][1]) <= MATCH_M:
                    self._claimed[p.id] = self.t
                    break

    def log(self, stream: str, record: Dict[str, Any]) -> None:
        self.logs.setdefault(stream, []).append(record)

    # -- scoring ----------------------------------------------------------------------------------------
    def result(self) -> Dict[str, Any]:
        """VIVID 2's mission score of the reports, with Lite's crash and airspace rules (see the module notes)."""
        m, fl = self.lite, self.flight
        found: Dict[str, Dict[str, float]] = {}
        false_alarms = 0
        for rep in sorted(self.reports, key=lambda r: r["t_report"]):
            if "invalid" in rep:
                false_alarms += 1
                continue
            best, best_d = None, float("inf")
            for p in m.people:
                d = math.hypot(p.n - rep["ned"][0], p.e - rep["ned"][1])
                if p.id not in found and d < best_d:
                    best, best_d = p, d
            if best is not None and best_d <= MATCH_M:
                found[best.id] = {"t": rep["t_report"] / 1e9, "error_m": round(best_d, 2)}
            elif not any(math.hypot(p.n - rep["ned"][0], p.e - rep["ned"][1]) <= MATCH_M
                         for p in m.people if p.id in found):
                false_alarms += 1
        n = max(1, len(m.people))
        people = sum(1.0 - TIME_WEIGHT * min(1.0, f["t"] / m.time_limit_s) for f in found.values()) / n
        s = max(0.0, 100.0 * people - FALSE_ALARM_POINTS * false_alarms)
        if fl.crash:
            s *= CRASH_FACTOR
        penalty = (NO_FLY_PENALTY_PER_S * fl.no_fly_s + GEOFENCE_PENALTY_PER_S * fl.geofence_s
                   + CEILING_PENALTY_PER_S * fl.ceiling_s)
        if fl.crash:
            end = "crash"
        elif len(self._claimed) >= len(m.people) > 0:
            end = "all_found"
        elif self.t >= m.time_limit_s - 1e-9:
            end = "time_limit"
        else:
            end = "landed" if self.landed else "agent_done"
        return {"score": round(max(0.0, s - penalty), 4), "people": round(100 * people, 2), "found": found,
                "of": len(m.people), "false_alarms": false_alarms, "crash": fl.crash, "penalty": round(penalty, 2),
                "no_fly_s": round(fl.no_fly_s, 2), "geofence_s": round(fl.geofence_s, 2),
                "ceiling_s": round(fl.ceiling_s, 2), "t_end": round(self.t, 2), "end_reason": end,
                "photos": self.frame_id, "reports": len(self.reports)}


class SensorPerception(Perception):
    """A stand-in detector for Lite's pixel-less photos, from the sensor model.

    A person in the photo is detected with a probability that rises with their size in pixels (about even
    odds at VIVID 2's 80 px visibility threshold) and falls with low contrast; the score is noisy around that
    probability. Each photo has a ``false_alarms_per_photo`` chance of one false detection somewhere, mostly
    with a low score (median about 0.35; 1 in 10 above 0.5), like a fine-tuned detector's clutter: a threshold
    and a second look keep most of them out of the reports. Draws are seeded per mission and photo, so a run
    repeats exactly.
    """

    name = "lite-sensor"

    def __init__(self, world: LiteWorld, false_alarms_per_photo: float = 0.02, score_noise: float = 0.1,
                 px50: float = 80.0, seed: int = 0):
        self.w = world
        self.fa = false_alarms_per_photo
        self.noise = score_noise
        self.px50 = px50
        self.seed = seed

    def detect(self, frame: Frame) -> List[Detection]:
        rng = np.random.RandomState((self.w.lite.seed * 7919 + frame.frame_id * 104729 + self.seed) & 0x7FFFFFFF)
        out = []
        for _pid, (u, v, px, contrast) in sorted(self.w._seen.get(frame.frame_id, {}).items()):
            p = 1.0 / (1.0 + math.exp(-(math.log(max(px, 1e-3)) - math.log(self.px50)) * 3.0))
            p *= 1.0 / (1.0 + math.exp(-(contrast - 6.0) / 1.5))
            draw = rng.rand()
            score = float(np.clip(p + rng.normal(0.0, self.noise), 0.01, 0.99))
            if draw < p:
                half = max(3.0, 0.6 * math.sqrt(px))
                out.append(Detection("person", (u - half, v - 2 * half, u + half, v + 2 * half), score))
        if rng.rand() < self.fa:
            u, v = rng.uniform(0, frame.width), rng.uniform(0, frame.height)
            out.append(Detection("person", (u - 8, v - 16, u + 8, v + 16), float(0.15 + 0.6 * rng.beta(1.5, 4.0))))
        return out


async def run_agent_async(agent: Agent, world: LiteWorld) -> Dict[str, Any]:
    """``run_agent`` for code that already runs an event loop: ``await run_agent_async(agent, world)``."""
    await agent.run(world)
    world.ended = True
    return world.result()


def run_agent(agent: Agent, world: LiteWorld) -> Dict[str, Any]:
    """Fly ``agent`` on ``world`` to the end of the mission and score it. Works in a notebook too (Jupyter and
    Kaggle run an event loop already: the agent then runs on a loop of its own in a worker thread)."""
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if not in_loop:
        return asyncio.run(run_agent_async(agent, world))
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, run_agent_async(agent, world)).result()
