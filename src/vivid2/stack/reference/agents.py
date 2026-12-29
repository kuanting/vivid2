"""Reference agents: a modular search agent (Perception -> Reasoner -> Planner -> Controller) and a survey agent."""
from __future__ import annotations

import asyncio
import itertools
import math
from typing import Any, Awaitable, Callable, Dict, List, Optional

import numpy as np

from vivid2.geo import (focal_px, nadir_footprint, pixel_ray_to_ground, pixel_to_world, quat_to_rot, world_to_pixel,
                        yaw_deg_of)
from vivid2.hazards.fire import no_fly_ceiling_agl
from vivid2.stack.base import (Agent, Assessment, DamageMapper, Frame, MissionContext, Perception, Planner, Reasoner,
                               TargetReport, UsageStats)
from vivid2.stack.reference.controllers import DESCENT_MPS
from vivid2.cameras import GIMBAL_SETTLE_S, GIMBAL_SLEW_DPS, wrap_deg
from vivid2.stack.reference.lowflight import DEPTH_MAX_M, CanopyMap, Clearing, DipSettings, LookAround
from vivid2.stack.reference.planners import FOLLOW_STEP_M, follow_down_at, follows_terrain
from vivid2.terrain import TerrainModel

DEPTH_SATURATION_M = 65.0  # 16-bit millimetre depth saturates at 65.535 m
NO_FRAME_RETRY_S = 0.1

# Closer look ("verify") before reporting, as search crews do
VERIFY_CLEARANCE_M = 10.0   # stay this far above the highest obstacle around the candidate
# The reference stacks' own floor for closer looks and dips: lower looks cost more time than they
# gain. A stack under test may fly as low as the scenario allows (limits.min_agl_m, 0.5 m).
LOOK_MIN_AGL_M = 8.0
VERIFY_RADIUS_M = 8.0       # ground radius checked for obstacles, and how far a confirmation may be from the candidate
LOOK_MEASURE_AGAIN = 2      # photos taken at a look point planned on unmeasured ground, to come lower
VERIFY_DESCENT_MPS = 3.0
TRACK_SLACK_M = 10.0        # look for a drone this much further along its route than its top speed allows
TRACK_TIE_M = 3.0           # of two parts of the route about as close to the drone, take the earlier one
AIM_MIN_OFF_NADIR_DEG = 2.0  # a candidate closer than this to straight down is looked at without moving the camera
# Optical zoom on close-ups (opt-in, --zoom on): the first close-up stays wide to find the person, the
# camera is then aimed at what it found and zoomed in so this much ground fills the photo's width. At
# 1920 px that is about 4 mm a pixel: a person some 400 px long, a face some 50 px.
ZOOM_VIEW_M = 8.0
ZOOM_AFTER_CLOSEUPS = 1

# Dips into clearings (see lowflight.py)
DIP_DESCENT_MPS = 3.0
DIP_CLIMB_MPS = 3.0
DIP_STEP_M = 10.0           # descend in steps, re-checking the clearing with each closer depth image
DIP_STEP_OVERHEAD_S = 1.5   # per step: settling, one frame
DIP_COLUMN_M = 4.0          # radius around the descent line that must stay clear
DIP_CLEARANCE_M = 3.0       # ... of anything higher than this below the next stop
DIP_KEEP_RADIUS = 0.75      # stop descending if the clearing shrinks below this share of min_radius_m
LANDING_OVERHEAD_S = 40.0   # final slow landing and disarm, in the time budget
MAX_GUARD_CLIMBS = 6
HOME_SKIP_M = 25.0          # no dips into the launch clearing
# Fire no-fly areas (MissionSpec.no_fly_zones): the reference stacks stay this far above a ceiling,
# because they only know the coarse DEM while scoring uses the 1 m terrain.
NO_FLY_MARGIN_M = 5.0


def no_fly_floor_down(mission, n: float, e: float) -> Optional[float]:
    """The lowest a reference stack flies over (n, e), as NED down: NO_FLY_MARGIN_M above the
    highest no-fly ceiling there (over the mission's coarse ground). None outside every no-fly area."""
    ceiling = no_fly_ceiling_agl(getattr(mission, "no_fly_zones", None), n, e)
    if ceiling is None:
        return None
    ground = float(mission.terrain.down_at(n, e)) if mission.terrain is not None else float(mission.ground_down_m)
    return ground - ceiling - NO_FLY_MARGIN_M


GROUND_TOLERANCE_M = 3.0  # a depth point this far above the coarse terrain is not on the ground
# ... it is a person on a raised surface (a roof) when the depth around it is a flat surface just below it, no
# more than RAISED_MAX_M above the terrain; else the crown a person is partly under (crowns were 15-23 m up in
# the forest runs), and the pixel's ray is followed down to the terrain.
RAISED_RING_M = 2.5       # the surface is looked for on a ring this far around the point (clear of a lying person)
RAISED_RING_SAMPLES = 24
RAISED_FIT_M = 0.15       # ring points this close to a plane lie on it (plus half a depth step, see depth_step) ...
RAISED_SHARE = 0.4        # ... and this share of the ring must (by a roof's edge, part of the ring is the ground below)
RAISED_MAX_SLOPE_DEG = 40.0
RAISED_MAX_M = 12.0       # people stand on roofs lower than this above the terrain
BODY_ABOVE_SURFACE_M = (-0.3, 2.2)  # the marked point is on the person: from the surface up to head height
# How the reference stacks turn a pixel into a position (part of describe(): a change re-runs).
GEOLOCATE = {"method": "depth_or_terrain_ray", "inside_photo": True,  # since 2026-12-13
             "raised_surface": {"ring_m": RAISED_RING_M, "fit_m": RAISED_FIT_M, "share": RAISED_SHARE,
                                "max_m": RAISED_MAX_M, "depth_step": "half_step_tolerance"}}


async def camera_geometry(ctx: MissionContext):
    """Payload camera ((width, height), fov_deg) for planning the survey before the first frame.

    From the mission spec; a context that doesn't describe its camera costs one frame, taken
    where the drone stands.
    """
    cam = ctx.mission.camera
    if cam:
        return (int(cam["width"]), int(cam["height"])), float(cam["fov_deg"])
    probe = await ctx.get_frame()
    return ((probe.width, probe.height), probe.fov_deg) if probe is not None else ((640, 480), 90.0)


async def pace(ctx: MissionContext, started_s: float, period_s: float) -> None:
    """Wait until ``period_s`` of mission time has passed since ``started_s`` (``ctx.elapsed_s()``).

    Mission time, not wall time: the simulator is paused while VIVID 2 records a
    frame, so wall-clock pacing would take fewer frames on a slower machine.
    """
    wait = period_s - (ctx.elapsed_s() - started_s)
    if wait > 0:
        await ctx.sleep(wait)


def ray_to_terrain(frame: Frame, u: float, v: float, terrain: TerrainModel, iterations: int = 4) -> Optional[np.ndarray]:
    """Where the pixel's ray meets the (smooth, coarse) terrain: a few flat-ground steps."""
    down = float(terrain.down_at(frame.cam_pos[0], frame.cam_pos[1]))
    p = None
    for _ in range(iterations):
        p = pixel_ray_to_ground(u, v, frame.cam_pos, frame.cam_q, frame.width, frame.height, frame.fov_deg, down)
        if p is None:
            return None
        down = float(terrain.down_at(p[0], p[1]))
    return p


def in_photo(frame: Frame, u: float, v: float) -> bool:
    """Whether pixel (u, v) lies in the photo (edges included)."""
    return bool(np.isfinite(u) and np.isfinite(v) and 0.0 <= u <= frame.width and 0.0 <= v <= frame.height)


def geolocate(frame: Frame, u: float, v: float, ground_down_m: float,
              terrain: Optional[TerrainModel] = None) -> Optional[np.ndarray]:
    """Pixel -> NED of a person on the ground, or on a raised surface such as a roof.

    Uses the depth around the pixel. When that lands well above the terrain, it is either a
    person on a raised surface (``on_raised_surface``: the point is kept) or the crown a person
    is partly under; then, as when there is no depth, the pixel's ray is intersected with the
    terrain (flat ``ground_down_m`` without a terrain model). On a tilted photo the ray lands
    beyond a person on a roof, by the roof's height times the tangent of the view angle (7 m for
    a person on a 7 m roof seen 45 degrees off straight down).

    A pixel outside the photo locates nothing (None): a reasoner's point off the photo is an
    error, not a position.
    """
    if not in_photo(frame, u, v):
        return None
    terrain = terrain if terrain is not None else TerrainModel.flat(ground_down_m)
    if frame.depth is not None:
        x, y = int(round(u)), int(round(v))
        patch = frame.depth[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
        valid = patch[(patch > 0.1) & (patch < DEPTH_SATURATION_M)]
        if valid.size:
            # 75th percentile: a person partly under a crown shows leaves in the patch; lean on the ground
            p = pixel_to_world(u, v, float(np.percentile(valid, 75)), frame.cam_pos, frame.cam_q,
                               frame.width, frame.height, frame.fov_deg)
            if p[2] >= float(terrain.down_at(p[0], p[1])) - GROUND_TOLERANCE_M:
                return p
            if on_raised_surface(frame, u, v, p, terrain):
                return p
    return ray_to_terrain(frame, u, v, terrain)


def depth_step(values: np.ndarray) -> float:
    """The step (m) of a quantized depth image, from some of its values; 0 if the depth looks continuous.

    Project AirSim's planar depth comes in whole metres (``depth_units`` events say 1 m per unit): every
    value is a multiple of the smallest gap between two of them.
    """
    uniq = np.unique(np.asarray(values, float))
    if uniq.size < 2:
        return 0.0
    gap = float(np.diff(uniq).min())
    if gap < 0.05:
        return 0.0
    k = uniq / gap
    return gap if bool(np.all(np.abs(k - np.round(k)) < 0.02)) else 0.0


def on_raised_surface(frame: Frame, u: float, v: float, p: np.ndarray, terrain: TerrainModel) -> bool:
    """Whether ``p``, a depth point at pixel (u, v) well above the terrain, is a person on a raised surface.

    The depth on a ring RAISED_RING_M around the point must show a flat surface (a plane, at most
    RAISED_MAX_SLOPE_DEG steep, holding RAISED_SHARE of the ring within RAISED_FIT_M) from which
    ``p`` stands BODY_ABOVE_SURFACE_M, and the surface must be at most RAISED_MAX_M above the
    terrain. A crown is ragged (leaves at many heights, the ground through its gaps) and higher.

    Quantized depth (whole metres) puts each ring point up to half a step along its ray from the
    surface; the tolerance grows by that much, as seen across the plane. Seen 55 degrees below the
    horizon a flat roof's points spread 0.8 m in height, and a zoomed close-up of a person near a
    roof's edge found no roof within 0.15 m (Roof1 in the landslide check run, 2026-12-13).
    """
    if float(terrain.down_at(p[0], p[1])) - float(p[2]) > RAISED_MAX_M + BODY_ABOVE_SURFACE_M[1]:
        return False
    cam = np.asarray(frame.cam_pos, float)
    rot = quat_to_rot(frame.cam_q)
    f = focal_px(frame.width, frame.fov_deg)
    planar = float((rot.T @ (np.asarray(p, float) - cam))[0])
    if planar <= 0.1:
        return False
    r_px = RAISED_RING_M * f / planar
    ang = np.linspace(0.0, 2.0 * np.pi, RAISED_RING_SAMPLES, endpoint=False)
    us, vs = u + r_px * np.cos(ang), v + r_px * np.sin(ang)
    h, w = frame.depth.shape[:2]
    sx, sy = w / frame.width, h / frame.height  # the depth image may be smaller than the photo
    inside = (us >= 0) & (us < frame.width) & (vs >= 0) & (vs < frame.height)
    if inside.sum() < RAISED_RING_SAMPLES // 2:
        return False
    pts, rays, seen = [], [], []
    for uu, vv in zip(us[inside], vs[inside]):
        x, y = int(uu * sx), int(vv * sy)
        patch = frame.depth[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
        d = patch[(patch > 0.1) & (patch < DEPTH_SATURATION_M)]
        if d.size:
            ray = pixel_to_world(uu, vv, 1.0, cam, frame.cam_q, frame.width, frame.height, frame.fov_deg) - cam
            pts.append(cam + float(np.median(d)) * ray)  # planar depth: the point is linear in it
            rays.append(ray)
            seen.append(d)
    need = max(6, int(np.ceil(RAISED_SHARE * inside.sum())))
    if len(pts) < need:
        return False
    pts, rays = np.asarray(pts), np.asarray(rays)
    half_step = 0.5 * depth_step(np.concatenate(seen))
    tri = np.asarray(list(itertools.combinations(range(len(pts)), 3)))
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    ok = norm > 1e-6
    n, a = n[ok] / norm[ok, None], a[ok]
    ok = np.abs(n[:, 2]) >= np.cos(np.radians(RAISED_MAX_SLOPE_DEG))  # roughly level, not a wall
    if not ok.any():
        return False
    n, a = n[ok], a[ok]
    dist = np.abs(np.einsum("tk,tpk->tp", n, pts[None, :, :] - a[:, None, :]))
    tol = RAISED_FIT_M + half_step * np.abs(n @ rays.T)  # a half step along each ray, across each plane
    flat = (dist <= tol).sum(axis=1) >= need
    if not flat.any():
        return False
    # Any of those surfaces just below p: by a roof's edge the ground seen past it can hold more of the ring
    n, a = n[flat], a[flat]
    surface_down = a[:, 2] - (n[:, 0] * (p[0] - a[:, 0]) + n[:, 1] * (p[1] - a[:, 1])) / n[:, 2]  # each plane under p
    above = surface_down - float(p[2])
    lo, hi = BODY_ABOVE_SURFACE_M
    low_enough = float(terrain.down_at(p[0], p[1])) - surface_down <= RAISED_MAX_M
    return bool(np.any((above >= lo) & (above <= hi) & low_enough))


def is_default_view(frame: Frame) -> bool:
    """A search photo taken straight down at full field of view (the camera's mount, no gimbal move)."""
    return getattr(frame, "gimbal", None) is None and getattr(frame, "camera", "Payload") == "Payload"


def highest_obstacle_down(frame: Frame, u: float, v: float, radius_m: float = VERIFY_RADIUS_M) -> Optional[float]:
    """NED down of the highest surface within ``radius_m`` of pixel (u, v), from a nadir depth image.

    Ground beyond the depth camera's range (DEPTH_SATURATION_M) is unseen, not clear: whatever stands
    there may be as high as the range allows, so that height is returned. (Until 2026-12-13 it counted
    as no obstacle: a closer look from a survey photo 81 m above a landslide's roof came down to
    LOOK_MIN_AGL_M, below the person standing on the roof, and hit her.)
    """
    return obstacle_top(frame, u, v, radius_m)[0]


def obstacle_top(frame: Frame, u: float, v: float, radius_m: float = VERIFY_RADIUS_M):
    """(``highest_obstacle_down``, whether that is only the range limit: all the ground there lay beyond
    the depth camera's range, so nothing was measured)."""
    if not is_default_view(frame):  # planar depth is the vertical distance only for a nadir photo
        return None, False
    if frame.depth is None:
        return None, False
    d_center = frame.depth[int(np.clip(round(v), 0, frame.height - 1)), int(np.clip(round(u), 0, frame.width - 1))]
    rng = float(d_center) if 0.1 < d_center < DEPTH_SATURATION_M else 50.0
    f = frame.width / 2.0 / np.tan(np.radians(frame.fov_deg) / 2.0)
    r_px = int(max(3, radius_m * f / max(rng, 1.0)))
    x, y = int(round(u)), int(round(v))
    patch = frame.depth[max(y - r_px, 0):y + r_px + 1, max(x - r_px, 0):x + r_px + 1]
    valid = patch[(patch > 0.1) & (patch < DEPTH_SATURATION_M)]
    if not valid.size:
        if np.any(patch >= DEPTH_SATURATION_M):  # all beyond the range: as high as an unseen surface can be
            return float(frame.cam_pos[2] + DEPTH_SATURATION_M), True
        return None, False
    # planar depth of a nadir camera ~ vertical distance; ground beyond the range is lower than any valid point
    return float(frame.cam_pos[2] + valid.min()), False


def progress_along(path: List[List[float]], pos_ne, done_m: float, reach_m: float) -> float:
    """How far along ``path`` (horizontal metres) a drone flying it is, now at ``pos_ne``: it was ``done_m``
    along it, and has flown at most ``reach_m`` since.

    Only that stretch is searched. The nearest part of the whole path may be a later one: survey lines
    lie side by side, and the flight out to the first line often crosses or touches others. Within it, a
    later leg must be TRACK_TIE_M closer to be chosen (the way back from a closer look can overlap the
    route ahead), so a mistake repeats a few metres instead of skipping them.
    """
    p = np.asarray(pos_ne[:2], float)
    best, best_d, s = done_m, np.inf, 0.0
    for w0, w1 in zip(path[:-1], path[1:]):
        a = np.asarray(w0[:2], float)
        ab = np.asarray(w1[:2], float) - a
        length = float(np.linalg.norm(ab))
        lo, hi = max(done_m - s, 0.0), min(done_m + reach_m - s, length)
        if length > 0.0 and lo <= hi:
            along = float(np.clip(np.dot(p - a, ab) / length, lo, hi))
            d = float(np.linalg.norm(a + ab * (along / length) - p))
            if d < best_d - TRACK_TIE_M:
                best, best_d = s + along, d
        s += length
    return best


def waypoints_after(path: List[List[float]], done_m: float) -> List[List[float]]:
    """The waypoints of ``path`` that are further along it than ``done_m`` (horizontal metres)."""
    out, s = [], 0.0
    for a, b in zip(path[:-1], path[1:]):
        s += float(np.hypot(b[0] - a[0], b[1] - a[1]))
        if s > done_m + 1e-6:
            out.append(list(b))
    return out


class LowFlightMixin:
    """Canopy map, survey guard and the dip tour, shared by the search and survey agents.

    Subclasses set ``self.low`` (DipSettings or None), ``self.frame_period_s`` and
    ``self._survey_down``, call ``_lf_start`` before takeoff, ``_set_path`` when they start
    the survey, ``_lf_observe`` on every payload frame and ``_track`` on every survey frame.

    On a terrain-following survey (``mission.altitude_ref`` "terrain") the survey height depends on
    where the drone is: ``_survey_down_at`` and ``_survey_down_between`` give it (elsewhere they
    return ``self._survey_down``).
    """

    low: Optional[DipSettings] = None
    frame_period_s: float = 1.0
    canopy_max_depth_m: float = DEPTH_MAX_M  # depth returns this far or further are not mapped
    _follow: Optional[tuple] = None  # (coarse terrain, altitude_m) on a terrain-following survey

    def _lf_start(self, mission, wh, fov: float) -> None:
        self._follow = (mission.terrain, float(mission.altitude_m)) if follows_terrain(mission) else None
        self._climbed_m = 0.0  # guard climbs on a terrain-following survey
        self._canopy: Optional[CanopyMap] = None
        self._dips = 0
        self._climbs = 0
        self._odo_m = 0.0
        self._last_pos: Optional[np.ndarray] = None
        self._t_ns = 0  # sim time of the newest frame
        self._assess_s = 0.0  # running mean mission time of one look (perception + reasoner)
        if self.low is None:
            return
        terrain = mission.terrain if mission.terrain is not None else TerrainModel.flat(mission.ground_down_m)
        self._canopy = CanopyMap(mission.search_polygon_ne, terrain, self.low.cell_m, self.low.open_height_m)
        foot = min(nadir_footprint(self._dip_height(mission), wh[0], wh[1], fov))
        self._dip_spacing = max(2.0 * self.low.min_radius_m, 0.8 * foot)

    def _lf_observe(self, frame: Frame) -> None:
        self._t_ns = frame.t_ns
        p = np.asarray(frame.cam_pos, float)
        if self._last_pos is not None:
            self._odo_m += float(np.linalg.norm(p - self._last_pos))
        self._last_pos = p
        if self._canopy is not None and is_default_view(frame):  # the canopy map assumes a nadir view
            self._canopy.add(frame, max_depth_m=self.canopy_max_depth_m)

    def _lf_event(self, ctx: MissionContext, kind: str, **kw) -> None:
        ctx.log("events", {"t": self._t_ns, "kind": kind, **kw})

    def _dip_height(self, mission) -> float:
        return max(self.low.dip_agl_m, LOOK_MIN_AGL_M)

    def _all_found(self, ctx: MissionContext) -> bool:
        return False

    def _survey_down_at(self, n: float, e: float) -> float:
        """The survey height over (n, e) as NED down: ``self._survey_down``, or on a terrain-following
        survey altitude_m above the highest coarse ground around (n, e), raised by any guard climbs."""
        if self._follow is None:
            return self._survey_down
        terrain, altitude = self._follow
        return follow_down_at(terrain, n, e, altitude) - self._climbed_m

    def _survey_down_between(self, a, b) -> float:
        """The highest survey height along the straight line a-b (``self._survey_down`` unless terrain-following)."""
        if self._follow is None:
            return self._survey_down
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        k = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / FOLLOW_STEP_M)))
        return min(self._survey_down_at(*(a + (b - a) * (i / k))) for i in range(k + 1))

    async def _climb_for_home(self, ctx: MissionContext) -> None:
        """On a terrain-following survey, first climb to clear the ground on the straight way home
        (the flight home keeps its height)."""
        if self._follow is None:
            return
        pos, _ = ctx.pose()
        safe = self._survey_down_between(pos, ctx.mission.start_ned)
        if safe < float(pos[2]):
            await ctx.controller.goto([float(pos[0]), float(pos[1]), safe], DESCENT_MPS)

    def _set_path(self, ctx: MissionContext, path: List[List[float]]) -> None:
        """The route to fly from now on; the drone is at its first point."""
        self._path, self._along_m, self._along_s = path, 0.0, ctx.elapsed_s()

    def _track(self, ctx: MissionContext, pos, now_s: float) -> None:
        """Keep up with how far along its route the drone is: at ``pos`` at about ``now_s`` (mission time).
        Only for positions on the route, not on a detour."""
        reach = ctx.mission.max_speed_mps * max(now_s - self._along_s, 0.0) + TRACK_SLACK_M
        self._along_m, self._along_s = progress_along(self._path, pos, self._along_m, reach), now_s

    async def _resume(self, ctx: MissionContext, left=None) -> None:
        """Climb back to the survey altitude and fly the rest of the route: from here or, after a detour,
        from ``left``, the point where the drone left the route, so that none of it is skipped."""
        pos, _ = ctx.pose()
        rest = waypoints_after(self._path, self._along_m)
        down = self._survey_down_at(float(pos[0]), float(pos[1]))
        if left is not None and rest:
            down = self._survey_down_between(pos, left)  # clear of the ground on the straight way back
            rest.insert(0, [float(left[0]), float(left[1]), down])
        back = [float(pos[0]), float(pos[1]), down]
        await ctx.controller.goto(back, VERIFY_DESCENT_MPS)
        self._set_path(ctx, [back] + rest)
        if rest:
            await ctx.controller.fly_path(rest, ctx.mission.max_speed_mps)

    async def _lf_guard(self, ctx: MissionContext) -> bool:
        """Climb if the canopy or ground ahead comes within the guard clearance; True if it climbed."""
        if self._canopy is None or self._climbs >= MAX_GUARD_CLIMBS:
            return False
        pos, _ = ctx.pose()
        self._track(ctx, pos, self._along_s)  # a little further on than the photo
        rest = waypoints_after(self._path, self._along_m)
        if not rest:
            return False
        ahead = np.asarray(rest[0][:2], float) - pos[:2]
        dist = float(np.linalg.norm(ahead))
        if dist < 1e-3:
            return False
        end = pos[:2] + ahead / dist * min(dist, self.low.guard_lookahead_m)
        top = self._canopy.highest_in_corridor(pos[:2], end, self.low.guard_half_width_m)
        if top is None or top - pos[2] >= self.low.guard_clearance_m:
            return False
        climb = self.low.guard_clearance_m - (top - pos[2]) + 2.0
        self._climbs += 1
        self._survey_down -= climb
        if self._follow is not None:  # the whole terrain-following path goes up by the climb
            self._climbed_m += climb
            self._path = [[w[0], w[1], w[2] - climb] for w in self._path]
        else:
            self._path = [[w[0], w[1], min(w[2], self._survey_down)] for w in self._path]
        self._lf_event(ctx, "guard_climb", clearance_m=float(top - pos[2]), climb_m=float(climb))
        await self._resume(ctx)
        return True

    def _transit_down(self, a, b) -> float:
        """Survey altitude, or higher if the mapped canopy along a-b would come too close."""
        top = self._canopy.highest_in_corridor(a[:2], b[:2], self.low.guard_half_width_m)
        survey = self._survey_down_between(a, b)
        if top is None:
            return survey
        return min(survey, top - self.low.guard_clearance_m)

    def _dip_cost(self, ctx: MissionContext, pos, spot: Clearing) -> Dict[str, float]:
        """Rough time (s) and path length (m) of a dip, and of the flight home after it."""
        m = ctx.mission
        drop = max(0.0, float(m.terrain.down_at(spot.n, spot.e)) - self._dip_height(m)
                   - self._survey_down_at(spot.n, spot.e)) if m.terrain is not None else 0.0
        travel = math.hypot(spot.n - pos[0], spot.e - pos[1])
        home = math.hypot(spot.n - m.start_ned[0], spot.e - m.start_ned[1])
        look_s = self.low.dip_frames * max(self.frame_period_s, self._assess_s)
        look = getattr(self, "look", None)
        if look is not None:  # every step a gimbal move and a look, then back to straight down
            look_s += look.steps * ((360.0 / look.steps) / GIMBAL_SLEW_DPS + GIMBAL_SETTLE_S
                                    + max(self.frame_period_s, self._assess_s)) + 2.0 * (90.0 / GIMBAL_SLEW_DPS)
        dip_s = (travel / m.max_speed_mps + drop / DIP_DESCENT_MPS + drop / DIP_CLIMB_MPS
                 + math.ceil(drop / DIP_STEP_M) * DIP_STEP_OVERHEAD_S + look_s)
        home_down = self._survey_down_between((spot.n, spot.e), m.start_ned)  # the height of the way home
        climb = max(0.0, self._survey_down_at(spot.n, spot.e) - home_down)  # 0 unless terrain-following
        home_s = (home / m.max_speed_mps + max(0.0, m.start_ned[2] - home_down) / DESCENT_MPS + climb / DIP_CLIMB_MPS
                  + LANDING_OVERHEAD_S)
        return {"dip_s": dip_s, "home_s": home_s, "dip_m": travel + 2 * drop,
                "home_m": home + max(0.0, m.start_ned[2] - home_down) + climb}

    def _dip_affordable(self, ctx: MissionContext, pos, spot: Clearing) -> bool:
        m = ctx.mission
        c = self._dip_cost(ctx, pos, spot)
        if ctx.elapsed_s() + c["dip_s"] + c["home_s"] > self.low.time_share * m.timeout_s:
            return False
        if m.energy_budget_m and self._odo_m + c["dip_m"] + c["home_m"] > self.low.time_share * m.energy_budget_m:
            return False
        return True

    async def _lf_tour(self, ctx: MissionContext,
                       look: Callable[[MissionContext, Clearing], Awaitable[None]]) -> None:
        """Dip into the clearings found, nearest first, while time and energy allow.

        The launch clearing is skipped: the drone saw it up close at takeoff.
        """
        home = ctx.mission.start_ned
        visited: List[tuple] = []

        def candidates() -> List[Clearing]:
            return [c for c in self._canopy.clearings(self.low.min_radius_m, self._dip_spacing, exclude=visited)
                    if math.hypot(c.n - home[0], c.e - home[1]) > HOME_SKIP_M and self._may_descend_at(c.n, c.e)
                    and self._dip_outside_no_fly(ctx.mission, c)]

        planned = candidates()
        self._lf_event(ctx, "dip_plan", spots=[[round(c.n, 1), round(c.e, 1), round(c.radius_m, 1)] for c in planned])
        while self._dips < self.low.max_dips and not ctx.should_stop() and not self._all_found(ctx):
            pos, _ = ctx.pose()
            spots = candidates()
            if not spots:
                break
            spot = min(spots, key=lambda c: math.hypot(c.n - pos[0], c.e - pos[1]))
            if not self._dip_affordable(ctx, pos, spot):
                self._lf_event(ctx, "dip_budget", dips=self._dips, elapsed_s=ctx.elapsed_s(), odo_m=self._odo_m)
                break
            visited.append((spot.n, spot.e))
            self._dips += 1
            await self._dip(ctx, spot, look)
        self._lf_event(ctx, "dip_tour_end", dips=self._dips, clearings=len(planned))

    async def _dip(self, ctx: MissionContext, spot: Clearing,
                   look: Callable[[MissionContext, Clearing], Awaitable[None]]) -> None:
        """Fly over a clearing, descend into it in checked steps, look, climb back."""
        m = ctx.mission
        pos, _ = ctx.pose()
        transit = self._transit_down(pos, (spot.n, spot.e))
        self._lf_event(ctx, "dip_start", at=[spot.n, spot.e], radius_m=spot.radius_m)
        await ctx.controller.goto([spot.n, spot.e, transit], m.max_speed_mps)
        z = transit
        stopped = None
        bottom = None
        while not ctx.should_stop():
            col = self._canopy.highest_within(spot.n, spot.e, DIP_COLUMN_M)    # highest thing in the descent line
            floor = self._canopy.lowest_within(spot.n, spot.e, DIP_COLUMN_M)   # the clearing floor seen
            ground = float(m.terrain.down_at(spot.n, spot.e)) if m.terrain is not None else m.ground_down_m
            if floor is not None:
                ground = min(ground, floor)  # never trust the coarse DEM below the floor the camera sees
            bottom = ground - self._dip_height(m)
            if z >= bottom - 0.5:
                break
            nz = min(z + DIP_STEP_M, bottom)
            if col is not None and col - nz < DIP_CLEARANCE_M:
                stopped = "obstacle"
                break
            if self._canopy.radius_at(spot.n, spot.e) < DIP_KEEP_RADIUS * self.low.min_radius_m:
                stopped = "clearing_shrank"
                break
            await ctx.controller.goto([spot.n, spot.e, nz], DIP_DESCENT_MPS)
            z = nz
            frame = await ctx.get_frame()
            if frame is not None:
                self._lf_observe(frame)
        height = (bottom + self._dip_height(m) - z) if bottom is not None else None
        self._lf_event(ctx, "dip_bottom", at=[spot.n, spot.e], height_m=height, stopped=stopped)
        await look(ctx, spot)
        await ctx.controller.goto([spot.n, spot.e, transit], DIP_CLIMB_MPS)
        self._lf_event(ctx, "dip_end", at=[spot.n, spot.e])

    def _lf_describe(self) -> Any:
        return self.low.describe() if self.low is not None else False

    def _may_descend_at(self, n: float, e: float) -> bool:
        """Whether this drone may leave its survey height over (n, e) for a closer look or a dip."""
        return True

    def _dip_outside_no_fly(self, mission, spot: Clearing) -> bool:
        """A dip's bottom (dip height over the coarse ground) stays above any no-fly floor there."""
        floor = no_fly_floor_down(mission, spot.n, spot.e)
        if floor is None:
            return True
        ground = float(mission.terrain.down_at(spot.n, spot.e)) if mission.terrain is not None else mission.ground_down_m
        return ground - self._dip_height(mission) <= floor


def _scalar_params(obj: Any) -> Optional[Dict[str, Any]]:
    """Public scalar attributes of a layer object (its tunable settings)."""
    if obj is None:
        return None
    return {k: v for k, v in sorted(getattr(obj, "__dict__", {}).items())
            if not k.startswith("_") and isinstance(v, (bool, int, float, str))}


class SearchAgent(LowFlightMixin, Agent):
    """Fly a coverage pattern; assess frames; report geolocated targets.

    ``perception`` may be None (pure-VLM stack); ``reasoner`` decides finds.

    With ``verify`` on, a candidate (a find at ``candidate_confidence`` or more)
    is not reported straight away. The agent:
    1. leaves the survey path and flies to a point on the line of sight from the
       candidate to the camera that saw it (so the view stays as unobstructed);
    2. descends along that line to about VERIFY_CLEARANCE_M above the highest
       obstacle around the candidate and under the look point, read from the
       depth image, and never below LOOK_MIN_AGL_M;
    3. takes up to ``verify_frames`` close-ups, the VLM looking at a full-resolution
       crop around the candidate, and reports the target only if a majority confirm
       it at ``min_confidence`` (a single noisy "yes" is not enough), located as the
       mean of the confirming close-ups; with ``zoom_view_m``, the close-ups after the
       first are taken with the search camera's optical zoom, aimed at what the first
       one found (or the candidate) so that about ``zoom_view_m`` of ground fills the
       photo's width;
    4. climbs back, returns to where it left the path and flies on from there.

    Dismissed spots are not checked again. ``max_verifications`` bounds the
    detours; after that, finds at ``min_confidence`` are reported directly.

    With ``dip`` (DipSettings), the agent then dips into the clearings it mapped
    during the survey (lowflight.py) and looks ``dip_frames`` times at the
    bottom of each; a majority of those looks must agree to report a find.
    """

    def __init__(
        self,
        name: str,
        planner: Planner,
        reasoner: Reasoner,
        perception: Optional[Perception] = None,
        min_confidence: float = 0.6,
        frame_period_s: float = 1.0,
        dedup_radius_m: float = 15.0,
        verify: bool = False,
        candidate_confidence: float = 0.3,
        verify_frames: int = 3,
        max_verifications: int = 8,
        dip: Optional[DipSettings] = None,
        look_around: Optional[LookAround] = None,
        damage_mapper: Optional[DamageMapper] = None,
        zoom_view_m: Optional[float] = None,
    ):
        if look_around is not None and dip is None:
            raise ValueError("look-around happens at the bottom of a dip: it needs dip settings")
        if zoom_view_m is not None and not verify:
            raise ValueError("zoomed close-ups are part of the closer look: they need verify")
        self.zoom_view_m = zoom_view_m
        self.name = name
        self.low = dip
        self.look = look_around
        self.planner = planner
        self.reasoner = reasoner
        self.perception = perception
        self.min_confidence = min_confidence
        self.frame_period_s = frame_period_s
        self.dedup_radius_m = dedup_radius_m
        self.verify = verify
        self.candidate_confidence = candidate_confidence
        self.verify_frames = verify_frames
        self.max_verifications = max_verifications
        # Damage task (mission.damage): looks at each survey photo; with it the agent flies the whole
        # survey even after everyone is found, and reports area outlines before flying home.
        self.mapper = damage_mapper
        self._path: List[List[float]] = []
        self._left_at: Optional[np.ndarray] = None  # where the drone left its route for the last closer look

    @property
    def uses_ground_truth(self) -> bool:
        return bool(getattr(self.perception, "uses_ground_truth", False) or getattr(self.mapper, "uses_ground_truth", False))

    def describe(self) -> Dict[str, Any]:
        provider = getattr(self.reasoner, "provider", None)
        return {
            "agent": self.name,
            "perception": self.perception.name if self.perception else None,
            "reasoner": self.reasoner.name,
            "reasoner_model": getattr(provider, "model", None),
            "planner": self.planner.name,
            "min_confidence": self.min_confidence,
            "frame_period_s": self.frame_period_s,
            "dedup_radius_m": self.dedup_radius_m,
            "geolocate": GEOLOCATE,
            "verify": ({"candidate_confidence": self.candidate_confidence, "frames": self.verify_frames,
                        "max": self.max_verifications, "approach": "line_of_sight", "aim": "candidate",
                        "rejoin": "where_left", "min_height_m": LOOK_MIN_AGL_M,
                        # since 2026-12-13: unseen ground is as high as the range allows (obstacle_top), and the
                        # look point is measured again from there (_measure_again)
                        "beyond_depth": {"assume": "highest_unseen", "measure_again": LOOK_MEASURE_AGAIN},
                        # only with zoom, so old run hashes stay valid
                        **({"zoom": {"view_m": self.zoom_view_m, "after_closeups": ZOOM_AFTER_CLOSEUPS}}
                           if self.zoom_view_m else {})} if self.verify else False),
            **({"dip": self._lf_describe()} if self.low is not None else {}),  # old run hashes stay valid
            **({"look_around": self.look.describe()} if self.look is not None else {}),
            **({"damage_mapper": self.mapper.describe()} if self.mapper is not None else {}),
            # Layer settings (sidelap, thresholds, VLM effort...) so a config change forces a re-run.
            "params": {
                "planner": _scalar_params(self.planner),
                "reasoner": _scalar_params(self.reasoner),
                "provider": provider.fingerprint() if hasattr(provider, "fingerprint") else _scalar_params(provider),
                "perception": _scalar_params(self.perception),
            },
        }

    async def run(self, ctx: MissionContext) -> None:
        m = ctx.mission
        wh, fov = await camera_geometry(ctx)
        self._survey_down = m.ground_down_m - m.altitude_m
        path = self._plan(m, fov, wh)
        self._reported: List[np.ndarray] = []
        self._dismissed: List[np.ndarray] = []
        self._verifications = 0
        self._lf_start(m, wh, fov)

        await self._depart(ctx, path)
        here, _ = ctx.pose()
        # where the flight starts counts as the first point
        self._set_path(ctx, [[float(v) for v in here]] + [list(w) for w in path])
        await ctx.controller.fly_path(path, m.max_speed_mps)

        finished = False  # everyone found, or the reasoner asked to go home
        while not ctx.should_stop() and not ctx.controller.path_done():
            t_loop = ctx.elapsed_s()
            frame = await ctx.get_frame()
            if frame is None:
                await ctx.sleep(NO_FRAME_RETRY_S)  # don't hammer the sim while no image is available
                continue
            self._lf_observe(frame)
            self._track(ctx, frame.cam_pos, t_loop)
            if await self._lf_guard(ctx):
                continue
            step = await self._survey_step(ctx, frame)
            await self._map(ctx, frame)
            if step == "stop":
                finished = True
                break
            if step == "resumed":
                continue
            await self._pace(ctx, t_loop)

        if self.low is not None and not finished and not ctx.should_stop():
            await self._lf_tour(ctx, self._dip_look)
        await self._map_finish(ctx)
        await self._go_home(ctx)

    # -- the damage task ----------------------------------------------------------------------
    async def _map(self, ctx: MissionContext, frame: Frame) -> None:
        """Let the damage layer look at a survey photo and send what it reports.

        A mapper with ``max_in_flight`` (a model) looks in the background, that many photos at
        once, so the person search goes on meanwhile; others look before the agent flies on.
        """
        m = ctx.mission
        if self.mapper is None or getattr(m, "damage", None) is None or not self.mapper.wants(frame, m):
            return
        slots = int(getattr(self.mapper, "max_in_flight", 0) or 0)
        if slots <= 0:
            await self._map_photo(ctx, frame)
            return
        if getattr(self, "_map_slots", None) is None:
            self._map_slots = asyncio.Semaphore(slots)
            self._map_tasks: List[asyncio.Task] = []
        self._map_tasks.append(asyncio.ensure_future(self._map_queued(ctx, frame)))

    async def _map_queued(self, ctx: MissionContext, frame: Frame) -> None:
        async with self._map_slots:
            if ctx.should_stop():
                return
            try:
                await self._map_photo(ctx, frame)
            except Exception as e:  # a background look must never bring the search down
                ctx.log("decisions", {"t": frame.t_ns, "frame_id": frame.frame_id, "layer": "damage_mapper",
                                      "output": {"error": f"{type(e).__name__}: {e}"}})

    async def _map_photo(self, ctx: MissionContext, frame: Frame) -> None:
        m = ctx.mission
        t0 = ctx.elapsed_s()
        reports, usage, rec = await ctx.think(self.mapper.observe, frame, m)
        if rec:
            ctx.log("decisions", {"t": frame.t_ns, "frame_id": frame.frame_id, "layer": "damage_mapper", "output": rec,
                                  "latency_s": usage.latency_s, "input_tokens": usage.input_tokens,
                                  "output_tokens": usage.output_tokens, "cost_usd": usage.cost_usd,
                                  "model": usage.model, "response_s": round(ctx.elapsed_s() - t0, 3),
                                  **usage.extras()})
        for r in reports:
            ctx.report_damage(r)

    async def _map_finish(self, ctx: MissionContext) -> None:
        if self.mapper is None or getattr(ctx.mission, "damage", None) is None:
            return
        if getattr(self, "_map_tasks", None):  # the photos still being looked at
            await asyncio.gather(*self._map_tasks)
            self._map_tasks = []
        for r in await ctx.think(self.mapper.finish, ctx.mission):
            ctx.report_damage(r)

    # -- hooks for a drone flying with others (stack/reference/team.py) -------------------
    def _plan(self, mission, fov: float, wh) -> List[List[float]]:
        """The survey path."""
        return self.planner.plan(mission, fov, wh)

    async def _depart(self, ctx: MissionContext, path: List[List[float]]) -> None:
        """Take off to the survey height; the survey path starts from there."""
        start = ctx.mission.start_ned
        await ctx.controller.takeoff(self._survey_down_at(start[0], start[1]))

    async def _go_home(self, ctx: MissionContext) -> None:
        """Fly home and land, unless the drone has a link to the control team: then the mission ends here."""
        if getattr(ctx.mission, "control_link", None):
            return
        await self._climb_for_home(ctx)
        await ctx.controller.return_and_land(ctx.mission.start_ned, ctx.mission.max_speed_mps)

    async def _survey_step(self, ctx: MissionContext, frame: Frame) -> str:
        """Assess one survey frame: "continue", "resumed" (after a closer look) or "stop"."""
        m = ctx.mission
        assessment, _ = await self._assess(ctx, frame)
        checking = self.verify and self._verifications < self.max_verifications
        threshold = self.candidate_confidence if checking else self.min_confidence
        if assessment.target_found and assessment.pixel and assessment.confidence >= threshold:
            ned = geolocate(frame, assessment.pixel[0], assessment.pixel[1], m.ground_down_m, m.terrain)
            if ned is not None and self._is_new(ned, self._reported + self._dismissed):
                if checking:
                    if not self._may_descend_at(float(ned[0]), float(ned[1])):
                        return "continue"  # not this drone's to look at closer (a teammate's area)
                    self._verifications += 1
                    report = await self._verify(ctx, frame, assessment, ned,
                                                self._survey_down_at(frame.cam_pos[0], frame.cam_pos[1]))
                    if report is not None:
                        self._reported.append(report.ned)
                        ctx.report_target(report)
                    else:
                        self._dismissed.append(ned)
                    if self._all_found(ctx) or ctx.should_stop():
                        return "stop"
                    await self._resume(ctx, self._left_at)
                    return "resumed"
                self._reported.append(ned)
                ctx.report_target(TargetReport(ned=ned, confidence=assessment.confidence, source=self.reasoner.name,
                                               frame_id=frame.frame_id, t_ns=frame.t_ns, note=assessment.description))
                if self._all_found(ctx):
                    return "stop"
        if assessment.next_action == "return_home":
            ctx.log("events", {"t": frame.t_ns, "kind": "agent_abort", "reason": assessment.description})
            return "stop"
        return "continue"

    def _all_found(self, ctx: MissionContext) -> bool:
        if self.mapper is not None and getattr(ctx.mission, "damage", None) is not None:
            return False  # the damage task: survey the whole area
        return len(self._reported) >= ctx.mission.expected_targets

    async def _pace(self, ctx: MissionContext, t_loop: float) -> None:
        """Wait for the next photo: ``frame_period_s`` after this one was asked for."""
        await pace(ctx, t_loop, self.frame_period_s)

    async def _dip_look(self, ctx: MissionContext, spot: Clearing) -> None:
        """Look ``dip_frames`` times from the bottom of a dip; report a find a majority agree on."""
        m = ctx.mission
        need = self.low.dip_frames // 2 + 1
        yes: List[Any] = []  # (ned, assessment, frame)
        for _ in range(self.low.dip_frames):
            if ctx.should_stop():
                break
            t_loop = ctx.elapsed_s()
            frame = await ctx.get_frame()
            if frame is None:
                await ctx.sleep(NO_FRAME_RETRY_S)
                continue
            self._lf_observe(frame)
            a, _ = await self._assess(ctx, frame, phase="dip")
            if a.target_found and a.pixel and a.confidence >= self.min_confidence:
                at = geolocate(frame, a.pixel[0], a.pixel[1], m.ground_down_m, m.terrain)
                if at is not None:
                    yes.append((at, a, frame))
            await self._pace(ctx, t_loop)
        # The largest group of looks that agree on where the person is
        best: List[Any] = []
        for at, _, _ in yes:
            group = [y for y in yes if np.linalg.norm(y[0][:2] - at[:2]) <= self.dedup_radius_m]
            if len(group) > len(best):
                best = group
        confirmed = len(best) >= need
        if confirmed:
            ned = np.mean([y[0] for y in best], axis=0)
            if self._is_new(ned, self._reported):
                last = best[-1]
                self._reported.append(ned)
                ctx.report_target(TargetReport(ned=ned, confidence=float(np.mean([y[1].confidence for y in best])),
                                               source=self.reasoner.name, frame_id=last[2].frame_id, t_ns=last[2].t_ns,
                                               note=last[1].description))
        self._lf_event(ctx, "dip_look", at=[spot.n, spot.e], votes=len(best), confirmed=confirmed)
        if self.look is not None and not ctx.should_stop():
            await self._look_around(ctx, spot)

    async def _look_around(self, ctx: MissionContext, spot: Clearing) -> None:
        """Pan the tilted search camera all round from the bottom of a dip; report what enough looks agree on."""
        m, la = ctx.mission, self.look
        yes: List[Any] = []
        try:
            for k in range(la.steps):
                if ctx.should_stop():
                    break
                await ctx.point_camera(tilt_deg=la.tilt_deg, pan_deg=k * 360.0 / la.steps)
                t_loop = ctx.elapsed_s()
                frame = await ctx.get_frame()
                if frame is None:
                    continue
                self._lf_observe(frame)
                a, _ = await self._assess(ctx, frame, phase="look_around")
                if a.target_found and a.pixel and a.confidence >= self.min_confidence:
                    at = geolocate(frame, a.pixel[0], a.pixel[1], m.ground_down_m, m.terrain)
                    if at is not None:
                        yes.append((at, a, frame))
                await self._pace(ctx, t_loop)
        finally:
            await ctx.point_camera(tilt_deg=-90.0, pan_deg=0.0)  # back to straight down for the flight on
        best: List[Any] = []
        for at, _, _ in yes:
            group = [y for y in yes if np.linalg.norm(y[0][:2] - at[:2]) <= self.dedup_radius_m]
            if len(group) > len(best):
                best = group
        confirmed = len(best) >= la.votes
        if confirmed:
            ned = np.mean([y[0] for y in best], axis=0)
            if self._is_new(ned, self._reported):
                last = best[-1]
                self._reported.append(ned)
                ctx.report_target(TargetReport(ned=ned, confidence=float(np.mean([y[1].confidence for y in best])),
                                               source=self.reasoner.name, frame_id=last[2].frame_id, t_ns=last[2].t_ns,
                                               note=last[1].description))
        self._lf_event(ctx, "look_around", at=[spot.n, spot.e], looks=la.steps, votes=len(best), confirmed=confirmed)

    @staticmethod
    def _aim_angles(pos, q, ned) -> Optional[tuple]:
        """Gimbal (tilt, pan) that points the search camera at ``ned`` from ``pos`` (attitude ``q``);
        None if it is about straight below."""
        v = np.asarray(ned, float)[:3] - np.asarray(pos, float)[:3]
        h = float(np.hypot(v[0], v[1]))
        tilt = -math.degrees(math.atan2(float(v[2]), h))  # NED: v[2] > 0 is below the drone
        if tilt <= -90.0 + AIM_MIN_OFF_NADIR_DEG:
            return None  # (nearly) straight down already
        pan = wrap_deg(math.degrees(math.atan2(v[1], v[0])) - yaw_deg_of(q))  # the gimbal pans around the drone
        return tilt, pan

    async def _aim_at(self, ctx: MissionContext, ned: np.ndarray) -> bool:
        """Point the search camera at ``ned`` from where the drone is; True if it moved (the caller
        points it back down), False if the candidate is about straight below or there is no gimbal."""
        pos, q = ctx.pose()
        angles = self._aim_angles(pos, q, ned)
        if angles is None:
            return False
        try:
            await ctx.point_camera(tilt_deg=angles[0], pan_deg=angles[1])
        except NotImplementedError:
            return False  # a context without a gimbal: look straight down, as before
        return True

    async def _zoom_at(self, ctx: MissionContext, ned: np.ndarray) -> Optional[float]:
        """Aim the search camera at ``ned`` and zoom in optically, so about ``zoom_view_m`` of ground
        fills the photo's width (within the gimbal's limits); one move. The field of view it zoomed
        to, or None if there is no gimbal."""
        pos, q = ctx.pose()
        rng = float(np.linalg.norm(np.asarray(ned, float)[:3] - np.asarray(pos, float)[:3]))
        fov = math.degrees(2.0 * math.atan(self.zoom_view_m / 2.0 / max(rng, 1e-3)))
        tilt, pan = self._aim_angles(pos, q, ned) or (-90.0, 0.0)
        try:
            g = await ctx.point_camera(tilt_deg=tilt, pan_deg=pan, fov_deg=fov)
        except NotImplementedError:
            return None
        return float((g or {}).get("fov_deg", fov))

    def _is_new(self, ned: np.ndarray, known: List[np.ndarray]) -> bool:
        return all(np.linalg.norm(ned[:2] - k[:2]) > self.dedup_radius_m for k in known)

    async def _assess(self, ctx: MissionContext, frame: Frame, phase: str = "survey"):
        # The agent's thinking takes mission time: the drone flies on (or hovers) meanwhile.
        t0 = ctx.elapsed_s()
        dets = []
        if self.perception is not None:
            dets = await ctx.think(self.perception.detect, frame)
            ctx.log("detections", {
                "t": frame.t_ns, "frame_id": frame.frame_id, "layer": "perception", "phase": phase,
                "dets": [{"label": d.label, "bbox": list(d.bbox), "score": d.score} for d in dets],
            })
        assessment, usage = await ctx.think(self.reasoner.assess, frame, dets, ctx.mission)
        took = ctx.elapsed_s() - t0
        ctx.log("decisions", {**decision_record(frame, assessment, usage), "phase": phase, "response_s": round(took, 3)})
        self._assess_s = took if not getattr(self, "_assess_s", 0.0) else 0.8 * self._assess_s + 0.2 * took
        return assessment, dets

    def _look_point(self, m, frame: Frame, assessment: Assessment, ned: np.ndarray, survey_down: float):
        """Where a closer look at the candidate ``ned`` (seen in ``frame`` at ``assessment.pixel``) is
        taken from: (look point, its NED down, whether a fire's no-fly ceiling limited it). See ``_verify``."""
        return self._look_plan(m, frame, assessment.pixel[0], assessment.pixel[1], ned, survey_down)[:3]

    def _look_plan(self, m, frame: Frame, u: float, v: float, ned: np.ndarray, survey_down: float):
        """``_look_point`` for the candidate at pixel (u, v) of ``frame``, and whether its height rests on
        ground beyond the depth range (unmeasured: ``obstacle_top``)."""
        ground = float(ned[2])  # the candidate sits on the ground
        top, unseen = obstacle_top(frame, u, v)
        height = LOOK_MIN_AGL_M
        if top is not None:
            height = max(height, ground - top + VERIFY_CLEARANCE_M)
        cam = np.asarray(frame.cam_pos, float)
        seen_from = ground - float(cam[2])  # height of the detecting camera above the candidate
        frac = float(np.clip(height / seen_from, 0.0, 1.0)) if seen_from > 0 else 1.0
        look = ned + frac * (cam - ned)
        # Keep clear of whatever lies under the look point too (it is between the candidate and the camera's nadir).
        below = world_to_pixel([look[0], look[1], ground], cam, frame.cam_q, frame.width, frame.height, frame.fov_deg)
        if below is not None and 0 <= below[0] < frame.width and 0 <= below[1] < frame.height:
            top_look, unseen_look = obstacle_top(frame, below[0], below[1])
            if top_look is not None and look[2] > top_look - VERIFY_CLEARANCE_M:
                unseen = unseen or unseen_look
                frac = float(np.clip((ground - (top_look - VERIFY_CLEARANCE_M)) / seen_from, frac, 1.0))
                look = ned + frac * (cam - ned)
        look_down = max(float(look[2]), survey_down)  # never climb above the survey altitude to look
        floor = no_fly_floor_down(m, float(look[0]), float(look[1]))
        limited = floor is not None and look_down > floor
        if limited:  # inside a fire's no-fly area: look from above its ceiling
            look_down = max(floor, survey_down)
        return look, look_down, limited, unseen

    async def _measure_again(self, ctx: MissionContext, ned: np.ndarray, look_down: float, survey_down: float) -> float:
        """The look point was planned on ground beyond the depth range (as if something stood as high as the
        range allows). From there the ground is in range: take a straight-down photo, plan the look on its
        depth and come down the line of sight to it. Returns the look's NED down."""
        m = ctx.mission
        for _ in range(LOOK_MEASURE_AGAIN):
            if ctx.should_stop():
                break
            here = await ctx.get_frame()
            if here is None:
                break
            self._lf_observe(here)
            px = world_to_pixel(ned, here.cam_pos, here.cam_q, here.width, here.height, here.fov_deg)
            if px is None or not (0 <= px[0] < here.width and 0 <= px[1] < here.height):
                break
            if obstacle_top(here, px[0], px[1])[0] is None:  # nothing measured (no depth, or not straight down)
                break
            look, down, limited, unseen = self._look_plan(m, here, px[0], px[1], ned, survey_down)
            if limited or down < look_down + 1.0:  # no lower than planned (NED: down grows downwards)
                break
            ctx.log("events", {"t": here.t_ns, "kind": "look_measured_again", "frame_id": here.frame_id,
                               "height_m": float(ned[2]) - down, "was_m": float(ned[2]) - look_down})
            await ctx.controller.goto([float(look[0]), float(look[1]), down], VERIFY_DESCENT_MPS)
            look_down = down
            if not unseen:
                break
        return look_down

    async def _verify(self, ctx: MissionContext, frame: Frame, assessment: Assessment, ned: np.ndarray,
                      survey_down: float) -> Optional[TargetReport]:
        """Come closer along the line of sight and look again; a confirmed report, or None.

        The look point lies on the line from the candidate to the camera that saw it, so the
        candidate is seen along the same line, unobstructed as it was, only larger. (Straight
        overhead, a person seen at an angle under a crown's edge is hidden by the crown.) Its
        height keeps VERIFY_CLEARANCE_M above the highest obstacle around the candidate and
        under the look point, and LOOK_MIN_AGL_M. There the search camera is pointed at the
        candidate (``_aim_at``), so it is in the middle of the close-ups, not where the survey
        photo saw it: a person at the edge of that photo would stay at the edge, cut off.

        With ``zoom_view_m``, after the first (wide) close-up the camera is aimed at where that
        close-up saw the person, or at the candidate if it saw nobody, and zoomed in optically
        (``_zoom_at``): the close-ups after it are new, sharper photos, not enlargements.
        """
        m = ctx.mission
        ground = float(ned[2])  # the candidate sits on the ground
        look, look_down, limited, unseen = self._look_plan(m, frame, assessment.pixel[0], assessment.pixel[1], ned,
                                                           survey_down)
        pos, _ = ctx.pose()
        ctx.log("events", {"t": frame.t_ns, "kind": "verify_start", "candidate": [float(v) for v in ned],
                           "confidence": assessment.confidence, "height_m": ground - look_down,
                           "look_at": [float(look[0]), float(look[1]), look_down], "frame_id": frame.frame_id,
                           **({"no_fly_limited": True} if limited else {})})
        self._track(ctx, pos, ctx.elapsed_s())
        self._left_at = pos  # where the drone leaves its route
        level = float(pos[2])
        if self._follow is not None:  # don't fly level into rising ground on the way
            level = min(level, self._survey_down_between(pos, look))
        await ctx.controller.goto([float(look[0]), float(look[1]), level], m.max_speed_mps)
        await ctx.controller.goto([float(look[0]), float(look[1]), look_down], VERIFY_DESCENT_MPS)
        if unseen and not limited:
            look_down = await self._measure_again(ctx, ned, look_down, survey_down)
        need = self.verify_frames // 2 + 1  # majority of the close-ups
        yes: List[Any] = []  # (ned, assessment, frame) of confirming close-ups
        looks = 0
        best_conf = 0.0
        last_t = frame.t_ns
        aimed = await self._aim_at(ctx, ned)
        near = lambda p: np.linalg.norm(p[:2] - ned[:2]) <= 2 * VERIFY_RADIUS_M + self.dedup_radius_m
        more = lambda: looks < self.verify_frames and len(yes) < need and (looks - len(yes)) <= self.verify_frames - need
        look_at = ned  # where the close-ups are aimed: the candidate, then what the zoom was aimed at
        wide_fov: Optional[float] = None
        zoom_fov: Optional[float] = None
        try:
            while more():
                if ctx.should_stop():
                    break
                close = await ctx.get_frame()
                if close is None:
                    await ctx.sleep(NO_FRAME_RETRY_S)
                    continue
                self._lf_observe(close)
                looks += 1
                last_t = close.t_ns
                px = world_to_pixel(look_at, close.cam_pos, close.cam_q, close.width, close.height, close.fov_deg)
                inside = px is not None and 0 <= px[0] < close.width and 0 <= px[1] < close.height
                close.focus = (px[0], px[1]) if inside else (close.width / 2.0, close.height / 2.0)
                a, _ = await self._assess(ctx, close, phase="verify")
                best_conf = max(best_conf, a.confidence if a.target_found else 0.0)
                seen = None  # where this close-up saw the person, if it did
                if a.target_found and a.pixel:
                    seen = geolocate(close, a.pixel[0], a.pixel[1], m.ground_down_m, m.terrain)
                    seen = seen if seen is not None and near(seen) else None
                if seen is not None and a.confidence >= self.min_confidence:
                    yes.append((seen, a, close))
                if (self.zoom_view_m and zoom_fov is None and looks == ZOOM_AFTER_CLOSEUPS and more()
                        and not ctx.should_stop()):
                    # Zoom in on what this close-up found if that is the candidate (within VERIFY_RADIUS_M),
                    # else on the candidate: a wide close-up may show someone else nearby. Votes for anyone
                    # else are dropped; the zoomed close-ups judge the spot zoomed on.
                    wide_fov = close.fov_deg
                    on = lambda p: np.linalg.norm(np.asarray(p)[:2] - ned[:2]) <= VERIFY_RADIUS_M
                    look_at = seen if seen is not None and on(seen) else ned
                    yes = [y for y in yes if np.linalg.norm(y[0][:2] - look_at[:2]) <= VERIFY_RADIUS_M]
                    if more():
                        zoom_fov = await self._zoom_at(ctx, look_at)
        finally:
            if zoom_fov is not None:  # back to straight down and zoomed out for the survey
                await ctx.point_camera(tilt_deg=-90.0, pan_deg=0.0, fov_deg=wide_fov)
            elif aimed:
                await ctx.point_camera(tilt_deg=-90.0, pan_deg=0.0)  # back to straight down for the survey
        found: Optional[TargetReport] = None
        if len(yes) >= need:
            at = np.mean([y[0] for y in yes], axis=0)
            last = yes[-1]
            found = TargetReport(ned=at, confidence=float(np.mean([y[1].confidence for y in yes])),
                                 source=self.reasoner.name, frame_id=last[2].frame_id, t_ns=last[2].t_ns,
                                 note=last[1].description)
        ctx.log("events", {"t": last_t, "kind": "verify_end", "confirmed": found is not None,
                           "confidence": best_conf, "looks": looks, "votes": len(yes),
                           **({"zoom_fov_deg": round(zoom_fov, 2)} if zoom_fov is not None else {})})
        return found


def decision_record(frame: Frame, assessment: Assessment, usage: UsageStats) -> Dict[str, Any]:
    """The ``decisions`` stream record for one reasoner call (closed or open loop)."""
    raw = assessment.raw or {}
    out: Dict[str, Any] = {
        "target_found": assessment.target_found, "confidence": assessment.confidence,
        "pixel": list(assessment.pixel) if assessment.pixel else None,
        "description": assessment.description, "hazards": assessment.hazards,
        "next_action": assessment.next_action,
    }
    for k in ("error", "point_raw", "point_outside"):
        if k in raw:
            out[k] = raw[k]
    rec = {
        "t": frame.t_ns, "frame_id": frame.frame_id, "layer": "reasoner", "output": out,
        "latency_s": usage.latency_s, "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens, "cost_usd": usage.cost_usd, "model": usage.model,
        **usage.extras(),
    }
    return rec


class SurveyAgent(LowFlightMixin, Agent):
    """Fly the coverage pattern and record every frame; makes no decisions.

    Used with ``--frame-bank`` to record the frames that VLMs are then compared
    on offline (``vivid2 eval-frames``), so every model sees identical images.
    With ``dip``, it also dips into the clearings it mapped and records
    ``dip_frames`` frames from the bottom of each.
    """

    def __init__(self, name: str, planner: Planner, frame_period_s: float = 1.0, dip: Optional[DipSettings] = None):
        self.name = name
        self.planner = planner
        self.frame_period_s = frame_period_s
        self.low = dip

    def describe(self) -> Dict[str, Any]:
        d = {"agent": self.name, "planner": self.planner.name, "frame_period_s": self.frame_period_s,
             "params": {"planner": _scalar_params(self.planner)}}
        if self.low is not None:
            d["dip"] = self._lf_describe()
        return d

    async def run(self, ctx: MissionContext) -> None:
        m = ctx.mission
        wh, fov = await camera_geometry(ctx)
        path = self.planner.plan(m, fov, wh)
        self._survey_down = m.ground_down_m - m.altitude_m
        self._lf_start(m, wh, fov)
        await ctx.controller.takeoff(self._survey_down_at(m.start_ned[0], m.start_ned[1]))
        here, _ = ctx.pose()
        self._set_path(ctx, [[float(v) for v in here]] + [list(w) for w in path])
        await ctx.controller.fly_path(path, m.max_speed_mps)
        while not ctx.should_stop() and not ctx.controller.path_done():
            t_loop = ctx.elapsed_s()
            frame = await ctx.get_frame()
            if frame is None:
                await ctx.sleep(NO_FRAME_RETRY_S)
                continue
            self._lf_observe(frame)
            self._track(ctx, frame.cam_pos, t_loop)
            if await self._lf_guard(ctx):
                continue
            await pace(ctx, t_loop, self.frame_period_s)
        if self.low is not None and not ctx.should_stop():
            await self._lf_tour(ctx, self._dip_record)
        if getattr(m, "control_link", None):
            return  # the mission ends here (a link to the control team: no flight home)
        await self._climb_for_home(ctx)
        await ctx.controller.return_and_land(m.start_ned, m.max_speed_mps)

    async def _dip_record(self, ctx: MissionContext, spot: Clearing) -> None:
        """Record ``dip_frames`` frames from the bottom of a dip."""
        for _ in range(self.low.dip_frames):
            if ctx.should_stop():
                break
            t_loop = ctx.elapsed_s()
            frame = await ctx.get_frame()
            if frame is not None:
                self._lf_observe(frame)
            await pace(ctx, t_loop, self.frame_period_s)
