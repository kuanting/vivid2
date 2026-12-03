"""The AI pilot: an agent whose AI model makes the search decisions (docs/ai_pilot.md).

The model
- plans each route and its search height, on a map drawn from the drone's own photos (PhotoMap);
- decides on every search photo whether to fly on, take a closer look, report a person at once,
  plan again or end the search;
- after a closer look, decides whether to report, and whether to return to the route where the
  drone left it (the default), skip ahead along it, or plan again.

Our code only flies those decisions safely and records them with their mission times: it moves
waypoints into the search area, keeps the search height within ``PilotLimits``, follows the ground,
keeps above trees the depth camera has measured and climbs if trees ahead come close (the tree
guard), flies the closer-look approach of the reference agents, and keeps above fire no-fly
ceilings. Every model call is one stateless request through ``VLMProvider.query``, so any backend
(and the record/replay cache) works; what the model needs to remember is in the map and the status.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace
from importlib import resources
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.geo import focal_px, points_in_polygon, world_to_pixel, yaw_deg_of
from vivid2.stack.base import Assessment, Frame, MissionContext, TargetReport, UsageStats
from vivid2.stack.reference.agents import (DEPTH_SATURATION_M, LANDING_OVERHEAD_S, LOOK_MIN_AGL_M, MAX_GUARD_CLIMBS,
                                           NO_FRAME_RETRY_S, VERIFY_CLEARANCE_M, VERIFY_DESCENT_MPS, VERIFY_RADIUS_M,
                                           SearchAgent,
                                           camera_geometry, decision_record, geolocate, no_fly_floor_down,
                                           progress_along, waypoints_after)
from vivid2.stack.reference.controllers import DESCENT_MPS
from vivid2.stack.reference.lowflight import DipSettings
from vivid2.stack.reference.photo_map import MAP_CELL_M, PhotoMap
from vivid2.stack.reference.planners import follow_terrain
from vivid2.stack.reference.reasoners import camera_note, load_prompt, parse_assessment
from vivid2.terrain import TerrainModel
from vivid2.vlm.base import VLMError, VLMProvider, encode_jpeg_bytes, vlm_views

PHOTO_ACTIONS = ("continue", "inspect", "report", "replan", "end_mission")
CLOSEUP_DECISIONS = ("report", "dismiss", "look_again")
AFTER_LOOK = ("return", "skip", "replan", "end_mission")
PLAN_ACTIONS = ("fly", "keep_route", "end_mission")
PERSON_LENGTH_M = 1.7
VERTICAL_MPS = 3.0           # climbs and descents on the spot, before a new route
MEASURE_AGL_M = DEPTH_SATURATION_M - 15.0  # 50 m: low enough for the depth camera to reach trees and ground
PILOT_PROMPTS = ("ai_pilot_plan.md", "ai_pilot_photo.md", "ai_pilot_closeup.md")
TRIGGERS = {
    "start": "Before takeoff: plan the first route.",
    "route_done": "The drone has flown the whole route.",
    "asked": "You asked to plan again, after a photo.",
    "after_look": "You asked to plan again, after a closer look.",
}


def _judgement_schema(extra: Dict[str, Any]) -> Dict[str, Any]:
    props = {
        "target_found": {"type": "boolean"},
        "confidence": {"type": "number"},
        "point": {"type": "array", "items": {"type": "number"}},
        "description": {"type": "string"},
        "hazards": {"type": "array", "items": {"type": "string"}},
        **extra,
    }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


PHOTO_SCHEMA = _judgement_schema({"action": {"type": "string", "enum": list(PHOTO_ACTIONS)},
                                  "reason": {"type": "string"}})
CLOSEUP_SCHEMA = _judgement_schema({"decision": {"type": "string", "enum": list(CLOSEUP_DECISIONS)},
                                    "after": {"type": "string", "enum": list(AFTER_LOOK)},
                                    "reason": {"type": "string"}})
CHOICE_KEYS = ("action", "decision", "after", "reason")
PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(PLAN_ACTIONS)},
        "height_m": {"type": "number"},
        "waypoints": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "note": {"type": "string"},
    },
    "required": ["action", "height_m", "waypoints", "note"],
    "additionalProperties": False,
}


@dataclass
class PilotLimits:
    """What our code holds the AI pilot to (all recorded in the run's config hash)."""

    min_height_m: float = 40.0     # search height above the ground: trees in VIVID 2's maps reach about 31 m
    max_height_m: float = 120.0    # a common legal ceiling
    max_plans: int = 30            # plan calls per mission (the model is told)
    max_closeups: int = 5          # close-ups per closer look
    max_waypoints: int = 100
    edge_inset_m: float = 2.0      # waypoints outside the search area are moved this far inside it
    map_cell_m: float = MAP_CELL_M
    map_max_side_px: int = 1024

    def describe(self) -> Dict[str, Any]:
        return asdict(self)


def _prompt_text(name: str) -> str:
    return resources.files("vivid2.vlm.prompts").joinpath(name).read_text(encoding="utf-8")


def _as_float(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _path_length(path: Sequence[Sequence[float]]) -> float:
    p = np.asarray(path, float)
    return float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def into_polygon(p: Sequence[float], polygon: np.ndarray, inset_m: float) -> Tuple[np.ndarray, float]:
    """``p`` (north, east), or the point ``inset_m`` inside the polygon nearest to it; and how far it moved."""
    p = np.asarray(p, float)[:2]
    if points_in_polygon(p[None, :], polygon)[0]:
        return p, 0.0
    best, best_d = None, np.inf
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        ab = b - a
        t = float(np.clip(np.dot(p - a, ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0))
        q = a + t * ab
        d = float(np.linalg.norm(q - p))
        if d < best_d:
            best, best_d = q, d
    centre = polygon.mean(axis=0)
    q = best
    for _ in range(20):  # step towards the middle until inside (by inset_m for a convex area)
        to_c = centre - q
        dist = float(np.linalg.norm(to_c))
        if dist < 1e-6:
            break
        cand = q + to_c / dist * min(inset_m, dist)
        if points_in_polygon(cand[None, :], polygon)[0]:
            q = cand
            break
        q = q + to_c / dist * min(max(inset_m, 1.0), dist)
    return q, float(np.linalg.norm(q - p))


class PilotReasoner:
    """The pilot's model calls: judging a search photo or a close-up and choosing what to do, and planning."""

    name = "ai_pilot_reasoner"

    def __init__(self, provider: VLMProvider, mission: Optional[str] = None, system: Optional[str] = None):
        self.provider = provider
        self.system = system
        self.mission = mission  # the mission type whose photo prompt is used (None: from the mission spec)
        self.texts = {n: _prompt_text(n) for n in PILOT_PROMPTS}
        self._templates: Dict[str, str] = {}

    def prompt_sha(self) -> str:
        """The prompts' fingerprint, so a changed prompt makes the runner fly again."""
        h = hashlib.sha256()
        for n in PILOT_PROMPTS:
            h.update(self.texts[n].encode("utf-8") + b"\0")
        if self.mission:
            h.update(load_prompt(self.mission).encode("utf-8"))
        return h.hexdigest()[:12]

    # -- photos -------------------------------------------------------------------------------
    def judgement_prompt(self, mission, height_m: float) -> str:
        """The mission's photo prompt (the ``vlm`` agent's) at the drone's height, without its next_action
        line: the pilot's choices take its place at the end of the answer list."""
        tpl = self._templates.setdefault(mission.mission, load_prompt(mission.mission))
        text = tpl.format(altitude_m=height_m, brief=mission.brief, detections_block="")
        lines = [ln for ln in text.split("\n") if not ln.startswith("- next_action:")]
        return "\n".join(lines).rstrip("\n") + "\n"

    def judge(self, frame: Frame, mission, height_m: float, block: str, closeup: bool,
              known: Sequence[Tuple[str, Sequence[float]]] = ()
              ) -> Tuple[Assessment, Dict[str, Any], UsageStats, Dict[str, Any]]:
        """Ask about one photo: the assessment, the choice fields, the usage, and what was sent.

        ``block`` is the pilot's text (choices and status), with ``{known}`` where the spots already
        reported or dismissed that fall inside the image are listed. What was sent is the prompt, the
        model's whole reply, the image's place in the frame (``view``: x0, y0, width, height, sx, sy;
        frame pixel = x0 + u * sx) and, when the image is a crop, its JPEG bytes."""
        focus = getattr(frame, "focus", None)
        view = vlm_views(frame.jpeg if frame.jpeg is not None else frame.rgb, "1x1", focus=focus)[0]
        focused = focus is not None and bool(view.x0 or view.y0 or view.width < frame.width)
        spots = []
        for label, ned in known:
            p = world_to_pixel(ned, frame.cam_pos, frame.cam_q, frame.width, frame.height, frame.fov_deg)
            if p is None:
                continue
            u, v = (p[0] - view.x0) / view.sx, (p[1] - view.y0) / view.sy
            if 0 <= u < view.width and 0 <= v < view.height:
                spots.append(f"{label} near point [{1000 * u / view.width:.0f}, {1000 * v / view.height:.0f}]")
        known_text = ("\nAlready handled, inside this image: " + "; ".join(spots) + ".") if spots else ""
        prompt = self.judgement_prompt(mission, height_m) + block.replace("{known}", known_text) + camera_note(frame)
        if focused:
            prompt += ("\n\nThe drone has descended over a possible sighting for a closer look. This image is a "
                       "full-resolution crop of the camera frame centred on that spot (a digital zoom).")
        sent: Dict[str, Any] = {
            "prompt": prompt, "reply": None,
            "view": [round(float(view.x0), 1), round(float(view.y0), 1), int(view.width), int(view.height),
                     round(float(view.sx), 4), round(float(view.sy), 4)],
            "jpeg": view.jpeg if focused else None,
        }
        try:
            out, usage = self.provider.query([view.jpeg], prompt, CLOSEUP_SCHEMA if closeup else PHOTO_SCHEMA,
                                             self.system)
        except VLMError as e:
            return Assessment(False, 0.0, raw={"error": str(e)}), {}, UsageStats(model=self.provider.model), sent
        sent["reply"] = out
        try:
            a = parse_assessment(out, view.width, view.height)
        except ValueError as e:
            return Assessment(False, 0.0, raw={"error": f"invalid reply: {e}", "reply": out}), {}, usage, sent
        if a.pixel is not None:
            a.pixel = view.to_frame(*a.pixel)
        choice = {k: out.get(k) for k in CHOICE_KEYS if k in out}
        # The point the model chose, in frame pixels, even with target_found false: "inspect" on a spot
        # the model isn't sure of is its decision to make. (The assessment keeps the shared parsing, so
        # the decisions record is scored as for any other stack.)
        pt = out.get("point")
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            u, v = _as_float(pt[0]), _as_float(pt[1])
            if u is not None and v is not None and 0 <= u <= 1000 and 0 <= v <= 1000:
                choice["point_px"] = view.to_frame(u / 1000.0 * view.width, v / 1000.0 * view.height)
        return a, choice, usage, sent

    # -- plans --------------------------------------------------------------------------------
    def plan(self, images: List[bytes], prompt: str) -> Tuple[Optional[Dict[str, Any]], UsageStats, Optional[str]]:
        try:
            out, usage = self.provider.query(images, prompt, PLAN_SCHEMA, self.system)
        except VLMError as e:
            return None, UsageStats(model=self.provider.model), str(e)
        return out, usage, None


class PilotAgent(SearchAgent):
    """A single drone flown by its AI model's decisions (module docstring)."""

    def __init__(self, name: str, reasoner: PilotReasoner, frame_period_s: float = 2.0,
                 limits: Optional[PilotLimits] = None, damage_mapper=None):
        super().__init__(name, planner=None, reasoner=reasoner, perception=None, frame_period_s=frame_period_s,
                         damage_mapper=damage_mapper)
        self.limits = limits or PilotLimits()
        self.low = DipSettings()  # the tree guard's settings and canopy map (the pilot never dips)
        self.canopy_max_depth_m = DEPTH_SATURATION_M  # the depth camera's 16-bit range: farther returns are not surfaces

    def describe(self) -> Dict[str, Any]:
        provider = self.reasoner.provider
        g = self.low
        return {
            "agent": self.name,
            "pilot": "ai",
            "reasoner": self.reasoner.name,
            "reasoner_model": getattr(provider, "model", None),
            "frame_period_s": self.frame_period_s,
            "limits": self.limits.describe(),
            "guard": {"clearance_m": g.guard_clearance_m, "lookahead_m": g.guard_lookahead_m,
                      "half_width_m": g.guard_half_width_m, "max_climbs": MAX_GUARD_CLIMBS,
                      "max_depth_m": self.canopy_max_depth_m},
            "look": {"approach": "line_of_sight", "aim": "candidate", "min_height_m": LOOK_MIN_AGL_M,
                     "clearance_m": VERIFY_CLEARANCE_M, "measure_from_m": MEASURE_AGL_M, "inside_area": True,
                     "unmeasured_floor_m": MEASURE_AGL_M},
            "geolocate": "depth_or_terrain_ray",
            "prompts": self.reasoner.prompt_sha(),
            **({"damage_mapper": self.mapper.describe()} if self.mapper is not None else {}),
            "params": {"provider": provider.fingerprint() if hasattr(provider, "fingerprint") else None},
        }

    # -- the mission ---------------------------------------------------------------------------
    async def run(self, ctx: MissionContext) -> None:
        m = ctx.mission
        lim = self.limits
        self._wh, self._fov = await camera_geometry(ctx)
        self._terrain = m.terrain if m.terrain is not None else TerrainModel.flat(m.ground_down_m)
        self._height = float(np.clip(m.altitude_m, lim.min_height_m, lim.max_height_m))
        self._survey_down = m.ground_down_m - self._height
        self._lf_start(m, self._wh, self._fov)
        self._follow = (self._terrain, self._height)  # the pilot always follows the ground
        self.map = PhotoMap(m.search_polygon_ne, self._terrain, start_ne=m.start_ned[:2], cell_m=lim.map_cell_m,
                            canopy=self._canopy)
        self._reports: List[Dict[str, Any]] = []
        self._dismissed: List[np.ndarray] = []
        self._reported = []
        self._look_s: List[float] = []
        self._looks = 0
        self._plans = 0
        self._routes = 0
        self._notes: List[str] = []  # what the autopilot changed, for the next plan call
        self._track_ne: List[List[float]] = [[float(m.start_ned[0]), float(m.start_ned[1])]]
        self._path = []
        self._marks: List[Tuple[int, float, float]] = []  # the current route's waypoints as the model numbered them
        self._along_m = 0.0
        self._airborne = False
        self._ended_by: Optional[str] = None

        plan = await self._ask_plan(ctx, "start")
        if plan is not None and plan["action"] == "fly":
            await self._fly_route(ctx, plan, takeoff=True)
            await self._search(ctx)
        else:
            self._ended_by = "ai" if plan is not None else "no_plan"
        if self._ended_by is None:
            self._ended_by = "stopped"  # the time limit, or the control team has everyone
        self._event(ctx, "mission_end", by=self._ended_by, map_seen_pct=round(100.0 * self.map.seen_share(), 2),
                    plans=self._plans, looks=self._looks)
        await self._map_finish(ctx)
        if self._airborne:
            await self._go_home(ctx)

    async def _search(self, ctx: MissionContext) -> None:
        while not ctx.should_stop():
            if ctx.controller.path_done():
                plan = await self._ask_plan(ctx, "route_done")
                if plan is None or plan["action"] != "fly":
                    self._ended_by = "ai" if plan is not None else "no_plan"
                    return
                await self._fly_route(ctx, plan)
                continue
            t_loop = ctx.elapsed_s()
            frame = await ctx.get_frame()
            if frame is None:
                await ctx.sleep(NO_FRAME_RETRY_S)
                continue
            self._observe(ctx, frame)
            self._track(ctx, frame.cam_pos, t_loop)
            before = self._climbed_m
            if await self._lf_guard(ctx):
                self._notes.append(f"the tree guard climbed {self._climbed_m - before:.0f} m because trees ahead "
                                   "came too close")
                continue
            step = await self._photo_step(ctx, frame)
            await self._map(ctx, frame)
            if step == "end":
                return
            if step == "moved":
                continue
            await self._pace(ctx, t_loop)

    def _all_found(self, ctx: MissionContext) -> bool:
        return False  # the AI decides when the search is over

    # -- records -------------------------------------------------------------------------------
    def _now_ns(self, ctx: MissionContext) -> int:
        """Sim time now where the context gives it (the live runner), else the newest photo's."""
        now = getattr(ctx, "sim_time_or_last", None)
        if callable(now):
            try:
                return int(now())
            except Exception:
                pass
        return int(self._t_ns)

    def _event(self, ctx: MissionContext, kind: str, **kw) -> None:
        ctx.log("events", {"t": self._now_ns(ctx), "kind": kind, "mission_s": round(ctx.elapsed_s(), 3), **kw})

    def _observe(self, ctx: MissionContext, frame: Frame) -> None:
        self._lf_observe(frame)
        self.map.add(frame, drone=getattr(ctx, "drone_id", "Drone1"), t_s=ctx.elapsed_s())
        p = [float(frame.cam_pos[0]), float(frame.cam_pos[1])]
        if math.hypot(p[0] - self._track_ne[-1][0], p[1] - self._track_ne[-1][1]) > 1.0:
            self._track_ne.append(p)

    def _report(self, ctx: MissionContext, ned, a: Assessment, frame: Frame, how: str) -> None:
        ned = np.asarray(ned, float)
        self._reports.append({"ned": ned, "how": how, "mission_s": ctx.elapsed_s()})
        self._reported.append(ned)
        ctx.report_target(TargetReport(ned=ned, confidence=a.confidence, source=self.reasoner.name,
                                       frame_id=frame.frame_id, t_ns=frame.t_ns, note=a.description))
        self._event(ctx, "pilot_report", how=how, frame_id=frame.frame_id, ned=[round(float(v), 2) for v in ned])

    # -- what the model is told ----------------------------------------------------------------
    def _height_now(self, ctx: MissionContext) -> float:
        pos, _ = ctx.pose()
        return float(self._terrain.down_at(pos[0], pos[1])) - float(pos[2])

    def _home_s(self, ctx: MissionContext) -> float:
        m = ctx.mission
        pos, _ = ctx.pose()
        d = math.hypot(pos[0] - m.start_ned[0], pos[1] - m.start_ned[1])
        return d / m.max_speed_mps + max(0.0, m.start_ned[2] - pos[2]) / DESCENT_MPS + LANDING_OVERHEAD_S

    def _home_text(self, ctx: MissionContext) -> str:
        return "" if ctx.mission.control_link else " and fly home"

    def _look_time_text(self) -> str:
        if not self._look_s:
            return ""
        return f" (a closer look has taken {np.mean(self._look_s):.0f} s on average so far)"

    def _known(self) -> List[Tuple[str, Sequence[float]]]:
        return ([(f"P{k} (reported)", r["ned"]) for k, r in enumerate(self._reports, 1)]
                + [("a spot you dismissed", d) for d in self._dismissed])

    def _photo_status(self, ctx: MissionContext) -> str:
        m = ctx.mission
        return (f"mission time {ctx.elapsed_s():.0f} s of {m.timeout_s:.0f} s; {len(self._reports)} of "
                f"{m.expected_targets} missing people reported; {self._looks} closer looks so far; flying "
                f"{self._height_now(ctx):.0f} m above the ground.")

    def _route_left(self) -> List[List[float]]:
        return waypoints_after(self._path, self._along_m) if self._path else []

    def _marks_left(self) -> List[Tuple[int, float, float]]:
        """The model's own waypoints still ahead on the route: (its number, north, east). They are points
        of the route (ground following only adds points between them), found again by position because
        the route is rebuilt from the drone's position after a closer look or a climb."""
        ahead = np.asarray([w[:2] for w in self._route_left()], float).reshape(-1, 2)
        if not len(ahead):
            return []
        return [(k, n, e) for k, n, e in self._marks
                if float(np.min(np.hypot(ahead[:, 0] - n, ahead[:, 1] - e))) < 0.05]

    def _plan_status(self, ctx: MissionContext, trigger: str) -> Tuple[str, Dict[str, Any]]:
        m = ctx.mission
        t = ctx.elapsed_s()
        pos, q = ctx.pose()
        lines = [TRIGGERS.get(trigger, trigger)]
        lines.append(f"Mission time: {t:.0f} s used of {m.timeout_s:.0f} s ({max(m.timeout_s - t, 0):.0f} s left).")
        energy = (f" of an energy budget of {m.energy_budget_m:.0f} m ({m.energy_budget_m - self._odo_m:.0f} m left)"
                  if m.energy_budget_m else "")
        lines.append(f"Distance flown: {self._odo_m:.0f} m{energy}.")
        if self._airborne:
            lines.append(f"Drone: at [north, east] = [{pos[0]:.0f}, {pos[1]:.0f}], {self._height_now(ctx):.0f} m above "
                         f"the ground, facing {yaw_deg_of(q) % 360:.0f} degrees.")
        else:
            lines.append("Drone: on the ground at the launch point.")
        if not m.control_link:
            lines.append(f"Flying home from here and landing takes about {self._home_s(ctx):.0f} s; the drone must be "
                         "home before the mission time is up.")
        found = "; ".join(f"P{k} at [{r['ned'][0]:.0f}, {r['ned'][1]:.0f}] "
                          f"({'after a closer look' if r['how'] == 'after_look' else 'from a search photo'}, at "
                          f"{r['mission_s']:.0f} s)" for k, r in enumerate(self._reports, 1))
        lines.append(f"Missing people: {m.expected_targets}. Reported so far: {len(self._reports)}"
                     + (f": {found}." if found else "."))
        if self._looks:
            lines.append(f"Closer looks so far: {self._looks}, taking " + ", ".join(f"{s:.0f}" for s in self._look_s)
                         + " s; spots dismissed: " + str(len(self._dismissed)) + ".")
        else:
            lines.append("Closer looks so far: none.")
        seen = 100.0 * self.map.seen_share()
        lines.append(f"Search area photographed: {seen:.0f}%.")
        rest = self._route_left()
        if rest and self._airborne:
            marks = self._marks_left()
            lines.append(f"Current route: {_path_length([pos] + rest):.0f} m left to fly, through your waypoints "
                         f"{', '.join(str(k) for k, _, _ in marks) or 'none'} (numbered on the map), "
                         f"at {self._height:.0f} m.")
        else:
            lines.append("Current route: none.")
        if self._notes:
            lines.append("What the autopilot changed since your last plan: " + "; ".join(self._notes) + ".")
        lines.append(f"This is plan call {self._plans} of at most {self.limits.max_plans}.")
        summary = {"mission_s": round(t, 3), "reported": len(self._reports), "looks": self._looks,
                   "seen_pct": round(seen, 2), "odo_m": round(self._odo_m, 1), "route_left": len(rest),
                   "airborne": self._airborne}
        return "\n".join(lines), summary

    def _plan_prompt(self, ctx: MissionContext, status: str, problems: Sequence[str], grid_m: float) -> str:
        m = ctx.mission
        lim = self.limits
        (w, h), fov = self._wh, self._fov
        f = focal_px(w, fov)
        _, q = ctx.pose()
        depth_h = DEPTH_SATURATION_M - 5.0
        link = ("Reports reach the rescue team at once. The mission ends by itself when everyone has been found; "
                "the drone need not fly home." if m.control_link else
                "There is no link to the rescue team: the drone must fly home and land before the mission time is "
                "up. Ending the search flies it home.")
        text = self.reasoner.texts["ai_pilot_plan.md"].format(
            brief=m.brief, corners="\n".join(f"[{p[0]:.0f}, {p[1]:.0f}]" for p in m.search_polygon_ne),
            launch=f"[{m.start_ned[0]:.0f}, {m.start_ned[1]:.0f}]", grid=grid_m, status=status,
            kw=w / f, kl=h / f, w60=60 * w / f, l60=60 * h / f, yaw=yaw_deg_of(q) % 360,
            period=self.frame_period_s, speed=m.max_speed_mps, spacing=m.max_speed_mps * self.frame_period_s,
            px40=PERSON_LENGTH_M * f / 40, px60=PERSON_LENGTH_M * f / 60, px120=PERSON_LENGTH_M * f / 120,
            min_h=lim.min_height_m, max_h=lim.max_height_m, clearance=self.low.guard_clearance_m,
            depth_max=DEPTH_SATURATION_M, depth_h=depth_h, link_rule=link, max_plans=lim.max_plans,
            home=self._home_text(ctx), max_wp=lim.max_waypoints)
        if problems:
            text += ("\n\nYour last answer could not be used: " + "; ".join(problems) + ". Please answer again.")
        return text

    # -- planning ------------------------------------------------------------------------------
    async def _ask_plan(self, ctx: MissionContext, trigger: str) -> Optional[Dict[str, Any]]:
        """Ask the model for a plan (one retry if the answer can't be used); None if there is none."""
        lim = self.limits
        problems: List[str] = []
        for attempt in (1, 2):
            if self._plans >= lim.max_plans:
                self._event(ctx, "plan_limit", plans=self._plans)
                return None
            self._plans += 1
            n = self._plans
            status, summary = self._plan_status(ctx, trigger)
            pos, q = ctx.pose()
            rest = self._route_left()
            drawn = await ctx.think(
                self.map.render, lim.map_max_side_px, track=self._track_ne,
                route=([[float(pos[0]), float(pos[1])]] + [w[:2] for w in rest]) if rest and self._airborne else (),
                route_marks=self._marks_left() if rest and self._airborne else (),
                drone=pos[:2], drone_yaw_deg=yaw_deg_of(q), launch=ctx.mission.start_ned[:2],
                reports=[r["ned"][:2] for r in self._reports], dismissed=[d[:2] for d in self._dismissed])
            images = [encode_jpeg_bytes(drawn[k], max_side=4096, quality=90) for k in ("photo", "height")]
            maps = [ctx.save_file(f"pilot_maps/plan_{n:03d}_{k}.jpg", img) for k, img in zip(("photo", "height"), images)]
            grid = 50.0 if max(self.map.shape) * self.map.cell <= 700 else 100.0
            prompt = self._plan_prompt(ctx, status, problems, grid)
            t0 = ctx.elapsed_s()
            out, usage, err = await ctx.think(self.reasoner.plan, images, prompt)
            took = ctx.elapsed_s() - t0
            if out is None:
                plan, problems, repairs = None, [f"the model call failed ({err})"], []
            else:
                plan, problems, repairs = self._check_plan(ctx, out, trigger)
            rec: Dict[str, Any] = {
                "t": self._now_ns(ctx), "mission_s": round(t0, 3), "plan": n, "trigger": trigger, "attempt": attempt,
                "status": summary, "prompt": prompt, "output": out if out is not None else {"error": err},
                "problems": problems, "repairs": repairs,
                "latency_s": usage.latency_s, "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                "cost_usd": usage.cost_usd, "model": usage.model, "response_s": round(took, 3),
                "maps": [p for p in maps if p],
            }
            if usage.fallback:
                rec["fallback"] = True
            if plan is not None:
                rec["action"] = plan["action"]
                if plan["action"] == "fly":
                    rec["height_m"] = plan["height_m"]
                    rec["route"] = [[round(p[0], 2), round(p[1], 2)] for p in plan["waypoints"]]
            ctx.log("plans", rec)
            if plan is not None:
                self._notes = list(repairs)
                return plan
        return None

    def _check_plan(self, ctx: MissionContext, out: Dict[str, Any], trigger: str):
        """(plan or None, problems, repairs): a plan our code can fly, and what it had to change."""
        lim = self.limits
        action = out.get("action") if isinstance(out, dict) else None
        if action not in PLAN_ACTIONS:
            return None, [f"action must be one of {', '.join(PLAN_ACTIONS)}"], []
        if action == "end_mission":
            return {"action": "end_mission"}, [], []
        if action == "keep_route":
            if not (self._airborne and self._route_left()):
                return None, ["there is no route left to keep: answer fly with a new route, or end_mission"], []
            return {"action": "keep_route"}, [], []
        repairs: List[str] = []
        raw = out.get("waypoints")
        wps: List[List[float]] = []
        unreadable = 0
        for p in raw if isinstance(raw, list) else []:
            if isinstance(p, (list, tuple)) and len(p) >= 2 and _as_float(p[0]) is not None and _as_float(p[1]) is not None:
                wps.append([float(p[0]), float(p[1])])
            else:
                unreadable += 1
        if not wps:
            return None, ["fly needs at least one waypoint as [north, east]"], []
        if unreadable:
            repairs.append(f"left out {unreadable} unreadable waypoints")
        if len(wps) > lim.max_waypoints:
            repairs.append(f"kept the first {lim.max_waypoints} of {len(wps)} waypoints")
            wps = wps[:lim.max_waypoints]
        poly = np.asarray(ctx.mission.search_polygon_ne, float)[:, :2]
        moved = []
        for k, p in enumerate(wps):
            q, d = into_polygon(p, poly, lim.edge_inset_m)
            if d > 0:
                wps[k] = [float(q[0]), float(q[1])]
                moved.append(d)
        if moved:
            repairs.append(f"moved {len(moved)} waypoints into the search area (the farthest by {max(moved):.0f} m)")
        height = _as_float(out.get("height_m"))
        if height is None:
            height = self._height
            repairs.append(f"no height given: kept {height:.0f} m")
        clamped = float(np.clip(height, lim.min_height_m, lim.max_height_m))
        if clamped != height:
            repairs.append(f"height {height:.0f} m is outside {lim.min_height_m:.0f}-{lim.max_height_m:.0f} m: "
                           f"used {clamped:.0f} m")
        return {"action": "fly", "height_m": clamped, "waypoints": wps}, [], repairs

    async def _fly_route(self, ctx: MissionContext, plan: Dict[str, Any], takeoff: bool = False) -> None:
        """Fly a new route: ground following at the chosen height, kept clear of measured trees and
        no-fly ceilings, from where the drone is (or from the launch point at takeoff)."""
        m = ctx.mission
        self._height = float(plan["height_m"])
        self._follow = (self._terrain, self._height)
        self._climbed_m, self._climbs = 0.0, 0
        pos, _ = ctx.pose()
        start = [float(m.start_ned[0]), float(m.start_ned[1])] if takeoff else [float(pos[0]), float(pos[1])]
        path = follow_terrain([start] + plan["waypoints"], self._terrain, self._height)
        self._marks = [(k, float(p[0]), float(p[1])) for k, p in enumerate(plan["waypoints"], 1)]
        raised = self._keep_clear(m, path)
        if raised["trees"] or raised["no_fly"]:
            self._notes.append(f"flew higher than {self._height:.0f} m over {raised['trees']} route points near "
                               f"measured trees and {raised['no_fly']} in no-fly areas")
        self._routes += 1
        self._event(ctx, "route_set", route=self._routes, height_m=self._height, waypoints=len(plan["waypoints"]),
                    length_m=round(_path_length(path), 1), raised=raised, takeoff=takeoff)
        if takeoff:
            await ctx.controller.takeoff(path[0][2])
            self._airborne = True
        else:
            await ctx.controller.goto([float(pos[0]), float(pos[1]), path[0][2]], VERTICAL_MPS)
        here, _ = ctx.pose()
        self._set_path(ctx, [[float(v) for v in here]] + [list(w) for w in path[1:]])
        await ctx.controller.fly_path(path[1:], m.max_speed_mps)

    def _keep_clear(self, m, path: List[List[float]]) -> Dict[str, int]:
        """Raise route points (in place) above no-fly ceilings and the trees the depth camera measured."""
        trees = nofly = 0
        clearance = self.low.guard_clearance_m
        for k, w in enumerate(path):
            floor = no_fly_floor_down(m, w[0], w[1])
            if floor is not None and w[2] > floor:
                w[2] = floor
                nofly += 1
            if self._canopy is not None:
                a = path[k - 1] if k else w
                top = self._canopy.highest_in_corridor(a, w, self.low.guard_half_width_m)
                if top is not None and w[2] > top - clearance:
                    w[2] = top - clearance
                    if k:
                        path[k - 1][2] = min(path[k - 1][2], w[2])
                    trees += 1
        return {"trees": trees, "no_fly": nofly}

    async def _replan(self, ctx: MissionContext, trigger: str) -> str:
        """Plan again: "moved" (a new route, or back on the route), "continue" (keep the route) or "end".

        Asked for after a photo, the drone hovers while the model plans, as a pilot would: flying on
        meanwhile would leave a stretch of the route without photos. After a closer look it is
        already stopped, and ``_rejoin`` takes it back to the route if the model keeps it."""
        hovering = trigger == "asked" and self._airborne
        if hovering:
            await ctx.controller.hover()
        plan = await self._ask_plan(ctx, trigger)
        if plan is not None and plan["action"] == "end_mission":
            self._ended_by = "ai"
            return "end"
        if plan is not None and plan["action"] == "fly":
            await self._fly_route(ctx, plan)
            return "moved"
        if not self._route_left():
            self._ended_by = "no_plan"
            return "end"
        if hovering:  # keep the route (or no plan): fly on from here
            await self._resume(ctx)
            return "moved"
        return "continue"

    # -- photos --------------------------------------------------------------------------------
    async def _judge(self, ctx: MissionContext, frame: Frame, phase: str, closeup: Optional[Tuple[int, float]] = None):
        """One model call on a photo, logged in ``decisions`` (scored like any reasoner's)."""
        home = self._home_text(ctx)
        if closeup is None:
            block = self.reasoner.texts["ai_pilot_photo.md"].format(look_time=self._look_time_text(), home=home,
                                                                 status=self._photo_status(ctx), known="{known}")
        else:
            block = self.reasoner.texts["ai_pilot_closeup.md"].format(home=home, seen_from=closeup[1], k=closeup[0],
                                                                   max_k=self.limits.max_closeups,
                                                                   status=self._photo_status(ctx), known="{known}")
        height = float(self._terrain.down_at(frame.cam_pos[0], frame.cam_pos[1])) - float(frame.cam_pos[2])
        t0 = ctx.elapsed_s()
        a, choice, usage, sent = await ctx.think(self.reasoner.judge, frame, ctx.mission, height, block,
                                                 closeup is not None, self._known())
        took = ctx.elapsed_s() - t0
        key = "decision" if closeup is not None else "action"
        a.next_action = str(choice.get(key) or "none")
        rec = decision_record(frame, a, usage)
        keys = ("decision", "after", "reason") if closeup is not None else ("action", "reason")
        rec["output"].update({k: choice.get(k) for k in keys})
        # Everything needed to study the step later: the prompt, the whole reply, and the image sent
        # (the frame is in the frame bank; a close-up's crop is saved beside it).
        rec.update({"phase": phase, "response_s": round(took, 3), "prompt": sent["prompt"], "reply": sent["reply"],
                    "view": sent["view"]})
        if sent["jpeg"] is not None:
            look = f"look_{self._looks:02d}_" if closeup is not None else ""
            rec["image"] = ctx.save_file(f"pilot_views/{look}{frame.frame_id}.jpg", sent["jpeg"])
        ctx.log("decisions", rec)
        self._assess_s = took if not getattr(self, "_assess_s", 0.0) else 0.8 * self._assess_s + 0.2 * took
        return a, choice

    async def _photo_step(self, ctx: MissionContext, frame: Frame) -> str:
        """One search photo: "continue", "moved" (the drone left its route) or "end"."""
        m = ctx.mission
        a, choice = await self._judge(ctx, frame, "survey")
        action = choice.get("action") if choice.get("action") in PHOTO_ACTIONS else "continue"
        ned = None
        if action in ("inspect", "report"):
            px = a.pixel or choice.get("point_px")
            if px:
                a = replace(a, pixel=px)  # the model's point, whether or not it is sure there is a person
                ned = geolocate(frame, px[0], px[1], m.ground_down_m, m.terrain)
            if ned is None:
                self._event(ctx, "pilot_ignored", action=action, frame_id=frame.frame_id,
                            reason="no point" if not px else "no ground point")
                action = "continue"
        if action == "inspect":
            after = await self._inspect(ctx, frame, a, ned)
            if ctx.should_stop():
                return "end"
            if after == "end_mission":
                self._ended_by = "ai"
                return "end"
            return "moved" if await self._rejoin(ctx, after) else "end"
        if action == "report":
            self._report(ctx, ned, a, frame, "direct")
            return "continue"
        if action == "replan":
            return await self._replan(ctx, "asked")
        if action == "end_mission":
            self._ended_by = "ai"
            return "end"
        return "continue"

    def _inside_area(self, m, n: float, e: float) -> Tuple[float, float, bool]:
        """(n, e), or the nearest point just inside the search area; and whether it moved. Closer looks
        stay inside it, like routes: a spot outside is looked at from the edge, the camera aimed at it."""
        q, d = into_polygon([n, e], np.asarray(m.search_polygon_ne, float)[:, :2], self.limits.edge_inset_m)
        return float(q[0]), float(q[1]), d > 0

    def _look_floor_down(self, n: float, e: float) -> float:
        """The lowest a closer look may go over (n, e), as NED down: VERIFY_CLEARANCE_M above the highest
        surface the depth camera has measured within VERIFY_RADIUS_M (and LOOK_MIN_AGL_M above the coarse
        ground), or MEASURE_AGL_M above the coarse ground where it has measured nothing there."""
        ground = float(self._terrain.down_at(n, e))
        top = self._canopy.highest_within(n, e, VERIFY_RADIUS_M) if self._canopy is not None else None
        if top is None:
            return ground - MEASURE_AGL_M
        return min(top - VERIFY_CLEARANCE_M, ground - LOOK_MIN_AGL_M)

    async def _measure_first(self, ctx: MissionContext, frame: Frame, a: Assessment, ned: np.ndarray):
        """The photo (and the pixel) to plan a closer look on.

        The approach keeps clear of the obstacles the photo's depth shows around the candidate. From
        higher than MEASURE_AGL_M above it, depth does not reach the trees (it saturates at 65.5 m),
        so the drone first comes down the line of sight to MEASURE_AGL_M and takes a photo there. On
        that line the candidate keeps its bearing from the camera, so it stays in view."""
        ground = float(ned[2])
        cam = np.asarray(frame.cam_pos, float)
        seen_from = ground - float(cam[2])
        if seen_from <= MEASURE_AGL_M + 5.0:
            return frame, a, False
        p = ned + (MEASURE_AGL_M / seen_from) * (cam - ned)
        n, e, _ = self._inside_area(ctx.mission, float(p[0]), float(p[1]))
        p = np.array([n, e, min(float(p[2]), self._look_floor_down(n, e))])
        pos, _ = ctx.pose()
        level = min(float(pos[2]), self._survey_down_between(pos, p))
        await ctx.controller.goto([float(p[0]), float(p[1]), level], ctx.mission.max_speed_mps)
        await ctx.controller.goto([float(p[0]), float(p[1]), float(p[2])], VERIFY_DESCENT_MPS)
        for _ in range(20):
            shot = await ctx.get_frame()
            if shot is not None or ctx.should_stop():
                break
            await ctx.sleep(NO_FRAME_RETRY_S)
        if shot is None:
            return frame, a, False
        self._observe(ctx, shot)
        px = world_to_pixel(ned, shot.cam_pos, shot.cam_q, shot.width, shot.height, shot.fov_deg)
        if px is None or not (0 <= px[0] < shot.width and 0 <= px[1] < shot.height):
            return frame, a, False
        return shot, Assessment(True, a.confidence, pixel=(px[0], px[1]), description=a.description), True

    async def _inspect(self, ctx: MissionContext, frame: Frame, a: Assessment, ned: np.ndarray) -> str:
        """Fly the closer-look approach and let the model judge close-ups; returns its choice for after."""
        m = ctx.mission
        ground = float(ned[2])
        seen_from = ground - float(frame.cam_pos[2])
        survey_down = self._survey_down_at(frame.cam_pos[0], frame.cam_pos[1])
        self._looks += 1
        look_no = self._looks
        t_start = ctx.elapsed_s()
        pos, _ = ctx.pose()
        self._event(ctx, "verify_start", look=look_no, candidate=[float(v) for v in ned], confidence=a.confidence,
                    frame_id=frame.frame_id, seen_from_m=round(seen_from, 1))
        self._track(ctx, pos, ctx.elapsed_s())
        self._left_at = pos
        confirmed, decision, after, looks, best = False, None, "return", 0, 0.0
        aimed = False
        try:
            plan_frame, plan_a, measured = await self._measure_first(ctx, frame, a, ned)
            look, look_down, limited = self._look_point(m, plan_frame, plan_a, ned, survey_down)
            ln, le, clamped = self._inside_area(m, float(look[0]), float(look[1]))
            floor = self._look_floor_down(ln, le)
            raised = look_down > floor
            look_down = min(look_down, floor)
            look = np.array([ln, le, look_down])
            self._event(ctx, "look_point", look=look_no, height_m=round(ground - look_down, 2),
                        look_at=[float(look[0]), float(look[1]), look_down], measured_first=measured,
                        frame_id=plan_frame.frame_id, **({"no_fly_limited": True} if limited else {}),
                        **({"moved_into_area": True} if clamped else {}), **({"raised": True} if raised else {}))
            pos, _ = ctx.pose()
            level = min(float(pos[2]), self._survey_down_between(pos, look))
            await ctx.controller.goto([float(look[0]), float(look[1]), level], m.max_speed_mps)
            await ctx.controller.goto([float(look[0]), float(look[1]), look_down], VERIFY_DESCENT_MPS)
            aimed = await self._aim_at(ctx, ned)
            while looks < self.limits.max_closeups and not ctx.should_stop():
                close = await ctx.get_frame()
                if close is None:
                    await ctx.sleep(NO_FRAME_RETRY_S)
                    continue
                self._observe(ctx, close)
                looks += 1
                px = world_to_pixel(ned, close.cam_pos, close.cam_q, close.width, close.height, close.fov_deg)
                inside = px is not None and 0 <= px[0] < close.width and 0 <= px[1] < close.height
                close.focus = (px[0], px[1]) if inside else (close.width / 2.0, close.height / 2.0)
                ca, choice = await self._judge(ctx, close, "verify", closeup=(looks, seen_from))
                best = max(best, ca.confidence if ca.target_found else 0.0)
                decision = choice.get("decision") if choice.get("decision") in CLOSEUP_DECISIONS else None
                after = choice.get("after") if choice.get("after") in AFTER_LOOK else "return"
                if decision == "report":
                    at = None
                    px = ca.pixel or choice.get("point_px")
                    if px:
                        at = geolocate(close, px[0], px[1], m.ground_down_m, m.terrain)
                    self._report(ctx, at if at is not None else ned, ca, close, "after_look")
                    confirmed = True
                    break
                if decision == "dismiss":
                    break
            if not confirmed:
                self._dismissed.append(np.asarray(ned, float))
        finally:
            if aimed:
                await ctx.point_camera(tilt_deg=-90.0, pan_deg=0.0)  # back to straight down for the search
            self._look_s.append(ctx.elapsed_s() - t_start)
            self._event(ctx, "verify_end", look=look_no, confirmed=confirmed, decision=decision or "none",
                        after=after, looks=looks, confidence=best, votes=int(confirmed))
        return after

    async def _rejoin(self, ctx: MissionContext, after: str) -> bool:
        """After a closer look: back to where the drone left its route (``return``), on from the nearest
        point ahead (``skip``) or a new plan (``replan``). False if the mission ends."""
        m = ctx.mission
        look_no = self._looks
        self._event(ctx, "rejoin_start", look=look_no, choice=after, along_m=round(self._along_m, 1))
        outcome = after
        if after == "replan":
            r = await self._replan(ctx, "after_look")
            if r == "end":
                self._event(ctx, "rejoin_end", look=look_no, choice=after, outcome="end_mission", skipped_m=0.0)
                return False
            if r == "moved":
                self._event(ctx, "rejoin_end", look=look_no, choice=after, outcome="new_route", skipped_m=0.0)
                return True
            outcome, after = "kept_route", "return"  # kept the route (or no plan): back to it, the default
        pos, _ = ctx.pose()
        rest = waypoints_after(self._path, self._along_m)
        skipped = 0.0
        if after == "skip" and rest:
            ahead = progress_along(self._path, pos, self._along_m, _path_length(self._path))
            skipped = max(ahead - self._along_m, 0.0)
            self._along_m = ahead
            rest = waypoints_after(self._path, ahead)
        left = self._left_at
        if after == "skip" or left is None or not rest:
            down = self._survey_down_at(float(pos[0]), float(pos[1]))
            back = [float(pos[0]), float(pos[1]), down]
            await ctx.controller.goto(back, VERIFY_DESCENT_MPS)
            self._set_path(ctx, [back] + rest)
        else:
            down = self._survey_down_between(pos, left)  # clear of the ground on the straight way back
            await ctx.controller.goto([float(pos[0]), float(pos[1]), down], VERIFY_DESCENT_MPS)
            back = [float(left[0]), float(left[1]), down]
            await ctx.controller.goto(back, m.max_speed_mps)
            self._set_path(ctx, [back] + rest)
        self._event(ctx, "rejoin_end", look=look_no, choice=after, outcome=outcome, skipped_m=round(skipped, 1))
        if rest:
            await ctx.controller.fly_path(rest, m.max_speed_mps)
        return True
