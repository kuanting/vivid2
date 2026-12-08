"""Fly a VIVID 2 Lite plan in the simulator (the course fly-off, and checks of Lite against VIVID 2).

The plan is the text a student submits to the planning competition (``vivid2.lite.core.parse_plan``):
waypoints ``wp N E ALT SPEED [TILT PAN]`` (ALT = metres above the home pad's ground) or time-stamped
setpoints ``sp T N E ALT ...``. The agent takes off straight up to the first point's height, flies the plan
with Project AirSim's own controller (runs of waypoints with the same speed and camera angles become one path;
setpoints become waypoints at the speed that keeps their timing; the plan's controller gains apply in Lite
only), and takes a search photo every ``frame_period_s`` of mission time, as Lite does.

With a detector (``--yolo-model``: a student's ONNX model), each detection at or above the threshold is put on
the ground and reported (one report per 15 m); without one the agent only records, and the photos' ground
truth tells who the flight saw (``tools/lite_validate.py``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from vivid2.lite.core import parse_plan
from vivid2.stack.base import Agent, MissionContext, Perception, TargetReport
from vivid2.stack.reference.agents import NO_FRAME_RETRY_S, geolocate, pace
from vivid2.terrain import TerrainModel

REPORT_SEPARATION_M = 15.0


def plan_legs(plan, home_down: float) -> List[Dict[str, Any]]:
    """Groups of consecutive NED waypoints flown at one speed with one camera pointing."""
    legs: List[Dict[str, Any]] = []
    if plan.kind == "wp":
        for n, e, alt, speed, tilt, pan in plan.points:
            key = (round(float(speed), 3), round(float(tilt), 2), round(float(pan), 2))
            p = [float(n), float(e), home_down - float(alt)]
            if legs and legs[-1]["key"] == key:
                legs[-1]["path"].append(p)
            else:
                legs.append({"key": key, "speed": key[0], "tilt": key[1], "pan": key[2], "path": [p]})
        return legs
    prev_t, prev_p = 0.0, None
    for row in plan.points:  # t n e alt vn ve vup tilt pan
        t, n, e, alt = (float(x) for x in row[:4])
        tilt, pan = round(float(row[-2]), 2), round(float(row[-1]), 2)
        p = [n, e, home_down - alt]
        # the speed that keeps the setpoints' timing, to the nearest 1 m/s (finer steps would break the path
        # into many short fly_path calls)
        speed = 2.0 if prev_p is None else math.dist(p, prev_p) / max(t - prev_t, 0.2)
        key = (float(min(max(round(speed), 1), 15)), tilt, pan)
        if legs and legs[-1]["key"] == key:
            legs[-1]["path"].append(p)
        else:
            legs.append({"key": key, "speed": key[0], "tilt": tilt, "pan": pan, "path": [p]})
        prev_t, prev_p = t, p
    return legs


class PlanFollowerAgent(Agent):
    def __init__(self, name: str, plan_text: str, terrain: Optional[TerrainModel], frame_period_s: float = 1.0,
                 perception: Optional[Perception] = None, threshold: float = 0.3, plan_label: str = ""):
        self.name = name
        self.plan_text = plan_text
        self.plan = parse_plan(plan_text)
        self.terrain = terrain
        self.frame_period_s = frame_period_s
        self.perception = perception
        self.threshold = threshold
        self.plan_label = plan_label
        self._reported: List[np.ndarray] = []

    def describe(self) -> Dict[str, Any]:
        import hashlib

        return {"agent": self.name, "plan": self.plan_label,
                "plan_sha8": hashlib.sha256(self.plan_text.encode()).hexdigest()[:8],
                "frame_period_s": self.frame_period_s, "threshold": self.threshold,
                "perception": getattr(self.perception, "name", None)}

    def _home_down(self, ctx: MissionContext) -> float:
        n, e = ctx.mission.start_ned[0], ctx.mission.start_ned[1]
        if self.terrain is not None:
            return float(self.terrain.down_at(n, e))
        return float(ctx.mission.ground_down_m)

    async def run(self, ctx: MissionContext) -> None:
        home_down = self._home_down(ctx)
        legs = plan_legs(self.plan, home_down)
        ctx.log("events", {"t": int(ctx.elapsed_s() * 1e9), "kind": "plan", "legs": len(legs),
                           "points": int(len(self.plan.points)), "home_down": home_down})
        first = legs[0]["path"][0]
        await ctx.controller.takeoff(first[2])
        tilt = pan = None
        for leg in legs:
            if ctx.should_stop():
                break
            if (leg["tilt"], leg["pan"]) != (tilt, pan):
                tilt, pan = leg["tilt"], leg["pan"]
                try:
                    await ctx.point_camera(tilt_deg=tilt, pan_deg=pan)
                except NotImplementedError:
                    pass
            await ctx.controller.fly_path(leg["path"], leg["speed"], heading="travel")
            while not ctx.should_stop() and not ctx.controller.path_done():
                t_loop = ctx.elapsed_s()
                frame = await ctx.get_frame()
                if frame is None:
                    await ctx.sleep(NO_FRAME_RETRY_S)
                    continue
                if self.perception is not None:
                    await self._detect(ctx, frame)
                await pace(ctx, t_loop, self.frame_period_s)
        await ctx.controller.hover()

    async def _detect(self, ctx: MissionContext, frame) -> None:
        dets = await ctx.think(self.perception.detect, frame)
        ctx.log("detections", {"frame_id": frame.frame_id, "t": frame.t_ns,
                               "dets": [{"label": d.label, "bbox": list(d.bbox), "score": d.score} for d in dets]})
        for d in sorted(dets, key=lambda d: -d.score):
            if d.score < self.threshold:
                break
            u, v = d.center
            p = geolocate(frame, u, v, ctx.mission.ground_down_m, self.terrain)
            if p is None or any(np.hypot(*(p[:2] - q[:2])) < REPORT_SEPARATION_M for q in self._reported):
                continue
            self._reported.append(p)
            ctx.report_target(TargetReport(ned=[float(x) for x in p], confidence=float(d.score),
                                           source=self.name, frame_id=frame.frame_id, t_ns=frame.t_ns,
                                           note="plan follower detection"))
