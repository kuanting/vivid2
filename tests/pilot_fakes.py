"""A scripted AI pilot for offline tests of vivid2.stack.reference.ai_pilot (no model, no sim).

``ScriptedPilot`` answers the pilot's model calls the way a careful pilot would: it plans lawnmower
lanes, inspects what it sees in a photo (it reads the fake world's ground truth, which only a test
may), reports after one close-up and then does ``after``, and ends the mission when the route is done.
"""
from __future__ import annotations

import re

import numpy as np

from conftest import FakeWorld
from vivid2.stack.base import UsageStats
from vivid2.vlm.base import VLMProvider


class PilotWorld(FakeWorld):
    """FakeWorld that remembers its last photo, so the scripted model can 'see' it."""

    last = None

    async def get_frame(self, camera=None):
        self.last = await super().get_frame(camera)
        return self.last


def lanes(polygon, height, inset=5.0, kw=960 / (480 / np.tan(np.radians(40)))):
    """A lawnmower route over the polygon's bounding box, north-south lanes."""
    p = np.asarray(polygon, float)
    n0, n1 = p[:, 0].min() + inset, p[:, 0].max() - inset
    e0, e1 = p[:, 1].min() + inset, p[:, 1].max() - inset
    es = list(np.arange(e0, e1, 0.8 * kw * height)) + [e1]
    out = []
    for k, e in enumerate(es):
        out += [[n0, e], [n1, e]] if k % 2 == 0 else [[n1, e], [n0, e]]
    return out


class ScriptedPilot(VLMProvider):
    """Answers like a careful pilot: plans lanes, inspects what it sees (unless already handled), reports
    after one close-up, then ``after``; ends the mission when the route is done."""

    model = "scripted"

    def __init__(self, world, height=40.0, photo_action="inspect", after="return", plans=None, unsure=False):
        self.world = world
        self.unsure = unsure  # target_found false on every answer, but still the point and the choice
        self.height = height
        self.photo_action = photo_action
        self.after = after
        self.plans = list(plans or [])  # canned plan answers, used first
        self.prompts = []

    def usage(self):
        return UsageStats(latency_s=0.1, input_tokens=100, output_tokens=20, cost_usd=0.01, model=self.model)

    def query(self, images, prompt, schema, system=None):
        self.prompts.append((schema, prompt, len(images)))
        props = schema["properties"]
        if "waypoints" in props:
            if self.plans:
                return self.plans.pop(0), self.usage()
            if "Before takeoff" in prompt:
                return {"action": "fly", "height_m": self.height,
                        "waypoints": lanes(self.world.mission.search_polygon_ne, self.height), "note": "lanes"}, self.usage()
            return {"action": "end_mission", "height_m": 0, "waypoints": [], "note": "done"}, self.usage()
        f = self.world.last
        known = [tuple(map(float, m)) for m in re.findall(r"near point \[(\d+), (\d+)\]", prompt)]
        seen = []
        for g in f.gt:
            u = (g.bbox[0] + g.bbox[2]) / 2 / f.width * 1000
            v = (g.bbox[1] + g.bbox[3]) / 2 / f.height * 1000
            if all(np.hypot(u - a, v - b) > 60 for a, b in known):
                seen.append((u, v))
        base = {"description": "", "hazards": [], "reason": "scripted"}
        if "decision" in props:
            if not seen:
                return {**base, "target_found": False, "confidence": 0.1, "point": [-1, -1], "decision": "dismiss",
                        "after": self.after}, self.usage()
            u, v = min(seen, key=lambda s: np.hypot(s[0] - 500, s[1] - 500))
            return {**base, "target_found": not self.unsure, "confidence": 0.9, "point": [u, v], "decision": "report",
                    "after": self.after}, self.usage()
        if seen:
            return {**base, "target_found": not self.unsure, "confidence": 0.6, "point": list(seen[0]),
                    "action": self.photo_action}, self.usage()
        return {**base, "target_found": False, "confidence": 0.05, "point": [-1, -1], "action": "continue"}, self.usage()
