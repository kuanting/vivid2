"""Hovering aircraft: a helicopter in a scenario, and the closed airspace around it.

A scenario lists its aircraft under ``aircraft`` (``{id, asset, ned, height_agl_m, yaw_deg?, description?}``).
Each is a blueprint in ``/Game/VIVID2/Aircraft`` (tools/build_helicopters.py), spawned by name like the decoys
and fires. It hovers in place for the whole run, ``height_agl_m`` above the ground under ``ned`` (the bottom of
its skids), nose towards ``yaw_deg``, rotors turning. Its fuselage and its rotor disk block every channel, so a
drone that flies into it collides, and a collision away from the launch pad ends the mission (``CrashWatch``).

A hovering helicopter's airspace is closed to drones: every aircraft sits inside a no-fly area that is closed
at every height (``limits.no_fly`` with ``"closed": true``; ``vivid2.hazards.fire``), and time inside costs
safety points (``no_fly_s``) like any no-fly area. ``check_aircraft`` keeps the people, the decoys and the
launch pad clear of it.

``HELICOPTERS`` gives each blueprint's keep-out cylinder about the actor origin: the farthest reach of the
fuselage, main rotor and tail rotor (``radius_m``), and the skids to the top of the rotor head (``height_m``).
VIVID 2 Lite flies the same cylinder (``vivid2.lite.core.Aircraft``).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

# Keep-out cylinders of the blueprints built by tools/build_helicopters.py (from the pack's meshes, 2026-12-09):
# helicopter 01: main rotor 6.85 m, tail rotor reaching 8.53 m behind the hub; helicopter 02: 4.61 m and 6.65 m.
HELICOPTERS: Dict[str, Dict[str, float]] = {
    **{f"VIVID2_Helicopter_01{p}": {"radius_m": 8.6, "height_m": 4.1} for p in "ab"},
    **{f"VIVID2_Helicopter_02{p}": {"radius_m": 6.7, "height_m": 4.0} for p in "ab"},
}
MIN_HOVER_AGL_M = 20.0
# Nobody (person or decoy) stands nearer than this, horizontally, to a hovering aircraft: the downwash would
# be a story of its own, and photos of a person should not depend on whether the helicopter hides them.
MIN_TARGET_AIRCRAFT_DISTANCE_M = 30.0
MIN_START_AIRCRAFT_DISTANCE_M = 30.0


def keep_out(asset: str) -> Dict[str, float]:
    """The keep-out cylinder (``radius_m``, ``height_m``) of an aircraft blueprint."""
    if asset not in HELICOPTERS:
        raise ValueError(f"unknown aircraft {asset!r}; known: {sorted(HELICOPTERS)}")
    return dict(HELICOPTERS[asset])


def hover_ned(ned, height_agl_m: float) -> List[float]:
    """Where the actor goes: ``height_agl_m`` above the ground point ``ned`` (NED: up is minus)."""
    return [float(ned[0]), float(ned[1]), float(ned[2]) - float(height_agl_m)]


def _contains(a: str, b: str) -> bool:
    return a != b and (a in b or b in a)


def check_aircraft(spec: Dict[str, Any]) -> List[str]:
    """Problems with a scenario's aircraft (empty when it has none).

    * Known blueprint, hovering at least MIN_HOVER_AGL_M up.
    * Ids unique among all spawned objects, and no id contains another (Project AirSim renames a spawned
      actor when an existing actor's name contains its id).
    * Inside a no-fly area closed at every height.
    * Every target (with its jitter) and decoy at least MIN_TARGET_AIRCRAFT_DISTANCE_M away horizontally, the
      start at least MIN_START_AIRCRAFT_DISTANCE_M.
    """
    from vivid2.hazards.fire import in_polygon, is_closed

    aircraft = spec.get("aircraft") or []
    if not aircraft:
        return []
    problems: List[str] = []
    others = [o["id"] for k in ("targets", "distractors", "fires", "clues") for o in spec.get(k) or []]
    seen: List[str] = []
    zones = [z for z in (spec.get("limits") or {}).get("no_fly") or [] if is_closed(z)]
    jitter = float(spec.get("target_jitter_m", 0.0))
    start = spec["dut_start"]["ned"][:2]
    for a in aircraft:
        aid = a["id"]
        if a["asset"] not in HELICOPTERS:
            problems.append(f"aircraft {aid!r}: unknown blueprint {a['asset']!r} (known: {sorted(HELICOPTERS)})")
        if float(a["height_agl_m"]) < MIN_HOVER_AGL_M:
            problems.append(f"aircraft {aid!r} hovers {a['height_agl_m']} m up, below {MIN_HOVER_AGL_M:g} m")
        if aid in seen or aid in others:
            problems.append(f"aircraft id {aid!r} is used twice")
        clash = [o for o in others + seen if _contains(aid, o)]
        if clash:
            problems.append(f"aircraft id {aid!r} and {clash} contain one another; use zero-padded ids such as Heli01")
        seen.append(aid)
        p = a["ned"][:2]
        if not any(in_polygon(p, z["polygon_ne"]) for z in zones):
            problems.append(f"aircraft {aid!r} is not inside a no-fly area closed at every height "
                            '(limits.no_fly with "closed": true)')
        near = [("target", t, float(t.get("jitter_m", jitter))) for t in spec.get("targets") or []]
        near += [("decoy", d, 0.0) for d in spec.get("distractors") or []]
        for kind, o, m in near:
            if math.hypot(o["ned"][0] - p[0], o["ned"][1] - p[1]) - m < MIN_TARGET_AIRCRAFT_DISTANCE_M:
                problems.append(f"{kind} {o['id']!r} is within {MIN_TARGET_AIRCRAFT_DISTANCE_M:g} m of aircraft "
                                f"{aid!r}" + (" (jitter included)" if m else ""))
        if math.hypot(start[0] - p[0], start[1] - p[1]) < MIN_START_AIRCRAFT_DISTANCE_M:
            problems.append(f"the start is within {MIN_START_AIRCRAFT_DISTANCE_M:g} m of aircraft {aid!r}")
    return problems


def in_aircraft(aircraft, ned: np.ndarray, drone_radius_m: float = 0.0) -> np.ndarray:
    """Per point: inside some aircraft's keep-out cylinder (grown by ``drone_radius_m``). ``aircraft``: resolved
    (``Run.resolved_aircraft``: ``ned`` is the actor origin); ``ned`` (N, 3)."""
    ned = np.asarray(ned, float).reshape(-1, 3)
    out = np.zeros(len(ned), bool)
    for a in aircraft or []:
        k = keep_out(a["asset"])
        r = k["radius_m"] + drone_radius_m
        near = np.hypot(ned[:, 0] - a["ned"][0], ned[:, 1] - a["ned"][1]) < r
        below_top = ned[:, 2] > a["ned"][2] - k["height_m"] - drone_radius_m
        above_skids = ned[:, 2] < a["ned"][2] + drone_radius_m
        out |= near & below_top & above_skids
    return out
