"""Swarm flight: fly a big fleet with the swarm hooks' ``SwarmFly`` (docs/swarm.md).

A Project AirSim move (``move_on_path_async``, ``takeoff_async``, ``land_async``, ...) holds one of the
sim server's few request threads until the drone gets there, and its wait spins. With more than a
few drones moving at once, every other request (the clock step, photos, poses) queues behind them:
with 24 drones hovering for 20 s, a one-millisecond request waited 20 s, and the moves ran in waves
of 8.

With swarm flight the drones' controller is ``swarm-flight-api`` (swarm hooks version 4): the same
simple_flight flight controller, plus a path follower in the plugin that steps on the physics clock
(a port of ``MoveOnPath``). A move is one quick ``SwarmFly`` request; one ``SwarmSnapshot`` a beat
gives every drone's pose and how its move is going (``FlightHub``).

``SwarmController`` has the reference controller's interface (``AirSimController``), so agents fly
the same either way. One difference: a ``"travel"`` path is flown in one go, turning to each leg's
bearing on the way, where ``AirSimController`` stops at every waypoint.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from vivid2.stack.base import Controller
from vivid2.stack.reference.controllers import (DESCENT_MPS, LAND_FROM_M, TURN_MARGIN_DEG, TURN_TIMEOUT_S,
                                                safe_heading, travel_legs)

SWARM_FLIGHT_TYPE = "swarm-flight-api"
STOCK_FLIGHT_TYPE = "simple-flight-api"
SWARM_FLIGHT_HOOKS = 4  # the swarm hooks version with SwarmFly
STOCK_FLEET_MAX = 4  # larger fleets fly with swarm flight (scenario swarm.flight "auto")
FLIGHT_MODES = ("auto", "swarm", "stock")
TAKEOFF_CLIMB_MPS = 3.0
# A drone just spawned settles onto its pad for about a second, and simple_flight refuses to take off
# while it moves: the take-off is tried again until it is still, for this long.
TAKEOFF_SETTLE_S = 5.0  # as AirSimController: from the take-off height to the survey height
FINAL = ("done", "failed", "timeout", "replaced")
WAIT_POLL_S = 0.25  # a waiting move asks for a snapshot itself if none came in this long


class SwarmFlightError(RuntimeError):
    pass


def flight_mode(spec: Dict[str, Any], fleet_size: int) -> str:
    """How a run's drones fly: ``"swarm"`` (SwarmFly) or ``"stock"`` (Project AirSim's moves).

    The scenario's ``swarm.flight``: ``"auto"`` (default) flies fleets of more than ``STOCK_FLEET_MAX``
    drones with swarm flight.
    """
    want = (spec.get("swarm") or {}).get("flight", "auto")
    if want not in FLIGHT_MODES:
        raise ValueError(f"swarm.flight must be one of {FLIGHT_MODES}, not {want!r}")
    if want == "auto":
        return "swarm" if fleet_size > STOCK_FLEET_MAX else "stock"
    return want


def swarm_flight_scene(scene: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``scene`` whose simple_flight drones use the swarm flight controller (same settings)."""
    scene = copy.deepcopy(scene)
    for actor in scene.get("actors", []):
        ctrl = (actor.get("robot-config") or {}).get("controller") if actor.get("type") == "robot" else None
        if ctrl and ctrl.get("type") == STOCK_FLIGHT_TYPE:
            ctrl["type"] = SWARM_FLIGHT_TYPE
    return scene


def check_hooks(info: Optional[Dict[str, Any]]) -> None:
    """Raise unless the simulator's SwarmInfo has swarm flight."""
    version = int((info or {}).get("version", 0))
    if version < SWARM_FLIGHT_HOOKS or "fly" not in (info or {}).get("features", []):
        have = f"version {version}" if info else "none"
        raise SwarmFlightError(
            f"this run flies its drones with swarm flight, which needs the swarm hooks version {SWARM_FLIGHT_HOOKS} "
            f"in the simulator (it has {have}). Rebuild the environment with the current "
            f"patches/projectairsim-swarm-hooks.patch (vivid2 unreal setup ... --apply-patch), or set the "
            f"scenario's swarm.flight to \"stock\" (fleets of up to {STOCK_FLEET_MAX} drones).")


class FlightHub:
    """Every drone's pose and SwarmFly task state, from one ``SwarmSnapshot`` at a time.

    The run's trajectory poller calls ``snapshot`` each beat; ``wait`` also asks for one itself when
    none came in for a while. ``fly`` starts moves.
    """

    def __init__(self, world):
        self.world = world
        self.topic = world.parent_topic
        self.states: Dict[str, Dict[str, Any]] = {}
        self.poses: Dict[str, Tuple[List[float], List[float]]] = {}  # id -> ([x, y, z], [w, x, y, z])
        self.t_ns: Optional[int] = None
        self.snapshots = 0
        self._changed: Optional[asyncio.Event] = None

    def _request(self, method: str, params: Dict[str, Any]) -> Any:
        client = self.world.client
        lock = getattr(client, "request_lock", None) or contextlib.nullcontext()
        with lock:
            return client.request({"method": f"{self.topic}/{method}", "params": params, "version": 1.0})

    def fly(self, commands: List[Dict[str, Any]]) -> List[Optional[int]]:
        """Start each ``{"id", "cmd", ...}``; their task ids (None for arm/disarm). Raises on any refusal."""
        reply = self._request("SwarmFly", {"robots": commands})
        for cmd, err in zip(commands, reply.get("errors", [])):
            if err:
                raise SwarmFlightError(f"{cmd.get('id')}: {cmd.get('cmd')}: {err}")
        return list(reply.get("tasks", []))

    def snapshot(self) -> Dict[str, Any]:
        snap = self._request("SwarmSnapshot", {})
        self.update(snap)
        return snap

    def update(self, snap: Dict[str, Any]) -> None:
        for r in snap.get("robots", []):
            pose = r.get("pose")
            if pose:
                self.poses[r["id"]] = (list(pose[:3]), list(pose[3:7]))
            if "fly" in r:
                self.states[r["id"]] = r["fly"]
        self.t_ns = snap.get("time_ns", self.t_ns)
        self.snapshots += 1
        if self._changed is not None:
            self._changed.set()

    def task_state(self, drone: str, task: Optional[int]) -> str:
        """A move's state: pending, active, done, failed, timeout, or replaced (a newer move started)."""
        if task is None:
            return "done"
        st = self.states.get(drone)
        if not st or int(st.get("task", 0)) < task:
            return "pending"  # no snapshot since it was sent
        if int(st["task"]) > task:
            return "replaced"
        return str(st.get("state"))

    def error(self, drone: str) -> Optional[str]:
        return (self.states.get(drone) or {}).get("error")

    async def wait(self, drone: str, task: Optional[int], should_stop: Callable[[], bool] = lambda: False) -> str:
        """Until the move ends (its final state), or the run stops (``"stopped"``)."""
        if self._changed is None:
            self._changed = asyncio.Event()
        while True:
            state = self.task_state(drone, task)
            if state in FINAL:
                return state
            if should_stop():
                return "stopped"
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=WAIT_POLL_S)
            except asyncio.TimeoutError:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self.snapshot)


class SwarmController(Controller):
    """``AirSimController``'s moves, flown with SwarmFly (one request each, none held open)."""

    name = "swarm_flight"

    def __init__(self, hub: FlightHub, drone, clock_ns: Callable[[], int], log: Callable[[str, Dict[str, Any]], None],
                 should_stop: Callable[[], bool] = lambda: False):
        self._hub = hub
        self._drone = drone
        self._id = drone.name
        self._clock = clock_ns
        self._log = log
        self._should_stop = should_stop
        self._task: Optional[int] = None
        self.took_off = False  # the takeoff climb is done (a crash before then is the simulator's: vivid2.crash)

    def _event(self, kind: str, **kw) -> None:
        self._log("events", {"t": self._clock(), "kind": kind, **kw})

    def _here(self) -> List[float]:
        t = self._drone.get_ground_truth_pose()["translation"]
        return [t["x"], t["y"], t["z"]]

    def _start(self, cmd: Dict[str, Any]) -> int:
        self._task = self._hub.fly([{"id": self._id, **cmd}])[0]
        return self._task

    async def _move(self, cmd: Dict[str, Any], retry_moving_s: float = 0.0) -> str:
        """Start a move and wait for it to end; a failed one is logged (as a stock move's error would be).
        ``retry_moving_s``: a move refused because the drone is still moving is tried again for this long."""
        t0 = time.monotonic()
        while True:
            task = self._start(cmd)
            state = await self._hub.wait(self._id, task, self._should_stop)
            refused = state == "failed" and "moving" in (self._hub.error(self._id) or "")
            if not refused or time.monotonic() - t0 >= retry_moving_s or self._should_stop():
                break
            await asyncio.sleep(WAIT_POLL_S)
        if state in ("failed", "timeout"):
            self._event("move_" + state, cmd=cmd["cmd"], **({"error": self._hub.error(self._id)}
                                                            if self._hub.error(self._id) else {}))
        return state

    @staticmethod
    def _path(points: Iterable[Sequence[float]], speed_mps: float, yaw_deg: Optional[float] = None) -> Dict[str, Any]:
        cmd: Dict[str, Any] = {"cmd": "path", "path": [[float(v) for v in p[:3]] for p in points],
                               "speed": float(speed_mps)}
        if yaw_deg is not None:
            cmd["yaw"] = math.radians(safe_heading(yaw_deg))
        return cmd

    async def takeoff(self, altitude_down_m: float) -> None:
        self._hub.fly([{"id": self._id, "cmd": "arm"}])
        self._event("takeoff")
        await self._move({"cmd": "takeoff"}, retry_moving_s=TAKEOFF_SETTLE_S)
        here = self._here()
        await self._move(self._path([[here[0], here[1], altitude_down_m]], TAKEOFF_CLIMB_MPS))
        self.took_off = True

    async def fly_path(self, waypoints: List[List[float]], speed_mps: float, heading: Any = "hold") -> None:
        if not (heading in ("hold", "travel") or isinstance(heading, (int, float))):
            raise ValueError(f"heading must be 'hold', 'travel' or degrees, not {heading!r}")
        start = self._here()
        self._event("path_start", waypoints=waypoints, speed=speed_mps, **{"from": start},
                    **({"heading": heading} if heading != "hold" else {}))
        cmd = self._path(waypoints, speed_mps, None if heading in ("hold", "travel") else float(heading))
        if heading == "travel":
            cmd["yaws"] = [None if b is None else math.radians(safe_heading(b)) for _, b in travel_legs(start, waypoints)]
        self._start(cmd)

    def path_done(self) -> bool:
        return self._task is None or self._hub.task_state(self._id, self._task) in FINAL

    async def goto(self, ned: Sequence[float], speed_mps: float, yaw_deg: Optional[float] = None) -> None:
        self._event("goto", target=list(ned), speed=speed_mps,
                    **({"yaw_deg": safe_heading(yaw_deg)} if yaw_deg is not None else {}))
        await self._move(self._path([ned], speed_mps, yaw_deg))

    async def turn_to(self, yaw_deg: float, rate_dps: Optional[float] = None) -> None:
        from vivid2.cameras import wrap_deg
        from vivid2.geo import yaw_deg_of

        want = wrap_deg(yaw_deg)
        eff = safe_heading(want)
        self._event("turn", yaw_deg=eff, **({"commanded_deg": want} if eff != want else {}),
                    **({"rate_dps": rate_dps} if rate_dps else {}))
        await self._move({"cmd": "turn", "yaw": math.radians(eff), "margin": math.radians(TURN_MARGIN_DEG),
                          "rate": math.radians(rate_dps) if rate_dps else 0.0, "timeout_s": TURN_TIMEOUT_S})
        q = self._drone.get_ground_truth_pose()["rotation"]
        self._event("turn_end", yaw_deg=round(yaw_deg_of((q["w"], q["x"], q["y"], q["z"])), 1))

    async def hover(self) -> None:
        self._event("hover")
        await self._move({"cmd": "hover"})

    async def return_and_land(self, home_ned: Sequence[float], speed_mps: float) -> None:
        here = self._here()
        self._event("rtl", home=list(home_ned))
        await self._move(self._path([[home_ned[0], home_ned[1], here[2]]], speed_mps))
        hover_z = home_ned[2] - LAND_FROM_M  # come down at a moderate rate first; landing is slow
        if here[2] < hover_z:
            await self._move(self._path([[home_ned[0], home_ned[1], hover_z]], DESCENT_MPS))
        await self._move({"cmd": "land"})
        self._hub.fly([{"id": self._id, "cmd": "disarm"}])
        self._event("landed")
