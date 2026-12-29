"""The shared clock of a run, and how a team of drones takes photos on it.

Project AirSim has one clock for the whole scene: pausing it stops every drone. A single drone
takes each photo in lockstep (pause, ask for the images, let the simulator run one capture step,
receive and record them paused, resume), so a photo costs the same mission time on any machine.

A team does the same in batches. Every drone that wants a photo at the same moment joins one
batch: one pause, one GetImages per (drone, camera), one capture step (the longest of their
cameras'), all photos recorded paused, one resume. Live on an RTX 5090 laptop
(tools/probe_fleet.py, 2026-11-08), one batch of 4 payload photos took 1.9 s of wall time against
1.2 s for one, and every photo was stamped within the 0.25 s step. A single drone asking for
several cameras at once (``get_frames``) takes them the same way, with ``lockstep_fetch``.

While one drone's photo pauses the clock, the other drones' models may still be computing in
their threads. ``SimMissionContext.think`` adds the mission time a call is still owed, so nobody
thinks for free while the clock stands still; the ledger of pauses kept here records why.

Real-time timing (``vivid2 run --timing realtime``) never pauses: a batch asks for each camera's
next capture while the drones fly on, and recording costs mission time too. Each photo is stamped
with the time of the pose it shows, and its frame record says how much mission time later its
agent got it (``latency_s``). Results then depend on the machines.
"""
from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from vivid2.stack.base import FleetContext, MissionContext, MissionSpec, TargetReport

# A drone whose sleep ends within this much mission time of a batch joins it (photos taken on a
# shared beat share one batch: about 2.5x less wall time for four drones).
FRAME_COALESCE_S = 0.05
# Event-loop turns given to drones woken for a batch to ask for their photo.
WAKE_TURNS = 20
# Bumped when the team runtime changes in a way that changes team results (part of a team run's
# config hash; single-drone runs don't use it). 2: simulator builds with the team weather fix
# (patches/projectairsim-team-weather.patch: before it, every camera saw every drone's fog).
# 3: the team's clock is read at most every CLOCK_MAX_AGE_S (SimClock), and fleets of more than four
# fly with swarm flight (vivid2.sim.swarm_flight).
FLEET_VERSION = 3
CLOCK_MAX_AGE_S = 0.02  # wall seconds a team's reading of the simulator clock may be reused


class SimClock:
    """The simulator's clock for a team run, asked at most once per ``max_age_s`` of wall time.

    Each read of Project AirSim's clock is a blocking request (about 4 ms), and a team's agents read
    it all the time: 48 drones' agents read it 12,000 times in a 140 s run, 44 s blocked on the event
    loop they all share, and they missed two photo beats in three. Reads within ``max_age_s`` share
    one answer, which never goes backwards; ``fresh()`` asks the simulator now (a batch's request
    time, real-time latency). ``install`` puts it in place of the world's ``get_sim_time``.
    """

    def __init__(self, read: Callable[[], int], max_age_s: float = CLOCK_MAX_AGE_S):
        self._read = read
        self.max_age_s = max_age_s
        self._t: Optional[int] = None
        self._at = 0.0
        self.reads = 0

    @classmethod
    def install(cls, world, max_age_s: float = CLOCK_MAX_AGE_S) -> "SimClock":
        clock = cls(world.get_sim_time, max_age_s)
        world.get_sim_time = clock
        return clock

    def fresh(self) -> int:
        at = time.monotonic()
        t = int(self._read())
        self.reads += 1
        self._t = t if self._t is None else max(self._t, t)
        self._at = at
        return self._t

    def __call__(self) -> int:
        if self._t is None or time.monotonic() - self._at > self.max_age_s:
            return self.fresh()
        return self._t


def exact_sim_time(world) -> int:
    """The simulator clock now, past any ``SimClock`` reuse."""
    get = world.get_sim_time
    return int(get.fresh() if isinstance(get, SimClock) else get())


class ClockState:
    """What every drone of a run shares about the simulator's clock and camera pipeline."""

    def __init__(self, t0_ns: int):
        self.t0_ns = t0_ns
        self.last_t_ns = t0_ns  # last sim time seen, for logging after the connection drops
        self.depth_scale: Optional[float] = None  # metres per raw depth unit, detected in flight
        self.frame_id = 0  # unique across the team and its cameras: frame-bank file names and metric joins use it
        self.frames_by_camera: Dict[str, int] = {}
        self.lockstep = True  # off if a lockstep frame fails LOCKSTEP_TRIES times (logged); frames then cost machine time
        self.pause_to_record = True  # off if the simulator's clock cannot pause (logged once)
        self.capture_step_ns = int(0.25e9)  # set from the camera's capture-interval by the runner
        self.stop = False
        # Who has the clock paused: photos (lockstep) and model calls waiting out a busy API
        # (vivid2.vlm.retry, from worker threads). It runs again when the last of them is done. A
        # command that needs it running (a gimbal move) and a hold never overlap.
        self._pause_lock = threading.Lock()
        self._photo_pauses = 0
        self._holds = 0
        self._commands = 0
        self._held_since: Optional[float] = None
        self._held_total = 0.0
        self.pauses = 0  # how often the clock was asked to stop, for photos and holds
        self.think_stats: Dict[str, Dict[str, float]] = {}  # by drone (``thought``)

    def is_paused(self) -> bool:
        return bool(self._photo_pauses or self._holds)

    def thought(self, drone: str, wall_s: float, mission_s: float, added_s: float, unpaused: bool) -> None:
        """Count a model call: its wall time (less its own holds), the mission time that passed
        meanwhile and the mission time added to make up the difference. ``unpaused``: nothing stopped
        the clock during it, so it shows how fast the clock runs on this machine."""
        st = self.think_stats.setdefault(drone, {"calls": 0, "wall_s": 0.0, "mission_s": 0.0, "added_s": 0.0,
                                                 "unpaused_wall_s": 0.0, "unpaused_mission_s": 0.0})
        st["calls"] += 1
        st["wall_s"] += wall_s
        st["mission_s"] += mission_s
        st["added_s"] += added_s
        if unpaused:
            st["unpaused_wall_s"] += wall_s
            st["unpaused_mission_s"] += mission_s

    def think_record(self) -> Dict[str, Dict[str, Any]]:
        """``meta.json`` ``think``, by drone. ``clock_rate``: mission seconds per wall second over the
        calls nothing paused (1.0 = real time); None if there were none."""
        out: Dict[str, Dict[str, Any]] = {}
        for drone, st in self.think_stats.items():
            wall = st["unpaused_wall_s"]
            out[drone] = {**{k: round(st[k], 3) for k in ("calls", "wall_s", "mission_s", "added_s", "paused_s") if k in st},
                          "clock_rate": round(st["unpaused_mission_s"] / wall, 3) if wall > 0 else None}
        return out

    def photo_pause(self, world) -> None:
        """Pause for a photo (blocking: call it in a thread)."""
        with self._pause_lock:
            self.pauses += 1
            world.pause()
            self._photo_pauses += 1

    def photo_resume(self, world) -> None:
        """A photo is done: the clock runs again unless a hold still has it."""
        with self._pause_lock:
            self._photo_pauses = max(0, self._photo_pauses - 1)
            if not self._photo_pauses and not self._holds:
                world.resume()

    def hold(self, world, poll_s: float = 0.05) -> bool:
        """Hold the clock for a model call waiting out a busy API (blocking, from a worker thread).
        False if this clock cannot pause."""
        if not self.pause_to_record:
            return False
        while True:
            with self._pause_lock:
                if not self._commands:
                    self.pauses += 1
                    if not self._holds and not self._photo_pauses:
                        world.pause()
                    self._holds += 1
                    if self._holds == 1:
                        self._held_since = time.monotonic()
                    return True
            time.sleep(poll_s)  # a gimbal move in progress needs the clock running

    def unhold(self, world) -> None:
        with self._pause_lock:
            self._holds = max(0, self._holds - 1)
            if self._holds:
                return
            if self._held_since is not None:
                self._held_total += time.monotonic() - self._held_since
                self._held_since = None
            if not self._photo_pauses:
                world.resume()

    def held_wall_s(self) -> float:
        """Wall seconds the clock has been held for model calls this run."""
        since = self._held_since
        return self._held_total + (time.monotonic() - since if since is not None else 0.0)

    @contextlib.asynccontextmanager
    async def command(self):
        """Send a command that needs the clock running (a gimbal move): waits for any hold to end."""
        while True:
            if self._pause_lock.acquire(blocking=False):  # never block the event loop on a pause request
                try:
                    if not self._holds:
                        self._commands += 1
                        break
                finally:
                    self._pause_lock.release()
            await asyncio.sleep(0.05)
        try:
            yield
        finally:
            with self._pause_lock:
                self._commands -= 1


class PauseLedger:
    """Wall-clock intervals during which the simulator was paused: for photos, and held by a drone's
    model call waiting out a busy API (``hold_started``, from worker threads)."""

    def __init__(self):
        self.intervals: List[Tuple[float, float]] = []
        self._since: Optional[float] = None
        self.holds: List[Tuple[float, float, Optional[str]]] = []  # (start, end, drone), in end order
        self._open: Dict[int, Tuple[float, Optional[str]]] = {}
        self._next = 0
        self._lock = threading.Lock()

    def paused(self) -> None:
        if self._since is None:
            self._since = time.monotonic()

    def resumed(self) -> None:
        if self._since is not None:
            with self._lock:
                self.intervals.append((self._since, time.monotonic()))
            self._since = None

    def hold_started(self, owner: Optional[str]) -> int:
        with self._lock:
            self._next += 1
            self._open[self._next] = (time.monotonic(), owner)
            return self._next

    def hold_ended(self, key: int) -> None:
        with self._lock:
            start, owner = self._open.pop(key)
            self.holds.append((start, time.monotonic(), owner))

    def overlap(self, a: float, b: float, exclude: Optional[str] = None) -> float:
        """Paused wall seconds within [a, b], less the time ``exclude``'s own holds had the clock
        (that drone is charged its answer's time in full when the hold ends: vivid2.vlm.retry)."""
        mine: List[Tuple[float, float]] = []
        spans: List[Tuple[float, float]] = []
        with self._lock:
            if self._since is not None:
                spans.append((self._since, b))
            for s, e in reversed(self.intervals):
                if e <= a:
                    break
                spans.append((s, e))
            held = [(s, e, o) for s, e, o in reversed(self.holds)] + [(s, b, o) for s, o in self._open.values()]
        for s, e, o in held:
            if e > a:
                (mine if exclude is not None and o == exclude else spans).append((s, e))
        if not mine:
            return _measure(spans, a, b)
        return _measure(spans + mine, a, b) - _measure(mine, a, b)


def _measure(spans: List[Tuple[float, float]], a: float, b: float) -> float:
    """Length of the union of ``spans`` within [a, b]."""
    total, end = 0.0, a
    for s, e in sorted((max(a, s), min(b, e)) for s, e in spans):
        if e <= s or e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


class LockstepFailed(Exception):
    """A batch failed; the photo is fetched with the simulator running instead."""


_CAMERA_TOPIC = re.compile(r"^(?P<scene>.+)/robots/(?P<robot>[^/]+)/sensors/(?P<camera>[^/]+)$")
# Wall time a batch reply may take beyond the batch's own timeout (the server replies at its
# timeout with whatever it has).
BATCH_REPLY_EXTRA_S = 10.0
# A batch goes out as at most BATCH_MAX_REQUESTS CaptureBatch requests of about BATCH_CHUNK
# cameras, all at once. The server copies a reply several times while it packs it, and keeps its
# peak memory, so one reply of 24 full payload photos (530 MB) costs gigabytes; each request also
# holds one server thread while it waits.
BATCH_CHUNK = 8
BATCH_MAX_REQUESTS = 4


def batch_chunks(n: int) -> List[range]:
    """How ``n`` cameras are split into CaptureBatch requests (in order)."""
    if n <= 0:
        return []
    k = max(1, min(BATCH_MAX_REQUESTS, -(-n // BATCH_CHUNK)))
    size = -(-n // k)
    return [range(i, min(n, i + size)) for i in range(0, n, size)]


def unpack_reply(msg) -> Any:
    """The result of a service reply, with binary values left as bytes.

    The client's ``postprocess_response`` tries to unpack every bytes value it finds as msgpack,
    which would mangle raw pixels. Raises RuntimeError for an error reply.
    """
    import msgpack

    outer = msgpack.unpackb(getattr(msg, "bytes", msg), raw=False)
    if "result" in outer:
        return msgpack.unpackb(outer["result"]["data"], raw=False)
    err = outer.get("error")
    if isinstance(err, dict) and "data" in err:
        err = msgpack.unpackb(err["data"], raw=False)
    if isinstance(err, dict):
        raise RuntimeError(f"ERROR code: {err.get('code')}, message: {err.get('message')}")
    raise RuntimeError(f"unexpected reply: {str(outer)[:200]}")


async def realtime_fetch(world, requests: List[Tuple[str, List[int]]], step_ns: int, register_s: float,
                         timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
    """``lockstep_fetch`` with the simulator running (real-time timing; ``step_ns`` and ``register_s`` unused).

    Each camera's next capture, stamped with the time of its pose. Returns the sim time once every
    image is in, and the images of each request by type. Raises if any reply is missing.
    """
    from vivid2.sim.cluster import capture_batch

    scene = capture_batch_scene(world, requests)
    if scene is not None:
        batch = []
        for topic, types in requests:
            m = _CAMERA_TOPIC.match(topic)
            batch.append({"robot": m["robot"], "camera": m["camera"], "image_types": [int(t) for t in types]})
        images = await capture_batch(world, batch, timeout_s)
    else:
        client = world.client
        socks, replies = [], []
        try:
            for topic, types in requests:
                req = {"method": f"{topic}/GetImages", "params": {"image_type_ids": [int(t) for t in types]},
                       "version": 1.0}
                sock = client.socket_services.new_context()
                socks.append(sock)
                await sock.asend(client.preprocess_request(req))
                replies.append(asyncio.ensure_future(sock.arecv_msg()))
            _, pending = await asyncio.wait(replies, timeout=timeout_s)
            if pending:
                raise TimeoutError(f"{len(pending)} of {len(replies)} photos not received in {timeout_s} s")
            images = [{int(k): v for k, v in client.postprocess_response(r.result()).items()} for r in replies]
        finally:
            for r in replies:
                if not r.done():
                    r.cancel()
            for s in socks:
                s.close()
    return int(await asyncio.to_thread(exact_sim_time, world)), images


def capture_batch_scene(world, requests: List[Tuple[str, List[int]]]) -> Optional[str]:
    """The scene topic to send one CaptureBatch request to, or None to use GetImages.

    CaptureBatch comes with the swarm hooks (patches/projectairsim-swarm-hooks.patch): one request
    for every camera of a batch, answered with binary pixels. Whether the simulator has it is asked
    once per scene (``SwarmInfo``) and remembered on the world.
    """
    matches = [_CAMERA_TOPIC.match(t) for t, _ in requests]
    if not matches or not all(matches):
        return None
    scenes = {m["scene"] for m in matches}
    if len(scenes) != 1:
        return None
    scene = scenes.pop()
    known = getattr(world, "_vivid2_capture_batch", None)
    if known is None:
        known = {}
        try:
            world._vivid2_capture_batch = known
        except AttributeError:
            return None
    if scene not in known:
        try:
            info = world.client.request({"method": f"{scene}/SwarmInfo", "params": {}, "version": 1.0})
            known[scene] = "capture_batch" in (info or {}).get("features", [])
        except Exception:  # an older simulator: no such service
            known[scene] = False
    return scene if known[scene] else None


async def _batch_fetch(world, scene: str, requests: List[Tuple[str, List[int]]], step_ns: int,
                       register_s: float, timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
    """``lockstep_fetch`` with a few CaptureBatch requests instead of one GetImages per camera."""
    client = world.client
    batch = []
    for topic, types in requests:
        m = _CAMERA_TOPIC.match(topic)
        batch.append({"robot": m["robot"], "camera": m["camera"], "image_types": [int(t) for t in types]})
    socks, replies = [], []
    try:
        for chunk in batch_chunks(len(batch)):
            req = {"method": f"{scene}/CaptureBatch", "version": 1.0,
                   "params": {"requests": [batch[i] for i in chunk], "timeout_ms": int(timeout_s * 1000)}}
            sock = client.socket_services.new_context()
            socks.append(sock)
            await sock.asend(client.preprocess_request(req))
            replies.append(asyncio.ensure_future(sock.arecv_msg()))
        await asyncio.sleep(register_s)
        t_fetched = int(await asyncio.to_thread(world.continue_for_sim_time, step_ns, True))
        _, pending = await asyncio.wait(replies, timeout=timeout_s + BATCH_REPLY_EXTRA_S)
        if pending:
            raise TimeoutError(f"{len(pending)} of {len(replies)} batch replies ({len(batch)} photos) not "
                               f"received in {timeout_s + BATCH_REPLY_EXTRA_S} s")
        results = [unpack_reply(r.result()) for r in replies]
    finally:
        for r in replies:
            if not r.done():
                r.cancel()
        for s in socks:
            s.close()
    images = [img for res in results for img in res["images"]]
    errors = [e for res in results for e in res.get("errors", []) if e]
    if errors:
        raise RuntimeError(f"{len(errors)} of {len(batch)} photos not received: {errors[0]}")
    return t_fetched, [{int(k): v for k, v in (img or {}).items()} for img in images]


async def lockstep_fetch(world, requests: List[Tuple[str, List[int]]], step_ns: int, register_s: float,
                         timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
    """Ask for several cameras' images, run one capture step, receive them all (simulator paused).

    ``requests`` are (camera topic, image types). With the swarm hooks the whole batch is one
    CaptureBatch request. Otherwise each camera's GetImages request goes out on its own nng context
    (as ``request_async`` does, but without its done-callback, which disconnects the client when
    a request fails); each holds a server thread while it waits, and from about 8 cameras the
    capture step stalls behind them (docs/swarm.md). The caller pauses before and resumes after.
    Returns the sim time after the step and the images of each request, by image type. Raises if
    any reply is missing.
    """
    scene = capture_batch_scene(world, requests)
    if scene is not None:
        return await _batch_fetch(world, scene, requests, step_ns, register_s, timeout_s)
    client = world.client
    socks, replies = [], []
    try:
        for topic, types in requests:
            req = {"method": f"{topic}/GetImages", "params": {"image_type_ids": [int(t) for t in types]},
                   "version": 1.0}
            sock = client.socket_services.new_context()
            socks.append(sock)
            await sock.asend(client.preprocess_request(req))
            replies.append(asyncio.ensure_future(sock.arecv_msg()))
        await asyncio.sleep(register_s)
        t_fetched = int(await asyncio.to_thread(world.continue_for_sim_time, step_ns, True))
        done, pending = await asyncio.wait(replies, timeout=timeout_s)
        if pending:
            raise TimeoutError(f"{len(pending)} of {len(replies)} photos not received in {timeout_s} s")
        return t_fetched, [{int(k): v for k, v in client.postprocess_response(r.result()).items()} for r in replies]
    finally:
        for r in replies:
            if not r.done():
                r.cancel()
        for s in socks:
            s.close()


class FetchFailed(Exception):
    """The simulator did not deliver a batch's photos (the cause is chained)."""


class TeamRuntime(ClockState):
    """The clock, photo batches and pause ledger of a team run (one per run, shared by all drones).

    Drone contexts call ``get_frames``, ``sleep_until``, ``command_gate`` and read ``ledger``.
    """

    def __init__(self, world, recorder, drone_ids: List[str], register_s: float = 0.02,
                 reply_timeout_s: float = 15.0, reply_extra_s: float = 5.0, render=None, timing: str = "lockstep"):
        super().__init__(world.get_sim_time())
        if timing not in ("lockstep", "realtime"):
            raise ValueError(f"timing must be lockstep or realtime, not {timing!r}")
        self.world = world
        self.timing_mode = timing
        self._wall0 = time.monotonic()
        self.latencies: List[float] = []  # real time: mission seconds from each photo's pose to its agent
        if timing == "realtime":
            self.pause_to_record = False  # the clock never stops, not even to record a photo
        # A render split (vivid2.sim.cluster.RenderSplit): photos come from its render workers.
        self.render = render
        # The oracle sensor tier (vivid2.sim.oracle.OracleTier): photos are not rendered at all.
        self.oracle = None
        self.recorder = recorder
        self.order = {d: i for i, d in enumerate(drone_ids)}
        self.register_s = register_s
        self.reply_timeout_s = reply_timeout_s  # one photo; each more in a batch adds reply_extra_s
        self.reply_extra_s = reply_extra_s
        self.ledger = PauseLedger()
        self.frame_owner: Dict[int, str] = {}
        self.last_pos: Dict[str, Any] = {}  # each drone's newest position (trajectory poller)
        self.batches = 0
        self.max_batch = 0
        self._pending: List[Tuple[Any, List[str], asyncio.Future]] = []  # (drone context, cameras, future)
        self._runner: Optional[asyncio.Future] = None
        self._sleepers: List[Tuple[float, asyncio.Future]] = []
        self._cmd_active = 0
        self._cmd_idle: Optional[asyncio.Event] = None
        self._batch_idle: Optional[asyncio.Event] = None
        self._fallback = None

    # -- clock --------------------------------------------------------------------------------
    def elapsed_s(self) -> float:
        return (self.world.get_sim_time() - self.t0_ns) / 1e9

    async def sleep_until(self, target_s: float, should_stop: Callable[[], bool]) -> None:
        """Wait until ``target_s`` of mission time; a batch starting just before may wake it early."""
        loop = asyncio.get_running_loop()
        while not should_stop():
            left = target_s - self.elapsed_s()
            if left <= 0.001:
                return
            fut = loop.create_future()
            entry = (target_s, fut)
            self._sleepers.append(entry)
            try:
                await asyncio.wait({fut}, timeout=min(left, 1.0))
            finally:
                self._sleepers.remove(entry)
            if fut.done():
                return  # woken to take its photo in the batch that is starting

    # -- photos ------------------------------------------------------------------------------
    def _events(self):
        if self._cmd_idle is None:
            self._cmd_idle, self._batch_idle = asyncio.Event(), asyncio.Event()
            self._cmd_idle.set()
            self._batch_idle.set()
            self._fallback = asyncio.Lock()

    async def get_frames(self, ctx, cameras: List[str]) -> Dict[str, Any]:
        """Photos from ``ctx``'s ``cameras``, in the next batch (or fetched running once lockstep failed)."""
        self._events()
        if self.lockstep:
            fut = asyncio.get_running_loop().create_future()
            self._pending.append((ctx, list(cameras), fut))
            self._kick()
            try:
                return await fut
            except LockstepFailed:
                pass
        return await self._running_frames(ctx, cameras)

    async def get_frame(self, ctx, camera: Optional[str] = None):
        cam = camera or ctx.camera_id
        return (await self.get_frames(ctx, [cam]))[cam]

    def _kick(self) -> None:
        if self._runner is None:
            self._batch_idle.clear()  # now, not when the task starts: a gimbal command must not slip in
            self._runner = asyncio.ensure_future(self._run_batches())

    async def _run_batches(self) -> None:
        paused = False
        results: List[Tuple[asyncio.Future, Any]] = []
        errors: List[Tuple[asyncio.Future, BaseException]] = []
        failed: List[Tuple[Any, List[str], asyncio.Future]] = []
        try:
            while self._cmd_active:  # a gimbal command needs the clock running
                await self._cmd_idle.wait()
            while self._pending:
                if not paused and self.timing_mode == "lockstep":
                    await asyncio.to_thread(self.photo_pause, self.world)
                    self.ledger.paused()
                    paused = True
                await self._wake_due()
                batch, self._pending = self._pending, []
                batch.sort(key=lambda item: self.order.get(item[0].drone_id, 0))
                if not self.lockstep:
                    failed += batch
                    continue
                # One photo per (drone, camera), in drone then camera order: two requests for the
                # same camera of the same drone share it.
                items: List[Tuple[Any, str]] = []
                for ctx, cams, _ in batch:
                    for cam in ctx._ordered(cams):
                        if not any(c is ctx and k == cam for c, k in items):
                            items.append((ctx, cam))
                try:
                    shots = await self._batch_with_retries(items, batch)
                    by_item = {(id(c), k): shot for (c, k), shot in zip(items, shots)}
                    for ctx, cams, f in batch:
                        got = {k: by_item[(id(ctx), k)] for k in cams}
                        err = next((v for v in got.values() if isinstance(v, BaseException)), None)
                        if err is not None:
                            errors.append((f, err))
                        else:
                            results.append((f, got))
                except FetchFailed as e:  # the simulator: photos are fetched running from now on
                    self.lockstep = False
                    self.recorder.log("events", {"t": self.last_t_ns, "kind": "lockstep_unavailable",
                                                 "error": repr(e.__cause__ or e),
                                                 "batch": [c.drone_id for c, _, _ in batch]})
                    failed += batch
                except Exception as e:  # recording the photos: the drones' agents get the error, as alone
                    errors += [(f, e) for _, _, f in batch]
        except BaseException as e:
            for _, _, fut in self._pending + failed:
                if not fut.done():
                    fut.set_exception(e if isinstance(e, Exception) else LockstepFailed())
            self._pending, failed = [], []
            raise
        finally:
            if paused:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self.photo_resume, self.world)
                self.ledger.resumed()
            self._runner = None
            self._batch_idle.set()
            for fut, frames in results:  # photos are handed over once the clock runs again
                if not fut.done():
                    fut.set_result(frames)
            for fut, err in errors:
                if not fut.done():
                    fut.set_exception(err)
            for _, _, fut in failed:
                if not fut.done():
                    fut.set_exception(LockstepFailed())
            if self._pending:
                self._kick()

    async def _batch_with_retries(self, items: List[Tuple[Any, str]], batch) -> List[Any]:
        """``_one_batch``, tried up to ``LOCKSTEP_TRIES`` times (the clock stays paused between tries)."""
        from vivid2.runner import LOCKSTEP_TRIES

        for attempt in range(1, LOCKSTEP_TRIES + 1):
            try:
                return await self._one_batch(items)
            except FetchFailed as e:
                if attempt == LOCKSTEP_TRIES:
                    raise
                self.recorder.log("events", {"t": self.last_t_ns, "kind": "lockstep_retry", "attempt": attempt,
                                             "error": repr(e.__cause__ or e),
                                             "batch": [c.drone_id for c, _, _ in batch]})
        raise AssertionError("unreachable")

    async def _wake_due(self) -> None:
        """Wake every drone whose sleep ends by now (plus FRAME_COALESCE_S), so it joins this batch."""
        if not self._sleepers:
            return
        now = self.elapsed_s()
        woke = False
        for target, fut in list(self._sleepers):
            if target <= now + FRAME_COALESCE_S and not fut.done():
                fut.set_result(None)
                woke = True
        if woke:
            for _ in range(WAKE_TURNS):
                await asyncio.sleep(0)

    async def _one_batch(self, items: List[Tuple[Any, str]]) -> List[Any]:
        """One capture step for every (drone context, camera) in ``items`` (simulator paused); their frames."""
        from projectairsim.types import ImageType

        w = self.world
        realtime = self.timing_mode == "realtime"
        source = self.oracle if self.oracle is not None else self.render
        if source is not None:
            fetch = source.fetch_realtime if realtime else source.fetch
        else:
            fetch = realtime_fetch if realtime else lockstep_fetch
        try:
            t_request = int(await asyncio.to_thread(exact_sim_time, w))
            step = max(ctx._step_ns(cam) for ctx, cam in items)
            timeout = self.reply_timeout_s + self.reply_extra_s * (len(items) - 1)
            t_fetched, images = await fetch(
                w, [(ctx._camera_topic(cam), ctx._types(cam)) for ctx, cam in items], step, self.register_s, timeout)
        except Exception as e:
            if self.oracle is not None:  # no fallback either: running photos would be rendered ones
                self.recorder.log("events", {"t": self.last_t_ns, "kind": "oracle_failed", "error": repr(e),
                                             "batch": [c.drone_id for c, _ in items]})
                raise
            if self.render is not None:
                # Split photos have no fallback (puppets only move in batches): the drones' agents get
                # the error, and the run ends with it.
                self.recorder.log("events", {"t": self.last_t_ns, "kind": "render_node_lost", "error": repr(e),
                                             "batch": [c.drone_id for c, _ in items]})
                raise
            raise FetchFailed(str(e)) from e
        self.last_t_ns = t_fetched
        wall0 = time.monotonic()
        ids: List[Optional[int]] = []
        for (ctx, cam), imgs in zip(items, images):  # ids in drone, then camera order
            if imgs.get(ImageType.SCENE):
                self.frame_id += 1
                ids.append(self.frame_id)
                self.frame_owner[self.frame_id] = ctx.drone_id
            else:
                ids.append(None)
        deferred: List[Tuple[int, Dict[str, Any]]] = []

        async def record(ctx, cam, imgs, fid):
            if fid is None:
                return None
            return await ctx._record_frame(imgs, imgs[ImageType.SCENE], t_request, t_fetched, wall0, frame_id=fid,
                                           deferred=deferred, batch=self.batches + 1, camera=cam)

        # one photo's failure to record stays its own: the others are delivered
        frames = await asyncio.gather(*(record(c, k, i, fid) for (c, k), i, fid in zip(items, images, ids)),
                                      return_exceptions=True)
        if realtime:  # mission time from each photo's pose to its agent getting it
            with contextlib.suppress(Exception):
                t_done = int(await asyncio.to_thread(exact_sim_time, w))
                self.last_t_ns = max(self.last_t_ns, t_done)
                for _, rec in deferred:
                    rec["latency_s"] = round(max(0, t_done - int(rec["t"])) / 1e9, 3)
                    self.latencies.append(rec["latency_s"])
        for _, rec in sorted(deferred, key=lambda x: x[0]):
            self.recorder.log("frames", rec)
        self.batches += 1
        self.max_batch = max(self.max_batch, len(items))
        return list(frames)

    async def _running_frames(self, ctx, cameras: List[str]):
        """After lockstep failed: one drone at a time, fetched running, recorded paused."""
        self._events()
        async with self._fallback:
            return await ctx._running_frames(cameras)

    @contextlib.asynccontextmanager
    async def command_gate(self):
        """Hold photo batches off while a command that needs the clock running is sent (a gimbal move).

        The camera renders its new pose only while the simulator runs (nor may a model call's hold
        pause it meanwhile: ``ClockState.command``).
        """
        self._events()
        while self._runner is not None:
            await self._batch_idle.wait()
            await asyncio.sleep(0)
        self._cmd_active += 1
        self._cmd_idle.clear()
        try:
            async with self.command():
                yield
        finally:
            self._cmd_active -= 1
            if not self._cmd_active:
                self._cmd_idle.set()

    def timing(self) -> Dict[str, Any]:
        from vivid2.sim.cluster import _percentiles

        wall = time.monotonic() - self._wall0
        mission = (self.last_t_ns - self.t0_ns) / 1e9
        return {"timing": self.timing_mode, "lockstep": self.lockstep, "capture_step_s": self.capture_step_ns / 1e9,
                "pause_to_record": self.pause_to_record, "batches": self.batches, "max_batch": self.max_batch,
                "frames": self.frame_id, "frames_by_camera": dict(self.frames_by_camera),
                # mission seconds per wall second (lockstep: the pauses for photos count as wall time)
                "rtf": round(mission / wall, 3) if wall > 0 and mission > 0 else None,
                **({"latency_s": _percentiles(self.latencies)} if self.latencies else {}),
                **({"render_wall_s": self.render.stats()} if self.render is not None else {}),
                **({"oracle": self.oracle.stats()} if self.oracle is not None else {})}


class SimFleetContext(FleetContext):
    """The central team's view: every drone's context on the shared clock."""

    def __init__(self, mission: MissionSpec, drones: Dict[str, MissionContext], runtime: TeamRuntime):
        self.mission = mission
        self.drones = drones
        self._runtime = runtime
        self._first = next(iter(drones.values()))

    def should_stop(self) -> bool:
        return self._first.should_stop()

    def elapsed_s(self) -> float:
        return self._first.elapsed_s()

    def t_ns(self) -> int:
        return self._first.sim_time_or_last()

    async def sleep(self, seconds: float) -> None:
        await self._first.sleep(seconds)

    def log(self, stream: str, record: Dict[str, Any]) -> None:
        self._runtime.recorder.log(stream, record)

    def report_target(self, report: TargetReport) -> None:
        """Report through the drone whose photo the find was made on."""
        owner = self._runtime.frame_owner.get(report.frame_id)
        (self.drones[owner] if owner in self.drones else self._first).report_target(report)

    def report_damage(self, report) -> None:
        """Report damage through the drone whose photo it cites."""
        owner = self._runtime.frame_owner.get(report.frame_id)
        (self.drones[owner] if owner in self.drones else self._first).report_damage(report)


class TeamAgentError(RuntimeError):
    def __init__(self, who: str, error: BaseException):
        super().__init__(f"{who}: {error!r}")
        self.who = who
        self.error = error


async def run_tasks(named: Dict[str, Awaitable[Any]], elapsed_s: Callable[[], float], hard_s: float,
                    wall_factor: float, stop_when: Callable[[], bool] = lambda: False,
                    held_s: Callable[[], float] = lambda: 0.0) -> bool:
    """Run every agent coroutine (one per drone, or one for the team); True if stopped at ``hard_s``
    or by ``stop_when()`` (a drone crashed, or the control team has everyone found).

    Mission time, like ``runner.run_agent``; a wall-clock limit (``wall_factor`` x) still catches a
    simulator that stops answering; it is extended by the time the clock was held for a busy API
    (``held_s``). The first agent error cancels the others and is raised as a TeamAgentError naming
    its drone.
    """
    tasks = {asyncio.ensure_future(c): who for who, c in named.items()}
    wall_end = time.monotonic() + wall_factor * hard_s
    try:
        while tasks:
            done, _ = await asyncio.wait(set(tasks), timeout=1.0, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                who = tasks.pop(t)
                if not t.cancelled() and t.exception() is not None:
                    raise TeamAgentError(who, t.exception()) from t.exception()
            if tasks and (stop_when() or elapsed_s() > hard_s or time.monotonic() - held_s() > wall_end):
                return True
        return False
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
