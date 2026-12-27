"""Render split: one physics authority and render workers (docs/swarm.md).

The drones fly on the **authority**, an ordinary Project AirSim instance whose drones carry no
cameras. Each **render worker** loads the same map and scene with every drone as a non-physics
puppet, and keeps the cameras of its share of the drones (its shard).

A photo batch, in lockstep (``RenderSplit.fetch``):
1. The authority is paused at T0. ``SwarmSnapshot`` gives every drone's pose at T0.
2. Every worker puts all its puppets there (``SwarmSetPoses``: teammates show in each other's
   photos), then takes its shard's photos (``CaptureBatch``).
3. Meanwhile the authority runs the capture step, T0 to T1. The photos show T0 exactly and are
   stamped T0.

Workers are never paused or stepped: their clocks run on their own, puppets stay where they were
put, and the authority's clock is the only mission clock. Every node needs a simulator built with
``patches/projectairsim-swarm-hooks.patch`` (version 2 or later; 3 for real-time timing and
compressed photos).

In real-time timing nothing is paused. A ``PoseRelay`` keeps copying the authority's snapshot to
every worker (``relay_hz``), and a photo batch is only ``CaptureBatch`` on the workers
(``RenderSplit.fetch_realtime``). Each photo is stamped with the authority's time of the poses it
shows, which the worker got with them.

Workers can compress photos before they cross the network (``photo_encoding``): ``lossless`` sends
depth and segmentation as PNG (decoded, the pixels are the raw ones; colour stays raw, since a
rendered forest shrinks only 1.4x as PNG and costs 65 ms to decode), ``jpeg`` also sends colour as
JPEG.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vivid2.scenario import load_jsonc

# Part of a split run's config hash: bumped when split photos change.
SPLIT_VERSION = 1
# Swarm hooks versions: 2 has SwarmSnapshot and SwarmSetPoses; 3 adds compressed photos (CaptureBatch
# "encode") and pose times (SwarmSetPoses "time_ns" -> "pose_time_ns").
MIN_HOOKS_VERSION = 2
POSE_TIME_HOOKS_VERSION = 3
SET_POSES_TIMEOUT_S = 10.0
TIMINGS = ("lockstep", "realtime")
# How render workers send photos (ClusterSpec.photo_encoding): raw pixels; "lossless", PNG for
# everything but colour (decoded, the pixels are the raw ones); or "jpeg", colour as JPEG too.
# A 1920x1440 payload photo (colour, depth, segmentation) is 22 MB raw, about 8.7 MB lossless and
# about 1.3 MB with JPEG 90 colour (ForestSAR, 2026-11-23).
PHOTO_ENCODINGS = ("raw", "lossless", "jpeg")
COLOUR_TYPES = (0,)  # scene: stays raw in "lossless", JPEG in "jpeg" (segmentation must stay exact)
DEFAULT_JPEG_QUALITY = 90
DEFAULT_RELAY_HZ = 30.0
# A relay that has not placed the puppets for this long fails the run.
RELAY_MAX_FAILURE_S = 3.0


class RenderSplitError(RuntimeError):
    """A render worker failed. Split photos have no fallback: the run fails (docs/swarm.md)."""


@dataclass
class NodeSpec:
    """One simulator instance of a render split."""

    name: str
    address: str = "127.0.0.1"
    topics_port: int = 8989
    services_port: int = 8990
    # Relative rendering capacity: a worker of weight 2 gets about twice the pixels.
    weight: float = 1.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any], default_name: str) -> "NodeSpec":
        unknown = set(d) - {"name", "address", "topics_port", "services_port", "weight"}
        if unknown:
            raise ValueError(f"render cluster node {d.get('name', default_name)!r}: unknown keys {sorted(unknown)}")
        node = cls(name=str(d.get("name", default_name)), address=str(d.get("address", "127.0.0.1")),
                   topics_port=int(d.get("topics_port", 8989)), services_port=int(d.get("services_port", 8990)),
                   weight=float(d.get("weight", 1.0)))
        if node.weight <= 0:
            raise ValueError(f"render cluster node {node.name!r}: weight must be positive")
        return node

    @property
    def endpoint(self) -> Tuple[str, int, int]:
        return (self.address, self.topics_port, self.services_port)


@dataclass
class ClusterSpec:
    """Where the authority and the render workers run (``vivid2 run --render-cluster PATH``).

    ``photo_encoding``: how workers send photos (PHOTO_ENCODINGS). ``relay_hz``: how often the
    authority's poses are copied to the workers in real-time timing.
    """

    authority: NodeSpec
    workers: List[NodeSpec]
    source: Optional[str] = field(default=None, compare=False)
    photo_encoding: str = "raw"
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    relay_hz: float = DEFAULT_RELAY_HZ

    @classmethod
    def from_dict(cls, d: Dict[str, Any], source: Optional[str] = None) -> "ClusterSpec":
        unknown = set(d) - {"authority", "workers", "photo_encoding", "jpeg_quality", "relay_hz"}
        if unknown:
            raise ValueError(f"render cluster: unknown keys {sorted(unknown)}")
        if "authority" not in d or not d.get("workers"):
            raise ValueError("render cluster: needs an 'authority' and at least one entry in 'workers'")
        spec = cls(authority=NodeSpec.from_dict(d["authority"], "authority"),
                   workers=[NodeSpec.from_dict(w, f"worker{i + 1}") for i, w in enumerate(d["workers"])],
                   source=source, photo_encoding=str(d.get("photo_encoding", "raw")),
                   jpeg_quality=int(d.get("jpeg_quality", DEFAULT_JPEG_QUALITY)),
                   relay_hz=float(d.get("relay_hz", DEFAULT_RELAY_HZ)))
        if spec.photo_encoding not in PHOTO_ENCODINGS:
            raise ValueError(f"render cluster: photo_encoding must be one of {PHOTO_ENCODINGS}")
        if not 1 <= spec.jpeg_quality <= 100:
            raise ValueError("render cluster: jpeg_quality must be 1 to 100")
        if not 1.0 <= spec.relay_hz <= 240.0:
            raise ValueError("render cluster: relay_hz must be 1 to 240")
        names = [spec.authority.name] + [w.name for w in spec.workers]
        if len(set(names)) != len(names):
            raise ValueError(f"render cluster: node names must differ ({names})")
        endpoints = [spec.authority.endpoint] + [w.endpoint for w in spec.workers]
        if len(set(endpoints)) != len(endpoints):
            raise ValueError("render cluster: two nodes have the same address and ports")
        return spec

    @classmethod
    def load(cls, path: str) -> "ClusterSpec":
        return cls.from_dict(load_jsonc(path), source=str(path))

    def record(self) -> Dict[str, Any]:
        return {"authority": asdict(self.authority), "workers": [asdict(w) for w in self.workers],
                "photo_encoding": self.photo_encoding,
                **({"jpeg_quality": self.jpeg_quality} if self.photo_encoding == "jpeg" else {}),
                "relay_hz": self.relay_hz}

    def encode_for(self, image_types: Sequence[int]) -> Dict[str, str]:
        """A CaptureBatch request's ``encode`` for these image types (empty: raw)."""
        if self.photo_encoding == "raw":
            return {}
        out = {}
        for t in map(int, image_types):
            if t not in COLOUR_TYPES:
                out[str(t)] = "png"
            elif self.photo_encoding == "jpeg":
                out[str(t)] = f"jpeg:{self.jpeg_quality}"
        return out

    def needs_hooks(self, timing: str) -> int:
        """The swarm hooks version every node needs for this cluster and timing."""
        return POSE_TIME_HOOKS_VERSION if (timing == "realtime" or self.photo_encoding != "raw") else MIN_HOOKS_VERSION


def render_hash(spec: Optional[ClusterSpec], timing: str = "lockstep") -> Optional[Dict[str, Any]]:
    """What a run's config hash covers about how its photos are taken (None: one simulator, lockstep).

    Where the nodes are doesn't count, nor lossless compression (the photos are the same).
    JPEG photos and real-time timing change results, so they do.
    """
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}")
    if spec is None:
        return None if timing == "lockstep" else {"mode": "single", "timing": timing}
    rec: Dict[str, Any] = {"mode": "split", "version": SPLIT_VERSION, "timing": timing}
    if spec.photo_encoding == "jpeg":
        rec["encoding"] = f"jpeg:{spec.jpeg_quality}"
    if timing == "realtime":
        rec["relay_hz"] = spec.relay_hz
    return rec


def plan_shards(costs: Dict[str, float], workers: Sequence[NodeSpec]) -> Dict[str, str]:
    """Each drone's render worker, balancing pixels per unit of worker weight.

    ``costs``: each drone's pixels per photo batch (in drone order). Largest first, each drone goes
    to the worker that would then have the least cost per weight (ties: the earlier worker, then
    the earlier drone), so the plan is the same on every run.
    """
    if not workers:
        raise ValueError("no render workers")
    load = {w.name: 0.0 for w in workers}
    order = sorted(range(len(costs)), key=lambda k: (-list(costs.values())[k], k))
    ids = list(costs)
    out: Dict[str, str] = {}
    for k in order:
        d = ids[k]
        best = min(workers, key=lambda w: ((load[w.name] + costs[d]) / w.weight, workers.index(w)))
        load[best.name] += costs[d]
        out[d] = best.name
    return {d: out[d] for d in ids}


def _robot_actors(scene: Dict[str, Any]) -> List[Dict[str, Any]]:
    actors = [a for a in scene.get("actors", []) if a.get("type") == "robot"]
    for a in actors:
        if not isinstance(a.get("robot-config"), dict):
            raise ValueError(f"robot {a.get('name')!r}: a render split needs its robot config inline")
    return actors


def authority_scene(scene: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``scene`` for the physics authority: every drone lean, with no cameras."""
    from vivid2.sim.scene_builder import lean_robot

    scene = copy.deepcopy(scene)
    for a in _robot_actors(scene):
        a["robot-config"] = lean_robot(a["robot-config"], keep_cameras=[])
    return scene


def puppet_scene(scene: Dict[str, Any], camera_drones: Sequence[str]) -> Dict[str, Any]:
    """A copy of ``scene`` for a render worker: every drone a puppet; ``camera_drones`` keep their cameras.

    The worker's clock runs from the start (it is never paused or stepped).
    """
    from vivid2.sim.scene_builder import lean_robot, puppet_robot

    keep = set(camera_drones)
    scene = copy.deepcopy(scene)
    for a in _robot_actors(scene):
        robot = lean_robot(a["robot-config"], keep_cameras=None if a["name"] in keep else [])
        a["robot-config"] = puppet_robot(robot)
    scene["clock"] = {**scene.get("clock", {}), "pause-on-start": False}
    return scene


def snapshot_poses(snap: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The SwarmSetPoses robots of a SwarmSnapshot, each with the snapshot's time.

    (Swarm hooks 3 stamp the robots' photos with it; older ones ignore it.)
    """
    t = int(snap["time_ns"])
    return [{"id": r["id"], "pose": [float(v) for v in r["pose"]],
             **({"twist": [float(v) for v in r["twist"]]} if r.get("twist") else {}), "time_ns": t}
            for r in snap["robots"]]


def decompress(msg: Dict[str, Any]) -> int:
    """Turn a compressed image (its ``compression``) back into raw pixels, in place.

    The raw layout is Project AirSim's: BGR bytes for colour, little-endian uint16 for 16UC1. A PNG
    decodes to exactly the raw pixels. Returns the image's bytes on the wire.
    """
    data = msg["data"]
    comp = msg.pop("compression", None)
    if comp is None:
        return len(data)
    import cv2

    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise RenderSplitError(f"a {comp} image ({len(data)} bytes) did not decode")
    enc = msg.get("encoding")
    if enc == "BGR":
        if arr.ndim == 2:  # a grey JPEG
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        raw = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)  # PNG: BGRA
    elif enc == "16UC1":
        raw = np.ascontiguousarray(arr, dtype="<u2")
    else:
        raise RenderSplitError(f"a {comp} image with pixel encoding {enc!r}")
    if raw.shape[:2] != (int(msg["height"]), int(msg["width"])):
        raise RenderSplitError(f"a {comp} image decoded to {raw.shape[:2]}, not {msg['height']}x{msg['width']}")
    msg["data"] = raw.tobytes()
    return len(data)


def decompress_photos(photos: List[Dict[int, Any]]) -> int:
    """``decompress`` every image of every photo; their bytes on the wire."""
    return sum(decompress(m) for imgs in photos for m in imgs.values())


def _connect_node(node: NodeSpec):
    from projectairsim import ProjectAirSimClient

    c = ProjectAirSimClient(address=node.address, port_topics=node.topics_port, port_services=node.services_port)
    c.connect()
    return c


def _percentiles(xs: Sequence[float], scale: float = 1.0, digits: int = 3) -> Dict[str, float]:
    if not xs:
        return {}
    a = np.asarray(xs, dtype=float) * scale
    return {"p50": round(float(np.percentile(a, 50)), digits), "p90": round(float(np.percentile(a, 90)), digits),
            "p99": round(float(np.percentile(a, 99)), digits), "max": round(float(a.max()), digits)}


class PoseRelay:
    """Real-time render split: keeps every worker's puppets where the authority's drones are.

    A thread takes the authority's snapshot ``hz`` times a second and places every worker's puppets
    there, with the snapshot's time (``SwarmSetPoses``), so each photo is stamped with the time of
    the poses it shows. It has its own connections (``connect(node)``), so it never waits behind the
    run's requests. A relay that fails for RELAY_MAX_FAILURE_S stops and sets ``error``.
    """

    def __init__(self, spec: ClusterSpec, scene_topic: str, hz: Optional[float] = None,
                 connect: Callable[[NodeSpec], Any] = _connect_node):
        self.spec = spec
        self.topic = scene_topic
        self.hz = float(hz or spec.relay_hz)
        self._connect = connect
        self.error: Optional[str] = None
        self.cycles = 0
        self.failures = 0
        self.last_error: Optional[str] = None
        self.last_time_ns: Optional[int] = None
        self.cycle_s: List[float] = []
        self._auth = None
        self._workers: Dict[str, Any] = {}
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._wall0 = 0.0
        self._wall1: Optional[float] = None

    def start(self) -> None:
        """Connect, place every puppet once (so every photo has a pose time), then keep relaying."""
        try:
            self._auth = self._connect(self.spec.authority)
            for w in self.spec.workers:
                self._workers[w.name] = self._connect(w)
        except Exception as e:
            self._disconnect()
            raise RenderSplitError(f"pose relay: cannot connect ({e!r})") from e
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self._workers)),
                                                           thread_name_prefix="pose-relay")
        try:
            self.step()
        except Exception as e:
            self.stop()
            raise RenderSplitError(f"pose relay: the first placement failed ({e})") from e
        self._wall0 = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, name="pose-relay", daemon=True)
        self._thread.start()

    def step(self) -> None:
        """One snapshot, placed on every worker (raises if any worker fails)."""
        w0 = time.perf_counter()
        snap = self._auth.request({"method": f"{self.topic}/SwarmSnapshot", "params": {}, "version": 1.0})
        req = {"method": f"{self.topic}/SwarmSetPoses", "version": 1.0,
               "params": {"robots": snapshot_poses(snap), "timeout_ms": int(SET_POSES_TIMEOUT_S * 1000)}}
        # each worker gets its own copy: Project AirSim's client rewrites the request it sends (it packs
        # "params" in place), so a shared one reaches the second worker packed twice
        futures = {name: self._pool.submit(c.request, dict(req)) for name, c in self._workers.items()}
        for name, f in futures.items():
            try:
                res = f.result(timeout=SET_POSES_TIMEOUT_S + 2.0)
            except Exception as e:
                raise RenderSplitError(f"render worker {name}: placing the drones failed ({e!r})") from e
            if res.get("missing") or res.get("not_puppets"):
                raise RenderSplitError(f"render worker {name}: drones missing {res.get('missing')}, not puppets "
                                       f"{res.get('not_puppets')}: is it running this run's scene?")
        self.cycles += 1
        self.last_time_ns = int(snap["time_ns"])
        self.cycle_s.append(time.perf_counter() - w0)

    def _loop(self) -> None:
        period = 1.0 / self.hz
        next_at = time.perf_counter() + period
        failing_since: Optional[float] = None
        while not self._stop.is_set():
            wait = next_at - time.perf_counter()
            if wait > 0 and self._stop.wait(wait):
                break
            now = time.perf_counter()
            next_at = next_at + period if now - next_at < period else now + period  # behind: don't catch up
            try:
                self.step()
                failing_since = None
            except Exception as e:
                self.failures += 1
                self.last_error = str(e)
                failing_since = failing_since if failing_since is not None else now
                if time.perf_counter() - failing_since > RELAY_MAX_FAILURE_S:
                    self.error = f"the pose relay failed for {RELAY_MAX_FAILURE_S:.0f} s: {e}"
                    break
        self._wall1 = time.perf_counter()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=SET_POSES_TIMEOUT_S + 5.0)
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        self._disconnect()

    def _disconnect(self) -> None:
        for c in [self._auth] + list(self._workers.values()):
            if c is None:
                continue
            try:
                c.disconnect()
            except Exception:
                pass

    def stats(self) -> Dict[str, Any]:
        wall = ((self._wall1 or time.perf_counter()) - self._wall0) if self._wall0 else 0.0
        return {"hz": self.hz, "cycles": self.cycles,
                "achieved_hz": round(max(0, self.cycles - 1) / wall, 2) if wall > 0 else None,
                "cycle_ms": _percentiles(self.cycle_s, 1000.0, 1), "failures": self.failures,
                **({"last_error": self.last_error} if self.last_error else {}),
                **({"error": self.error} if self.error else {})}


class RenderSplit:
    """A run's render workers: their clients and worlds, and which drones each renders.

    ``clients`` maps each worker's name to a connected ProjectAirSimClient. ``load`` loads the
    run's scene on every worker; ``fetch`` takes a lockstep photo batch.
    """

    def __init__(self, spec: ClusterSpec, clients: Dict[str, Any], timing: str = "lockstep"):
        if timing not in TIMINGS:
            raise ValueError(f"timing must be one of {TIMINGS}")
        self.spec = spec
        self.clients = clients
        self.timing_mode = timing
        self.worlds: Dict[str, Any] = {}
        self.shards: Dict[str, str] = {}  # drone id -> worker name
        self.batches = 0
        self.timing = {"snapshot_s": 0.0, "set_poses_s": 0.0, "capture_s": 0.0, "decode_s": 0.0}
        self.wire_bytes = 0
        self.photos = 0
        self.relay: Optional[PoseRelay] = None

    @classmethod
    def connect(cls, spec: ClusterSpec, prepare: Optional[Callable[[Any], None]] = None,
                timing: str = "lockstep") -> "RenderSplit":
        """Connect to every worker (``prepare`` is applied to each client, as to the authority's)."""
        from projectairsim import ProjectAirSimClient

        clients: Dict[str, Any] = {}
        try:
            for w in spec.workers:
                c = ProjectAirSimClient(address=w.address, port_topics=w.topics_port, port_services=w.services_port)
                try:
                    c.connect()
                except Exception as e:
                    raise RenderSplitError(f"cannot connect to render worker {w.name} at {w.address}:"
                                           f"{w.topics_port}/{w.services_port} ({type(e).__name__}): is its "
                                           "simulator running?") from e
                clients[w.name] = c
                if prepare is not None:
                    prepare(c)
        except BaseException:
            for c in clients.values():
                try:
                    c.disconnect()
                except Exception:
                    pass
            raise
        return cls(spec, clients, timing)

    def disconnect(self) -> None:
        self.stop_relay()
        for c in self.clients.values():
            try:
                c.unsubscribe_all()
            except Exception:
                pass
            try:
                c.disconnect()
            except Exception:
                pass

    # -- setup ---------------------------------------------------------------------------------
    def load(self, scene: Dict[str, Any], sim_config_dir: str, costs: Dict[str, float],
             load_world: Callable[[Any, Dict[str, Any], str], Any]) -> None:
        """Plan the shards and load each worker's puppet scene (``load_world(client, scene, dir)``)."""
        self.shards = plan_shards(costs, self.spec.workers)
        for w in self.spec.workers:
            mine = [d for d, name in self.shards.items() if name == w.name]
            try:
                self.worlds[w.name] = load_world(self.clients[w.name], puppet_scene(scene, mine), sim_config_dir)
            except Exception as e:
                raise RenderSplitError(f"render worker {w.name}: loading the scene failed ({e!r})") from e
            info = hooks_info(self.worlds[w.name])
            need = self.spec.needs_hooks(self.timing_mode)
            if not info or int(info.get("version", 0)) < need:
                raise RenderSplitError(f"render worker {w.name}: its simulator has no render split services for "
                                       f"this run (swarm hooks {info.get('version') if info else 'missing'}; "
                                       f"needs {need}+, patches/projectairsim-swarm-hooks.patch)")

    def worker_of(self, drone_id: str) -> str:
        try:
            return self.shards[drone_id]
        except KeyError:
            raise RenderSplitError(f"no render worker renders {drone_id}") from None

    def world_of(self, drone_id: str):
        return self.worlds[self.worker_of(drone_id)]

    def client_of(self, drone_id: str):
        return self.clients[self.worker_of(drone_id)]

    def record(self) -> Dict[str, Any]:
        """What meta.json says about the split."""
        workers = {w.name: sorted(d for d, n in self.shards.items() if n == w.name) for w in self.spec.workers}
        return {"mode": "split", "version": SPLIT_VERSION, "timing": self.timing_mode, "nodes": self.spec.record(),
                "shards": workers, "source": self.spec.source}

    def hash_record(self) -> Dict[str, Any]:
        """What a split run's config hash covers (``render_hash``)."""
        return render_hash(self.spec, self.timing_mode)

    def stats(self) -> Dict[str, Any]:
        return {"batches": self.batches, **{k: round(v, 3) for k, v in self.timing.items()},
                "photos": self.photos,
                "wire_mb_per_photo": round(self.wire_bytes / self.photos / 1e6, 3) if self.photos else None,
                **({"relay": self.relay.stats()} if self.relay is not None else {})}

    # -- real-time timing ----------------------------------------------------------------------
    def start_relay(self, scene_topic: str, connect: Callable[[NodeSpec], Any] = _connect_node) -> None:
        """Start copying the authority's poses to the workers (real-time timing)."""
        self.stop_relay()
        relay = PoseRelay(self.spec, scene_topic, connect=connect)
        relay.start()
        self.relay = relay

    def stop_relay(self) -> None:
        if self.relay is not None:
            self.relay.stop()

    # -- photos --------------------------------------------------------------------------------
    async def fetch(self, world, requests: List[Tuple[str, List[int]]], step_ns: int, register_s: float,
                    timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
        """``team_runtime.lockstep_fetch`` for a split run (the authority ``world`` is paused).

        Returns the authority's sim time after the capture step and each request's images by
        type, every one stamped with the snapshot time T0 (the worker's own capture time is kept
        as ``worker_time_stamp``). Raises RenderSplitError if any photo is missing.
        """
        from vivid2.team_runtime import _CAMERA_TOPIC

        w0 = time.perf_counter()
        snap = await asyncio.to_thread(take_snapshot, world)
        t0 = int(snap["time_ns"])
        w1 = time.perf_counter()
        poses = snapshot_poses(snap)
        by_worker: Dict[str, List[int]] = {}
        batch: List[Dict[str, Any]] = []
        for i, (topic, types) in enumerate(requests):
            m = _CAMERA_TOPIC.match(topic)
            if m is None:
                raise RenderSplitError(f"not a camera topic: {topic}")
            by_worker.setdefault(self.worker_of(m["robot"]), []).append(i)
            batch.append(self._request(m, types))
        placed_at: Dict[str, float] = {}
        decoded: Dict[str, float] = {}

        async def on_worker(name: str, idx: List[int]) -> List[Tuple[int, Dict[int, Any]]]:
            w = self.worlds[name]
            try:
                res = await asyncio.to_thread(w.client.request, {
                    "method": f"{w.parent_topic}/SwarmSetPoses", "version": 1.0,
                    "params": {"robots": poses, "timeout_ms": int(SET_POSES_TIMEOUT_S * 1000)}})
            except Exception as e:
                raise RenderSplitError(f"render worker {name}: placing the drones failed ({e!r})") from e
            placed_at[name] = time.perf_counter()
            if res.get("missing") or res.get("not_puppets"):
                raise RenderSplitError(f"render worker {name}: drones missing {res.get('missing')}, not puppets "
                                       f"{res.get('not_puppets')}: is it running this run's scene?")
            try:
                images = await capture_batch(w, [batch[i] for i in idx], timeout_s)
            except Exception as e:
                raise RenderSplitError(f"render worker {name}: {e}") from e
            d0 = time.perf_counter()
            await self._decompress(images)
            decoded[name] = time.perf_counter() - d0
            return list(zip(idx, images))

        tasks = [asyncio.ensure_future(on_worker(n, idx)) for n, idx in by_worker.items()]
        try:
            t_fetched = int(await asyncio.to_thread(world.continue_for_sim_time, step_ns, True))
            got = await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout_s + SET_POSES_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise RenderSplitError(f"render workers did not deliver {len(requests)} photos in "
                                   f"{timeout_s + SET_POSES_TIMEOUT_S:.0f} s") from None
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
        w2 = time.perf_counter()
        out: List[Dict[int, Any]] = [{} for _ in requests]
        for pairs in got:
            for i, imgs in pairs:
                for msg in imgs.values():
                    msg["worker_time_stamp"] = msg.get("time_stamp")
                    msg["time_stamp"] = t0
                out[i] = imgs
        self.batches += 1
        self.timing["snapshot_s"] += w1 - w0
        self.timing["set_poses_s"] += max(placed_at.values(), default=w1) - w1
        self.timing["capture_s"] += w2 - max(placed_at.values(), default=w1)
        self.timing["decode_s"] += max(decoded.values(), default=0.0)
        return t_fetched, out

    async def fetch_realtime(self, world, requests: List[Tuple[str, List[int]]], step_ns: int, register_s: float,
                             timeout_s: float) -> Tuple[int, List[Dict[int, Any]]]:
        """A photo batch with every clock running (real-time timing; ``step_ns`` and ``register_s`` unused).

        The relay keeps the puppets where the authority's drones are; each worker photographs its
        shard at its next placement. Every photo is stamped with the authority's time of the poses it
        shows (``pose_time_ns``; the worker's own time is kept as ``worker_time_stamp``). Returns the
        authority's sim time once every photo is in, and each request's images by type.
        """
        from vivid2.team_runtime import _CAMERA_TOPIC

        if self.relay is None:
            raise RenderSplitError("real-time photos need the pose relay (RenderSplit.start_relay)")
        if self.relay.error:
            raise RenderSplitError(self.relay.error)
        w0 = time.perf_counter()
        by_worker: Dict[str, List[int]] = {}
        batch: List[Dict[str, Any]] = []
        for i, (topic, types) in enumerate(requests):
            m = _CAMERA_TOPIC.match(topic)
            if m is None:
                raise RenderSplitError(f"not a camera topic: {topic}")
            by_worker.setdefault(self.worker_of(m["robot"]), []).append(i)
            batch.append(self._request(m, types))
        decoded: Dict[str, float] = {}

        async def on_worker(name: str, idx: List[int]) -> List[Tuple[int, Dict[int, Any]]]:
            try:
                images = await capture_batch(self.worlds[name], [batch[i] for i in idx], timeout_s)
            except Exception as e:
                why = f"; the relay: {self.relay.error}" if self.relay is not None and self.relay.error else ""
                raise RenderSplitError(f"render worker {name}: {e}{why}") from e
            d0 = time.perf_counter()
            await self._decompress(images)
            decoded[name] = time.perf_counter() - d0
            return list(zip(idx, images))

        tasks = [asyncio.ensure_future(on_worker(n, idx)) for n, idx in by_worker.items()]
        try:
            got = await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout_s + SET_POSES_TIMEOUT_S)
        except asyncio.TimeoutError:
            raise RenderSplitError(f"render workers did not deliver {len(requests)} photos in "
                                   f"{timeout_s + SET_POSES_TIMEOUT_S:.0f} s") from None
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
        out: List[Dict[int, Any]] = [{} for _ in requests]
        for pairs in got:
            for i, imgs in pairs:
                for msg in imgs.values():
                    if msg.get("pose_time_ns") is None:
                        raise RenderSplitError(f"a photo of {batch[i]['robot']} has no pose time: its worker's "
                                               "simulator needs swarm hooks 3 and the pose relay")
                    msg["worker_time_stamp"] = msg.get("time_stamp")
                    msg["time_stamp"] = int(msg["pose_time_ns"])
                out[i] = imgs
        from vivid2.team_runtime import exact_sim_time

        t_fetched = int(await asyncio.to_thread(exact_sim_time, world))
        self.batches += 1
        self.timing["capture_s"] += time.perf_counter() - w0
        self.timing["decode_s"] += max(decoded.values(), default=0.0)
        return t_fetched, out

    # -- shared --------------------------------------------------------------------------------
    def _request(self, m, types: Sequence[int]) -> Dict[str, Any]:
        req = {"robot": m["robot"], "camera": m["camera"], "image_types": [int(t) for t in types]}
        encode = self.spec.encode_for(req["image_types"])
        if encode:
            req["encode"] = encode
        return req

    async def _decompress(self, images: List[Dict[int, Any]]) -> None:
        """Decode a worker's compressed photos, one thread per photo (OpenCV releases the GIL)."""
        sizes = await asyncio.gather(*(asyncio.to_thread(decompress_photos, [imgs]) for imgs in images))
        self.wire_bytes += sum(sizes)
        self.photos += len(images)


def hooks_info(world) -> Optional[Dict[str, Any]]:
    """The simulator's SwarmInfo, or None without the swarm hooks."""
    try:
        return world.client.request({"method": f"{world.parent_topic}/SwarmInfo", "params": {}, "version": 1.0})
    except Exception:
        return None


def take_snapshot(world) -> Dict[str, Any]:
    """Every robot's pose and twist at one sim time (``SwarmSnapshot``; pause first)."""
    return world.client.request({"method": f"{world.parent_topic}/SwarmSnapshot", "params": {}, "version": 1.0})


async def capture_batch(world, batch: List[Dict[str, Any]], timeout_s: float) -> List[Dict[int, Any]]:
    """Every camera of ``batch`` (CaptureBatch requests) from ``world``, without stepping its clock.

    The cameras take their photos at their next frame. Raises if any is missing.
    """
    from vivid2.team_runtime import BATCH_REPLY_EXTRA_S, batch_chunks, unpack_reply

    client = world.client
    socks, replies = [], []
    try:
        for chunk in batch_chunks(len(batch)):
            req = {"method": f"{world.parent_topic}/CaptureBatch", "version": 1.0,
                   "params": {"requests": [batch[i] for i in chunk], "timeout_ms": int(timeout_s * 1000)}}
            sock = client.socket_services.new_context()
            socks.append(sock)
            await sock.asend(client.preprocess_request(req))
            replies.append(asyncio.ensure_future(sock.arecv_msg()))
        _, pending = await asyncio.wait(replies, timeout=timeout_s + BATCH_REPLY_EXTRA_S)
        if pending:
            raise TimeoutError(f"{len(pending)} of {len(replies)} batch replies ({len(batch)} photos) not received "
                               f"in {timeout_s + BATCH_REPLY_EXTRA_S} s")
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
    return [{int(k): v for k, v in (img or {}).items()} for img in images]


def check_cluster(spec: ClusterSpec, rounds: int = 5) -> List[Dict[str, Any]]:
    """Whether each node answers, its build commit and its request round trip (``vivid2 cluster check``).

    The swarm hooks are scene services, so they are checked when a run loads its scene.
    """
    from projectairsim import ProjectAirSimClient

    out = []
    for role, node in [("authority", spec.authority)] + [("worker", w) for w in spec.workers]:
        row: Dict[str, Any] = {"node": node.name, "role": role,
                               "address": f"{node.address}:{node.topics_port}/{node.services_port}"}
        c = ProjectAirSimClient(address=node.address, port_topics=node.topics_port, port_services=node.services_port)
        try:
            c.connect()
        except Exception as e:
            out.append({**row, "ok": False, "error": f"cannot connect ({type(e).__name__}): is its simulator running?"})
            continue
        try:
            rtts = []
            for _ in range(max(1, rounds)):
                t = time.perf_counter()
                row["build"] = c.get_build_commit_hash()
                rtts.append(time.perf_counter() - t)
            row["rtt_ms"] = round(1000 * sorted(rtts)[len(rtts) // 2], 2)
            row["ok"] = True
        except Exception as e:
            row.update({"ok": False, "error": repr(e)})
        finally:
            try:
                c.disconnect()
            except Exception:
                pass
        out.append(row)
    builds = {r.get("build") for r in out if r.get("ok")}
    if len(builds) > 1:
        for r in out:
            if r.get("ok"):
                r["warning"] = "the nodes run different builds"
    return out
