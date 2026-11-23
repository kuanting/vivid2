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
``patches/projectairsim-swarm-hooks.patch`` (version 2 or later).
"""
from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vivid2.scenario import load_jsonc

# Part of a split run's config hash: bumped when split photos change.
SPLIT_VERSION = 1
# The swarm hooks version that has SwarmSnapshot and SwarmSetPoses.
MIN_HOOKS_VERSION = 2
SET_POSES_TIMEOUT_S = 10.0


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
    """Where the authority and the render workers run (``vivid2 run --render-cluster PATH``)."""

    authority: NodeSpec
    workers: List[NodeSpec]
    source: Optional[str] = field(default=None, compare=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any], source: Optional[str] = None) -> "ClusterSpec":
        unknown = set(d) - {"authority", "workers"}
        if unknown:
            raise ValueError(f"render cluster: unknown keys {sorted(unknown)}")
        if "authority" not in d or not d.get("workers"):
            raise ValueError("render cluster: needs an 'authority' and at least one entry in 'workers'")
        spec = cls(authority=NodeSpec.from_dict(d["authority"], "authority"),
                   workers=[NodeSpec.from_dict(w, f"worker{i + 1}") for i, w in enumerate(d["workers"])],
                   source=source)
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
        return {"authority": asdict(self.authority), "workers": [asdict(w) for w in self.workers]}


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
    """The SwarmSetPoses robots of a SwarmSnapshot."""
    return [{"id": r["id"], "pose": [float(v) for v in r["pose"]],
             **({"twist": [float(v) for v in r["twist"]]} if r.get("twist") else {})} for r in snap["robots"]]


class RenderSplit:
    """A run's render workers: their clients and worlds, and which drones each renders.

    ``clients`` maps each worker's name to a connected ProjectAirSimClient. ``load`` loads the
    run's scene on every worker; ``fetch`` takes a lockstep photo batch.
    """

    def __init__(self, spec: ClusterSpec, clients: Dict[str, Any]):
        self.spec = spec
        self.clients = clients
        self.worlds: Dict[str, Any] = {}
        self.shards: Dict[str, str] = {}  # drone id -> worker name
        self.batches = 0
        self.timing = {"snapshot_s": 0.0, "set_poses_s": 0.0, "capture_s": 0.0}

    @classmethod
    def connect(cls, spec: ClusterSpec, prepare: Optional[Callable[[Any], None]] = None) -> "RenderSplit":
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
        return cls(spec, clients)

    def disconnect(self) -> None:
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
            if not info or int(info.get("version", 0)) < MIN_HOOKS_VERSION:
                raise RenderSplitError(f"render worker {w.name}: its simulator has no render split services "
                                       f"(swarm hooks {info.get('version') if info else 'missing'}; needs "
                                       f"{MIN_HOOKS_VERSION}+, patches/projectairsim-swarm-hooks.patch)")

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
        return {"mode": "split", "version": SPLIT_VERSION, "timing": "lockstep", "nodes": self.spec.record(),
                "shards": workers, "source": self.spec.source}

    @staticmethod
    def hash_record() -> Dict[str, Any]:
        """What a split run's config hash covers: the mode, not where the nodes are."""
        return {"mode": "split", "version": SPLIT_VERSION, "timing": "lockstep"}

    def stats(self) -> Dict[str, Any]:
        return {"batches": self.batches, **{k: round(v, 3) for k, v in self.timing.items()}}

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
            batch.append({"robot": m["robot"], "camera": m["camera"], "image_types": [int(t) for t in types]})
        placed_at: Dict[str, float] = {}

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
        return t_fetched, out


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
