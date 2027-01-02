"""Render split (vivid2.sim.cluster): cluster files, shards, scenes, and split photo batches."""
import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import lfs_file
from vivid2 import team_runtime as tr
from vivid2.sim import cluster as cl

msgpack = pytest.importorskip("msgpack")

ROOT = Path(__file__).resolve().parents[2]
SCENE = "/Sim/Scene"


def _topic(robot, camera="Payload"):
    return f"{SCENE}/robots/{robot}/sensors/{camera}"


# -- cluster files ---------------------------------------------------------------------------
def test_the_example_cluster_is_one_authority_and_one_worker():
    spec = cl.ClusterSpec.load(str(ROOT / "sim_config" / "cluster_local2.jsonc"))
    assert spec.authority.endpoint == ("127.0.0.1", 8989, 8990)
    assert [w.endpoint for w in spec.workers] == [("127.0.0.1", 8999, 9000)]
    assert spec.record()["workers"][0]["name"] == "worker1"


def test_the_lan_example_cluster_loads():
    spec = cl.ClusterSpec.load(str(ROOT / "sim_config" / "cluster_lan.jsonc"))
    assert spec.photo_encoding == "jpeg" and len(spec.workers) == 2
    assert spec.needs_hooks("lockstep") == cl.POSE_TIME_HOOKS_VERSION


@pytest.mark.parametrize("d, match", [
    ({"authority": {}}, "at least one"),
    ({"authority": {}, "workers": [{"name": "authority", "services_port": 1}]}, "names must differ"),
    ({"authority": {}, "workers": [{}]}, "same address and ports"),
    ({"authority": {}, "workers": [{"port": 1}]}, "unknown keys"),
    ({"authority": {}, "workers": [{"topics_port": 1, "weight": 0}]}, "weight must be positive"),
    ({"authority": {}, "workers": [{"topics_port": 1}], "extra": 1}, "unknown keys"),
])
def test_bad_cluster_files_are_refused(d, match):
    with pytest.raises(ValueError, match=match):
        cl.ClusterSpec.from_dict(d)


# -- shards ----------------------------------------------------------------------------------
def _workers(*weights):
    return [cl.NodeSpec(f"w{i + 1}", topics_port=9000 + 2 * i, services_port=9001 + 2 * i, weight=w)
            for i, w in enumerate(weights)]


def test_one_worker_renders_every_drone():
    assert cl.plan_shards({"Drone1": 3.0, "Drone2": 3.0}, _workers(1)) == {"Drone1": "w1", "Drone2": "w1"}


def test_shards_balance_pixels_and_follow_weights():
    costs = {f"Drone{i + 1}": 1.0 for i in range(6)}
    shards = cl.plan_shards(costs, _workers(1, 1))
    assert list(shards) == list(costs)  # drone order kept
    assert sorted(shards.values()).count("w1") == 3
    heavy = cl.plan_shards(costs, _workers(2, 1))
    assert list(heavy.values()).count("w1") == 4
    # a drone with a big camera counts for more
    mixed = cl.plan_shards({"A": 4.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0}, _workers(1, 1))
    assert mixed["A"] == "w1" and [mixed[k] for k in "BCDE"].count("w2") == 4
    assert cl.plan_shards(costs, _workers(1, 1)) == shards  # the same plan every time


# -- scenes ----------------------------------------------------------------------------------
def _robot():
    return {"physics-type": "fast-physics", "controller": {"type": "simple-flight-api"},
            "actuators": [{"name": "Prop1"}],
            "links": [{"name": "Frame", "collision": {"enabled": True}}],
            "joints": [{"id": "Frame_Prop1", "type": "revolute"}],
            "sensors": [{"id": "Payload", "type": "camera"}, {"id": "Chase", "type": "camera"},
                        {"id": "IMU1", "type": "imu"}]}


def _scene(n=3):
    return {"id": "Scene", "actors": [{"type": "robot", "name": f"Drone{i + 1}", "robot-config": _robot()}
                                      for i in range(n)] + [{"type": "env-actor", "name": "Sun"}],
            "clock": {"type": "steppable", "pause-on-start": True}}


def test_the_authority_flies_every_drone_without_cameras():
    s = cl.authority_scene(_scene())
    for a in s["actors"][:3]:
        r = a["robot-config"]
        assert r["physics-type"] == "fast-physics" and "controller" in r
        assert r["sensors"] == []
    assert _scene()["actors"][0]["robot-config"]["sensors"]  # a copy


def test_a_worker_holds_puppets_and_only_its_shard_keeps_cameras():
    s = cl.puppet_scene(_scene(), ["Drone2"])
    robots = {a["name"]: a["robot-config"] for a in s["actors"] if a["type"] == "robot"}
    assert all(r["physics-type"] == "non-physics" and "controller" not in r and "actuators" not in r
               for r in robots.values())
    assert [x["id"] for x in robots["Drone2"]["sensors"]] == ["Payload", "Chase"]
    assert robots["Drone1"]["sensors"] == [] and robots["Drone3"]["sensors"] == []
    assert s["clock"]["pause-on-start"] is False  # never paused or stepped
    assert s["actors"][3] == {"type": "env-actor", "name": "Sun"}


def test_a_robot_config_given_by_file_name_is_refused():
    s = _scene(1)
    s["actors"][0]["robot-config"] = "robot_vivid_quad.jsonc"
    with pytest.raises(ValueError, match="inline"):
        cl.authority_scene(s)


def test_a_team_scene_splits():
    from vivid2.scenario import Campaign
    from vivid2.sim.scene_builder import build_scene
    from vivid2.terrain import load_for_run

    lfs_file(ROOT / "sim_config/maps/ForestSAR/terrain_dtm.npz")
    camp = Campaign.load(str(ROOT / "campaigns" / "forest_team_v0.1.jsonc"))
    run = next(r for r in camp.runs() if r.fleet_size == 4)
    terrain, _ = load_for_run(camp.sim_config_dir, run.spec)
    fleet = run.resolved_fleet(terrain)
    scene = build_scene(run, camp.sim_config_dir, run.resolved_targets(terrain), start_ned=run.resolved_start(terrain),
                        fleet=fleet)
    auth = cl.authority_scene(scene)
    work = cl.puppet_scene(scene, ["Drone1", "Drone3"])
    for s in (auth, work):
        assert [a["name"] for a in s["actors"] if a["type"] == "robot"] == ["Drone1", "Drone2", "Drone3", "Drone4"]
        assert s["spawn-objects"] == scene["spawn-objects"]  # the same targets everywhere
    cams = {a["name"]: [x["id"] for x in a["robot-config"]["sensors"] if x["type"] == "camera"]
            for a in work["actors"] if a["type"] == "robot"}
    assert cams["Drone1"] and cams["Drone3"] and not cams["Drone2"] and not cams["Drone4"]


# -- split photo batches -------------------------------------------------------------------------
def _image(t_ns, value):
    px = np.full((2, 2, 3), value, np.uint8).tobytes()
    return {"time_stamp": t_ns, "height": 2, "width": 2, "encoding": "BGR", "big_endian": False, "step": 1,
            "data": px, "pos_x": 0.0, "pos_y": 0.0, "pos_z": -50.0, "rot_w": 1.0, "rot_x": 0.0, "rot_y": 0.0,
            "rot_z": 0.0, "annotations": []}


def _reply(result):
    inner = msgpack.packb(result, use_bin_type=True)
    return SimpleNamespace(bytes=msgpack.packb({"id": 1, "result": {"data": inner}, "version": 1.0},
                                               use_bin_type=True))


class _Authority:
    """Paused at T0; answers SwarmSnapshot and steps its clock."""

    def __init__(self, drones):
        self.t = 7_000_000_000
        self.parent_topic = SCENE
        self.calls = []
        world = self

        def request(req):
            world.calls.append(req["method"])
            assert req["method"] == f"{SCENE}/SwarmSnapshot"
            return {"time_ns": world.t, "robots": [{"id": d, "pose": [float(i), 0.0, -60.0, 1.0, 0.0, 0.0, 0.0],
                                                     "twist": [5.0, 0, 0, 0, 0, 0]} for i, d in enumerate(drones)]}

        self.client = SimpleNamespace(request=request)

    def continue_for_sim_time(self, ns, wait):
        self.calls.append("continue")
        self.t += ns
        return self.t


class _Socket:
    def __init__(self, worker):
        self.worker = worker

    async def asend(self, req):
        self.req = req
        self.worker.sent.append(req)

    async def arecv_msg(self):
        w = self.worker
        assert w.placed, "photos asked for before the puppets were placed"
        images, errors = [], []
        for r in self.req["params"]["requests"]:
            if r["robot"] in w.fail:
                images.append(None)
                errors.append(f"no capture of camera {r['robot']}/{r['camera']}")
            else:
                images.append({str(t): _image(123, int(r["robot"][len("Drone"):])) for t in r["image_types"]})
                errors.append(None)
        return _reply({"t_request": 123, "images": images, "errors": errors})

    def close(self):
        pass


class _Worker:
    """No pause, continue or get_sim_time: a worker's clock is never touched."""

    def __init__(self, name, missing=(), fail=()):
        self.name = name
        self.parent_topic = SCENE
        self.placed = None
        self.sent = []
        self.fail = set(fail)
        world = self

        def request(req):
            assert req["method"] == f"{SCENE}/SwarmSetPoses"
            world.placed = req["params"]["robots"]
            ids = [r["id"] for r in world.placed]
            return {"time_ns": 1, "placed": len(ids) - len(missing), "missing": list(missing), "not_puppets": []}

        self.client = SimpleNamespace(request=request, preprocess_request=lambda r: r,
                                      socket_services=SimpleNamespace(new_context=lambda: _Socket(world)))


def _split(drones, shards, workers):
    spec = cl.ClusterSpec(cl.NodeSpec("authority"), [cl.NodeSpec(w.name, topics_port=9000 + i)
                                                      for i, w in enumerate(workers)])
    split = cl.RenderSplit(spec, {w.name: w.client for w in workers})
    split.worlds = {w.name: w for w in workers}
    split.shards = shards
    return split


def test_a_split_batch_poses_every_puppet_and_takes_each_shard_on_its_worker():
    drones = ["Drone1", "Drone2", "Drone3"]
    auth = _Authority(drones)
    w1, w2 = _Worker("w1"), _Worker("w2")
    split = _split(drones, {"Drone1": "w1", "Drone2": "w2", "Drone3": "w1"}, [w1, w2])
    reqs = [(_topic("Drone1"), [0, 1]), (_topic("Drone2"), [0]), (_topic("Drone3"), [0]), (_topic("Drone3", "Front"), [0])]
    t, images = asyncio.run(split.fetch(auth, reqs, int(0.25e9), 0.0, 15.0))
    assert auth.calls == [f"{SCENE}/SwarmSnapshot", "continue"]  # one snapshot at T0, one capture step
    assert t == 7_250_000_000
    for w in (w1, w2):  # every worker gets every drone's pose: teammates show in its photos
        assert [r["id"] for r in w.placed] == drones
        assert w.placed[1]["pose"][0] == 1.0 and w.placed[1]["twist"][0] == 5.0
    assert [r["robot"] for s in w1.sent for r in s["params"]["requests"]] == ["Drone1", "Drone3", "Drone3"]
    assert [r["robot"] for s in w2.sent for r in s["params"]["requests"]] == ["Drone2"]
    from vivid2.runner import _decode
    assert [int(_decode(i[0], np.uint8, 3)[0, 0, 0]) for i in images] == [1, 2, 3, 3]
    assert sorted(images[0]) == [0, 1]
    # stamped with the authority's T0, the worker's own time kept aside
    assert {m["time_stamp"] for i in images for m in i.values()} == {7_000_000_000}
    assert {m["worker_time_stamp"] for i in images for m in i.values()} == {123}
    assert split.stats()["batches"] == 1


def test_a_worker_missing_drones_or_photos_fails_the_batch():
    drones = ["Drone1", "Drone2"]
    split = _split(drones, {"Drone1": "w1", "Drone2": "w1"}, [_Worker("w1", missing=["Drone2"])])
    with pytest.raises(cl.RenderSplitError, match="w1: drones missing"):
        asyncio.run(split.fetch(_Authority(drones), [(_topic("Drone1"), [0])], 1, 0.0, 5.0))
    split = _split(drones, {"Drone1": "w1", "Drone2": "w1"}, [_Worker("w1", fail=["Drone2"])])
    with pytest.raises(cl.RenderSplitError, match="w1: 1 of 2 photos not received"):
        asyncio.run(split.fetch(_Authority(drones), [(_topic("Drone1"), [0]), (_topic("Drone2"), [0])], 1, 0.0, 5.0))
    with pytest.raises(cl.RenderSplitError, match="no render worker renders Drone9"):
        asyncio.run(split.fetch(_Authority(drones), [(_topic("Drone9"), [0])], 1, 0.0, 5.0))


class _Ctx:
    def __init__(self, drone_id):
        self.drone_id = drone_id

    def _ordered(self, cams):
        return list(cams)

    def _step_ns(self, cam):
        return int(0.25e9)

    def _camera_topic(self, cam):
        return _topic(self.drone_id, cam)

    def _types(self, cam):
        return [0]


class _Rec:
    def __init__(self):
        self.records = []

    def log(self, stream, rec):
        self.records.append((stream, rec))


def test_a_team_batch_that_fails_on_a_worker_does_not_fall_back_to_running_photos():
    drones = ["Drone1", "Drone2"]
    auth = _Authority(drones)
    auth.get_sim_time = lambda: auth.t
    auth.pause = auth.resume = lambda: None
    split = _split(drones, {"Drone1": "w1", "Drone2": "w1"}, [_Worker("w1", fail=["Drone2"])])
    rec = _Rec()
    team = tr.TeamRuntime(auth, rec, drones, register_s=0.0, render=split)

    async def go():
        return await asyncio.gather(team.get_frame(_Ctx("Drone1"), "Payload"), team.get_frame(_Ctx("Drone2"), "Payload"),
                                    return_exceptions=True)

    got = asyncio.run(go())
    assert all(isinstance(g, cl.RenderSplitError) for g in got)
    assert team.lockstep  # no fallback to photos fetched running (puppets only move in batches)
    events = [r for s, r in rec.records if s == "events"]
    assert [e["kind"] for e in events] == ["render_node_lost"]
    assert events[0]["batch"] == drones
    assert "render_wall_s" in team.timing()


def test_the_config_hash_changes_only_with_a_split():
    from vivid2.runner import run_config_hash
    from vivid2.scenario import Campaign

    run = Campaign.load(str(ROOT / "campaigns" / "forest_team_v0.1.jsonc")).runs()[0]
    agent = {"agent": "coverage_gt-central"}
    spec = cl.ClusterSpec.load(str(ROOT / "sim_config" / "cluster_local2.jsonc"))
    assert run_config_hash(run, agent) == run_config_hash(run, agent, cl.render_hash(None, "lockstep"))
    assert run_config_hash(run, agent, cl.render_hash(spec)) != run_config_hash(run, agent)


def test_what_the_config_hash_covers_of_timing_and_encoding():
    raw = cl.ClusterSpec.load(str(ROOT / "sim_config" / "cluster_local2.jsonc"))
    # a lockstep split hashes as it did before photos could be compressed (S2 results still resume)
    assert cl.render_hash(raw) == {"mode": "split", "version": 1, "timing": "lockstep"}
    moved = cl.ClusterSpec(cl.NodeSpec("a", address="10.0.0.2"), [cl.NodeSpec("w", address="10.0.0.3")])
    assert cl.render_hash(moved) == cl.render_hash(raw)  # where the nodes are doesn't count
    lossless = cl.ClusterSpec(raw.authority, raw.workers, photo_encoding="lossless")
    assert cl.render_hash(lossless) == cl.render_hash(raw)  # the same photos
    jpeg = cl.ClusterSpec(raw.authority, raw.workers, photo_encoding="jpeg", jpeg_quality=80)
    assert cl.render_hash(jpeg)["encoding"] == "jpeg:80"
    assert cl.render_hash(raw, "realtime") == {"mode": "split", "version": 1, "timing": "realtime", "relay_hz": 30.0}
    assert cl.render_hash(None, "realtime") == {"mode": "single", "timing": "realtime"}
    with pytest.raises(ValueError):
        cl.render_hash(None, "fast")


# -- compressed photos ---------------------------------------------------------------------------
def test_cluster_files_choose_how_photos_cross_the_network():
    d = {"authority": {}, "workers": [{"topics_port": 8999, "services_port": 9000}]}
    spec = cl.ClusterSpec.from_dict(d)
    assert (spec.photo_encoding, spec.relay_hz) == ("raw", 30.0)
    assert spec.encode_for([0, 1, 3]) == {} and spec.needs_hooks("lockstep") == 2
    spec = cl.ClusterSpec.from_dict({**d, "photo_encoding": "lossless"})
    assert spec.encode_for([0, 1, 3]) == {"1": "png", "3": "png"} and spec.needs_hooks("lockstep") == 3
    spec = cl.ClusterSpec.from_dict({**d, "photo_encoding": "jpeg", "jpeg_quality": 85, "relay_hz": 20})
    assert spec.encode_for([0, 1, 3]) == {"0": "jpeg:85", "1": "png", "3": "png"}  # segmentation stays exact
    assert spec.record()["jpeg_quality"] == 85 and spec.relay_hz == 20.0
    assert cl.ClusterSpec.from_dict(d).needs_hooks("realtime") == 3
    for bad in ({"photo_encoding": "webp"}, {"jpeg_quality": 0}, {"relay_hz": 0}):
        with pytest.raises(ValueError):
            cl.ClusterSpec.from_dict({**d, **bad})


def _png_msg(arr, encoding):
    cv2 = pytest.importorskip("cv2")
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    h, w = arr.shape[:2]
    return {"height": h, "width": w, "encoding": encoding, "compression": "png", "data": buf.tobytes()}


def test_png_photos_decode_to_exactly_the_raw_pixels():
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (6, 5, 3), dtype=np.uint8)
    msg = _png_msg(bgr, "BGR")
    wire = cl.decompress(msg)
    assert "compression" not in msg and wire > 0
    assert msg["data"] == bgr.tobytes()  # Project AirSim's raw layout: B, G, R bytes
    bgra = np.dstack([bgr, np.full((6, 5), 255, np.uint8)])  # the plugin's PNGs have alpha
    msg = _png_msg(bgra, "BGR")
    cl.decompress(msg)
    assert msg["data"] == bgr.tobytes()
    depth = rng.integers(0, 65535, (6, 5), dtype=np.uint16)
    msg = _png_msg(depth, "16UC1")
    cl.decompress(msg)
    assert msg["data"] == depth.astype("<u2").tobytes()
    raw = {"height": 1, "width": 1, "encoding": "BGR", "data": b"abc"}
    assert cl.decompress(raw) == 3 and raw["data"] == b"abc"  # raw images pass through


def test_jpeg_photos_decode_close_to_the_raw_pixels():
    cv2 = pytest.importorskip("cv2")
    bgr = np.zeros((16, 16, 3), np.uint8)
    bgr[:, :, 0], bgr[:, :, 2] = 40, 200  # blue 40, red 200
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    msg = {"height": 16, "width": 16, "encoding": "BGR", "compression": "jpeg", "data": buf.tobytes()}
    cl.decompress(msg)
    got = np.frombuffer(msg["data"], np.uint8).reshape(16, 16, 3).astype(int)
    assert np.abs(got - bgr).max() <= 3  # channels in the same order


def test_a_photo_that_does_not_decode_fails():
    msg = {"height": 2, "width": 2, "encoding": "BGR", "compression": "png", "data": b"not a png"}
    pytest.importorskip("cv2")
    with pytest.raises(cl.RenderSplitError, match="did not decode"):
        cl.decompress(msg)
    msg = _png_msg(np.zeros((3, 3, 3), np.uint8), "BGR")
    msg["width"] = 4
    with pytest.raises(cl.RenderSplitError, match="decoded to"):
        cl.decompress(msg)


class _EncodingSocket(_Socket):
    """Answers with PNG images where a request asks for them, stamped with the robot's pose time."""

    async def arecv_msg(self):
        cv2 = pytest.importorskip("cv2")
        w = self.worker
        images = []
        for r in self.req["params"]["requests"]:
            px = np.full((2, 2, 3), int(r["robot"][len("Drone"):]), np.uint8)
            imgs = {}
            for t in r["image_types"]:
                img = _image(123, 0)
                if r.get("encode", {}).get(str(t)) == "png":
                    img.update(compression="png", data=cv2.imencode(".png", px)[1].tobytes())
                else:
                    img["data"] = px.tobytes()
                if w.pose_time is not None:
                    img["pose_time_ns"] = w.pose_time
                imgs[str(t)] = img
            images.append(imgs)
        return _reply({"t_request": 123, "images": images, "errors": [None] * len(images)})


def _encoding_worker(name, pose_time=None):
    w = _Worker(name)
    w.pose_time = pose_time
    w.client.socket_services = SimpleNamespace(new_context=lambda: _EncodingSocket(w))
    return w


def test_a_lossless_split_batch_asks_for_png_and_hands_over_raw_pixels():
    from vivid2.runner import _decode

    drones = ["Drone1", "Drone2"]
    auth = _Authority(drones)
    w1 = _encoding_worker("w1")
    split = _split(drones, {"Drone1": "w1", "Drone2": "w1"}, [w1])
    split.spec.photo_encoding = "lossless"
    t, images = asyncio.run(split.fetch(auth, [(_topic("Drone1"), [3]), (_topic("Drone2"), [3])], 1, 0.0, 5.0))
    assert [r["encode"] for s in w1.sent for r in s["params"]["requests"]] == [{"3": "png"}, {"3": "png"}]
    assert {p["time_ns"] for p in w1.placed} == {7_000_000_000}  # the puppets carry T0 as their pose time
    assert [int(_decode(i[3], np.uint8, 3)[1, 1, 2]) for i in images] == [1, 2]
    assert all("compression" not in m for i in images for m in i.values())
    st = split.stats()
    assert st["photos"] == 2 and split.wire_bytes > 0 and st["wire_mb_per_photo"] is not None


# -- real-time timing ----------------------------------------------------------------------------
def test_a_real_time_batch_only_asks_the_workers_and_stamps_photos_with_their_pose_time():
    drones = ["Drone1", "Drone2"]
    auth = _Authority(drones)
    auth.get_sim_time = lambda: 9_000_000_000
    w1 = _encoding_worker("w1", pose_time=8_500_000_000)
    w1.placed = True  # the relay placed the puppets
    split = _split(drones, {"Drone1": "w1", "Drone2": "w1"}, [w1])
    split.relay = SimpleNamespace(error=None, stop=lambda: None, stats=lambda: {})
    t, images = asyncio.run(split.fetch_realtime(auth, [(_topic("Drone1"), [0]), (_topic("Drone2"), [0])],
                                                 1, 0.0, 5.0))
    assert auth.calls == []  # no snapshot, no step: the clock runs and the relay moves the puppets
    assert t == 9_000_000_000
    assert {m["time_stamp"] for i in images for m in i.values()} == {8_500_000_000}
    assert {m["worker_time_stamp"] for i in images for m in i.values()} == {123}


def test_a_real_time_batch_fails_without_the_relay_or_a_pose_time():
    drones = ["Drone1"]
    auth = _Authority(drones)
    auth.get_sim_time = lambda: 1
    w1 = _encoding_worker("w1")
    w1.placed = True
    split = _split(drones, {"Drone1": "w1"}, [w1])
    with pytest.raises(cl.RenderSplitError, match="need the pose relay"):
        asyncio.run(split.fetch_realtime(auth, [(_topic("Drone1"), [0])], 1, 0.0, 5.0))
    split.relay = SimpleNamespace(error=None, stop=lambda: None, stats=lambda: {})
    with pytest.raises(cl.RenderSplitError, match="has no pose time"):
        asyncio.run(split.fetch_realtime(auth, [(_topic("Drone1"), [0])], 1, 0.0, 5.0))
    split.relay = SimpleNamespace(error="the pose relay failed for 3 s: boom", stop=lambda: None, stats=lambda: {})
    with pytest.raises(cl.RenderSplitError, match="boom"):
        asyncio.run(split.fetch_realtime(auth, [(_topic("Drone1"), [0])], 1, 0.0, 5.0))


class _RelayNode:
    """A node's own connection for the relay: the authority's clock runs 10 ms per snapshot."""

    def __init__(self, name, log, drones, fail=lambda: False):
        self.name, self.log, self.drones, self.fail = name, log, drones, fail
        self.t = 0

    def request(self, req):
        # like Project AirSim's client, which packs "params" in place in the request it is given
        self.last_req = req
        params = req["params"]
        if "data" in params:
            raise RuntimeError("Required parameter 'robots' not provided (the request was packed twice)")
        req["id"], req["params"] = 1, {"data": params}
        if self.fail():
            raise ConnectionError(f"{self.name} is gone")
        self.log.append((self.name, req["method"].rsplit("/", 1)[1]))
        if req["method"].endswith("SwarmSnapshot"):
            self.t += 10_000_000
            return {"time_ns": self.t, "robots": [{"id": d, "pose": [0, 0, -50, 1, 0, 0, 0]} for d in self.drones]}
        self.placed = params["robots"]
        return {"placed": len(self.placed), "missing": [], "not_puppets": []}

    def disconnect(self):
        self.log.append((self.name, "disconnect"))


def _relay(fail=lambda: False, hz=200.0):
    drones = ["Drone1", "Drone2"]
    log = []
    spec = cl.ClusterSpec(cl.NodeSpec("auth"), [cl.NodeSpec("w1", topics_port=1), cl.NodeSpec("w2", topics_port=2)],
                          relay_hz=hz)
    nodes = {}

    def connect(node):
        nodes[node.name] = _RelayNode(node.name, log, drones, fail if node.name == "w2" else (lambda: False))
        return nodes[node.name]

    return cl.PoseRelay(spec, SCENE, connect=connect), nodes, log


def test_the_relay_places_every_worker_s_puppets_with_the_snapshot_s_time():
    relay, nodes, log = _relay()
    relay.start()  # places once before it returns
    assert {n for n, m in log if m == "SwarmSetPoses"} == {"w1", "w2"}
    assert [p["time_ns"] for p in nodes["w1"].placed] == [10_000_000, 10_000_000]
    # each worker is sent its own request: the client packs the one it is given in place
    assert nodes["w1"].last_req is not nodes["w2"].last_req
    deadline = time.monotonic() + 5.0
    while relay.cycles < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
    relay.stop()
    st = relay.stats()
    assert st["cycles"] >= 5 and st["failures"] == 0 and "error" not in st
    assert nodes["w2"].placed[0]["time_ns"] == relay.last_time_ns
    assert ("auth", "disconnect") in log and ("w1", "disconnect") in log


def test_a_relay_that_keeps_failing_stops_with_an_error(monkeypatch):
    monkeypatch.setattr(cl, "RELAY_MAX_FAILURE_S", 0.1)
    broken = threading.Event()
    relay, nodes, log = _relay(fail=broken.is_set)
    relay.start()
    broken.set()
    deadline = time.monotonic() + 5.0
    while relay.error is None and time.monotonic() < deadline:
        time.sleep(0.01)
    relay.stop()
    assert relay.error and "w2" in relay.error and relay.failures > 0
    with pytest.raises(cl.RenderSplitError, match="first placement failed"):
        cl.PoseRelay(relay.spec, SCENE, connect=lambda n: _RelayNode(n.name, [], ["Drone1"], lambda: True)).start()
