"""Photo batches as one CaptureBatch request (swarm hooks), and the GetImages fallback."""
import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from vivid2 import team_runtime as tr

msgpack = pytest.importorskip("msgpack")

SCENE = "/Sim/Scene"


def _topic(robot, camera="Payload"):
    return f"{SCENE}/robots/{robot}/sensors/{camera}"


def _image(t_ns, value=7):
    px = np.full((4, 4, 3), value, np.uint8).tobytes()
    return {"time_stamp": t_ns, "height": 4, "width": 4, "encoding": "BGR", "big_endian": False, "step": 1,
            "data": px, "pos_x": 0.0, "pos_y": 0.0, "pos_z": -50.0, "rot_w": 1.0, "rot_x": 0.0, "rot_y": 0.0,
            "rot_z": 0.0, "annotations": []}


def _success(result):
    """A reply as the sim server packs it: msgpack(id, {data: msgpack(result)}, version)."""
    inner = msgpack.packb(result, use_bin_type=True)
    return SimpleNamespace(bytes=msgpack.packb({"id": 1, "result": {"data": inner}, "version": 1.0},
                                               use_bin_type=True))


def _failure(code, message):
    inner = msgpack.packb({"code": code, "message": message}, use_bin_type=True)
    return SimpleNamespace(bytes=msgpack.packb({"id": 1, "error": {"data": inner}, "version": 1.0},
                                               use_bin_type=True))


class _Socket:
    def __init__(self, world):
        self.world = world

    async def asend(self, req):
        self.world.sent.append(req)
        self.req = req

    async def arecv_msg(self):
        while not self.world.stepped:
            await asyncio.sleep(0.001)
        method = self.req["method"]
        if method.endswith("/CaptureBatch"):
            return self.world.batch_reply(self.req["params"])
        types = self.req["params"]["image_type_ids"]
        return {str(t): _image(self.world.t) for t in types}  # GetImages: already postprocessed

    def close(self):
        pass


class _World:
    def __init__(self, swarm_hooks=True, errors=None):
        self.t = 5_000_000_000
        self.sent = []
        self.stepped = False
        self.info_calls = 0
        self.errors = errors or {}
        world = self

        def request(req):
            assert req["method"] == f"{SCENE}/SwarmInfo"
            world.info_calls += 1
            if not swarm_hooks:
                raise RuntimeError("ERROR code: 1.0, message: unknown method")
            return {"version": 1, "features": ["capture_batch", "binary_images"], "cameras": 3}

        self.client = SimpleNamespace(request=request, preprocess_request=lambda r: r,
                                      postprocess_response=lambda m: m,
                                      socket_services=SimpleNamespace(new_context=lambda: _Socket(world)))

    def continue_for_sim_time(self, ns, wait):
        self.t += ns
        self.stepped = True
        return self.t

    def batch_reply(self, params):
        images, errors = [], []
        for i, r in enumerate(params["requests"]):
            if i in self.errors:
                images.append(None)
                errors.append(self.errors[i])
            else:
                images.append({str(t): _image(self.t, value=int(r["robot"][len("Drone"):])) for t in r["image_types"]})
                errors.append(None)
        return _success({"t_request": 5_000_000_000, "images": images, "errors": errors})


def _fetch(world, requests, timeout_s=15.0):
    return asyncio.run(tr.lockstep_fetch(world, requests, int(0.25e9), 0.0, timeout_s))


def test_a_batch_is_one_request_with_every_camera_and_binary_pixels():
    w = _World()
    reqs = [(_topic("Drone1"), [0, 1, 3]), (_topic("Drone2"), [0]), (_topic("Drone2", "Front"), [0, 1])]
    t, images = _fetch(w, reqs)
    assert t == 5_250_000_000
    assert len(w.sent) == 1
    sent = w.sent[0]
    assert sent["method"] == f"{SCENE}/CaptureBatch"
    assert sent["params"]["requests"] == [
        {"robot": "Drone1", "camera": "Payload", "image_types": [0, 1, 3]},
        {"robot": "Drone2", "camera": "Payload", "image_types": [0]},
        {"robot": "Drone2", "camera": "Front", "image_types": [0, 1]}]
    assert sent["params"]["timeout_ms"] == 15000
    assert [sorted(i) for i in images] == [[0, 1, 3], [0], [0, 1]]
    rgb = images[1][0]
    assert isinstance(rgb["data"], bytes)
    from vivid2.runner import _decode
    assert (_decode(rgb, np.uint8, 3) == 2).all()  # Drone2's


def test_swarm_info_is_asked_once_per_world():
    w = _World()
    _fetch(w, [(_topic("Drone1"), [0])])
    w.stepped = False
    _fetch(w, [(_topic("Drone1"), [0])])
    assert w.info_calls == 1


def test_an_older_simulator_gets_one_get_images_per_camera():
    w = _World(swarm_hooks=False)
    reqs = [(_topic("Drone1"), [0, 1]), (_topic("Drone2"), [0])]
    t, images = _fetch(w, reqs)
    assert [r["method"] for r in w.sent] == [f"{_topic('Drone1')}/GetImages", f"{_topic('Drone2')}/GetImages"]
    assert [sorted(i) for i in images] == [[0, 1], [0]]
    assert w.info_calls == 1


def test_topics_the_batch_cannot_name_use_get_images():
    w = _World()
    assert tr.capture_batch_scene(w, [("/elsewhere/Payload", [0])]) is None
    assert tr.capture_batch_scene(w, [(_topic("Drone1"), [0]), ("/Sim/Other/robots/D/sensors/C", [0])]) is None
    assert tr.capture_batch_scene(w, []) is None
    assert w.info_calls == 0
    assert tr.capture_batch_scene(w, [(_topic("Drone1"), [0])]) == SCENE


def test_a_missing_photo_fails_the_batch():
    w = _World(errors={1: "no capture of camera Drone2/Payload within 15000 ms"})
    with pytest.raises(RuntimeError, match="1 of 2 photos not received: no capture of camera Drone2"):
        _fetch(w, [(_topic("Drone1"), [0]), (_topic("Drone2"), [0])])


@pytest.mark.parametrize("n, sizes", [(0, []), (1, [1]), (8, [8]), (9, [5, 4]), (20, [7, 7, 6]), (32, [8, 8, 8, 8]),
                                      (100, [25, 25, 25, 25])])
def test_batches_split_into_a_few_requests(n, sizes):
    chunks = tr.batch_chunks(n)
    assert [len(c) for c in chunks] == sizes
    assert [i for c in chunks for i in c] == list(range(n))


def test_a_large_batch_goes_out_as_a_few_requests_and_comes_back_in_order():
    w = _World()
    reqs = [(_topic(f"Drone{i + 1}"), [0]) for i in range(20)]
    t, images = _fetch(w, reqs)
    assert [len(r["params"]["requests"]) for r in w.sent] == [7, 7, 6]
    assert [r["robot"] for s in w.sent for r in s["params"]["requests"]] == [f"Drone{i + 1}" for i in range(20)]
    from vivid2.runner import _decode
    assert [int(_decode(i[0], np.uint8, 3)[0, 0, 0]) for i in images] == list(range(1, 21))


def test_unpack_reply_keeps_bytes_and_raises_on_errors():
    px = bytes(range(256)) * 3  # would not survive the client's recursive msgpack decode
    assert tr.unpack_reply(_success({"data": px}))["data"] == px
    with pytest.raises(RuntimeError, match="ERROR code: 1.0, message: CaptureBatch: boom"):
        tr.unpack_reply(_failure(1.0, "CaptureBatch: boom"))
