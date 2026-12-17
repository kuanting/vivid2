"""VIVID 2 Gz end to end (needs Gazebo Harmonic's Python bindings, e.g. the docker/gz image; skipped without).

A small synthetic map is built, a mission flown with GzWorld: takeoff, a photo straight down and an oblique one
(each person found where the segmentation says, and geolocated from the photo's pose and depth within 1.5 m),
a short path (Lite's track within 1 m), a crash into a crown and a landing on the pad.
"""
import asyncio
import math
import os

import numpy as np
import pytest

pytest.importorskip("gz.sim8", reason="Gazebo Harmonic's Python bindings are not installed")

from vivid2.gz.world import GzWorld  # noqa: E402
from vivid2.gz.worldgen import MapStyle, build_map  # noqa: E402
from vivid2.lite.context import LiteWorld  # noqa: E402
from vivid2.lite.core import Camera, Mission, Person, Rasters  # noqa: E402
from vivid2.stack.reference.agents import geolocate  # noqa: E402

PEOPLE = [Person(id="A", n=20.0, e=-10.0, pose="lying"), Person(id="B", n=-15.0, e=12.0, pose="standing")]


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    n = np.arange(241)[:, None].astype(float)
    e = np.arange(241)[None, :].astype(float)
    g = -(100.0 + 3.0 * np.sin(n / 40.0) + 2.0 * np.cos(e / 30.0)) + 0 * e
    top = g.copy()
    r = np.hypot(n - 120.0, e - 180.0)  # one crown at n 0, e 60 (the map's origin is -120, -120)
    top = np.minimum(top, g - 15.0 * np.clip(1.0 - (r / 4.0) ** 2, 0.0, 1.0))
    top[top > g - 1.0] = g[top > g - 1.0]
    rasters = Rasters(g.astype(np.float32), top.astype(np.float32), -120.0, -120.0, 1.0, "GzTest")
    out = tmp_path_factory.mktemp("gz_worlds")
    build_map(rasters, out, MapStyle())
    return rasters, out


def _mission(**kw):
    base = dict(id="gztest", map="GzTest", area_ne=[[-60, -60], [60, -60], [60, 90], [-60, 90]], time_limit_s=300,
                n_people=2, people=PEOPLE, gust_mps=0.0, seed=5, conditions={"time_of_day": "12:00"})
    base.update(kw)
    return Mission(**base)


def _run(world, coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture(scope="module")
def world(maps, tmp_path_factory):
    rasters, out = maps
    w = GzWorld(_mission(), rasters, maps_dir=out, camera=Camera(width=640, height=480), renderer="cpu",
                work_dir=tmp_path_factory.mktemp("gz_run"))
    yield w
    w.close()


def test_photos_ground_truth_and_geolocation(world):
    m = world.mission

    async def go():
        await world.controller.takeoff(m.ground_down_m - 45.0)
        nadir = await world.get_frame()
        await world.point_camera(tilt_deg=-50.0, pan_deg=0.0)
        oblique = await world.get_frame()
        return nadir, oblique

    nadir, oblique = _run(world, go())
    assert nadir.rgb.shape == (480, 640, 3) and nadir.depth.shape == (480, 640)
    for frame in (nadir, oblique):
        rec = world.logs["frames"][frame.frame_id - 1]
        seen = {pid: g for pid, g in rec["gt"].items() if g["visible_px"] > 0}
        assert seen, f"nobody in photo {frame.frame_id}"
        for pid, g in seen.items():
            p = geolocate(frame, g["u"], g["v"], m.ground_down_m, m.terrain)
            truth = next(q for q in PEOPLE if q.id == pid)
            assert p is not None and math.hypot(p[0] - truth.n, p[1] - truth.e) < 1.5, (pid, p)


def test_follows_lite_and_lands(maps, tmp_path):
    rasters, out = maps
    m = _mission(people=[], n_people=0)
    path = [[0.0, 0.0, -150.0], [40.0, 0.0, -150.0], [40.0, 40.0, -150.0]]
    tracks = []
    for kind in ("lite", "gz"):
        w = (LiteWorld(m, rasters) if kind == "lite" else
             GzWorld(m, rasters, maps_dir=out, camera=Camera(width=320, height=240), renderer="cpu", work_dir=tmp_path))

        async def go(w=w):
            await w.controller.takeoff(-150.0)
            await w.controller.fly_path(path, 5.0)
            while not w.controller.path_done() and not w.should_stop():
                await w.sleep(0.5)
            await w.controller.return_and_land(w.mission.start_ned, 6.0)

        _run(w, go())
        tracks.append(np.array([(n, e, d) for _t, n, e, d, _y in w.flight.track]))
        if kind == "gz":
            assert w.landed and w.flight.crash is None
            w.close()
    lite, gz = tracks
    near = [np.min(np.linalg.norm(lite[:, :2] - p[:2], axis=1)) for p in gz if p[2] < -149.0]
    assert np.median(near) < 1.0


def test_crash_into_a_crown(maps, tmp_path):
    rasters, out = maps
    w = GzWorld(_mission(people=[], n_people=0), rasters, maps_dir=out, camera=Camera(width=320, height=240),
                renderer="cpu", work_dir=tmp_path)

    async def go():
        top = w.mission.ground_down_m
        await w.controller.takeoff(top - 8.0)
        await w.controller.goto([0.0, 60.0, top - 8.0], 4.0)

    _run(w, go())
    assert w.flight.crash is not None and w.flight.crash["what"] == "tree or obstacle"
    assert abs(w.flight.crash["ne"][1] - 60.0) < 6.0
    w.close()


@pytest.mark.skipif(os.environ.get("VIVID2_GZ_SLOW") != "1", reason="set VIVID2_GZ_SLOW=1 for the repeat test")
def test_the_same_flight_twice_is_the_same(maps, tmp_path):
    rasters, out = maps
    tracks = []
    for k in range(2):
        w = GzWorld(_mission(), rasters, maps_dir=out, camera=Camera(width=320, height=240), renderer="cpu",
                    work_dir=tmp_path / str(k))

        async def go(w=w):
            await w.controller.takeoff(w.mission.ground_down_m - 40.0)
            await w.controller.goto([20.0, 10.0, w.mission.ground_down_m - 40.0], 5.0)

        _run(w, go())
        tracks.append(np.array(w.flight.track))
        w.close()
    assert np.array_equal(tracks[0], tracks[1])
