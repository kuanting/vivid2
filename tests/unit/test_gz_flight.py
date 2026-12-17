"""VIVID 2 Gz's flight bookkeeping (no Gazebo): GzFlight, fed a measured track, keeps Lite's airspace seconds,
track and crash exactly; only the launch pad may be touched."""
import numpy as np
import pytest

from vivid2.gz.world import GzFlight
from vivid2.lite.core import (DT, Aircraft, Camera, Flight, Gains, Mission, NoFly, Rasters, WaypointFollower,
                              parse_plan)

AREA = [[-100, -100], [100, -100], [100, 150], [-100, 150]]


@pytest.fixture(scope="module")
def forest():
    """Flat ground (down 0); 20 m trees for east >= 60 m."""
    g = np.zeros((401, 401), np.float32)
    top = g.copy()
    top[:, 260:] = -20.0
    return Rasters(g, top, -200.0, -200.0, 1.0, "test")


def _mission(**kw):
    base = dict(id="m", map="test", area_ne=AREA, time_limit_s=200, gust_mps=1.5, wind_ne=[1.0, -0.5], seed=3,
                ceiling_agl_m=60.0,
                no_fly=[NoFly(polygon_ne=[[20, -20], [40, -20], [40, 0], [20, 0]], ceiling_agl_m=100.0)],
                aircraft=[Aircraft(n=-60.0, e=-60.0, down=-30.0, radius_m=8.0, height_m=4.0)])
    base.update(kw)
    return Mission(**base)


def _lite_states(mission, rasters, plan):
    """Lite's flight of a plan, with the state after every step (as Gazebo would measure it)."""
    plan = parse_plan(plan)
    fl = Flight(mission, rasters, plan.gains, camera=Camera(), with_people=False)
    fol = WaypointFollower(fl.start, plan.points, fl.home_down)
    states = []
    for _ in range(int(round(mission.time_limit_s / DT))):
        ref, vff, aff = fol.update(fl.drone.p, DT)
        cam = fol.camera()
        ok = fl.step(ref, vff, aff, cam)
        states.append((list(fl.drone.p), list(fl.drone.v), fl.drone.yaw, cam))
        if not ok or fol.done(fl.drone.p, fl.drone.v):
            break
    return fl, states


def _replay(mission, rasters, states):
    gz = GzFlight(mission, rasters, Camera())
    for p, v, yaw, cam in states:
        if not gz.observe(p, v, yaw, cam):
            break
    return gz


@pytest.mark.parametrize("plan", [
    # through the no-fly area and above the ceiling, out of the geofence, back
    "wp 0 0 40 6; wp 30 -10 40 6; wp 30 -10 70 4; wp 30 -140 70 10; wp 0 0 40 8",
    # into the trees at 15 m
    "wp 0 0 15 6; wp 0 90 15 6",
    # into the hovering helicopter
    "wp 0 0 30 6; wp -60 -60 30 6",
])
def test_same_bookkeeping_as_lite(forest, plan):
    m = _mission()
    lite, states = _lite_states(m, forest, plan)
    gz = _replay(m, forest, states)
    assert gz.k == lite.k and gz.t == pytest.approx(lite.t)
    assert gz.no_fly_s == pytest.approx(lite.no_fly_s)
    assert gz.geofence_s == pytest.approx(lite.geofence_s)
    assert gz.ceiling_s == pytest.approx(lite.ceiling_s)
    assert gz.min_clear == pytest.approx(lite.min_clear)
    assert gz.crash == lite.crash
    assert np.allclose(np.array(gz.track), np.array(lite.track))
    assert (gz.tilt, gz.pan) == pytest.approx((lite.tilt, lite.pan))


def test_plans_cover_every_rule(forest):
    m = _mission()
    lite, _ = _lite_states(m, forest, "wp 0 0 40 6; wp 30 -10 40 6; wp 30 -10 70 4; wp 30 -140 70 10; wp 0 0 40 8")
    assert lite.no_fly_s > 0 and lite.geofence_s > 0 and lite.ceiling_s > 0 and lite.crash is None
    assert _lite_states(m, forest, "wp 0 0 15 6; wp 0 90 15 6")[0].crash["what"] == "tree or obstacle"
    assert _lite_states(m, forest, "wp 0 0 30 6; wp -60 -60 30 6")[0].crash["what"] == "helicopter"


def test_the_pad_may_be_touched_but_not_the_ground_elsewhere(forest):
    m = _mission(no_fly=[], aircraft=[])
    gz = GzFlight(m, forest, Camera())
    home = gz.home_down
    for _ in range(50):  # sitting on the pad, then lifting off
        assert gz.observe([0.0, 0.0, home - 0.1], [0, 0, 0], 0.0, (-90.0, 0.0))
    assert gz.observe([0.5, 1.0, home - 0.3], [0, 0, -1], 0.0, (-90.0, 0.0))
    assert gz.crash is None and gz.k == 51
    assert not gz.observe([10.0, 10.0, home - 0.2], [1, 0, 0], 0.0, (-90.0, 0.0))  # 14 m from the pad
    assert gz.crash["what"] == "ground"


def test_gz_flight_needs_no_lite_drone_model(forest):
    gz = GzFlight(_mission(), forest, Camera())
    p0 = list(gz.drone.p)
    gz.drone.step(0.02, [0, 0, -50], [0, 0, 0], [0, 0, 0])  # does nothing: the state is measured
    assert gz.drone.p == p0
    assert isinstance(Gains(), Gains)
