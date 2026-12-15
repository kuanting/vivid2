"""VIVID 2 Lite: plans, flight model, crash and airspace checks, sensor model, scoring."""
import math

import numpy as np
import pytest

from vivid2.lite.core import (Gains, Mission, NoFly, Person, PlanError, Rasters, SensorParams, evaluate, fly,
                              format_plan, mission_score, parse_plan, photo_visibility)

AREA = [[-100, -100], [100, -100], [100, 150], [-100, 150]]


@pytest.fixture(scope="module")
def forest():
    """Flat ground (down 0); 20 m trees for east >= 60 m, with a 40x40 m clearing at n 0, e 100."""
    g = np.zeros((401, 401), np.float32)
    top = g.copy()
    top[:, 260:] = -20.0
    top[180:221, 280:321] = 0.0
    return Rasters(g, top, -200.0, -200.0, 1.0, "test")


def mission(**kw):
    base = dict(id="m", map="test", area_ne=AREA, time_limit_s=300, gust_mps=0.0, seed=1)
    base.update(kw)
    return Mission(**base)


# --- plans -------------------------------------------------------------------------------------------------

def test_parse_waypoints_and_gains():
    p = parse_plan("gains 1.5 3 0.5 0.1; wp 0 0 40 3\nwp 10 20 40 8 -60 90  # oblique look right")
    assert p.kind == "wp" and p.points.shape == (2, 6)
    assert p.gains == Gains(1.5, 3, 0.5, 0.1)
    assert list(p.points[0, 4:]) == [-90.0, 0.0] and list(p.points[1, 4:]) == [-60.0, 90.0]


def test_parse_setpoints_with_velocity():
    p = parse_plan("sp 0 0 0 10 0 0 1; sp 1 0 0 11 0 0 1")
    assert p.kind == "sp" and p.has_vel and p.points.shape == (2, 9)


@pytest.mark.parametrize("text, msg", [
    ("", "no wp or sp"),
    ("wp 0 0 40", "wp needs"),
    ("wp 0 0 40 30", "speed"),
    ("wp 0 0 40 5; sp 1 0 0 40", "not both"),
    ("gains 9 2 0 0; wp 0 0 40 5", "kp_pos"),
    ("fly 0 0 40 5", "unknown keyword"),
    ("sp 0 0 0 40; sp 0.1 0 0 40", "increase"),
    ("wp 0 0 40 5 -120", "tilt"),
    ("wp 0 0 nan 5", "finite"),
])
def test_parse_errors(text, msg):
    with pytest.raises(PlanError, match=msg):
        parse_plan(text)


def test_comment_runs_to_the_end_of_its_line():
    p = parse_plan("# lane 1; north then east\nwp 0 0 40 3  # climb; then go\nwp 10 0 40 5; wp 10 10 40 5 # end; wp 0 0 1 1")
    assert p.points[:, :2].tolist() == [[0, 0], [10, 0], [10, 10]]


def test_format_round_trip():
    text = format_plan(Gains(1, 2, 0.2, 0), "wp", [[0, 0, 40, 3, -90, 0], [12.5, -3.25, 41, 8, -45, 30]])
    p = parse_plan(text)
    assert p.points[1].tolist() == [12.5, -3.25, 41, 8, -45, 30]


# --- flight ------------------------------------------------------------------------------------------------

def test_hover_holds_position_in_gusts(forest):
    m = mission(gust_mps=2.5, time_limit_s=60)
    res = fly(m, "sp 0 0 0 30; sp 60 0 0 30", forest, with_people=False)
    tail = res.track[res.track[:, 0] > 20]
    err = np.hypot(tail[:, 1], tail[:, 2])
    assert res.crash is None and err.max() < 1.5


def test_waypoints_reached_and_plan_done(forest):
    res = fly(mission(), "wp 0 0 40 3; wp 50 0 40 8; wp 50 -50 40 8", forest, with_people=False)
    assert res.end_reason == "plan_done" and res.crash is None
    assert math.dist(res.track[-1, 1:3], (50, -50)) < 1.5


def test_faster_corners_overshoot_more(forest):
    def overshoot(speed):
        res = fly(mission(), f"wp 0 0 40 3; wp 80 0 40 {speed}; wp 80 -80 40 {speed}", forest, with_people=False)
        return float((res.track[:, 1] - 80).max())
    assert overshoot(15) > overshoot(4) + 1.0


@pytest.mark.parametrize("speed", [10, 12])
def test_overshooting_a_corner_does_not_lock_the_follower(forest, speed):
    # Lite 0.2.0: after a row end at kp_pos 1 the drone settled speed / kp_pos ahead of a waiting carrot (more
    # than its lead_max) and hovered there until the time limit.
    rows = ["wp 0 -90 40 3"]
    for k in range(4):
        n0, n1 = (-80, 80) if k % 2 == 0 else (80, -80)
        rows += [f"wp {n0} {-90 + 30 * k} 40 {speed}", f"wp {n1} {-90 + 30 * k} 40 {speed}"]
    res = fly(mission(time_limit_s=600), "; ".join(rows), forest, with_people=False)
    assert res.end_reason == "plan_done" and res.t_end < 150


def test_follower_waits_for_a_lagging_climb(forest):
    # a climb faster than the drone can follow: the carrot must wait, not run ahead along the leg
    res = fly(mission(), "wp 0 -80 10 3; wp 0 -60 100 10; wp 0 -40 100 5", forest, with_people=False)
    assert res.end_reason == "plan_done" and res.crash is None
    tr = res.track
    k0 = int(np.argmax(tr[:, 2] < -79))  # at the foot of the climb
    k = k0 + int(np.argmax(tr[k0:, 2] > -60))  # passing the top of the climb, horizontally
    assert -tr[k, 3] > 75  # well up (87 m with the wait; 51 m if the carrot ran on at 10 m/s)


def test_flying_into_trees_crashes(forest):
    res = fly(mission(), "wp 0 0 10 3; wp 0 100 10 8", forest, with_people=False)
    assert res.crash and res.crash["what"] == "tree or obstacle" and 55 < res.crash["ne"][1] < 61
    over = fly(mission(), "wp 0 0 30 3; wp 0 100 30 8", forest, with_people=False)
    assert over.crash is None


def test_flying_into_a_helicopter_crashes(forest):
    from vivid2.lite.core import Aircraft

    heli = Aircraft(50.0, 0.0, -40.0, radius_m=8.6, height_m=4.1)  # skids 40 m up, rotor head at 44.1 m
    m = mission(aircraft=[heli])
    res = fly(m, "wp 0 0 42 3; wp 100 0 42 6", forest, with_people=False)
    assert res.crash and res.crash["what"] == "helicopter" and 40.0 < res.crash["ne"][0] < 42.0  # 8.6 + 0.5 m short
    for alt in (30, 50):  # under its skids, over its rotor
        assert fly(m, f"wp 0 0 {alt} 3; wp 100 0 {alt} 6", forest, with_people=False).crash is None
    assert Mission.from_dict(m.to_dict()).aircraft == [heli] and m.public_dict()["aircraft"][0]["down"] == -40.0


def test_each_corridor_gets_a_helicopter_clear_of_everyone_and_above_the_trees(forest):
    from vivid2.lite.core import point_in_polygon
    from vivid2.lite.missions import _corridor, place_helicopter

    box = (-100, 100, -100, 150)
    for side in ("west", "east", "north", "south"):
        for seed in range(8):
            rng = np.random.RandomState(seed)
            zone = _corridor(rng, box, (-500.0, -500.0), (side,))[0]
            h = place_helicopter(rng, zone, box, forest)
            assert point_in_polygon(h.n, h.e, zone.polygon_ne) and box[0] < h.n < box[1] and box[2] < h.e < box[3]
            p = np.asarray(zone.polygon_ne)  # a rectangle: nobody missing is in it, so all are >= 30 m away
            assert min(h.n - p[:, 0].min(), p[:, 0].max() - h.n, h.e - p[:, 1].min(), p[:, 1].max() - h.e) >= 30.0
            assert 40.0 <= float(forest.ground(h.n, h.e)) - h.down <= 80.0  # the 20 m trees are well below
            assert forest.top_near(h.n, h.e, h.radius_m) - h.down >= 15.0


def test_airspace_accounting(forest):
    zone = NoFly([[20, -10], [40, -10], [40, 10], [20, 10]], ceiling_agl_m=50)
    m = mission(no_fly=[zone], ceiling_agl_m=45)
    res = fly(m, "wp 0 0 40 3; wp 60 0 40 5", forest, with_people=False)
    assert 3.0 < res.no_fly_s < 6.0  # 20 m of zone at 5 m/s
    hi = fly(m, "wp 0 0 60 4; wp 60 0 60 5", forest, with_people=False)
    assert hi.no_fly_s == 0.0 and hi.ceiling_s > 10
    out = fly(mission(), "wp 0 0 40 4; wp 0 -150 40 10; wp 0 0 40 10", forest, with_people=False)
    assert out.geofence_s > 0


def test_deterministic(forest):
    m = mission(gust_mps=2.0, people=[Person("A", 50, 0, "lying")])
    a = fly(m, "wp 0 0 40 3; wp 50 0 40 6", forest)
    b = fly(m, "wp 0 0 40 3; wp 50 0 40 6", forest)
    assert np.array_equal(a.track, b.track) and a.found == b.found


# --- sensor model --------------------------------------------------------------------------------------------

def _vis(forest, person, cam, fog=0.0, tilt=-90.0, yaw=0.0):
    from vivid2.lite.core import Camera
    p = SensorParams()
    pts = np.array([[person.n, person.e, -p.centre_m[person.pose]]])
    return photo_visibility(cam, yaw, tilt, [person], pts, forest, Camera(), p, fog)[0]


def test_open_ground_person_visible_from_above(forest):
    px, c = _vis(forest, Person("A", 0, 0, "lying", 25), (0, 0, -40))
    assert px > 160 and c == pytest.approx(25)
    px_hi, _ = _vis(forest, Person("A", 0, 0, "lying", 25), (0, 0, -80))
    assert px_hi == pytest.approx(px / 4, rel=0.01)  # pixels fall with range squared


def test_canopy_hides_and_fog_fades(forest):
    open_px, _ = _vis(forest, Person("A", 0, 100, "lying"), (0, 100, -40))  # clearing
    hidden_px, _ = _vis(forest, Person("B", 0, 70, "lying"), (0, 70, -40))  # under 20 m crowns
    assert hidden_px < 0.5 * open_px
    _, c = _vis(forest, Person("A", 0, 0, "lying", 25), (0, 0, -40), fog=0.02)
    assert c == pytest.approx(25 * math.exp(-0.02 * 39.8), rel=0.01)
    # a map of thin crowns has its own, lower extinction; other maps keep the common one
    from vivid2.lite.core import Camera
    pts = np.array([[0.0, 70.0, -0.2]])
    for name, expect in (("test", 1.0), ("other", hidden_px / open_px)):
        r = Rasters(forest.ground_down, forest.top_down, forest.n0, forest.e0, 1.0, name)
        px, _ = photo_visibility((0, 70, -40), 0.0, -90.0, [Person("B", 0, 70, "lying")], pts, r, Camera(),
                                 SensorParams(canopy_mu_map={"test": 0.0}), 0.0)[0]
        assert px / open_px == pytest.approx(expect, rel=0.02)


def test_outside_photo_is_none(forest):
    assert _vis(forest, Person("A", 100, 0, "lying"), (0, 0, -40)) is None


# --- scoring -------------------------------------------------------------------------------------------------

def test_score_rewards_early_finds_and_halves_crashes(forest):
    people = [Person("A", 50, 0, "lying", 25), Person("B", 0, 100, "standing", 25)]
    m = mission(people=people, time_limit_s=400)
    res = fly(m, "wp 0 0 40 3; wp 50 0 40 8; wp 50 100 40 8; wp 0 100 40 8", forest)
    s = mission_score(m, res)
    assert s["found"] == 2 and s["crashed"] is False
    expected = 100 * np.mean([1 - 0.5 * res.found[p] / 400 for p in ("A", "B")])
    assert s["score"] == pytest.approx(expected, abs=1e-3)
    crash = fly(m, "wp 0 0 40 3; wp 50 0 40 8; wp 50 100 10 8", forest)
    sc = mission_score(m, crash)
    assert sc["crashed"] and sc["score"] == pytest.approx(100 * (1 - 0.5 * crash.found["A"] / 400) / 2 / 2, abs=1e-3)


def test_evaluate_bad_plan_scores_zero(forest):
    out = evaluate(mission(people=[Person("A", 0, 0, "lying")]), "wp 0 0", forest)
    assert out["score"] == 0.0 and "wp needs" in out["error"]


def test_rasters_text_round_trip(forest):
    r = Rasters.from_b64(forest.to_b64())
    assert np.allclose(r.top_down, forest.top_down) and r.n0 == forest.n0 and r.name == "test"
    rough = Rasters(np.random.RandomState(0).uniform(-300, -200, (50, 60)), np.full((50, 60), -400.0), 3.0, -7.0)
    back = Rasters.from_b64(rough.to_b64())
    assert np.abs(back.ground_down - rough.ground_down).max() <= 0.006
    assert np.abs(back.top_down - rough.top_down).max() <= 0.06
    # the compact form is stable: the competition gives students these maps, so they score as the metric does
    again = Rasters.from_npz_bytes(Rasters.from_b64(back.to_b64()).to_npz_bytes())
    assert np.array_equal(again.ground_down, back.ground_down) and np.array_equal(again.top_down, back.top_down)


def test_mission_from_a_vivid2_scenario(forest):
    from vivid2.lite.missions import FOG_PER_M_002, from_scenario

    spec = {"id": "flyoff_01", "scene": {"map": "test"}, "dut_start": {"ned": [-90, -90, -1]},
            "search_area": {"polygon_ne": AREA},
            "targets": [{"id": "H1", "asset": "VIVID2_Hiker_RedJacket_LyingBack", "ned": [10, 20, 0]},
                        {"id": "H2", "asset": "VIVID2_Hiker_BlueHoodie_Waving", "ned": [-40, 50, 0]}],
            "environment": {"time_of_day": "2026-09-28 15:30:00", "weather": {"fog": 0.04}, "wind_ned": [2, 1, 0]},
            "limits": {"timeout_s": 1200, "geofence_margin_m": 25,
                       "no_fly": [{"polygon_ne": [[0, 0], [50, 0], [50, 50], [0, 50]], "ceiling_agl_m": 30},
                                  {"polygon_ne": [[60, 60], [90, 60], [90, 90]], "closed": True},
                                  {"polygon_ne": [[-60, -60], [-30, -60], [-30, -30]], "ceiling_agl_m": 1000}]},
            "aircraft": [{"id": "Heli01", "asset": "VIVID2_Helicopter_02a", "ned": [80, 70, 0], "height_agl_m": 50,
                          "yaw_deg": 45}],
            "brief": "Find them."}
    m, prior = from_scenario(spec, forest)
    assert (m.id, m.map, m.home_ne, m.time_limit_s, m.geofence_margin_m, m.n_people) == ("flyoff_01", "test",
                                                                                      (-90.0, -90.0), 1200.0, 25.0, 2)
    assert [z.ceiling_agl_m for z in m.no_fly] == [30.0, 1e9, 1e9]  # 1000 m: above Lite's 120 m limit
    heli = m.aircraft[0]
    assert (heli.n, heli.e, heli.down, heli.radius_m, heli.yaw_deg, heli.asset) == (80.0, 70.0, -50.0, 6.7, 45.0,
                                                                                   "VIVID2_Helicopter_02a")
    assert m.wind_ne == (2.0, 1.0)
    assert m.fog_per_m == pytest.approx(2 * FOG_PER_M_002) and m.conditions["time_of_day"] == "15:30"
    assert [(p.id, p.pose, p.n, p.e) for p in m.people] == [("H1", "lying", 10.0, 20.0), ("H2", "waving", -40.0, 50.0)]
    assert prior.grid.sum() == pytest.approx(1.0, abs=1e-5)
    again, prior2 = from_scenario(spec, forest, with_people=False)
    assert again.people == [] and again.n_people == 2 and np.array_equal(prior.grid, prior2.grid)
    assert from_scenario({**spec, "id": "flyoff_02"}, forest)[1].meta() != prior.meta()  # its own prior


def test_no_one_missing_inside_a_no_fly_area(forest):
    from vivid2.lite.core import Camera
    from vivid2.lite.missions import PRIOR_CELL_M, MapSetup, make_prior, place_people

    setup = MapSetup("test", (-90.0, -90.0), [], {"standing": 1.0, "lying": 1.0}, ["12:00"], "")
    zone = [[-110, -110], [110, -110], [110, 0], [-110, 0]]  # the area's west part, at every height
    rng = np.random.RandomState(0)
    prior = make_prior(rng, setup, forest, {}, AREA, closed=[zone])
    e_centres = prior.e0 + (np.arange(prior.grid.shape[1]) + 0.5) * PRIOR_CELL_M
    assert prior.grid[:, e_centres < 0].sum() == 0 and prior.grid.sum() == pytest.approx(1.0, abs=1e-5)
    people = place_people(rng, setup, forest, prior, AREA, 4, "12:00", 0.0, SensorParams(), Camera(), avoid=[zone])
    assert len(people) == 4 and all(p.e >= 0 for p in people)


def test_prior_samples_fall_inside_their_cells():
    from vivid2.lite.missions import Prior

    grid = np.zeros((4, 6), np.float32)
    grid[2, 3] = 1.0  # all the mass in one cell: north 10-15 m, east 15-20 m past the corner (0, 0)
    prior = Prior(grid, 0.0, 0.0, 5.0)
    rng = np.random.RandomState(0)
    pts = np.array([prior.sample(rng) for _ in range(500)])
    assert pts[:, 0].min() >= 10 and pts[:, 0].max() <= 15 and pts[:, 1].min() >= 15 and pts[:, 1].max() <= 20
    assert pts.mean(axis=0) == pytest.approx([12.5, 17.5], abs=0.3)  # the cell's centre, not 2.5 m south-west


def test_vivid2_quad_turns_at_lites_yaw_rate(root):
    """Lite assumes the drone holds its height in turns at its yaw rate; the benchmark quad is capped at it."""
    from vivid2.lite.core import Airframe
    from vivid2.scenario import load_jsonc

    robot = load_jsonc(root / "sim_config" / "robot_vivid_quad.jsonc")
    params = robot["controller"]["simple-flight-api-settings"]["parameters"]
    assert math.degrees(params["MC_YAWRATE_MAX"]) == pytest.approx(Airframe().yaw_rate_dps, abs=0.1)
