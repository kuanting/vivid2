"""The demo movie's offline pieces (tools/demo_movie): coordinates, run loading, timeline."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from demo_movie import ue_coords as uc  # noqa: E402
from demo_movie.run_data import Track, load_run  # noqa: E402
from vivid2.geo import quat_to_rot, rpy_to_quat  # noqa: E402


def test_ned_to_ue_axes_and_units():
    # Project AirSim: NED origin = UE origin, north -> +X, east -> +Y, down -> -Z, m -> cm
    assert uc.ned_to_ue_cm([1, 2, 3]) == (100.0, 200.0, -300.0)
    assert uc.ue_cm_to_ned(uc.ned_to_ue_cm([12.5, -7, -258.06])) == pytest.approx((12.5, -7, -258.06))


@pytest.mark.parametrize("rpy", [(0, 0, 0), (0, 0, 90), (0, 0, -135), (10, 0, 0), (0, 20, 0), (5, -15, 170),
                                 (0, -89, 30)])
def test_quaternion_to_rotator_round_trip(rpy):
    q = rpy_to_quat(*(math.radians(a) for a in rpy))
    r = uc.quat_ned_to_rotator(q)
    assert (r["roll"], r["pitch"], r["yaw"]) == pytest.approx(rpy, abs=1e-6)


def _ue_rotator_matrix(roll, pitch, yaw):
    """FRotationMatrix(FRotator(pitch, yaw, roll)) axes in UE world coordinates (rows X, Y, Z axes)."""
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    sy, cy = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    sr, cr = math.sin(math.radians(roll)), math.cos(math.radians(roll))
    x = np.array([cp * cy, cp * sy, sp])
    y = np.array([sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp])
    z = np.array([-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp])
    return x, y, z


@pytest.mark.parametrize("rpy", [(0, 0, 45), (12, -30, 100), (-20, 10, -60), (3, -88, 10)])
def test_rotator_points_the_same_way_as_the_ned_attitude(rpy):
    """The UE rotator's forward and right axes equal the NED body axes after NED -> UE conversion
    (forward/right keep their N, E components, the down component flips sign)."""
    q = rpy_to_quat(*(math.radians(a) for a in rpy))
    R = quat_to_rot(q)  # body -> NED
    fwd_ned, right_ned = R[:, 0], R[:, 1]
    r = uc.quat_ned_to_rotator(q)
    x, y, _ = _ue_rotator_matrix(r["roll"], r["pitch"], r["yaw"])
    flip = np.array([1.0, 1.0, -1.0])
    assert x == pytest.approx(fwd_ned * flip, abs=1e-9)
    assert y == pytest.approx(right_ned * flip, abs=1e-9)


def test_look_at_and_unwrap():
    r = uc.look_at_rotator((0, 0, 0), (100, 100, -141.4213562))
    assert r["yaw"] == pytest.approx(45) and r["pitch"] == pytest.approx(-45, abs=1e-6)
    assert uc.unwrap_deg([170, -175, -170, 179]) == pytest.approx([170, 185, 190, 179])


def test_focal_length_matches_payload_fov():
    assert uc.hfov_to_focal_mm(80) == pytest.approx(21.4516, abs=1e-3)
    assert uc.focal_mm_to_hfov(uc.hfov_to_focal_mm(33.0)) == pytest.approx(33.0)
    assert uc.payload_crop_16x9(1920, 1440) == (0, 180, 1920, 1260)


def test_track_dedups_and_interpolates():
    t0 = 1_000_000_000
    recs = [{"t": t0 + int(s * 1e9), "pos": p, "q": [1, 0, 0, 0]} for s, p in
            [(0.0, [0, 0, 0]), (0.003, [0, 0, 0.001]), (0.1, [1, 0, 0]), (0.44, [4.4, 0, 0])]]
    tr = Track.from_records(recs, t0)
    assert len(tr.t) == 3  # the 3 ms near-duplicate replaced its predecessor
    p, q = tr.pose_at(0.27)
    assert p[0] == pytest.approx(2.7) and q == pytest.approx([1, 0, 0, 0])
    assert tr.pose_at(-5)[0][0] == pytest.approx(0) and tr.pose_at(99)[0][0] == pytest.approx(4.4)
    # slerp half-way between yaw 0 and yaw 90 is yaw 45
    q90 = rpy_to_quat(0, 0, math.pi / 2)
    tr = Track(np.array([0.0, 1.0]), np.zeros((2, 3)), np.array([[1, 0, 0, 0], q90], float))
    assert uc.quat_ned_to_rotator(tr.pose_at(0.5)[1])["yaw"] == pytest.approx(45)


def test_load_run_from_logs(tmp_path):
    t0 = 5_000_000_000
    meta = {"t0_ns": t0, "fleet": [{"id": "Drone1"}, {"id": "Drone2"}],
            "targets": [{"id": "Hiker1", "ned": [10, 0, -250]}], "success": {"localization_tolerance_m": 10}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    traj = [{"t": t0 + i * 100_000_000, "pos": [i, 0, -260], "q": [1, 0, 0, 0], "drone": d}
            for i in range(20) for d in ("Drone1", "Drone2")]
    (tmp_path / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in traj))
    events = [{"t": t0, "kind": "takeoff", "drone": "Drone1"}, {"t": t0 + 10**9, "kind": "verify_start", "drone": "Drone2"},
              {"t": t0 + 2 * 10**9, "kind": "verify_end", "drone": "Drone2"}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (tmp_path / "reports.jsonl").write_text(json.dumps(
        {"t": t0 + 15 * 10**8, "t_report": t0 + 16 * 10**8, "drone": "Drone2", "ned": [12, 1, -250], "frame_id": 3}))
    run = load_run(tmp_path)
    assert run.drones == ["Drone1", "Drone2"] and run.duration == pytest.approx(1.9)
    km = run.key_moments()
    assert km["takeoff"] == {"Drone1": 0.0}
    assert km["verify"][0]["start"] == pytest.approx(1.0) and km["verify"][0]["end"] == pytest.approx(2.0)
    hit = run.matched_reports()["Hiker1"]
    assert hit["rt"] == pytest.approx(1.6) and hit["error_m"] == pytest.approx(math.hypot(2, 1))


# -- the edit -------------------------------------------------------------------------------------

from demo_movie import compose as cp  # noqa: E402
from demo_movie import typo as ty  # noqa: E402
from demo_movie.data_shots import MapView  # noqa: E402


class _Solid:
    def __init__(self, n, value):
        self.n, self.value = n, value

    def frame(self, i):
        return np.full((ty.H, ty.W, 3), self.value, np.uint8)


class _Sink:
    def __init__(self):
        self.frames = []

    def write(self, f):
        self.frames.append(int(f[540, 960, 0]))


def test_concat_dissolve_overlaps_parts():
    c = cp.Concat([_Solid(10, 0), _Solid(10, 200)], dissolve=4)
    assert c.n == 16
    assert c.frame(0)[0, 0, 0] == 0 and c.frame(15)[0, 0, 0] == 200
    mids = [int(c.frame(i)[0, 0, 0]) for i in range(6, 10)]
    assert mids == sorted(mids) and 0 < mids[0] < mids[-1] < 200


def test_render_writes_every_frame_once_and_ranges():
    items = [cp.Item("A", _Solid(5, 10), grade=False), cp.Item("B", _Solid(7, 90), transition="fade:3", grade=False)]
    sink = _Sink()
    assert cp.render(items, sink) == 12 and len(sink.frames) == 12
    assert sink.frames[:5] == [10] * 5 and sink.frames[5] < sink.frames[7] < sink.frames[8] == 90
    sink = _Sink()
    assert cp.render(items, sink, frames=range(4, 8)) == 4


def test_unrendered_shot_is_a_placeholder(tmp_path):
    s = cp.Seq(tmp_path, "S99", 30, label="test")
    img = s.frame(3)
    assert img.shape == (ty.H, ty.W, 3) and img.mean() > 10


def test_map_view_is_north_up():
    v = MapView.ortho(0.0, 0.0, 0.5)
    assert v.px((0, 0, 0)) == pytest.approx((960, 540))
    assert v.px((10, 0, 0)) == pytest.approx((960, 520), abs=1e-3)   # north is up
    assert v.px((0, 10, 0)) == pytest.approx((980, 540), abs=1e-3)   # east is right


def test_golden_plan_shot_lengths_match_the_edit():
    from demo_movie.golden_plan import FRAMES
    # the edit uses: S03a 55 (+8 black), S12 45 of the rendered frames, and S14 and H1 whole
    assert FRAMES["S03a"] >= 55
    assert FRAMES["S12"] >= 45 and FRAMES["S14"] >= 120
    assert "S10" not in FRAMES  # the dip between the crowns was cut (2026-12-10)


def test_no_fly_words_and_volumes():
    from demo_movie import data_shots as ds
    from demo_movie import edit
    from demo_movie.golden_plan import CLOSED_TOP_AGL_M, map_hfov, nofly_actors

    closed = {"polygon_ne": [[0, 0], [20, 0], [20, 30], [0, 30]], "closed": True}
    ceiling = {"polygon_ne": [[0, 0], [20, 0], [20, 30], [0, 30]], "ceiling_agl_m": 30}
    assert ds.nofly_label(closed) == "NO-FLY · HELICOPTER" and ds.nofly_label(ceiling) == "NO-FLY < 30 m"
    assert "helicopter" in edit.nofly_words(closed) and edit.nofly_words(ceiling) == "no-fly below 30 m"

    class Flat:
        model = SimpleNamespace(down_at=lambda n, e: np.zeros_like(np.asarray(n, float)))

        def down(self, n, e):
            return 0.0

    vol = nofly_actors(Flat(), closed, "NoFly0")
    assert [a["name"] for a in vol][:3] == ["NoFly0", "NoFly0Post0", "NoFly0Edge0"] and len(vol) == 9
    assert all(a["hidden"] for a in vol)
    assert vol[0]["scale"][2] == pytest.approx(CLOSED_TOP_AGL_M + 10)  # a closed area is drawn tall
    assert nofly_actors(Flat(), ceiling, "NoFly0")[0]["scale"][2] == pytest.approx(40)
    assert map_hfov((300, 330)) == pytest.approx(24.0)  # the search area alone fits the default
    assert map_hfov((420, 330)) > 24.0  # a helicopter south of it widens the map


def test_front_band_takes_the_front_fires_in_the_search_area():
    from demo_movie.story import front_band

    meta = {"search_area": {"polygon_ne": [[-100, -100], [100, -100], [100, 100], [-100, 100]]},
            "fires": [{"ned": [-50, 40, 0], "description": "front"}, {"ned": [50, 60, 0], "description": "front"},
                      {"ned": [-150, 50, 0], "description": "front, outside the area"},
                      {"ned": [0, -60, 0], "description": "spot fire ahead of the front"}]}
    band = front_band(meta)
    assert band.min(0) == pytest.approx([-60, 10]) and band.max(0) == pytest.approx([60, 90])
    assert front_band({"search_area": meta["search_area"], "fires": []}) is None


# -- the disaster films ---------------------------------------------------------------------------

def _single_drone_run(tmp_path):
    """One drone (no "drone" keys anywhere, as single-drone runs log), two closer looks: one finds the
    target, one finds nobody."""
    t0 = 5_000_000_000
    s = 10**9
    meta = {"t0_ns": t0, "targets": [{"id": "Trapped1", "ned": [10, 0, -250], "asset": "VIVID2_Hiker_RedJacket_Waving"}],
            "success": {"localization_tolerance_m": 10}, "search_area": {"polygon_ne": [[0, 0], [0, 50], [-50, 50], [-50, 0]]}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    traj = [{"t": t0 + i * s // 10, "pos": [i / 10, 0, -260], "q": [1, 0, 0, 0]} for i in range(100)]
    (tmp_path / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in traj))
    events = [{"t": t0, "kind": "takeoff"},
              {"t": t0 + 1 * s, "kind": "verify_start", "candidate": [11, 0, -250], "frame_id": 4},
              {"t": t0 + 2 * s, "kind": "verify_end"},
              {"t": t0 + 5 * s, "kind": "verify_start", "candidate": [-30, 20, -250], "frame_id": 9},
              {"t": t0 + 6 * s, "kind": "verify_end"}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (tmp_path / "reports.jsonl").write_text(json.dumps({"t": t0 + 19 * s // 10, "ned": [12, 1, -250], "frame_id": 5}))
    return tmp_path


def test_story_of_a_single_drone_run(tmp_path):
    from demo_movie.story import build_story
    story = build_story(load_run(_single_drone_run(tmp_path)), people=None)
    f = story.finds["Trapped1"]
    assert f.drone == "Drone1" and f.survey_frame == 4 and f.verify["start"] == pytest.approx(1.0)
    assert [(v["frame_id"], v["found"]) for v in story.looks] == [(4, "Trapped1"), (9, None)]
    assert story.notes == ["no dips in this run"]


def test_wipe_goes_from_before_to_after():
    from demo_movie.disaster_shots import Wipe
    w = Wipe(_Solid(60, 20), _Solid(60, 200), at=20, dur=20)
    assert w.n == 60
    assert w.frame(10)[540, 960, 0] == 20 and w.frame(50)[540, 960, 0] == 200
    mid = w.frame(30)  # half way: the left part is already "after"
    assert mid[540, 100, 0] == 200 and mid[540, 1800, 0] == 20


def test_clue_names():
    from demo_movie.disaster_shots import clue_name
    assert clue_name("VIVID2_Decoy_SleepingBag_Blue") == "sleeping bag"
    assert clue_name("VIVID2_Clue_Skis_Orange") == "skis"
    assert clue_name("VIVID2_Clue_SkiPair_Black") == "skis"
    assert clue_name("VIVID2_Clue_Board_Blue") == "snowboard"
    assert clue_name("VIVID2_Clue_Backpack_Red") == "backpack"


class _Ground:
    """Flat ground at down 0 with a 30 m wall east of e = 20 (and a slope rising north beyond n = 100)."""

    def down(self, n, e):
        d = 0.0
        if 20 <= e <= 25:
            d -= 30.0
        if n > 100:
            d -= (n - 100) * 0.5
        return d


def test_pick_eye_avoids_the_wall_and_keeps_ground_behind():
    from demo_movie.disaster_plan import Rig2, clear_view, pick_eye
    rig = Rig2(_Ground())
    target = (0.0, 0.0, -1.0)
    eye, bearing = pick_eye(rig, target, 30.0, 3.0, prefer_deg=90.0)  # east is behind the wall
    assert rig.g.down(eye[0], eye[1]) - eye[2] >= 1.5
    ok, behind = clear_view(rig, eye, target)
    assert ok and behind
    assert not (20 <= eye[1] <= 40)   # not on the far side of the wall
    assert math.hypot(eye[0], eye[1]) == pytest.approx(30.0)



def test_drone_follow_keeps_its_side_when_the_drone_is_over_the_spot(monkeypatch):
    """A closer look whose drone is right above the spot at one key, having come from the far side 15 s earlier:
    the camera stays on the side of the other keys (it swung round for that key: a whip pan)."""
    from types import SimpleNamespace
    from demo_movie import disaster_plan as dp

    class Track:
        def pose_at(self, t):
            n = 20.0 if t < 0 else (0.0 if abs(t - 6.0) < 0.5 else -5.0)  # from the north; south; over it at 6 s
            return np.array([n, 0.0, -20.0]), np.array([1.0, 0.0, 0.0, 0.0])

    monkeypatch.setattr(dp, "flight", lambda *a, **k: {})
    story = SimpleNamespace(run=SimpleNamespace(tracks={dp.DRONE: Track()}))
    sh = dp.Shots("landslide", {})
    dp.drone_follow(sh, dp.Rig2(_Ground()), "L11", story, (0.0, 0.0), 0.0, 8.0)
    yaws = np.unwrap(np.radians([r[2] for r in sh.shots[-1]["camera"]["transform"]["rot"]]))
    assert np.degrees(yaws.max() - yaws.min()) < 10.0

def _lane_run(tmp_path):
    """One drone flying a lane north (n 0 -> 60 m at 1 m/s), then back south; a closer look at 8-12 s."""
    t0, s = 5_000_000_000, 10**9
    meta = {"t0_ns": t0, "targets": [], "search_area": {"polygon_ne": [[0, 0], [0, 10], [60, 10], [60, 0]]}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    traj = [{"t": t0 + i * s // 4, "pos": [min(i / 4, 120 - i / 4), 0, -50], "q": [1, 0, 0, 0]} for i in range(481)]
    (tmp_path / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in traj))
    events = [{"t": t0, "kind": "takeoff"},
              {"t": t0 + 8 * s, "kind": "verify_start", "candidate": [10, 0, 0], "frame_id": 3},
              {"t": t0 + 12 * s, "kind": "verify_end"}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    (tmp_path / "reports.jsonl").write_text("")
    return tmp_path


def test_pass_time_finds_the_lane_pass_outside_closer_looks(tmp_path):
    from demo_movie.disaster_plan import pass_time
    from demo_movie.story import build_story
    story = build_story(load_run(_lane_run(tmp_path)), people=None)
    assert pass_time(story, (30.0, 0.0), (1.0, 0.0)) == pytest.approx(30.0, abs=0.3)   # northbound
    assert pass_time(story, (30.0, 0.0), (-1.0, 0.0)) == pytest.approx(90.0, abs=0.3)  # southbound
    assert pass_time(story, (10.0, 0.0), (-1.0, 0.0)) == pytest.approx(110.0, abs=0.3)
    with pytest.raises(ValueError):  # northbound within 2 m of n = 10 only during the closer look (5-15 s with margins)
        pass_time(story, (10.0, 0.0), (1.0, 0.0), max_off_m=2.0)


def test_disaster_films_end_on_a_landing_only():
    from types import SimpleNamespace
    from demo_movie.disaster_edit import Common
    # with a link to the rescue team the run ends where the survey ends: no closing scene for that
    c = SimpleNamespace(story=SimpleNamespace(landed_rt={}), shots={"L12": {}}, seq=lambda sid, label="": None)
    assert Common.finish(c, "L12", "landing on the road") == []
    c.story.landed_rt = {"Drone1": 300.0}
    assert [it.id for it in Common.finish(c, "L12", "landing on the road")] == ["L12"]


def test_forest_film_reads_the_ai_models_own_words():
    from types import SimpleNamespace
    from demo_movie.forest_plan import described_point
    from demo_movie.forest_shots import AIMap, decision_words
    rec = {"width": 1920, "height": 1440}
    # its words name points in its 0-1000 image coordinates: only one on the person counts
    desc = "rocks near (620,215), and a small dark-green figure-like shape near (775,253) is too ambiguous"
    assert described_point(desc, rec, (1458, 344, 1510, 389)) == pytest.approx([1488.0, 364.32])
    assert described_point("rocks near (100,100)", rec, (1458, 344, 1510, 389)) is None
    # and what it took that shape for, when its words say
    from demo_movie.forest_plan import described_as
    desc = "small grey objects near (523,697) and (210,466) look like rocks, no person-colored clothing visible"
    pt = described_point(desc, rec, (990, 990, 1020, 1020))
    assert pt is not None and described_as(desc, rec, pt) == "rock"
    assert described_as("a small object near (885,705) is indistinct", rec, [1699.2, 1015.2]) is None
    # its map: points drawn where the stack's own map images put them (the yellow search-area edge)
    meta = {"search_area": {"polygon_ne": [[-150, -100], [150, -100], [150, 100], [-150, 100]], "ground_down_m": 0},
            "start_ned": [0.0, 0.0, -1.0]}
    run = SimpleNamespace(meta=meta, result={"agent_config": {"limits": {"map_cell_m": 0.5, "map_max_side_px": 1024}}})
    geo = AIMap(run)
    img = geo.pm.render(geo.max_side)["photo"]
    for n, e in ((-150, -100), (150, 100), (0, 100)):
        x, y = (int(round(v)) for v in geo.px(n, e))
        assert tuple(img[y, x]) == pytest.approx((0, 230, 255), abs=60)
    # a decision record in the words the film shows
    log = {"decisions": [{"frame_id": 8, "phase": "survey", "output": {
        "target_found": True, "confidence": 0.45, "pixel": [1320.96, 1241.28], "action": "inspect", "decision": None,
        "after": None, "reason": "too small to confirm from 61 m", "description": "Small dark blue figure"}}]}
    w = decision_words(SimpleNamespace(log=log), 8)
    assert w["decision"] == "inspect" and w["reason"] == "too small to confirm from 61 m" and w["model"] == ""
    assert decision_words(SimpleNamespace(log=log), 9) is None


def test_films_name_no_model_and_damage_words():
    from types import SimpleNamespace
    from demo_movie import disaster_edit, disaster_shots, edit, forest_edit, forest_plan, forest_shots, winter_edit
    from demo_movie.disaster_edit import damage_words, found_clue
    # VIVID 2 compares AI models: the films call the one that flew "the AI model", never by name
    assert disaster_edit.AI == "the AI model" and disaster_edit.cap(disaster_edit.AI) == "The AI model"
    for mod in (disaster_edit, disaster_shots, edit, forest_edit, forest_plan, forest_shots, winter_edit):
        code = [l.split("#")[0] for l in Path(mod.__file__).read_text(encoding="utf-8").splitlines()]
        strings = [l for l in code if '"' in l and '"""' not in l]
        assert not [l for l in strings if "Claude" in l or "CLAUDE'S" in l or "Opus" in l]
    run = SimpleNamespace(
        meta={"clues": [{"id": "Skis1", "asset": "VIVID2_Clue_Skis_Orange"}, {"id": "Pack1", "asset": "VIVID2_Clue_Backpack_Red"}]},
        result={"metrics": {"damage": {"areas": {"debris": {"recall": 0.52}},
                                       "clues": {"clues": 2, "matched": {"Skis1": {"error_m": 0.5}}},
                                       "buried": {"covered": {"Buried1": False, "Buried2": True}}}}})
    assert damage_words(run) == {"debris": "half the debris mapped", "gear": "the skis found, not the backpack",
                                 "buried": "one buried victim in or next to the map"}
    assert found_clue(run, ("Pack1", "Skis1")) == "Skis1"


def test_films_name_no_photo_interval():
    import re
    from demo_movie import disaster_edit
    # how often a stack takes photos is its own setting and depends on the hardware: captions don't name it
    interval = re.compile(r"photo every|every \d+(\.\d+)? ?s(ec|econds?)?\b|every second", re.I)
    films = sorted(Path(disaster_edit.__file__).parent.glob("*.py"))
    assert len(films) > 6
    for f in films:
        code = [l.split("#")[0] for l in f.read_text(encoding="utf-8").splitlines()]
        strings = [l for l in code if '"' in l and '"""' not in l]
        assert not [l for l in strings if interval.search(l)], f.name


def test_placed_keeps_a_slope_laid_targets_roll_and_pitch():
    from demo_movie import planlib as pl

    upright = pl.placed({"id": "Hiker1", "asset": "A", "ned": [1, 2, -3], "yaw_deg": 40}, "/Game/T")
    assert upright["rotation"] == [0.0, 0.0, 40.0]
    assert upright["location"] == [100.0, 200.0, 300.0]
    laid = pl.placed({"id": "Hiker2", "asset": "A", "ned": [1, 2, -3], "yaw_deg": 40, "rpy_deg": [5.7, -6.3, 40.0]},
                     "/Game/T")
    assert laid["rotation"] == [5.7, -6.3, 40.0]  # an Unreal rotator's roll, pitch, yaw are the NED ones


def test_a_find_below_the_reporting_confidence_reads_not_sure():
    from demo_movie.edit import below_report

    w = {"description": "possibly the injured man", "confidence": 0.45, "found": True, "pixel": [866, 101]}
    out = below_report(w, 0.6)
    assert out["found"] is False and "not sure" in out["verdict"] and out["pixel"] == [866, 101]
    assert below_report(dict(w, confidence=0.8), 0.6)["found"] is True
    assert below_report(None, 0.6) is None


def test_the_counter_example_is_the_most_confident_false_alarm():
    from demo_movie.edit import false_alarm

    run = SimpleNamespace(meta={"targets": [{"id": "Hiker1", "ned": [0, 0, 0]}], "success": {"localization_tolerance_m": 10}},
                          reports=lambda: [{"ned": [3, 0, 0], "confidence": 0.9}, {"ned": [50, 0, 0], "confidence": 0.4},
                                           {"ned": [0, 60, 0], "confidence": 0.7}])
    assert false_alarm(run)["ned"] == [0, 60, 0]
    assert false_alarm(SimpleNamespace(meta=run.meta, reports=lambda: [{"ned": [1, 1, 0], "confidence": 0.9}])) is None


def test_the_film_draws_the_segmentation_box_which_stays_on_the_target():
    from demo_movie.run_data import gt_box

    # golden_hour_02 frame 92, fetched running: the annotation box is 80 px below Chen, the segmentation's on him
    g = {"object_id": "Hiker1", "bbox": [848, 161, 888, 201], "bbox_vis": [846.0, 85.0, 879.0, 117.0], "visible_px": 375}
    assert gt_box(g) == [846.0, 85.0, 879.0, 117.0]
    assert gt_box({"bbox": [1, 2, 3, 4], "bbox_vis": None}) == [1, 2, 3, 4]  # nothing visible: the annotation



def test_the_last_card_shows_complete_boards_by_kind_of_ai_and_no_model_names():
    from demo_movie.data_shots import Leaderboard, board_summary

    def row(agent, overall, found, total, runs=4, of=4):
        return {"agent": agent, "model": "Some Model 9", "overall": overall, "found": found, "total": total,
                "runs": runs, "of": of}

    boards = [({"env": "ForestSAR"}, [row("ai_pilot-x", 47.4, 5, 9, runs=3), row("coverage_yolo-yolox-s-verify", 13.1, 1, 12),
                                       row("coverage_yolo-yolox-s", 10.7, 1, 12), row("coverage_gt", 98.1, 12, 12)]),
              ({"env": "Landslide"}, [row("vlm-x", 24.9, 0, 16), row("coverage_yolo-yolox-s", 3.4, 0, 16),
                                       row("coverage_gt", 96.3, 16, 16)])]
    s = board_summary(boards)
    assert s[0] == {"env": "ForestSAR", "model": None,  # 3 of 4 runs: not on the board yet
                    "detector": {"found": 1, "total": 12, "overall": 13.1}, "oracle": {"found": 12, "total": 12, "overall": 98.1}}
    assert s[1]["model"] == {"found": 0, "total": 16, "overall": 24.9}
    assert "Some Model" not in repr(s)  # films don't name models
    img = Leaderboard(s, 240, "note").frame(200)
    assert img.shape == (1080, 1920, 3) and img.mean() > 16


def test_the_helicopter_shot_ends_on_all_four_corner_posts():
    from demo_movie.golden_plan import H1_FOCAL_MM, project_ned, reveal_view

    class Flat:
        def down(self, n, e):
            return 0.0

    zone = {"polygon_ne": [[-245, 55], [-162, 55], [-162, 160], [-245, 160]], "closed": True}
    drone, heli = np.array([-150.0, 90.0, -40.0]), np.array([-190.0, 100.0, -42.0])
    u = (heli[:2] - drone[:2]) / np.linalg.norm(heli[:2] - drone[:2])
    side = np.array([-u[1], u[0]])
    eye, tgt = reveal_view(Flat(), zone, [drone, heli], u, side, drone, H1_FOCAL_MM)
    for n_, e_ in [(-245, 55), (-162, 55), (-162, 160), (-245, 160)]:
        for z in (0.0, -45.0):
            x, y = project_ned(eye, tgt, np.array([n_, e_, z]), H1_FOCAL_MM)
            assert 0 < x < 1920 and 0 < y < 1080
    x, y = project_ned(eye, tgt, drone, H1_FOCAL_MM)
    assert 0 < x < 1920 and 0 < y < 1080


def test_the_lock_on_closes_in_on_the_person():
    from demo_movie.disaster_shots import LockOn

    plan = {"actors": [{"name": "Cam", "focal_mm": 50.0}],
            "shots": [{"id": "S14", "camera": {"actor": "Cam", "transform": {
                "frames": [0, 100], "loc": [[0, 0, 0], [0, 0, 0]], "rot": [[0, 0, 0], [0, 0, 0]]}}}]}
    base = SimpleNamespace(n=100, frame=lambda i: np.zeros((1080, 1920, 3), np.uint8))
    lo = LockOn(base, plan, "S14", head_ue=[2000, 0, 80], feet_ue=[2000, 0, -80], label="Lin", start=20, settle=40)
    assert lo.box(10) is None
    w = lambda b: b[2] - b[0]
    assert w(lo.box(20)) == pytest.approx(3 * w(lo.box(90)))  # three times her size, then settled on her
    cx = (lo.box(90)[0] + lo.box(90)[2]) / 2
    assert cx == pytest.approx(960, abs=1)
    assert lo.frame(90).any()


# -- optical zoom vs the film's own enlargement ------------------------------------------------------

def _zoomed_look_run(tmp_path):
    """The single-drone run with three photos in its first closer look: the survey sighting, a wide close-up
    (more confident) and a close-up the camera zoomed in on (25 degrees)."""
    root = _single_drone_run(tmp_path)
    t0, s = 5_000_000_000, 10**9
    meta = json.loads((root / "meta.json").read_text())
    meta["mission_spec"] = {"camera": {"width": 1920, "height": 1440, "fov_deg": 80.0}}
    (root / "meta.json").write_text(json.dumps(meta))
    gt = [{"object_id": "Trapped1", "bbox": [900, 700, 1000, 760], "visible_px": 900}]
    frames = [{"t": t0 + s // 2, "frame_id": 4, "camera": "Payload", "fov_deg": 80.0, "gt": gt, "rgb": "frames/4.jpg"},
              {"t": t0 + 13 * s // 10, "frame_id": 5, "camera": "Payload", "fov_deg": 80.0, "gt": gt, "rgb": "frames/5.jpg"},
              {"t": t0 + 16 * s // 10, "frame_id": 6, "camera": "Payload", "fov_deg": 25.0, "gt": gt, "rgb": "frames/6.jpg",
               "gimbal": {"tilt_deg": -60.0, "pan_deg": 10.0, "fov_deg": 25.0}}]
    (root / "frames.jsonl").write_text("\n".join(json.dumps(f) for f in frames))
    decisions = [{"t": f["t"], "frame_id": f["frame_id"], "layer": "reasoner",
                  "output": {"target_found": True, "confidence": c, "pixel": [950, 730], "description": "a person"}}
                 for f, c in zip(frames, (0.5, 0.95, 0.8))]
    (root / "decisions.jsonl").write_text("\n".join(json.dumps(d) for d in decisions))
    return root


def test_the_found_shot_prefers_the_optically_zoomed_close_up(tmp_path):
    from demo_movie.disaster_edit import best_found_frame, look_zoom
    from demo_movie.story import build_story
    story = build_story(load_run(_zoomed_look_run(tmp_path)), people=None)
    f = story.finds["Trapped1"]
    assert best_found_frame(story, "Trapped1", f.verify["start"], f.report_rt + 1) == 6  # not the more confident 5
    want = math.tan(math.radians(40)) / math.tan(math.radians(12.5))
    assert look_zoom(story, f.verify) == pytest.approx(want)
    assert look_zoom(story, story.looks[1]) is None  # the second look took no zoomed photo


def test_zoom_tags_tell_optical_zoom_from_an_enlarged_photo(tmp_path, monkeypatch):
    from demo_movie import data_shots as ds
    run = load_run(_zoomed_look_run(tmp_path))
    assert ds.photo_zoom(run, run.frame(5)) == (pytest.approx(1.0), 80.0)
    optical, fov = ds.photo_zoom(run, run.frame(6))
    assert optical == pytest.approx(math.tan(math.radians(40)) / math.tan(math.radians(12.5))) and fov == 25.0
    said = []
    monkeypatch.setattr(ds.ty, "text", lambda img, xy, s, *a, **k: said.append(s))
    img = np.zeros((ds.H, ds.W, 3), np.uint8)
    ds.zoom_tag(img, 1.0, optical, fov, 1.25)
    ds.zoom_tag(img, 1.0, 1.0, 80.0, 3.2)
    ds.zoom_tag(img, 1.0, 1.0, 80.0, 1.1)  # hardly enlarged: no tag
    assert said == [f"OPTICAL ZOOM {optical:.1f}× · 25° field of view", "DIGITAL ZOOM 3.2× · the photo enlarged"]
    # the film hardly enlarges a photo the camera zoomed in on, and keeps enlarging unzoomed ones
    monkeypatch.setattr(ds.cv2, "imread", lambda p, *a: np.zeros((1440, 1920, 3), np.uint8))
    assert ds.DetectionZoom(run, 6, "Trapped1", 30, zoom_to=3.0).zoom_to == ds.OPTICAL_ENLARGE_MAX
    assert ds.DetectionZoom(run, 5, "Trapped1", 30, zoom_to=3.0).zoom_to == 3.0


def test_the_empty_look_is_a_sighting_of_nobody_not_a_person_placed_wrong():
    from demo_movie.disaster_plan import landslide_subjects

    frames = {20: [{"object_id": "Driver1", "visible_px": 628}], 46: []}

    class Run:
        meta = {"targets": [{"id": "Driver1", "ned": [0, 0, 0]}, {"id": "Roof1", "ned": [50, 0, 0]}]}

        def frame(self, fid):
            if fid not in frames:
                raise KeyError(fid)
            return {"frame_id": fid, "gt": frames[fid]}

        def reports(self):
            return []

    looks = [{"start": 10.0, "found": "Roof1", "confirmed": True, "frame_id": 7},
             {"start": 170.0, "found": None, "confirmed": False, "frame_id": 20},
             {"start": 306.0, "found": None, "confirmed": False, "frame_id": 46}]
    story = SimpleNamespace(finds={"Roof1": None}, looks=looks, run=Run())
    sub = landslide_subjects(story)
    assert sub["empty"]["frame_id"] == 46 and sub["empty_seen"] == []
    # only the misplaced sighting: it is still shown, with what it really was
    story.looks = looks[:2]
    sub = landslide_subjects(story)
    assert sub["empty"]["frame_id"] == 20 and sub["empty_seen"] == ["Driver1"]


def test_the_winter_film_follows_whom_the_run_found_and_missed():
    from demo_movie.winter_edit import PEOPLE
    from demo_movie.winter_plan import ORDER, best_pass, subjects
    from vivid2.scenario import load_jsonc

    def photo(rt, **px):
        return {"rt": rt, "gt": [{"object_id": k, "visible_px": v} for k, v in px.items()]}

    photos = [photo(10, Rider1=512), photo(12, Rider1=300, Trapped1=0), photo(30, Hole1=900), photo(50, Survivor1=400)]
    run = SimpleNamespace(meta={"targets": [{"id": t} for t in ORDER]}, frames=lambda cam=None: photos)
    find = lambda verify: SimpleNamespace(verify=verify)
    story = SimpleNamespace(run=run, looks=[{"start": 29.0, "end": 31.0}],
                            finds={"Survivor1": find({"start": 51}), "Trapped1": find(None)})
    # the first find is one with a closer look; of those missed, the one the photos showed best comes first
    assert subjects(story) == {"main": "Survivor1", "others": ["Trapped1"], "missed": ["Hole1", "Rider1"]}
    assert best_pass(story, "Rider1") == 10
    with pytest.raises(ValueError):  # seen only during a closer look: no pass of the survey to film
        best_pass(story, "Hole1")
    # everyone in the scenario has words in the cut
    spec = load_jsonc(ROOT / "scenarios" / "avalanche" / "avalanche_sar_07.jsonc")
    assert {t["id"] for t in spec["targets"]} == set(PEOPLE) == set(ORDER)


def test_a_dropped_look_is_an_unconfirmed_one_at_the_missed_person():
    from demo_movie.winter_plan import dropped_look
    look = lambda n, e, **k: {"candidate": [n, e, -30], "start": 1.0, "end": 2.0, "found": None, "confirmed": False, **k}
    looks = [look(50, 0), look(1, 1, found="Hole1", confirmed=True), look(3, 4)]
    story = SimpleNamespace(target=lambda tid: {"ned": [0, 0, -30]}, looks=looks)
    assert dropped_look(story, "Rider1") is looks[2]  # not the far one, nor the one that found somebody
    assert dropped_look(SimpleNamespace(target=story.target, looks=looks[:2]), "Rider1") is None


def test_the_winter_film_says_when_everyone_is_found():
    from demo_movie.disaster_plan import FRAMES
    from demo_movie.winter_edit import found_captions
    from demo_movie.winter_plan import FIND_SHOTS, MISS_SHOTS, ORDER
    # a shot for every find after the first, and for every miss when one is found; never both uses of a shot at once
    assert len(FIND_SHOTS) == len(ORDER) - 1 and set(FIND_SHOTS + MISS_SHOTS) <= set(FRAMES["avalanche_winter"])
    for found in range(1, len(ORDER) + 1):
        assert not set(FIND_SHOTS[:found - 1]) & set(MISS_SHOTS[:len(ORDER) - found])
    [one] = found_captions("the skier", 0.62, 120, all_found=False)
    assert one.title == "The skier is found the same way" and one.sub == "0.6 m off" and one.end is None
    first, last = found_captions("the skier", 0.62, 105, all_found=True)
    assert first.end < last.start and "buried out of sight are not" in last.sub


def test_the_damage_check_counts_false_gear_reports(monkeypatch):
    from demo_movie import disaster_edit as de
    clues = {"clues": 1, "found": 1, "false_alarms": 1, "matched": {"Pack1": {"error_m": 0.1}}}
    monkeypatch.setattr(de, "damage_metrics", lambda run: {"clues": clues})
    run = SimpleNamespace(meta={"clues": [{"id": "Pack1", "asset": "/Game/X/Backpack"}]})
    assert de.damage_words(run) == {"gear": "all the gear found", "false_gear": "1 false gear report"}
    clues["false_alarms"] = 0
    assert "false_gear" not in de.damage_words(run)


def test_the_position_shot_counts_the_close_ups_the_report_averaged(tmp_path):
    from demo_movie.disaster_edit import averaged, verify_points
    from demo_movie.story import build_story
    d = _single_drone_run(tmp_path)
    t0, s = 5_000_000_000, 10**9
    shot = lambda fid, t: {"t": t0 + int(t * s), "frame_id": fid, "camera": "Payload", "rgb": "x.jpg", "gt": []}
    said = lambda fid: {"frame_id": fid, "output": {"target_found": True, "confidence": 0.9, "pixel": [1, 2], "description": "a person"}}
    (d / "frames.jsonl").write_text("\n".join(json.dumps(shot(*x)) for x in ((4, 1.0), (5, 1.5), (6, 1.8), (7, 2.0))))
    (d / "decisions.jsonl").write_text("\n".join(json.dumps(said(k)) for k in (4, 5, 6, 7)))
    look = build_story(load_run(d), people=None).finds["Trapped1"].verify
    # photo 4 is the search photo that started the look, not a close-up (the shot counted it as one)
    story = build_story(load_run(d), people=None)
    assert [k for k, _ in verify_points(story, look)] == [5, 6, 7] and averaged(story, look) == 3
    # the stack's own count wins: it averages only the close-ups that passed
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()]
    ev[2]["votes"] = 2
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    story = build_story(load_run(d), people=None)
    assert averaged(story, story.finds["Trapped1"].verify) == 2


def test_the_winter_film_exposes_for_snow():
    from demo_movie.disaster_plan import FRAMES
    from demo_movie.winter_plan import SNOW_EXPOSURE, WinterShots
    from vivid2.scenario import load_jsonc
    sh = WinterShots("avalanche_winter", {})
    sh.add("W02", {"frames": [0], "loc": [[0, 0, 0]], "rot": [[0, 0, 0]]}, focal=30.0)
    assert sh.cams[0]["exposure"] == SNOW_EXPOSURE and sh.shots[0]["frames"] == FRAMES["avalanche_winter"]["W02"]
    spec = load_jsonc(ROOT / "scenarios" / "avalanche" / "avalanche_sar_07.jsonc")
    assert SNOW_EXPOSURE["bias"] == spec["scene"]["exposure_ev"]  # as the drone's own cameras


@pytest.mark.parametrize("target", [(1110, 253), (1910, 10), (10, 1430), (960, 720), (40, 700)])
def test_a_zoom_keeps_its_target_on_screen_from_the_first_frame(target):
    """The belongings shot's sleeping bag sat near the top of an oblique photo: the zoom moved its centre in
    photo pixels while the enlargement grew, and the bag left the screen until the zoom was nearly done."""
    from demo_movie import data_shots as ds
    iw, ih = 1920, 1440
    for zoom_to in (4.0, 1.3):
        for k in range(21):
            zt = k / 20
            z = 1.0 + (zoom_to - 1.0) * zt
            u, v = ty.cover_map(iw, ih, ty.W, ty.H, ds.zoom_center(iw, ih, target, zt, z), z)(*target)
            assert 0 <= u <= ty.W and 0 <= v <= ty.H, (zoom_to, zt, u, v)
        cx, cy = ds.zoom_center(iw, ih, target, 1.0, zoom_to)
        assert (cx, cy) == pytest.approx(target)
