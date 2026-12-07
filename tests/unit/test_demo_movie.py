"""The demo movie's offline pieces (tools/demo_movie): coordinates, run loading, timeline."""
import json
import math
import sys
from pathlib import Path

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
    # the edit uses: S03a 55 (+8 black), S10 90, S12 45, S14 120 of the rendered frames
    assert FRAMES["S03a"] >= 55 and FRAMES["S10"] >= 90
    assert FRAMES["S12"] >= 45 and FRAMES["S14"] >= 120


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
    from demo_movie import disaster_edit, disaster_shots, edit, forest_edit, forest_plan, forest_shots
    from demo_movie.disaster_edit import damage_words, found_clue
    # VIVID 2 compares AI models: the films call the one that flew "the AI model", never by name
    assert disaster_edit.AI == "the AI model" and disaster_edit.cap(disaster_edit.AI) == "The AI model"
    for mod in (disaster_edit, disaster_shots, edit, forest_edit, forest_plan, forest_shots):
        code = [l.split("#")[0] for l in Path(mod.__file__).read_text(encoding="utf-8").splitlines()]
        strings = [l for l in code if '"' in l and '"""' not in l]
        assert not [l for l in strings if "Claude" in l or "CLAUDE'S" in l or "Opus" in l]
    run = SimpleNamespace(
        meta={"clues": [{"id": "Skis1", "asset": "VIVID2_Clue_Skis_Orange"}, {"id": "Pack1", "asset": "VIVID2_Clue_Backpack_Red"}]},
        result={"metrics": {"damage": {"areas": {"debris": {"recall": 0.52}},
                                       "clues": {"clues": 2, "matched": {"Skis1": {"error_m": 0.5}}},
                                       "buried": {"covered": {"Buried1": False, "Buried2": True}}}}})
    assert damage_words(run) == {"debris": "half the debris mapped", "gear": "the skis found, not the backpack",
                                 "buried": "one buried victim inside the map"}
    assert found_clue(run, ("Pack1", "Skis1")) == "Skis1"


def test_placed_keeps_a_slope_laid_targets_roll_and_pitch():
    from demo_movie import planlib as pl

    upright = pl.placed({"id": "Hiker1", "asset": "A", "ned": [1, 2, -3], "yaw_deg": 40}, "/Game/T")
    assert upright["rotation"] == [0.0, 0.0, 40.0]
    assert upright["location"] == [100.0, 200.0, 300.0]
    laid = pl.placed({"id": "Hiker2", "asset": "A", "ned": [1, 2, -3], "yaw_deg": 40, "rpy_deg": [5.7, -6.3, 40.0]},
                     "/Game/T")
    assert laid["rotation"] == [5.7, -6.3, 40.0]  # an Unreal rotator's roll, pitch, yaw are the NED ones
