"""VIVID 2 Gz world builder (numpy only, no Gazebo): meshes, trees, textures, the map build, SDF, the sun."""
import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from vivid2.gz import meshes, sdf
from vivid2.gz.world import sun_position
from vivid2.gz.worldgen import MapStyle, _trail_distance, build_map, find_trees, foliage_texture, tiles_near
from vivid2.lite.core import Rasters

CROWNS = [(30.0, 40.0, 14.0), (80.0, 120.0, 18.0), (150.0, 60.0, 12.0), (120.0, 170.0, 16.0)]  # n, e, height
TRAIL = [[[0.0, 100.0], [200.0, 100.0]]]  # north-south, along e = 100 (n, e)


def _ground(n, e):
    return -(200.0 + 6.0 * np.sin(n / 37.0) + 4.0 * np.cos(e / 23.0))  # down


@pytest.fixture(scope="module")
def rasters():
    """200 x 200 m at 1 m: rolling ground and four round crowns (radius ~3.5 m), one of them over the trail."""
    n = np.arange(201)[:, None].astype(float)
    e = np.arange(201)[None, :].astype(float)
    g = _ground(n, e) + 0 * e
    top = g.copy()
    for cn, ce, h in CROWNS:
        r = np.hypot(n - cn, e - ce)
        top = np.minimum(top, g - h * np.clip(1.0 - (r / 3.5) ** 2, 0.0, 1.0))
    top[(top > g - 1.0)] = g[(top > g - 1.0)]
    return Rasters(g.astype(np.float32), top.astype(np.float32), 0.0, 0.0, 1.0, "Synth")


def _style():
    return MapStyle(trails=[{"width_m": 1.2, "soft_m": 0.4, "polylines_ne": TRAIL}])


@pytest.fixture(scope="module")
def built(rasters, tmp_path_factory):
    out = tmp_path_factory.mktemp("gz")
    return out, build_map(rasters, out, _style(), tile_m=100.0, px_per_m=2.0)


def _tree_files(root):
    return sorted(p for p in (root / "Synth").rglob("*") if p.is_file())


# --- meshes ------------------------------------------------------------------------------------------------

def test_grid_mesh_and_height_agree_at_nodes_and_inside_cells():
    z = np.random.RandomState(1).uniform(0, 5, (6, 7))
    v, f, uv = meshes.grid_mesh(z, 10.0, 20.0, 2.0)
    assert v.shape == (42, 3) and f.shape == (2 * 5 * 6, 3)
    assert np.allclose(v[:, 2], z.ravel())
    for i in range(6):
        for j in range(7):
            assert meshes.grid_height(z, 10.0, 20.0, 2.0, 10.0 + 2.0 * j, 20.0 + 2.0 * i) == pytest.approx(z[i, j], abs=1e-5)
    # inside a cell the height is that of the triangle the point lies in: a point on a triangle's face
    tri = v[f[7]]
    c = tri.mean(0)
    assert meshes.grid_height(z, 10.0, 20.0, 2.0, c[0], c[1]) == pytest.approx(c[2])


def test_glb_round_trip(tmp_path):
    b = meshes.MeshBuilder()
    v, f = meshes.icosphere(1)
    b.add("leaf", v, f, v[:, :2])
    b.add("bark", *meshes.prism(6, 0.2, 0.1, 0.0, 3.0))
    tex = meshes.png_bytes(foliage_texture((0.4, 0.5, 0.2), 3, open_frac=0.5, size=64))
    meshes.write_glb(tmp_path / "t.glb", b, {"leaf": {"kd": (1, 1, 1), "texture": tex, "mask": True},
                                             "bark": {"kd": (0.7, 0.7, 0.6)}})
    data = (tmp_path / "t.glb").read_bytes()
    magic, version, length = struct.unpack("<III", data[:12])
    assert (magic, version, length) == (0x46546C67, 2, len(data))
    jlen = struct.unpack("<I", data[12:16])[0]
    gl = json.loads(data[20:20 + jlen])
    mats = {m["name"]: m for m in gl["materials"]}
    assert mats["leaf"]["alphaMode"] == "MASK" and "alphaMode" not in mats["bark"]
    assert "matrix" not in gl["nodes"][0]  # Gazebo reads glTF vertices as z-up: written as they are
    pos = [gl["accessors"][p["attributes"]["POSITION"]] for p in gl["meshes"][0]["primitives"]]
    assert sum(a["count"] for a in pos) == len(v) + len(meshes.prism(6, 0.2, 0.1, 0.0, 3.0)[0])


def test_foliage_texture_has_the_asked_share_of_gaps_and_repeats():
    img = foliage_texture((0.4, 0.5, 0.2), 7, open_frac=0.4, size=128)
    assert img.shape == (128, 128, 4)
    assert (img[..., 3] == 0).mean() == pytest.approx(0.4, abs=0.02)
    # it tiles: the jump across the wrap is no bigger than between neighbouring rows
    a = img[..., :3].astype(float)
    wrap = np.abs(a[0] - a[-1]).mean()
    inner = np.abs(np.diff(a, axis=0)).mean()
    assert wrap < 3.0 * inner


# --- trees -------------------------------------------------------------------------------------------------

def test_tree_tops_at_the_canopy_maxima(rasters):
    trees = find_trees(np.asarray(rasters.ground_down, float), np.asarray(rasters.top_down, float), 0.0, 0.0, 1.0,
                       MapStyle(), seed=0)
    assert len(trees) == len(CROWNS)
    for cn, ce, h in CROWNS:
        t = min(trees, key=lambda t: math.hypot(t.n - cn, t.e - ce))
        assert math.hypot(t.n - cn, t.e - ce) <= 1.0
        assert t.height == pytest.approx(h, abs=1.5)
        assert 2.0 <= t.radius <= 4.5


def test_no_trunk_on_a_trail(rasters):
    style = _style()
    trees = find_trees(np.asarray(rasters.ground_down, float), np.asarray(rasters.top_down, float), 0.0, 0.0, 1.0,
                       style, seed=0)
    d = [_trail_distance(np.array([t.e]), np.array([t.n]), TRAIL)[0, 0] for t in trees]
    assert min(d) >= 0.6 + 0.5 - 1e-6  # half the trail's width + the clearance
    assert len(trees) == len(CROWNS)  # the tree on the trail is moved, not dropped


# --- the map build -------------------------------------------------------------------------------------------

def test_build_writes_tiles_and_a_manifest(built, rasters):
    out, man = built
    assert man["map"] == "Synth" and man["n_trees"] == len(CROWNS)
    assert len(man["tiles"]) == 4  # 200 x 200 m in 100 m tiles
    for t in man["tiles"]:
        assert (out / "Synth" / t["ground"]).exists()
        if t.get("forest"):
            assert (out / "Synth" / t["forest"]).suffix == ".glb"
    assert json.loads((out / "Synth/manifest.json").read_text()) == man


def test_ground_mesh_heights_are_the_raster(built, rasters):
    out, man = built
    t = man["tiles"][0]
    v = np.array([[float(x) for x in line.split()[1:4]] for line in (out / "Synth" / t["ground"]).read_text().splitlines()
                  if line.startswith("v ")])
    x0, y0 = t["bounds_en"][:2]
    j = np.round(v[:, 0] - rasters.e0).astype(int)
    i = np.round(v[:, 1] - rasters.n0).astype(int)
    assert np.allclose(v[:, 0], rasters.e0 + j) and np.allclose(v[:, 1], rasters.n0 + i)
    assert np.allclose(v[:, 2], -np.asarray(rasters.ground_down, float)[i, j], atol=2e-3)
    assert v[:, 0].min() == pytest.approx(x0) and v[:, 1].min() == pytest.approx(y0)


def test_build_is_deterministic(built, rasters, tmp_path):
    out, man = built
    man2 = build_map(rasters, tmp_path, _style(), tile_m=100.0, px_per_m=2.0)
    assert man2 == man
    a = {p.relative_to(out).as_posix(): hashlib.sha1(p.read_bytes()).hexdigest() for p in _tree_files(out)}
    b = {p.relative_to(tmp_path).as_posix(): hashlib.sha1(p.read_bytes()).hexdigest() for p in _tree_files(tmp_path)}
    assert a == b


def test_tiles_near(built):
    _out, man = built
    keys = {t["key"] for t in tiles_near(man, [[10.0, 10.0], [20.0, 20.0]], 5.0)}
    assert len(keys) == 1
    assert len(tiles_near(man, [[95.0, 95.0], [105.0, 105.0]], 0.0)) == 4
    assert len(tiles_near(man, [[50.0, 50.0]], 60.0)) == 4


# --- SDF and the sun ---------------------------------------------------------------------------------------

def test_world_sdf_is_valid_xml_with_a_quadrotor_and_cameras():
    cams = sdf.rig_cameras(320, 240, (80, 20))
    text = sdf.world_sdf("w", [sdf.drone_sdf(1, 2, 3, 0.5), sdf.rig_sdf(cams, 0, 0, 10),
                               sdf.person_proxy_sdf("p", 0, 0, 0, 0, "lying", sdf.JACKETS["red"], 3)])
    root = ET.fromstring(text)
    plugins = [p.get("name") for p in root.iter("plugin")]
    assert plugins.count("gz::sim::systems::MulticopterMotorModel") == 4
    assert "gz::sim::systems::MulticopterVelocityControl" in plugins
    assert {c.kind for c in cams} == {"camera", "depth_camera", "segmentation"} and len(cams) == 6
    assert len([s for s in root.iter("sensor")]) == 6
    assert any(p.get("name") == "gz::sim::systems::Label" for p in root.iter("plugin"))


def test_gz_yaw_and_sun():
    assert sdf.gz_yaw(0.0) == pytest.approx(math.pi / 2)  # north = Gazebo's +y
    assert sdf.gz_yaw(90.0) == pytest.approx(0.0)  # east = +x
    # equinox noon (solar time) at 24.24 N: the sun ~66 degrees up, due south
    elev, az = sun_position(24.2436, 121.2467, "2026-03-20", "11:59", 8.0)
    assert elev == pytest.approx(65.8, abs=1.5) and az == pytest.approx(180.0, abs=8.0)
    elev, az = sun_position(24.2436, 121.2467, "2026-09-28", "07:00", 8.0)
    assert 5.0 < elev < 25.0 and 80.0 < az < 110.0  # morning: low in the east


# --- people ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pose, lo, hi", [("standing", 1.55, 1.95), ("waving", 1.75, 2.25), ("crouching", 0.95, 1.35),
                                          ("sitting", 0.8, 1.2), ("lying", 0.2, 0.4)])
def test_people_poses(pose, lo, hi, tmp_path):
    from vivid2.gz.people import person_mesh, write_person

    b, mats = person_mesh(pose, sdf.JACKETS["red"], seed=11)
    v = np.concatenate([v for parts in b.parts.values() for v, *_ in parts])
    assert v[:, 2].min() == pytest.approx(0.0, abs=1e-9)  # on the ground
    assert lo <= v[:, 2].max() <= hi
    assert abs(v[:, 0].max() + v[:, 0].min()) < 1e-9 and abs(v[:, 1].max() + v[:, 1].min()) < 1e-9  # centred
    assert mats["jacket"]["kd"] == sdf.JACKETS["red"] and b.n_triangles < 1500
    if pose == "lying":
        assert np.ptp(v[:, 1]) > 1.5  # lying along y
    p = write_person(tmp_path / "p.glb", pose, sdf.JACKETS["red"], 11)
    assert p.read_bytes() == write_person(tmp_path / "q.glb", pose, sdf.JACKETS["red"], 11).read_bytes()


# --- dressing people for their contrast, exposure -----------------------------------------------------------

def test_srgb_to_lab_matches_known_values():
    from vivid2.gz.people import srgb_to_lab

    lab = srgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert lab[0] == pytest.approx([100.0, 0.0, 0.0], abs=0.05)
    assert lab[1] == pytest.approx([0.0, 0.0, 0.0], abs=0.05)
    assert lab[2] == pytest.approx([53.24, 80.09, 67.20], abs=0.3)  # sRGB red


def test_top_view_shares_add_up_and_a_lying_person_shows_their_trousers():
    from vivid2.gz.people import person_mesh, top_view_shares

    for pose in ("standing", "lying"):
        sh = top_view_shares(person_mesh(pose, sdf.JACKETS["red"], 5)[0])
        assert sum(sh.values()) == pytest.approx(1.0)
    assert top_view_shares(person_mesh("lying", sdf.JACKETS["red"], 5)[0])["trousers"] > 0.3


@pytest.mark.parametrize("target", [8.0, 15.0, 25.0])  # (the most within reach: about 30)
def test_outfit_reaches_the_contrast_asked(target):
    from vivid2.gz.people import outfit_for_contrast

    for hue in sorted(sdf.JACKETS):
        j, tr, pred = outfit_for_contrast("lying", 3, target, (0.62, 0.58, 0.43), hue)
        assert pred == pytest.approx(target, rel=1e-3)
        assert all(0.0 <= c <= 1.0 for c in j + tr)


def test_outfit_too_bright_to_reach_takes_the_furthest():
    from vivid2.gz.people import outfit_for_contrast

    j, tr, pred = outfit_for_contrast("standing", 3, 500.0, (0.62, 0.58, 0.43), "yellow")
    assert pred < 500.0 and any(np.allclose(j, c) for c in sdf.JACKETS.values())


def test_exposure_and_camera_gain():
    assert sdf.exposure(60.0) == pytest.approx(1.0)
    assert sdf.exposure(30.0) > 1.0 and sdf.exposure(10.0) > sdf.exposure(30.0) and sdf.exposure(1.0) <= 3.0
    assert sdf.camera_gain(58.0) == pytest.approx(1.0) and 1.0 < sdf.camera_gain(10.0) <= 2.0


def test_build_writes_the_ground_colour(built):
    from vivid2.gz.worldgen import ground_rgb

    out, man = built
    img = np.load(out / "Synth" / "ground_rgb.npy")
    assert img.shape == (201, 201, 3) and img.dtype == np.uint8
    c = ground_rgb(out, man, 50.0, 50.0)
    assert c.shape == (3,) and 0.1 < c.mean() < 0.9


# --- vivid2 gz fly: the agent's factory -----------------------------------------------------------------------

def test_agent_factory_takes_the_flyoff_convention_and_a_world_factory(tmp_path, monkeypatch):
    from vivid2.gz.commands import agent_factory

    (tmp_path / "flyoff_agent.py").write_text(
        "def make_agent(plan_text, perception):\n    return ('flyoff', plan_text, perception)\n", encoding="utf-8")
    (tmp_path / "world_agent.py").write_text("def build(world):\n    return ('world', world)\n", encoding="utf-8")
    make = agent_factory(str(tmp_path / "flyoff_agent.py"))
    assert make("W", "PLAN", "P") == ("flyoff", "PLAN", "P")
    monkeypatch.chdir(tmp_path)
    assert agent_factory("world_agent:build")("W", "PLAN", "P") == ("world", "W")
    with pytest.raises(SystemExit):
        agent_factory(str(tmp_path / "missing.py"))
